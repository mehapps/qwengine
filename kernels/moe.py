"""Routed NVFP4 experts (W4A16): 256 experts, 2048 -> 512 (gate, up) -> 2048, SiLU(gate) * up.

NVFP4 layout as stored (ref.Checkpoint.nvfp4): e2m1 codes two per byte, low nibble = even element; one e4m3 scale per
16 elements; one fp32 weight_scale_2 per expert projection. The code x e4m3 scale product has at most 6 significant
bits, so it is exactly a bf16: the kernels dequantize to bf16 with no rounding and apply weight_scale_2 to the fp32
accumulator. The only rounding beyond fp32 sums is the bf16 activations (x, and act between the two GEMMs).

Prefill: the (token, slot) pairs are sorted by expert and cut into blocks of BM rows of one expert (tensor cores).
Decode (T <= 16: batches, spec verify): a CUDA-core GEMV per pair, no sort; a token's result never depends on the
other rows, so verify / batched rows are bit for bit T = 1 (tests/gpu_moe_exact.py), and it is ~2-4x faster than
BM 16 MMA tiles (one valid row of 16). No atomics: w2 writes each pair's output, combine sums a token's 8 in slot
order (deterministic: bit-identical runs, needed for warm == cold).

API
    W = stack(get, layer)            -> dict of stacked weights (get(name) -> tensor, e.g. ref.Checkpoint.raw);
                                        w13 [256, 1024, 1024] u8 (gate rows then up rows), s13 [256, 1024, 128] e4m3,
                                        g13 [256, 2] f32, w2 [256, 2048, 256] u8, s2 [256, 2048, 32] e4m3, g2 [256] f32
    out = moe(x, idx, wts, W, tile=None)
                                     x [T, 2048] bf16, idx [T, 8] int (router top-8), wts [T, 8] fp32 (renormalized)
                                     -> fp32 [T, 2048] = sum_k wts[t, k] * expert_{idx[t, k]}(x[t]) (no shared expert,
                                     no edit: the caller adds those); tile forces the prefill tiles (GPU tile sweeps)
    idx, wts = route(lg)             lg [T, 256] fp32 router logits -> idx [T, 8] int32 (top 8, descending; ties: the
                                     lower expert), wts [T, 8] fp32 = their softmax (= softmax over all, renormalized);
                                     lg's rows may be strided (a column view of a fused router GEMM)
    y = pairs(x, idx, W)             decode (T * 8 <= DECODE) without the combine: y [T * 8, 2048] fp32 unweighted
                                     expert outputs (row 8 t + k); the caller combines (common.moe_out: one launch)
    y, wts[, sh] = route_pairs(x, lg, W, shared=None)
                                     route + pairs in two launches (each GEMV program recomputes its pair's expert
                                     from the logits), same bits; shared = the FP8 shared expert (gu q, s, down q, s):
                                     also run as a 9th pair per token -> sh [T, 2048] fp32 (other bits than fp8.gemm)
The caller does the router GEMM and (unless shared) the shared expert (fp8.gemm).
"""
import os

import torch
import triton
import triton.language as tl

from .common import PDL, PROF, e2m1, gdc_launch_dependents, gdc_wait, mma, prof_mark, silu, to_bf16

E, H, NI = 256, 2048, 512
_E = tl.constexpr(E)


def stack(get, layer, prefix='model.language_model.'):
    p = f'{prefix}layers.{layer}.mlp.experts.'
    W = {k: [] for k in ('w13', 's13', 'g13', 'w2', 's2', 'g2')}
    for e in range(E):
        f = lambda n, k: get(f'{p}{e}.{n}.{k}')  # noqa: E731
        W['w13'].append(torch.cat([f('gate_proj', 'weight'), f('up_proj', 'weight')]))
        W['s13'].append(torch.cat([f('gate_proj', 'weight_scale'), f('up_proj', 'weight_scale')]).view(torch.uint8))
        W['g13'].append(torch.stack([f('gate_proj', 'weight_scale_2'), f('up_proj', 'weight_scale_2')]).float())
        W['w2'].append(f('down_proj', 'weight'))
        W['s2'].append(f('down_proj', 'weight_scale').view(torch.uint8))
        W['g2'].append(f('down_proj', 'weight_scale_2').float().reshape(()))
    W = {k: torch.stack(v) for k, v in W.items()}
    W['s13'], W['s2'] = W['s13'].view(torch.float8_e4m3fn), W['s2'].view(torch.float8_e4m3fn)
    return W


def blocks(sorted_e, BM, n_blk):
    """sorted_e: expert per sorted pair. -> (expert, row0, row1) per block, int32 [n_blk]; expert -1 = unused.
    On device, no host sync; n_blk is an upper bound that depends only on the pair count (CUDA-graph safe)."""
    ar = torch.arange(E, device=sorted_e.device)
    start = torch.searchsorted(sorted_e, ar)
    cnt = torch.searchsorted(sorted_e, ar, right=True) - start
    nb = (cnt + BM - 1) // BM
    cb = nb.cumsum(0)  # first block of the next expert
    b = torch.arange(n_blk, device=sorted_e.device)
    e = torch.searchsorted(cb, b, right=True)
    ec = e.clamp(max=E - 1)
    r0 = start[ec] + (b - (cb[ec] - nb[ec])) * BM
    return torch.where(e < E, e, -1).int(), r0.int(), (start[ec] + cnt[ec]).int()


@triton.jit
def _e2m1h(c):
    """Low nibble e2m1 code -> fp32 value / 2^14, exact: the 3 magnitude bits placed as the fp16 exponent's low bits and
    first mantissa bit give 2^-14 times the e2m1 value (its subnormal 0.5 included); the sign goes to bit 15. Half the
    integer ops of common.e2m1 (the GEMVs are partly ALU bound); callers fold the 2^14 into the scale."""
    c = c.to(tl.int16)
    return (((c & 7) << 9) | ((c & 8) << 12)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _wraw(w_ptr, s_ptr, n, k0, ldw, lds, BK: tl.constexpr):
    """Packed codes q [BN, BK // 2] u8 and their scales [BN, BK // 2] e4m3 of weight rows n, elements k0..k0+BK."""
    j = k0 // 2 + tl.arange(0, BK // 2)
    return tl.load(w_ptr + n[:, None] * ldw + j[None, :]), tl.load(s_ptr + n[:, None] * lds + (j // 8)[None, :])


@triton.jit
def _deq(q, s):
    """-> fp32 (even elements, odd elements), exact (code x scale has at most 6 significant bits)."""
    s = s.to(tl.float32) * 16384.0
    return _e2m1h(q) * s, _e2m1h(q >> 4) * s


@triton.jit
def _wtile(w_ptr, s_ptr, n, k0, ldw, lds, BK: tl.constexpr):
    """Dequantized weight rows n, elements k0..k0+BK, as bf16 [BN, BK] (exact)."""
    g0, g1 = _deq(*_wraw(w_ptr, s_ptr, n, k0, ldw, lds, BK))
    return tl.interleave(g0, g1).to(tl.bfloat16)


@triton.jit
def _wpair(w_ptr, s_ptr, n, k0, ldw, lds, BK: tl.constexpr):
    """Weight rows n, elements k0..k0+BK as fp32 (even elements, odd elements), each [BN, BK // 2] (exact)."""
    return _deq(*_wraw(w_ptr, s_ptr, n, k0, ldw, lds, BK))


@triton.jit
def _topk(lg_ptr, t, tm, sl):
    """Router top 8 of rows t [BT] (mask tm): ids [BT, 8] int32 (descending; ties: the lower expert), logits [BT, 8]."""
    e = tl.arange(0, _E)
    v = tl.load(lg_ptr + t[:, None] * sl + e[None, :], mask=tm[:, None], other=0.)
    j = tl.arange(0, 8)
    val = tl.zeros([t.shape[0], 8], tl.float32)
    ids = tl.zeros([t.shape[0], 8], tl.int32)
    for k in tl.static_range(8):
        m = tl.max(v, 1)
        i = tl.min(tl.where(v == m[:, None], e[None, :], _E), 1)
        val = tl.where(j[None, :] == k, m[:, None], val)
        ids = tl.where(j[None, :] == k, i[:, None], ids)
        v = tl.where(e[None, :] == i[:, None], -float('inf'), v)
    return ids, val


@triton.jit
def _softmax8(val):
    p = tl.exp(val - tl.max(val, 1)[:, None])
    return p / tl.sum(p, 1)[:, None]


@triton.jit
def _slot(lg_ptr, sl, p):
    """Expert of routed pair p (token p // 8, slot p % 8) from the router logits, as route picks it: p % 8 + 1 rounds
    of max over (logit, -expert) packed in one int64 (one reduction a round; -0 counts as +0, as route's ==)."""
    e = tl.arange(0, _E)
    b = (tl.load(lg_ptr + (p // 8) * sl + e) + 0.0).to(tl.int32, bitcast=True)
    key = ((b ^ ((b >> 31) & 0x7FFFFFFF)).to(tl.int64) << 32) | (e ^ (_E - 1))  # int order = float order
    for _ in range(p % 8):
        key = tl.where(key == tl.max(key, 0), -0x7FFFFFFFFFFFFFFF, key)
    return ((tl.max(key, 0) & (_E - 1)) ^ (_E - 1)).to(tl.int64)


@triton.jit
def _f8pair(w_ptr, n, k0, ld, BK: tl.constexpr):
    """FP8 e4m3 rows n (row stride ld), elements k0..k0+BK as fp32 (even, odd elements), each [BN, BK // 2]."""
    j = k0 // 2 + tl.arange(0, BK // 2)
    v = tl.load(w_ptr.to(tl.pointer_type(tl.uint16)) + n[:, None] * (ld // 2) + j[None, :])
    return _f8(v & 255), _f8(v >> 8)


@triton.jit
def _f8(b):
    return b.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)


@triton.jit
def _w13_gemv(x_ptr, idx_ptr, lg_ptr, sl, w_ptr, s_ptr, g_ptr, act_ptr, wts_ptr, P, sq_ptr, ss_ptr,
              BN: tl.constexpr, BK: tl.constexpr, H: tl.constexpr, NI: tl.constexpr, ROUTE: tl.constexpr,
              SH: tl.constexpr):
    """Decode: one (token, slot) pair per program, no tensor cores; a pair's result never depends on the others.
    ROUTE: routing fused, each program picks its pair's expert from the router logits itself (no route launch); the
    programs (0, p) write idx[p] and their logit (into wts, made weights by _w2_gemv). SH: programs p >= P are the
    shared expert of token p - P (FP8 gate|up rows sq [2 NI, H], row scales ss; last: 4% faster at T = 1 than
    first, 6% slower at T = 4)."""
    p = tl.program_id(1)
    gdc_wait()  # (the expert id comes from the router: no weight can be read before it)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    if SH and p >= P:
        xe = x_ptr + (p - P) * H + 2 * tl.arange(0, BK // 2)
        ag = tl.zeros([BN, BK // 2], tl.float32)
        au = tl.zeros([BN, BK // 2], tl.float32)
        for k0 in range(0, H, BK):
            x0 = tl.load(xe + k0).to(tl.float32)[None, :]
            x1 = tl.load(xe + k0 + 1).to(tl.float32)[None, :]
            g0, g1 = _f8pair(sq_ptr, n, k0, H, BK)
            ag += g0 * x0 + g1 * x1
            u0, u1 = _f8pair(sq_ptr, n + NI, k0, H, BK)
            au += u0 * x0 + u1 * x1
        gdc_launch_dependents()
        a = silu(tl.sum(ag, 1) * tl.load(ss_ptr + n)) * (tl.sum(au, 1) * tl.load(ss_ptr + n + NI))
    else:
        if ROUTE:
            e = _slot(lg_ptr, sl, p)
            if tl.program_id(0) == 0:
                tl.store(idx_ptr + p, e.to(tl.int32))
                tl.store(wts_ptr + p, tl.load(lg_ptr + (p // 8) * sl + e))
        else:
            e = tl.load(idx_ptr + p).to(tl.int64)
        we = w_ptr + e * (2 * NI * H // 2)
        se = s_ptr + e * (2 * NI * H // 16)
        xe = x_ptr + (p // 8) * H + 2 * tl.arange(0, BK // 2)
        ag = tl.zeros([BN, BK // 2], tl.float32)
        au = tl.zeros([BN, BK // 2], tl.float32)
        for k0 in range(0, H, 2 * BK):  # two K steps a round, loads first: 4.3% faster at T = 1, same sums
            gqa, gsa = _wraw(we, se, n, k0, H // 2, H // 16, BK)
            uqa, usa = _wraw(we, se, n + NI, k0, H // 2, H // 16, BK)
            gqb, gsb = _wraw(we, se, n, k0 + BK, H // 2, H // 16, BK)
            uqb, usb = _wraw(we, se, n + NI, k0 + BK, H // 2, H // 16, BK)
            x0 = tl.load(xe + k0).to(tl.float32)[None, :]
            x1 = tl.load(xe + k0 + 1).to(tl.float32)[None, :]
            g0, g1 = _deq(gqa, gsa)
            ag += g0 * x0 + g1 * x1
            u0, u1 = _deq(uqa, usa)
            au += u0 * x0 + u1 * x1
            x0 = tl.load(xe + k0 + BK).to(tl.float32)[None, :]
            x1 = tl.load(xe + k0 + BK + 1).to(tl.float32)[None, :]
            g0, g1 = _deq(gqb, gsb)
            ag += g0 * x0 + g1 * x1
            u0, u1 = _deq(uqb, usb)
            au += u0 * x0 + u1 * x1
        gdc_launch_dependents()
        a = silu(tl.sum(ag, 1) * tl.load(g_ptr + 2 * e)) * (tl.sum(au, 1) * tl.load(g_ptr + 2 * e + 1))
    tl.store(act_ptr + p * NI + n, to_bf16(a))


@triton.jit
def _w2_gemv(act_ptr, idx_ptr, w_ptr, s_ptr, g_ptr, y_ptr, wts_ptr, P, dq_ptr, ds_ptr,
             BN: tl.constexpr, BK: tl.constexpr, H: tl.constexpr, NI: tl.constexpr, ROUTE: tl.constexpr,
             SH: tl.constexpr):
    """Programs as _w13_gemv's (shared: FP8 down rows dq [H, NI], row scales ds); y row p. ROUTE: program (0, 8 t)
    turns token t's 8 logits (from _w13_gemv, in wts) into route's weights."""
    p = tl.program_id(1)
    gdc_wait()
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    ae = act_ptr + p * NI + 2 * tl.arange(0, BK // 2)
    acc = tl.zeros([BN, BK // 2], tl.float32)
    if SH and p >= P:
        for k0 in range(0, NI, BK):
            w0, w1 = _f8pair(dq_ptr, n, k0, NI, BK)
            acc += w0 * tl.load(ae + k0).to(tl.float32)[None, :] + w1 * tl.load(ae + k0 + 1).to(tl.float32)[None, :]
        o = tl.sum(acc, 1) * tl.load(ds_ptr + n)
    else:
        e = tl.load(idx_ptr + p).to(tl.int64)
        if ROUTE and tl.program_id(0) == 0 and p % 8 == 0:
            w = wts_ptr + p + tl.arange(0, 8)[None, :]
            tl.store(w, _softmax8(tl.load(w)))
        we = w_ptr + e * (H * NI // 2)
        se = s_ptr + e * (H * NI // 16)
        for k0 in range(0, NI, BK):
            w0, w1 = _wpair(we, se, n, k0, NI // 2, NI // 16, BK)
            acc += w0 * tl.load(ae + k0).to(tl.float32)[None, :] + w1 * tl.load(ae + k0 + 1).to(tl.float32)[None, :]
        o = tl.sum(acc, 1) * tl.load(g_ptr + e)
    gdc_launch_dependents()
    tl.store(y_ptr + p.to(tl.int64) * H + n, o)


@triton.jit
def _w13_kernel(x_ptr, pair_ptr, be_ptr, b0_ptr, b1_ptr, w_ptr, s_ptr, g_ptr, act_ptr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, H: tl.constexpr, NI: tl.constexpr):
    b = tl.program_id(1)
    e = tl.load(be_ptr + b)
    if e >= 0:
        r = tl.load(b0_ptr + b) + tl.arange(0, BM)
        rm = r < tl.load(b1_ptr + b)
        t = tl.load(pair_ptr + r, mask=rm, other=0) // 8
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        we = w_ptr + e.to(tl.int64) * (2 * NI * H // 2)
        se = s_ptr + e.to(tl.int64) * (2 * NI * H // 16)
        k = tl.arange(0, BK)
        ag = tl.zeros([BM, BN], tl.float32)
        au = tl.zeros([BM, BN], tl.float32)
        for k0 in range(0, H, BK):
            x = tl.load(x_ptr + t[:, None] * H + k0 + k[None, :])
            ag = mma(x, tl.trans(_wtile(we, se, n, k0, H // 2, H // 16, BK)), ag)
            au = mma(x, tl.trans(_wtile(we, se, n + NI, k0, H // 2, H // 16, BK)), au)
        a = silu(ag * tl.load(g_ptr + 2 * e)) * (au * tl.load(g_ptr + 2 * e + 1))
        tl.store(act_ptr + r[:, None] * NI + n[None, :], to_bf16(a), mask=rm[:, None])


@triton.jit
def _w2_kernel(act_ptr, pair_ptr, be_ptr, b0_ptr, b1_ptr, w_ptr, s_ptr, g_ptr, y_ptr, wts_ptr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, H: tl.constexpr, NI: tl.constexpr):
    """y[pair] = (expert output * weight_scale_2) * wts[pair]: the two fp32 products torch's combine did (same bits)."""
    b = tl.program_id(1)
    e = tl.load(be_ptr + b)
    if e >= 0:
        r = tl.load(b0_ptr + b) + tl.arange(0, BM)
        rm = r < tl.load(b1_ptr + b)
        rc = tl.minimum(r, tl.load(b1_ptr + b) - 1)
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        we = w_ptr + e.to(tl.int64) * (H * NI // 2)
        se = s_ptr + e.to(tl.int64) * (H * NI // 16)
        k = tl.arange(0, BK)
        acc = tl.zeros([BM, BN], tl.float32)
        for k0 in range(0, NI, BK):
            a = tl.load(act_ptr + rc[:, None] * NI + k0 + k[None, :])
            acc = mma(a, tl.trans(_wtile(we, se, n, k0, NI // 2, NI // 16, BK)), acc)
        p = tl.load(pair_ptr + r, mask=rm, other=0)
        w = tl.load(wts_ptr + p, mask=rm, other=0.)
        tl.store(y_ptr + p[:, None].to(tl.int64) * H + n[None, :], acc * tl.load(g_ptr + e) * w[:, None],
                 mask=rm[:, None])


@triton.jit
def _route_kernel(lg_ptr, idx_ptr, w_ptr, T, sl, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < T
    gdc_wait()
    gdc_launch_dependents()
    ids, val = _topk(lg_ptr, t, tm, sl)
    out = t[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(idx_ptr + out, ids, mask=tm[:, None])
    tl.store(w_ptr + out, _softmax8(val), mask=tm[:, None])


def route(lg):
    T = lg.shape[0]
    idx = torch.empty(T, 8, dtype=torch.int32, device=lg.device)
    wts = torch.empty(T, 8, device=lg.device)
    # one row per warp: 1.5 vs 4.3 us at T = 1 (BT 16, 4 warps), same bits on sm_120; a row never sees the others
    assert lg.stride(1) == 1  # (rows may be strided: a column view of a fused router GEMM)
    _route_kernel[(T,)](lg, idx, wts, T, lg.stride(0), BT=1, num_warps=1, launch_pdl=PDL)
    return idx, wts


def cfg(P):
    """(BM, BN13, BN2, BK, num_warps, num_stages) of the prefill tiles (P > DECODE pairs); BK = weight elements per K
    step. GPU sweeps 2026-12-09 (layer 10, 4,096 tokens, whole moe() incl. sort and sum): 2.65 ms (64, 64, 64, 128, 4,
    3 stages) -> 2.05 (2 stages) -> 1.86 (w2 128 wide, BK 64); 2,048 tokens 1.73 -> 1.24. Bit-identical: no tile
    changes the MMA's k order (checked on the GPU, tests/kbench.py)."""
    return (64, 64, 128, 64, 4, 2)


DECODE = 128  # pairs: T <= 16 (batched decode, spec verify) takes the per-pair GEMV
GEMV = (8, 256, 32, 256, 4, 4)  # BN13, BK13, BN2, BK2, warps13, warps2; GPU sweep: BN / BK / warps within ~5%


def gemv(x, idx, wts, W):
    T = x.shape[0]
    return (pairs(x, idx, W).view(T, 8, H) * wts.view(T, 8, 1).float()).sum(1)


def pairs(x, idx, W):
    """Decode path without the combine: -> y [T * 8, 2048] fp32, row 8 t + k = expert idx[t, k] of x[t] (unweighted)."""
    return _pairs(x, idx.reshape(-1).int(), None, W)[0]


def route_pairs(x, lg, W, shared=None):
    """route + pairs with the routing fused into the GEMVs (two launches): lg [T, 256] fp32 router logits (rows may be
    strided) -> (y as pairs, wts as route), the same bits as route then pairs. shared = (gu q [1024, 2048] FP8, gu row
    scales, down q [2048, 512] FP8, down row scales): the shared expert also runs here, as a 9th pair per token
    (unweighted, no edit) -> (y [8 T, 2048], wts, shared out [T, 2048] fp32); T-invariant, but not the bits of
    fp8.gemm + common.silu_mul (another sum order, MMA vs CUDA cores)."""
    assert lg.stride(1) == 1
    return _pairs(x, None, lg, W, shared)


SHARED9 = os.environ.get('QW_SHARED9') == '1'  # model.py: shared expert as the 9th pair (changes bits; default off)


def _pairs(x, idx, lg, W, shared=None):
    T = x.shape[0]
    P = T * 8
    S = T if shared is not None else 0
    BN13, BK13, BN2, BK2, nw13, nw2 = GEMV
    act = torch.empty(S + P, NI, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(S + P, H, dtype=torch.float32, device=x.device)
    R = lg is not None
    wts = torch.empty(T, 8, device=x.device) if R else act
    if R:
        idx = torch.empty(P, dtype=torch.int32, device=x.device)
    if S:
        gq, gs, dq, ds = shared
        assert gq.shape == (2 * NI, H) and dq.shape == (H, NI) and gq.dtype == dq.dtype == torch.float8_e4m3fn
        assert gq.is_contiguous() and dq.is_contiguous()
    else:
        gq, gs, dq, ds = W['w13'], W['g2'], W['w2'], W['g2']  # (unused; scale dtypes as the real ones)
    _w13_gemv[(NI // BN13, S + P)](x.contiguous(), idx, lg if R else idx, lg.stride(0) if R else 0, W['w13'], W['s13'],
                                   W['g13'], act, wts, P, gq, gs, BN=BN13, BK=BK13, H=H, NI=NI, ROUTE=R, SH=S > 0,
                                   num_warps=nw13, launch_pdl=PDL)
    _w2_gemv[(H // BN2, S + P)](act, idx, W['w2'], W['s2'], W['g2'], y, wts, P, dq, ds, BN=BN2, BK=BK2, H=H, NI=NI,
                                ROUTE=R, SH=S > 0, num_warps=nw2, launch_pdl=PDL)
    return (y[:P], wts) + ((y[P:],) if S else ())


def moe(x, idx, wts, W, tile=None):
    T = x.shape[0]
    P = T * 8
    if P <= DECODE and tile is None:
        return gemv(x, idx, wts, W)
    BM, BN13, BN2, BK, nw, *st = tile or cfg(P)
    st = dict(num_stages=st[0]) if st else {}
    flat = idx.reshape(-1)
    sorted_e, pair = flat.sort(stable=True)
    n_blk = min(E, P) + P // BM
    be, b0, b1 = blocks(sorted_e, BM, n_blk)
    pair = pair.int()
    act = torch.empty(P, NI, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(P, H, dtype=torch.float32, device=x.device)
    x = x.contiguous()
    if PROF:
        prof_mark('moe_route')
    _w13_kernel[(NI // BN13, n_blk)](x, pair, be, b0, b1, W['w13'], W['s13'], W['g13'], act,
                                     BM=BM, BN=BN13, BK=BK, H=H, NI=NI, num_warps=nw, **st)
    if PROF:
        prof_mark('moe_w13')
    _w2_kernel[(H // BN2, n_blk)](act, pair, be, b0, b1, W['w2'], W['s2'], W['g2'], y, wts.float().contiguous(),
                                  BM=BM, BN=BN2, BK=BK, H=H, NI=NI, num_warps=nw, **st)
    if PROF:
        prof_mark('moe_w2')
    out = y.view(T, 8, H).sum(1)  # (the weights are in y already: w2 multiplies as torch did, then torch's sum)
    if PROF:
        prof_mark('moe_combine')
    return out


def compile_cases():
    t = dict(pair_ptr='*i32', be_ptr='*i32', b0_ptr='*i32', b1_ptr='*i32', w_ptr='*u8', s_ptr='*fp8e4nv', g_ptr='*fp32')
    yield 'moe.route', _route_kernel, dict(lg_ptr='*fp32', idx_ptr='*i32', w_ptr='*fp32', T='i32', sl='i32'), \
        dict(BT=1), 1
    BM, BN13, BN2, BK, nw, st = cfg(4096)
    yield ('moe.w13', _w13_kernel, dict(t, x_ptr='*bf16', act_ptr='*bf16'), dict(BM=BM, BN=BN13, BK=BK, H=H, NI=NI),
           dict(num_warps=nw, num_stages=st))
    yield ('moe.w2', _w2_kernel, dict(t, act_ptr='*bf16', y_ptr='*fp32', wts_ptr='*fp32'),
           dict(BM=BM, BN=BN2, BK=BK, H=H, NI=NI), dict(num_warps=nw, num_stages=st))
    BN13, BK13, BN2, BK2, nw13, nw2 = GEMV
    g = dict(idx_ptr='*i32', w_ptr='*u8', s_ptr='*fp8e4nv', g_ptr='*fp32', wts_ptr='*fp32', P='i32')
    for R, SH in ((True, False), (False, False), (True, True)):
        f = f'{" route" * R}{" shared" * SH}'
        yield (f'moe.w13 gemv{f}', _w13_gemv, dict(g, x_ptr='*bf16', lg_ptr='*fp32', sl='i32', act_ptr='*bf16',
                                                   sq_ptr='*fp8e4nv', ss_ptr='*fp32'),
               dict(BN=BN13, BK=BK13, H=H, NI=NI, ROUTE=R, SH=SH), nw13)
        yield (f'moe.w2 gemv{f}', _w2_gemv, dict(g, act_ptr='*bf16', y_ptr='*fp32', dq_ptr='*fp8e4nv', ds_ptr='*fp32'),
               dict(BN=BN2, BK=BK2, H=H, NI=NI, ROUTE=R, SH=SH), nw2)
