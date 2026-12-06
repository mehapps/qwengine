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
The caller does the router GEMM and the shared expert (fp8.gemm).
"""
import torch
import triton
import triton.language as tl

from .common import PDL, e2m1, gdc_launch_dependents, gdc_wait, mma, silu, to_bf16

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
def _wtile(w_ptr, s_ptr, n, k0, ldw, lds, BK: tl.constexpr):
    """Dequantized weight rows n, elements k0..k0+BK, as bf16 [BN, BK] (exact)."""
    j = k0 // 2 + tl.arange(0, BK // 2)
    q = tl.load(w_ptr + n[:, None] * ldw + j[None, :])
    s = tl.load(s_ptr + n[:, None] * lds + (j // 8)[None, :]).to(tl.float32)
    return tl.interleave(e2m1(q & 15) * s, e2m1(q >> 4) * s).to(tl.bfloat16)


@triton.jit
def _wpair(w_ptr, s_ptr, n, k0, ldw, lds, BK: tl.constexpr):
    """Weight rows n, elements k0..k0+BK as fp32 (even elements, odd elements), each [BN, BK // 2] (exact)."""
    j = k0 // 2 + tl.arange(0, BK // 2)
    q = tl.load(w_ptr + n[:, None] * ldw + j[None, :])
    s = tl.load(s_ptr + n[:, None] * lds + (j // 8)[None, :]).to(tl.float32)
    return e2m1(q & 15) * s, e2m1(q >> 4) * s


@triton.jit
def _w13_gemv(x_ptr, idx_ptr, w_ptr, s_ptr, g_ptr, act_ptr,
              BN: tl.constexpr, BK: tl.constexpr, H: tl.constexpr, NI: tl.constexpr):
    """Decode: one (token, slot) pair per program, no tensor cores; a pair's result never depends on the others."""
    p = tl.program_id(1)
    gdc_wait()  # (the expert id comes from the router: no weight can be read before it)
    e = tl.load(idx_ptr + p).to(tl.int64)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    we = w_ptr + e * (2 * NI * H // 2)
    se = s_ptr + e * (2 * NI * H // 16)
    xe = x_ptr + (p // 8) * H + 2 * tl.arange(0, BK // 2)
    ag = tl.zeros([BN, BK // 2], tl.float32)
    au = tl.zeros([BN, BK // 2], tl.float32)
    for k0 in range(0, H, BK):
        x0 = tl.load(xe + k0).to(tl.float32)[None, :]
        x1 = tl.load(xe + k0 + 1).to(tl.float32)[None, :]
        g0, g1 = _wpair(we, se, n, k0, H // 2, H // 16, BK)
        ag += g0 * x0 + g1 * x1
        u0, u1 = _wpair(we, se, n + NI, k0, H // 2, H // 16, BK)
        au += u0 * x0 + u1 * x1
    gdc_launch_dependents()
    a = silu(tl.sum(ag, 1) * tl.load(g_ptr + 2 * e)) * (tl.sum(au, 1) * tl.load(g_ptr + 2 * e + 1))
    tl.store(act_ptr + p * NI + n, to_bf16(a))


@triton.jit
def _w2_gemv(act_ptr, idx_ptr, w_ptr, s_ptr, g_ptr, y_ptr,
             BN: tl.constexpr, BK: tl.constexpr, H: tl.constexpr, NI: tl.constexpr):
    p = tl.program_id(1)
    gdc_wait()
    e = tl.load(idx_ptr + p).to(tl.int64)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    we = w_ptr + e * (H * NI // 2)
    se = s_ptr + e * (H * NI // 16)
    ae = act_ptr + p * NI + 2 * tl.arange(0, BK // 2)
    acc = tl.zeros([BN, BK // 2], tl.float32)
    for k0 in range(0, NI, BK):
        w0, w1 = _wpair(we, se, n, k0, NI // 2, NI // 16, BK)
        acc += w0 * tl.load(ae + k0).to(tl.float32)[None, :] + w1 * tl.load(ae + k0 + 1).to(tl.float32)[None, :]
    gdc_launch_dependents()
    tl.store(y_ptr + p.to(tl.int64) * H + n, tl.sum(acc, 1) * tl.load(g_ptr + e))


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
def _w2_kernel(act_ptr, pair_ptr, be_ptr, b0_ptr, b1_ptr, w_ptr, s_ptr, g_ptr, y_ptr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, H: tl.constexpr, NI: tl.constexpr):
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
        tl.store(y_ptr + p[:, None].to(tl.int64) * H + n[None, :], acc * tl.load(g_ptr + e), mask=rm[:, None])


@triton.jit
def _route_kernel(lg_ptr, idx_ptr, w_ptr, T, sl, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < T
    e = tl.arange(0, _E)
    gdc_wait()
    gdc_launch_dependents()
    v = tl.load(lg_ptr + t[:, None] * sl + e[None, :], mask=tm[:, None], other=0.)
    j = tl.arange(0, 8)
    val = tl.zeros([BT, 8], tl.float32)
    ids = tl.zeros([BT, 8], tl.int32)
    for k in tl.static_range(8):
        m = tl.max(v, 1)
        i = tl.min(tl.where(v == m[:, None], e[None, :], _E), 1)
        val = tl.where(j[None, :] == k, m[:, None], val)
        ids = tl.where(j[None, :] == k, i[:, None], ids)
        v = tl.where(e[None, :] == i[:, None], -float('inf'), v)
    p = tl.exp(val - tl.max(val, 1)[:, None])
    out = t[:, None] * 8 + j[None, :]
    tl.store(idx_ptr + out, ids, mask=tm[:, None])
    tl.store(w_ptr + out, p / tl.sum(p, 1)[:, None], mask=tm[:, None])


def route(lg):
    T = lg.shape[0]
    idx = torch.empty(T, 8, dtype=torch.int32, device=lg.device)
    wts = torch.empty(T, 8, device=lg.device)
    # one row per warp: 1.5 vs 4.3 us at T = 1 (BT 16, 4 warps), same bits on sm_120; a row never sees the others
    assert lg.stride(1) == 1  # (rows may be strided: a column view of a fused router GEMM)
    _route_kernel[(T,)](lg, idx, wts, T, lg.stride(0), BT=1, num_warps=1, launch_pdl=PDL)
    return idx, wts


def cfg(P):
    """(BM, BN13, BN2, BK, num_warps) of the prefill tiles (P > DECODE pairs); BK = weight elements per K step."""
    return (64, 64, 64, 128, 4)


DECODE = 128  # pairs: T <= 16 (batched decode, spec verify) takes the per-pair GEMV
GEMV = (8, 256, 32, 256, 4, 4)  # BN13, BK13, BN2, BK2, warps13, warps2; GPU sweep: BN / BK / warps within ~5%


def gemv(x, idx, wts, W):
    T = x.shape[0]
    return (pairs(x, idx, W).view(T, 8, H) * wts.view(T, 8, 1).float()).sum(1)


def pairs(x, idx, W):
    """Decode path without the combine: -> y [T * 8, 2048] fp32, row 8 t + k = expert idx[t, k] of x[t] (unweighted)."""
    T = x.shape[0]
    P = T * 8
    BN13, BK13, BN2, BK2, nw13, nw2 = GEMV
    act = torch.empty(P, NI, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(P, H, dtype=torch.float32, device=x.device)
    i = idx.reshape(-1).int()
    _w13_gemv[(NI // BN13, P)](x.contiguous(), i, W['w13'], W['s13'], W['g13'], act, BN=BN13, BK=BK13, H=H, NI=NI,
                               num_warps=nw13, launch_pdl=PDL)
    _w2_gemv[(H // BN2, P)](act, i, W['w2'], W['s2'], W['g2'], y, BN=BN2, BK=BK2, H=H, NI=NI, num_warps=nw2,
                            launch_pdl=PDL)
    return y


def moe(x, idx, wts, W, tile=None):
    T = x.shape[0]
    P = T * 8
    if P <= DECODE and tile is None:
        return gemv(x, idx, wts, W)
    BM, BN13, BN2, BK, nw = tile or cfg(P)
    flat = idx.reshape(-1)
    sorted_e, pair = flat.sort(stable=True)
    n_blk = min(E, P) + P // BM
    be, b0, b1 = blocks(sorted_e, BM, n_blk)
    pair = pair.int()
    act = torch.empty(P, NI, dtype=torch.bfloat16, device=x.device)
    y = torch.empty(P, H, dtype=torch.float32, device=x.device)
    x = x.contiguous()
    _w13_kernel[(NI // BN13, n_blk)](x, pair, be, b0, b1, W['w13'], W['s13'], W['g13'], act,
                                     BM=BM, BN=BN13, BK=BK, H=H, NI=NI, num_warps=nw)
    _w2_kernel[(H // BN2, n_blk)](act, pair, be, b0, b1, W['w2'], W['s2'], W['g2'], y,
                                  BM=BM, BN=BN2, BK=BK, H=H, NI=NI, num_warps=nw)
    return (y.view(T, 8, H) * wts.view(T, 8, 1).float()).sum(1)


def compile_cases():
    t = dict(pair_ptr='*i32', be_ptr='*i32', b0_ptr='*i32', b1_ptr='*i32', w_ptr='*u8', s_ptr='*fp8e4nv', g_ptr='*fp32')
    yield 'moe.route', _route_kernel, dict(lg_ptr='*fp32', idx_ptr='*i32', w_ptr='*fp32', T='i32', sl='i32'), \
        dict(BT=1), 1
    BM, BN13, BN2, BK, nw = cfg(4096)
    yield 'moe.w13', _w13_kernel, dict(t, x_ptr='*bf16', act_ptr='*bf16'), dict(BM=BM, BN=BN13, BK=BK, H=H, NI=NI), nw
    yield 'moe.w2', _w2_kernel, dict(t, act_ptr='*bf16', y_ptr='*fp32'), dict(BM=BM, BN=BN2, BK=BK, H=H, NI=NI), nw
    BN13, BK13, BN2, BK2, nw13, nw2 = GEMV
    g = dict(idx_ptr='*i32', w_ptr='*u8', s_ptr='*fp8e4nv', g_ptr='*fp32')
    yield ('moe.w13 gemv', _w13_gemv, dict(g, x_ptr='*bf16', act_ptr='*bf16'), dict(BN=BN13, BK=BK13, H=H, NI=NI),
           nw13)
    yield 'moe.w2 gemv', _w2_gemv, dict(g, act_ptr='*bf16', y_ptr='*fp32'), dict(BN=BN2, BK=BK2, H=H, NI=NI), nw2
