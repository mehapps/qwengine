"""Routed NVFP4 experts (W4A16): 256 experts, 2048 -> 512 (gate, up) -> 2048, SiLU(gate) * up.

NVFP4 layout as stored (ref.Checkpoint.nvfp4): e2m1 codes two per byte, low nibble = even element; one e4m3 scale per
16 elements; one fp32 weight_scale_2 per expert projection. The code x e4m3 scale product has at most 6 significant
bits, so it is exactly a bf16: the kernels dequantize to bf16 with no rounding and apply weight_scale_2 to the fp32
accumulator. The only rounding beyond fp32 sums is the bf16 activations (x, and act between the two GEMMs).

The (token, slot) pairs are sorted by expert and cut into blocks of BM rows of one expert (prefill, BM 64); decode
(<= 64 pairs, BM 16) gives each pair its own block instead, with no sort. No atomics: w2 writes each pair's output,
combine sums a token's 8 in slot order (deterministic: bit-identical runs, needed for warm == cold).

API
    W = stack(get, layer)            -> dict of stacked weights (get(name) -> tensor, e.g. ref.Checkpoint.raw);
                                        w13 [256, 1024, 1024] u8 (gate rows then up rows), s13 [256, 1024, 128] e4m3,
                                        g13 [256, 2] f32, w2 [256, 2048, 256] u8, s2 [256, 2048, 32] e4m3, g2 [256] f32
    out = moe(x, idx, wts, W, tile=None)
                                     x [T, 2048] bf16, idx [T, 8] int (router top-8), wts [T, 8] fp32 (renormalized)
                                     -> fp32 [T, 2048] = sum_k wts[t, k] * expert_{idx[t, k]}(x[t]) (no shared expert,
                                     no edit: the caller adds those); tile overrides cfg (GPU tile sweeps)
    idx, wts = route(lg)             lg [T, 256] fp32 router logits -> idx [T, 8] int32 (top 8, descending; ties: the
                                     lower expert), wts [T, 8] fp32 = their softmax (= softmax over all, renormalized)
The caller does the router GEMM and the shared expert (fp8.gemm).
"""
import torch
import triton
import triton.language as tl

from .common import e2m1, mma, silu, to_bf16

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
def _route_kernel(lg_ptr, idx_ptr, w_ptr, T, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < T
    e = tl.arange(0, _E)
    v = tl.load(lg_ptr + t[:, None] * _E + e[None, :], mask=tm[:, None], other=0.)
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
    _route_kernel[(triton.cdiv(T, 16),)](lg.contiguous(), idx, wts, T, BT=16, num_warps=4)
    return idx, wts


def cfg(P):
    """(BM, BN13, BN2, BK, num_warps) for P routed pairs: decode = narrow tiles, many programs and 128-byte row reads
    (bandwidth bound); BK = weight elements per K step (BK / 2 packed bytes, BK / 16 scales)."""
    return (16, 32, 64, 128, 4) if P <= 64 else (64, 64, 64, 128, 4)  # (16, 16, 64, 256): 25% slower on the GPU


def moe(x, idx, wts, W, tile=None):
    T = x.shape[0]
    P = T * 8
    BM, BN13, BN2, BK, nw = tile or cfg(P)
    if P <= 64:  # decode: one block per (token, slot) pair, no sort (~20 fewer launches; a repeated expert is read
        # once per pair, which only happens across tokens of a small batch)
        n_blk = P
        be, b0 = idx.reshape(-1).int(), torch.arange(P, dtype=torch.int32, device=x.device)
        b1, pair = b0 + 1, b0
    else:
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
    yield 'moe.route', _route_kernel, dict(lg_ptr='*fp32', idx_ptr='*i32', w_ptr='*fp32', T='i32'), dict(BT=16), 4
    for P in (8, 4096):
        BM, BN13, BN2, BK, nw = cfg(P)
        yield (f'moe.w13 P={P}', _w13_kernel, dict(t, x_ptr='*bf16', act_ptr='*bf16'),
               dict(BM=BM, BN=BN13, BK=BK, H=H, NI=NI), nw)
        yield (f'moe.w2 P={P}', _w2_kernel, dict(t, act_ptr='*bf16', y_ptr='*fp32'),
               dict(BM=BM, BN=BN2, BK=BK, H=H, NI=NI), nw)
