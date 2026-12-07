"""Hyper-connections (ref.hc_mix / hc_write): 4 residual streams of 2048, mixed into one block input through a
rank-256 bottleneck, and the block output written back with 4 learned weights. Two launches per mix:

  down: per (row block, stream s, K split ks, BN bottleneck rows): finishes the pending write-back of the previous
        block (x + y * inject, stored once to x_out), the partial sum of squares of stream s and the partial
        bottleneck products of stream s over the split's columns (the norm's 1/rms is a per-row factor, applied after
        summing the splits). The nb == 0 programs also do the 4 inject sums. The last program of each (BN rows, row
        block) to finish (an atomic count) sums the splits in fixed order: h = silu(sum_s rstd_s * partials / 4) bf16
        for its rows, and (nb 0) the inject weights 2 * sigmoid(. / 4). Decode splits K 8 ways with 32 bottleneck rows
        per program (256 programs); prefill takes all 256 rows in one program so x is read once. At T = 1 there is no
        such tail: every up program sums the splits itself (same op order, so the same bits; the atomic round trip
        cost more than 32 KB of L2 reads per program, which scale with T, so T > 1 keeps the tail).
  up:   per (row block, BN output columns): 1/rms of each stream, the up projection of h for the 4 streams at those
        columns, sigmoid, times the normed streams, mean over streams -> block input (bf16).

API
    a, inj = mix(x, W, prev=None, x_out=None, a=None)
        x [T, 8192] residual (fp32 recommended; bf16 works), W = {'norm': [8192], 'down': (q [256, 8192], s [256]),
        'up': (q [8192, 256], s [8192]), 'inject': [4, 8192] bf16 or None (the final mixer)}. q is e4m3 from
        fp8.quant_w, or bf16 with s = ones. prev = (y [T, 2048], inj [T, 4]) of the previous block: x + y * inj is
        written to x_out (same shape/dtype as x, not x itself) and the mix reads that. y may also be a pending
        unedited common.moe_out (pairs [8 T, 2048] fp32, wts [T, 8], sh [T, 2048] fp32, gate [T] view): the down
        kernel combines it in moe_out's op order (same bits, one launch fewer).
        -> a [T, 2048] bf16 (into a if given: any row stride), inj [T, 4] fp32 (None without 'inject').
    x = write(x, y, inj)    plain torch write-back (for the one place a mix doesn't follow: PLE at layer 1).
"""
import torch
import triton
import triton.language as tl

from .common import PDL, cvt, moe_out, gdc_launch_dependents, gdc_wait, mma, prefetch_l2, sigmoid, silu, to_bf16

D, R = 2048, 256
NP = R + 4  # partial row: 256 bottleneck sums + 4 inject sums
_D, _R, _NP = tl.constexpr(D), tl.constexpr(R), tl.constexpr(NP)


@triton.jit
def _down_kernel(x_ptr, y_ptr, inj_ptr, xo_ptr, nw_ptr, wd_ptr, sd_ptr, wi_ptr, part_ptr, ss_ptr, h_ptr, io_ptr,
                 lock_ptr, mw_ptr, sh_ptr, mg_ptr, sg, T, HAS_W: tl.constexpr, MOE: tl.constexpr, HAS_I: tl.constexpr,
                 TAIL: tl.constexpr, KS: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    nb, sk, tb = tl.program_id(0), tl.program_id(1), tl.program_id(2)  # sk = stream * KS + split
    s = sk // KS
    t = tb * BT + tl.arange(0, BT)
    tm = t < T
    tc = tl.minimum(t, T - 1)
    k = tl.arange(0, BK)
    n = nb * BN + tl.arange(0, BN)
    j = tl.arange(0, 16)  # inject rows (4 used)
    ss = tl.zeros([BT], tl.float32)
    acc = tl.zeros([BT, BN], tl.float32)
    gi = tl.zeros([BT, 16], tl.float32)
    k_lo = (sk % KS) * (_D // KS)
    prefetch_l2(wd_ptr + n * (4 * _D) + s * _D + k_lo, _D // KS, 256)
    gdc_wait()
    for k0 in range(k_lo, k_lo + _D // KS, BK):
        col = s * _D + k0 + k
        xv = tl.load(x_ptr + tc[:, None] * (4 * _D) + col[None, :]).to(tl.float32)
        if HAS_W:
            if MOE:  # y = the pending moe_out: sum_k wts[t, k] pairs[8 t + k] + sigmoid(gate[t]) sh[t], its op order
                yv = tl.zeros([BT, BK], tl.float32)
                for kk in tl.static_range(8):
                    yv += tl.load(y_ptr + (tc[:, None] * 8 + kk) * _D + k0 + k[None, :]) * \
                        tl.load(mw_ptr + tc * 8 + kk)[:, None]
                yv = yv + sigmoid(tl.load(mg_ptr + tc * sg).to(tl.float32))[:, None] * \
                    tl.load(sh_ptr + tc[:, None] * _D + k0 + k[None, :]).to(tl.float32)
            else:
                yv = tl.load(y_ptr + tc[:, None] * _D + k0 + k[None, :]).to(tl.float32)
            xv += yv * tl.load(inj_ptr + tc * 4 + s)[:, None]
            if nb == 0:
                tl.store(xo_ptr + t[:, None] * (4 * _D) + col[None, :], cvt(xv, xo_ptr.dtype.element_ty),
                         mask=tm[:, None])
        ss += tl.sum(xv * xv, 1)
        xw = to_bf16(xv * (1.0 + tl.load(nw_ptr + col).to(tl.float32))[None, :])
        w = tl.load(wd_ptr + n[:, None] * (4 * _D) + col[None, :]).to(tl.bfloat16)
        acc = mma(xw, tl.trans(w), acc)
        if HAS_I:
            if nb == 0:
                wi = tl.load(wi_ptr + j[:, None] * (4 * _D) + col[None, :], mask=(j < 4)[:, None], other=0.)
                gi = mma(xw, tl.trans(wi.to(tl.bfloat16)), gi)
    gdc_launch_dependents()
    acc = acc * tl.load(sd_ptr + n)[None, :]
    row = part_ptr + (sk * T + t[:, None]) * _NP
    tl.store(row + n[None, :], acc, mask=tm[:, None])
    tl.store(ss_ptr + (nb * T + t) * (4 * KS) + sk, ss, mask=tm)  # per nb: its last program reads only its own
    if HAS_I:
        if nb == 0:
            tl.store(row + _R + j[None, :], gi, mask=tm[:, None] & (j < 4)[None, :])
    if not TAIL:
        return
    # the last of the 4 * KS programs of (nb, tb) reduces the partials: h = silu(sum_s rstd_s * sum_ks part / 4) for
    # its BN bottleneck rows, and (nb 0) the inject weights. Fixed summation order: a row never depends on the others.
    tl.debug_barrier()  # every thread's stores precede the release below
    lock = lock_ptr + nb * tl.num_programs(2) + tb
    if tl.atomic_add(lock, 1, sem='acq_rel', scope='gpu') == 4 * KS - 1:
        q = tl.arange(0, 4 * KS)
        ssq = tl.load(ss_ptr + (nb * T + tc[:, None]) * (4 * KS) + q[None, :], volatile=True)
        h = tl.zeros([BT, BN], tl.float32)
        g = tl.zeros([BT, 4], tl.float32)
        j4 = tl.arange(0, 4)
        for st in tl.static_range(4):
            rstd = tl.rsqrt(tl.sum(tl.where(q[None, :] // KS == st, ssq, 0.), 1) / _D + 1e-6)
            hs = tl.zeros([BT, BN], tl.float32)
            for ks in tl.static_range(KS):
                hs += tl.load(part_ptr + ((st * KS + ks) * T + tc[:, None]) * _NP + n[None, :], volatile=True)
            h += hs * rstd[:, None]
            if HAS_I:
                if nb == 0:
                    for ks in tl.static_range(KS):
                        g += tl.load(part_ptr + ((st * KS + ks) * T + tc[:, None]) * _NP + _R + j4[None, :],
                                     volatile=True) * rstd[:, None]
        tl.store(h_ptr + t[:, None] * _R + n[None, :], to_bf16(silu(h / 4)), mask=tm[:, None])
        if HAS_I:
            if nb == 0:
                tl.store(io_ptr + t[:, None] * 4 + j4[None, :], 2 * sigmoid(g / 4), mask=tm[:, None])
        tl.store(lock, 0)


@triton.jit
def _up_kernel(h_ptr, ss_ptr, x_ptr, nw_ptr, wu_ptr, su_ptr, a_ptr, sa, part_ptr, io_ptr, T, T1: tl.constexpr,
               HAS_I: tl.constexpr, KS: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr):
    cb = tl.program_id(0)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    tm = t < T
    tc = tl.minimum(t, T - 1)
    r = tl.arange(0, _R)
    q = tl.arange(0, 4 * KS)
    c = cb * BN + tl.arange(0, BN)
    prefetch_l2(wu_ptr + tl.reshape(tl.arange(0, 4)[:, None] * _D + c[None, :], [4 * BN]) * _R, _R, 512)
    gdc_wait()
    ssq = tl.load(ss_ptr + tc[:, None] * (4 * KS) + q[None, :])  # [BT, 4 * KS] (nb 0's copy)
    if T1:  # the down kernel's tail, done per program on [R] vectors (the same ops, in the same order)
        j4 = tl.arange(0, 4)
        sq1 = tl.load(ss_ptr + q)
        h1 = tl.zeros([_R], tl.float32)
        g = tl.zeros([BT, 4], tl.float32)
        for st in tl.static_range(4):
            rs1 = tl.rsqrt(tl.sum(tl.where(q // KS == st, sq1, 0.), 0) / _D + 1e-6)
            hs1 = tl.zeros([_R], tl.float32)
            for ks in tl.static_range(KS):
                hs1 += tl.load(part_ptr + (st * KS + ks) * _NP + r)
            h1 += hs1 * rs1
            if HAS_I:
                if cb == 0:  # (in the tail's [BT, 4] form: a [4] vector rounds the sigmoid differently)
                    rstd = tl.rsqrt(tl.sum(tl.where(q[None, :] // KS == st, ssq, 0.), 1) / _D + 1e-6)
                    for ks in tl.static_range(KS):
                        g += tl.load(part_ptr + (st * KS + ks) * _NP + _R + tl.zeros([BT], tl.int32)[:, None] +
                                     j4[None, :]) * rstd[:, None]
        h = tl.broadcast_to(to_bf16(silu(h1 / 4))[None, :], [BT, _R])
        if HAS_I:
            if cb == 0:
                tl.store(io_ptr + t[:, None] * 4 + j4[None, :], 2 * sigmoid(g / 4), mask=tm[:, None])
    else:
        h = tl.load(h_ptr + tc[:, None] * _R + r[None, :])
    acc = tl.zeros([BT, BN], tl.float32)
    for s in tl.static_range(4):
        rstd = tl.rsqrt(tl.sum(tl.where(q[None, :] // KS == s, ssq, 0.), 1) / _D + 1e-6)
        w = tl.load(wu_ptr + (s * _D + c[:, None]) * _R + r[None, :]).to(tl.bfloat16)
        m = sigmoid(mma(h, tl.trans(w), tl.zeros([BT, BN], tl.float32)) * tl.load(su_ptr + s * _D + c)[None, :])
        xv = tl.load(x_ptr + tc[:, None] * (4 * _D) + s * _D + c[None, :]).to(tl.float32)
        xn = xv * rstd[:, None] * (1.0 + tl.load(nw_ptr + s * _D + c).to(tl.float32))[None, :]
        acc += m * xn
    gdc_launch_dependents()
    tl.store(a_ptr + t[:, None] * sa + c[None, :], to_bf16(acc / 4), mask=tm[:, None])


def cfg(T):
    """(BT, BN down, BK down, K splits, BN up, num_warps). Decode (GPU A/B, sm_120, µs per mix at T = 1 / 4 / 16):
    7.6 / 8.5 / 10.6 vs 8.0 / 12.8 / 19.8 when the up kernel reduced the partials itself."""
    return (16, 32, 256, 8, 32, 4) if T <= 16 else (32, 256, 64, 1, 64, 8)


_LOCKS = {}


def mix(x, W, prev=None, x_out=None, a=None):
    T = x.shape[0]
    BT, BND, BK, KS, BNU, nw = cfg(T)
    if T <= 16 and W['down'][0].dtype == torch.bfloat16:
        BK = 128  # (QW_FP8=0: BK 256 needs 105 KB of shared memory)
    dev = x.device
    nbt = triton.cdiv(T, BT)
    part = torch.empty(4 * KS, T, NP, device=dev)
    ss = torch.empty(R // BND, T, 4 * KS, device=dev)
    h = torch.empty(T, R, dtype=torch.bfloat16, device=dev)
    a = torch.empty(T, D, dtype=torch.bfloat16, device=dev) if a is None else a
    inj = torch.empty(T, 4, device=dev) if W.get('inject') is not None else None
    lock = _LOCKS.get(dev)
    if lock is None:  # zeros once (outside any graph capture: the capture's warm-up run comes first); left zeroed
        lock = _LOCKS[dev] = torch.zeros(1 << 14, dtype=torch.int32, device=dev)
    assert (R // BND) * nbt <= len(lock) and a.stride(1) == 1
    (wd, sd), (wu, su) = W['down'], W['up']
    moe = prev is not None and isinstance(prev[0], tuple)
    if moe and (inj is None or W['down'][0].dtype == torch.bfloat16):  # the fused loads get pipelined through
        # shared memory: 346 KB in the final mixer (no inject), 185 KB with bf16 weights (QW_FP8=0). Combine first.
        prev, moe = (moe_out(*prev[0]), prev[1]), False
    if moe:
        y, mw, sh, mg = prev[0]
        assert y.shape == (8 * T, D) and y.is_contiguous() and mw.is_contiguous() and sh.is_contiguous()
    else:
        mw = sh = mg = ss
    if prev is not None:
        assert x_out is not None and x_out.data_ptr() != x.data_ptr()
        y, pinj = (y if moe else prev[0]), prev[1]
    else:
        y, pinj, x_out = x, x, x
    # T1=True (no atomic tail at T = 1) is off: it broke spec on/off identity on the full model (unexplained)
    _down_kernel[(R // BND, 4 * KS, nbt)](
        x, y.contiguous(), pinj.contiguous(), x_out, W['norm'], wd, sd, W['inject'] if inj is not None else wd, part,
        ss, h, inj if inj is not None else ss, lock, mw, sh, mg, mg.stride(0), T, HAS_W=prev is not None, MOE=moe,
        HAS_I=inj is not None, TAIL=True, KS=KS, BT=BT, BN=BND, BK=BK, num_warps=nw, launch_pdl=PDL)
    _up_kernel[(D // BNU, nbt)](h, ss, x_out, W['norm'], wu, su, a, a.stride(0), part, inj if inj is not None else ss,
                                T, T1=False, HAS_I=inj is not None, KS=KS, BT=BT, BN=BNU, num_warps=nw,
                                launch_pdl=PDL)
    return a, inj


def write(x, y, inj):
    return x + (y.float()[:, None, :] * inj[:, :, None]).flatten(1).to(x.dtype)


def compile_cases():
    for T in (1, 4, 4096):
        BT, BND, BK, KS, BNU, nw = cfg(T)
        for w in ('*fp8e4nv', '*bf16'):
            BK = 128 if T <= 16 and w == '*bf16' else BK
            yield (f'hc.down T={T} w={w[1:]}', _down_kernel,
                   dict(x_ptr='*fp32', y_ptr='*fp32', inj_ptr='*fp32', xo_ptr='*fp32', nw_ptr='*bf16', wd_ptr=w,
                        sd_ptr='*fp32', wi_ptr='*bf16', part_ptr='*fp32', ss_ptr='*fp32', h_ptr='*bf16',
                        io_ptr='*fp32', lock_ptr='*i32', mw_ptr='*fp32', sh_ptr='*fp32', mg_ptr='*fp32', sg='i32',
                        T='i32'),
                   dict(HAS_W=True, MOE=T <= 16 and w == '*fp8e4nv', HAS_I=True, TAIL=True, KS=KS, BT=BT, BN=BND, BK=BK), nw)
            yield (f'hc.up T={T} w={w[1:]}', _up_kernel,
                   dict(h_ptr='*bf16', ss_ptr='*fp32', x_ptr='*fp32', nw_ptr='*bf16', wu_ptr=w, su_ptr='*fp32',
                        a_ptr='*bf16', sa='i32', part_ptr='*fp32', io_ptr='*fp32', T='i32'),
                   dict(T1=T == 1, HAS_I=True, KS=KS, BT=BT, BN=BNU), nw)
