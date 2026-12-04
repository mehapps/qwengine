"""Hyper-connections (ref.hc_mix / hc_write): 4 residual streams of 2048, mixed into one block input through a
rank-256 bottleneck, and the block output written back with 4 learned weights. Two launches per mix:

  down: per (row block, stream s, K split ks, BN bottleneck rows): finishes the pending write-back of the previous
        block (x + y * inject, stored once to x_out), the partial sum of squares of stream s and the partial
        bottleneck products of stream s over the split's columns (the norm's 1/rms is a per-row factor, so the up
        kernel applies it after summing the splits). The nb == 0 programs also do the 4 inject sums. Decode splits K 8
        ways with 16 bottleneck rows per program (512 programs: the 2 MB weight streams at bandwidth); prefill takes
        all 256 rows in one program so x is read once.
  up:   per (row block, BN output columns): 1/rms of each stream, silu(sum of the partials / 4), the up projection
        of the 4 streams at those columns, sigmoid, times the normed streams, mean over streams -> block input (bf16);
        and the inject weights 2 * sigmoid(. / 4).

API
    a, inj = mix(x, W, prev=None, x_out=None)
        x [T, 8192] residual (fp32 recommended; bf16 works), W = {'norm': [8192], 'down': (q [256, 8192], s [256]),
        'up': (q [8192, 256], s [8192]), 'inject': [4, 8192] bf16 or None (the final mixer)}. q is e4m3 from
        fp8.quant_w, or bf16 with s = ones. prev = (y [T, 2048], inj [T, 4]) of the previous block: x + y * inj is
        written to x_out (same shape/dtype as x, not x itself) and the mix reads that.
        -> a [T, 2048] bf16, inj [T, 4] fp32 (None without 'inject').
    x = write(x, y, inj)    plain torch write-back (for the one place a mix doesn't follow: PLE at layer 1).
"""
import torch
import triton
import triton.language as tl

from .common import cvt, mma, sigmoid, silu, to_bf16

D, R = 2048, 256
NP = R + 4  # partial row: 256 bottleneck sums + 4 inject sums
_D, _R, _NP = tl.constexpr(D), tl.constexpr(R), tl.constexpr(NP)


@triton.jit
def _down_kernel(x_ptr, y_ptr, inj_ptr, xo_ptr, nw_ptr, wd_ptr, sd_ptr, wi_ptr, part_ptr, ss_ptr, T,
                 HAS_W: tl.constexpr, HAS_I: tl.constexpr, KS: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr,
                 BK: tl.constexpr):
    nb, sk = tl.program_id(0), tl.program_id(1)  # sk = stream * KS + split
    s = sk // KS
    t = tl.program_id(2) * BT + tl.arange(0, BT)
    tm = t < T
    tc = tl.minimum(t, T - 1)
    k = tl.arange(0, BK)
    n = nb * BN + tl.arange(0, BN)
    j = tl.arange(0, 16)  # inject rows (4 used)
    ss = tl.zeros([BT], tl.float32)
    acc = tl.zeros([BT, BN], tl.float32)
    gi = tl.zeros([BT, 16], tl.float32)
    k_lo = (sk % KS) * (_D // KS)
    for k0 in range(k_lo, k_lo + _D // KS, BK):
        col = s * _D + k0 + k
        xv = tl.load(x_ptr + tc[:, None] * (4 * _D) + col[None, :]).to(tl.float32)
        if HAS_W:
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
    acc = acc * tl.load(sd_ptr + n)[None, :]
    row = part_ptr + (sk * T + t[:, None]) * _NP
    tl.store(row + n[None, :], acc, mask=tm[:, None])
    if nb == 0:
        tl.store(ss_ptr + t * (4 * KS) + sk, ss, mask=tm)
        if HAS_I:
            tl.store(row + _R + j[None, :], gi, mask=tm[:, None] & (j < 4)[None, :])


@triton.jit
def _up_kernel(part_ptr, ss_ptr, x_ptr, nw_ptr, wu_ptr, su_ptr, a_ptr, inj_ptr, T,
               HAS_I: tl.constexpr, KS: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr):
    cb = tl.program_id(0)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    tm = t < T
    tc = tl.minimum(t, T - 1)
    r = tl.arange(0, _R)
    q = tl.arange(0, 4 * KS)
    ssq = tl.load(ss_ptr + tc[:, None] * (4 * KS) + q[None, :])  # [BT, 4 * KS]
    h = tl.zeros([BT, _R], tl.float32)
    for s in tl.static_range(4):
        hs = tl.zeros([BT, _R], tl.float32)
        for ks in tl.static_range(KS):
            hs += tl.load(part_ptr + ((s * KS + ks) * T + tc[:, None]) * _NP + r[None, :])
        h += hs * tl.rsqrt(tl.sum(tl.where(q[None, :] // KS == s, ssq, 0.), 1) / _D + 1e-6)[:, None]
    h = to_bf16(silu(h / 4))
    c = cb * BN + tl.arange(0, BN)
    acc = tl.zeros([BT, BN], tl.float32)
    for s in tl.static_range(4):
        rstd = tl.rsqrt(tl.sum(tl.where(q[None, :] // KS == s, ssq, 0.), 1) / _D + 1e-6)
        w = tl.load(wu_ptr + (s * _D + c[:, None]) * _R + r[None, :]).to(tl.bfloat16)
        m = sigmoid(mma(h, tl.trans(w), tl.zeros([BT, BN], tl.float32)) * tl.load(su_ptr + s * _D + c)[None, :])
        xv = tl.load(x_ptr + tc[:, None] * (4 * _D) + s * _D + c[None, :]).to(tl.float32)
        xn = xv * rstd[:, None] * (1.0 + tl.load(nw_ptr + s * _D + c).to(tl.float32))[None, :]
        acc += m * xn
    tl.store(a_ptr + t[:, None] * _D + c[None, :], to_bf16(acc / 4), mask=tm[:, None])
    if HAS_I:
        if cb == 0:
            j = tl.arange(0, 4)
            g = tl.zeros([BT, 4], tl.float32)
            for s in tl.static_range(4):
                rstd = tl.rsqrt(tl.sum(tl.where(q[None, :] // KS == s, ssq, 0.), 1) / _D + 1e-6)
                for ks in tl.static_range(KS):
                    g += tl.load(part_ptr + ((s * KS + ks) * T + tc[:, None]) * _NP + _R + j[None, :]) * rstd[:, None]
            tl.store(inj_ptr + t[:, None] * 4 + j[None, :], 2 * sigmoid(g / 4), mask=tm[:, None])


def cfg(T):
    """(BT, BN down, BK down, K splits, BN up, num_warps)"""
    return (16, 16, 256, 8, 32, 4) if T <= 16 else (32, 256, 64, 1, 64, 8)  # up BN 16 was 2x slower on the GPU


def mix(x, W, prev=None, x_out=None):
    T = x.shape[0]
    BT, BND, BK, KS, BNU, nw = cfg(T)
    dev = x.device
    part = torch.empty(4 * KS, T, NP, device=dev)
    ss = torch.empty(T, 4 * KS, device=dev)
    a = torch.empty(T, D, dtype=torch.bfloat16, device=dev)
    inj = torch.empty(T, 4, device=dev) if W.get('inject') is not None else None
    (wd, sd), (wu, su) = W['down'], W['up']
    if prev is not None:
        assert x_out is not None and x_out.data_ptr() != x.data_ptr()
        y, pinj = prev
    else:
        y, pinj, x_out = x, x, x
    nbt = triton.cdiv(T, BT)
    _down_kernel[(R // BND, 4 * KS, nbt)](
        x, y.contiguous(), pinj.contiguous(), x_out, W['norm'], wd, sd, W['inject'] if inj is not None else wd, part,
        ss, T, HAS_W=prev is not None, HAS_I=inj is not None, KS=KS, BT=BT, BN=BND, BK=BK, num_warps=nw)
    _up_kernel[(D // BNU, nbt)](part, ss, x_out, W['norm'], wu, su, a, inj if inj is not None else ss, T,
                                HAS_I=inj is not None, KS=KS, BT=BT, BN=BNU, num_warps=nw)
    return a, inj


def write(x, y, inj):
    return x + (y.float()[:, None, :] * inj[:, :, None]).flatten(1).to(x.dtype)


def compile_cases():
    for T in (1, 4096):
        BT, BND, BK, KS, BNU, nw = cfg(T)
        for w in ('*fp8e4nv', '*bf16'):
            yield (f'hc.down T={T} w={w[1:]}', _down_kernel,
                   dict(x_ptr='*fp32', y_ptr='*fp32', inj_ptr='*fp32', xo_ptr='*fp32', nw_ptr='*bf16', wd_ptr=w,
                        sd_ptr='*fp32', wi_ptr='*bf16', part_ptr='*fp32', ss_ptr='*fp32', T='i32'),
                   dict(HAS_W=True, HAS_I=True, KS=KS, BT=BT, BN=BND, BK=BK), nw)
            yield (f'hc.up T={T} w={w[1:]}', _up_kernel,
                   dict(part_ptr='*fp32', ss_ptr='*fp32', x_ptr='*fp32', nw_ptr='*bf16', wu_ptr=w, su_ptr='*fp32',
                        a_ptr='*bf16', inj_ptr='*fp32', T='i32'),
                   dict(HAS_I=True, KS=KS, BT=BT, BN=BNU), nw)
