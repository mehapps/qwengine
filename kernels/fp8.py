"""FP8 (e4m3) dense weights with a per-output-row scale, used for every dense projection that runs as FP8
(ARCHITECTURE §7): DeltaNet / QSA projections, shared experts, hyper-connection mixes (hc.py reads them directly),
lm_head. Activations stay bf16 (W8A16): the weight is upcast in registers, so the only extra error is the weight
rounding.

API
    q, s = quant_w(w)              w [N, K] (bf16/fp32, any device) -> q [N, K] e4m3, s [N] fp32 (s = amax(row) / 448)
    y = gemm(x, q, s, out=None, tile=None)
                                   x [T, K] bf16 -> y [T, N] = (x @ q^T) * s, fp32 accumulate, y bf16 (or `out`'s
                                   dtype, e.g. fp32). Also takes a bf16 weight with s = None (no scale). tile
                                   overrides tiles(T) (GPU tile sweeps).
Reference: `(x.float() @ (q.float() * s[:, None]).T)`.
"""
import torch
import triton
import triton.language as tl

from .common import PDL, cvt, gdc_launch_dependents, gdc_wait, mma, prefetch_l2

E4M3_MAX = 448.0


def quant_w(w, rows=16384):
    qs, ss = [], []
    for a in range(0, w.shape[0], rows):  # bounds the fp32 temporary (lm_head is 248k rows)
        x = w[a:a + rows].float()
        s = (x.abs().amax(1) / E4M3_MAX).clamp_min(1e-12)
        qs.append((x / s[:, None]).to(torch.float8_e4m3fn))
        ss.append(s)
    return torch.cat(qs), torch.cat(ss)


@triton.jit
def _gemm_kernel(x_ptr, w_ptr, s_ptr, y_ptr, T, N, K, sx, sw, sy, HAS_S: tl.constexpr,
                 BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    tm, nm = t < T, n < N
    # weights: clamp instead of masking (out-of-range rows are computed and not stored): fewer registers. Activations:
    # small tiles mask, because clamped x rows (duplicate addresses) made T < 16 up to 2x slower than T = 16 on sm_120
    xp = x_ptr + (t if BT <= 64 else tl.minimum(t, T - 1))[:, None] * sx + k[None, :]
    wp = w_ptr + tl.minimum(n, N - 1)[None, :] * sw + k[:, None]
    acc = tl.zeros([BT, BN], tl.float32)
    prefetch_l2(w_ptr + tl.minimum(n, N - 1) * sw, K, 256)  # (decode chain A/B: 256 B > 128, 512, 1024)
    gdc_wait()
    for _ in range(0, K, BK):  # K % BK == 0 (asserted by the caller)
        xv = tl.load(xp, mask=tm[:, None], other=0.) if BT <= 64 else tl.load(xp)
        acc = mma(xv, tl.load(wp).to(tl.bfloat16), acc)
        xp += BK
        wp += BK
    gdc_launch_dependents()
    if HAS_S:
        acc = acc * tl.load(s_ptr + n, mask=nm, other=0.)[None, :]
    tl.store(y_ptr + t[:, None] * sy + n[None, :], cvt(acc, y_ptr.dtype.element_ty), mask=tm[:, None] & nm[None, :])


@triton.jit
def _gemv_kernel(x_ptr, w_ptr, s_ptr, y_ptr, T, N, K, sx, sw, sy, HAS_S: tl.constexpr,
                 BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Decode rows of narrow weights (N <= 640): CUDA-core dot products, BN (= 4) rows per program for parallelism, one
    fp32 reduction over K at the end. A row's sum order doesn't depend on BT or the row block (bit-exact on sm_120)."""
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    xp = x_ptr + tl.minimum(t, T - 1)[:, None, None] * sx + k[None, None, :]
    wp = w_ptr + tl.minimum(n, N - 1)[None, :, None] * sw + k[None, None, :]
    acc = tl.zeros([BT, BN, BK], tl.float32)
    prefetch_l2(w_ptr + tl.minimum(n, N - 1) * sw, K, 256)
    gdc_wait()
    for _ in range(0, K, BK):
        acc += tl.load(xp).to(tl.float32) * tl.load(wp).to(tl.float32)
        xp += BK
        wp += BK
    gdc_launch_dependents()
    y = tl.sum(acc, 2)
    tm, nm = t < T, n < N
    if HAS_S:
        y = y * tl.load(s_ptr + n, mask=nm, other=0.)[None, :]
    tl.store(y_ptr + t[:, None] * sy + n[None, :], cvt(y, y_ptr.dtype.element_ty), mask=tm[:, None] & nm[None, :])


def tiles(T, N=1 << 20):
    """(BT, BN, BK, num_warps[, num_stages]); BN < 16 = the GEMV kernel. Decode rows are weight-bandwidth bound (many
    narrow programs), prefill is MMA bound. T <= 16 picks the kernel by N only, never by T: spec verify (T = 2..16) and
    batched decode must give each row its T = 1 result bit for bit, and each kernel's row result is independent of T
    (the MMA's even of its tile shape; both checked on sm_120). GPU sweep 2026-12-05 (decode shapes, weights > L2): the
    GEMV wins at every T for N <= 256 and at T <= 4 up to N = 640, but is 2-3x slower than the MMA at T = 16 for
    N >= 1024 (CUDA-core bound); the 16 x 32 x 256 MMA with 4 stages reads 1.2-1.4 TB/s at any T <= 16."""
    if T <= 16:
        return (min(triton.next_power_of_2(T), 4), 4, 512, 4) if N <= 640 else (16, 32, 256, 4, 4)
    if T <= 64:
        return 64, 64, 64, 4
    return 128, 128, 32, 8


def gemm(x, q, s=None, out=None, tile=None):
    T, K = x.shape
    N = q.shape[0]
    out = torch.empty(T, N, dtype=torch.bfloat16, device=x.device) if out is None else out
    BT, BN, BK, nw, *st = tile or tiles(T, N)
    BK = min(BK, K) if BN < 16 else BK
    assert K % BK == 0 and x.stride(1) == 1 and q.stride(1) == 1 and out.stride(1) == 1
    (_gemv_kernel if BN < 16 else _gemm_kernel)[(triton.cdiv(N, BN), triton.cdiv(T, BT))](
        x, q, s if s is not None else q, out, T, N, K, x.stride(0), q.stride(0), out.stride(0), HAS_S=s is not None,
        BT=BT, BN=BN, BK=BK, num_warps=nw, num_stages=st[0] if st else 3, launch_pdl=PDL)
    return out


def compile_cases():
    for T, N in ((1, 256), (4, 256), (16, 256), (1, 2048), (16, 2048), (64, 2048), (4096, 2048)):
        BT, BN, BK, nw, *st = tiles(T, N)
        for w in ('*fp8e4nv', '*bf16'):
            yield (f'fp8.gemm T={T} N={N} w={w[1:]}', _gemv_kernel if BN < 16 else _gemm_kernel,
                   dict(x_ptr='*bf16', w_ptr=w, s_ptr='*fp32', y_ptr='*bf16', T='i32', N='i32', K='i32', sx='i32',
                        sw='i32', sy='i32'),
                   dict(HAS_S=w != '*bf16', BT=BT, BN=BN, BK=BK), dict(num_warps=nw, num_stages=st[0] if st else 3))
