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

from .common import cvt, mma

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
    # clamp instead of masking the loads (out-of-range rows are computed and not stored): fewer registers
    xp = x_ptr + tl.minimum(t, T - 1)[:, None] * sx + k[None, :]
    wp = w_ptr + tl.minimum(n, N - 1)[None, :] * sw + k[:, None]
    acc = tl.zeros([BT, BN], tl.float32)
    for _ in range(0, K, BK):  # K % BK == 0 (asserted by the caller)
        acc = mma(tl.load(xp), tl.load(wp).to(tl.bfloat16), acc)
        xp += BK
        wp += BK
    tm, nm = t < T, n < N
    if HAS_S:
        acc = acc * tl.load(s_ptr + n, mask=nm, other=0.)[None, :]
    tl.store(y_ptr + t[:, None] * sy + n[None, :], cvt(acc, y_ptr.dtype.element_ty), mask=tm[:, None] & nm[None, :])


def tiles(T):
    """(BT, BN, BK, num_warps): decode rows are weight-bandwidth bound (many narrow programs), prefill is MMA bound."""
    if T <= 16:  # GPU sweep at T = 1 (2026-12-04): 64 x 128 reads 626-1007 GB/s on the decode shapes, 16 x 256 333-485
        return 16, 64, 128, 4
    if T <= 64:
        return 64, 64, 64, 4
    return 128, 128, 32, 8


def gemm(x, q, s=None, out=None, tile=None):
    T, K = x.shape
    N = q.shape[0]
    out = torch.empty(T, N, dtype=torch.bfloat16, device=x.device) if out is None else out
    BT, BN, BK, nw = tile or tiles(T)
    assert K % BK == 0 and x.stride(1) == 1 and q.stride(1) == 1 and out.stride(1) == 1
    _gemm_kernel[(triton.cdiv(N, BN), triton.cdiv(T, BT))](
        x, q, s if s is not None else q, out, T, N, K, x.stride(0), q.stride(0), out.stride(0), HAS_S=s is not None,
        BT=BT, BN=BN, BK=BK, num_warps=nw)
    return out


def compile_cases():
    for T in (1, 64, 4096):
        BT, BN, BK, nw = tiles(T)
        for w in ('*fp8e4nv', '*bf16'):
            yield (f'fp8.gemm T={T} w={w[1:]}', _gemm_kernel,
                   dict(x_ptr='*bf16', w_ptr=w, s_ptr='*fp32', y_ptr='*bf16', T='i32', N='i32', K='i32', sx='i32',
                        sw='i32', sy='i32'),
                   dict(HAS_S=w != '*bf16', BT=BT, BN=BN, BK=BK), nw)
