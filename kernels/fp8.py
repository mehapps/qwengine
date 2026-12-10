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

from .common import PDL, cvt, gdc_launch_dependents, gdc_wait, mma, prefetch_l2, silu, silu_mul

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
def _mma_part(x_ptr, w_ptr, s_ptr, y_ptr, T, N, K, sx, sw, sy, pn, pt, HAS_S: tl.constexpr, BT: tl.constexpr,
              BN: tl.constexpr, BK: tl.constexpr, GLU: tl.constexpr = False):
    """Tile (pn, pt) of y = (x @ w^T) * s on tensor cores. GLU: w is [2N, K] gate | up and y [T, N] = silu(gate) * up;
    the tile's BN weight rows are BN / 2 gate rows and their up rows (a column's MMA result doesn't depend on its place
    in the tile: bit-identical to the fp32 [T, 2N] product then common.silu_mul; a second accumulator for the up rows
    instead was 2x slower, 2026-12-09). (Split-K, 2026-12-07: only the shared expert's gate|up
    gained, 3.3 -> 2.65 µs, and it changes bits: not kept.)"""
    t = pt * BT + tl.arange(0, BT)
    if GLU:
        j = tl.arange(0, BN)
        n = pn * (BN // 2) + j % (BN // 2)  # output column
        r = tl.minimum(n, N - 1) + N * (j // (BN // 2))  # its gate row, then its up row
    else:
        n = pn * BN + tl.arange(0, BN)
        r = tl.minimum(n, N - 1)
    k = tl.arange(0, BK)
    tm, nm = t < T, n < N
    # weights: clamp instead of masking (out-of-range rows are computed and not stored): fewer registers. Activations:
    # small tiles mask, because clamped x rows (duplicate addresses) made T < 16 up to 2x slower than T = 16 on sm_120
    xp = x_ptr + (t if BT <= 64 else tl.minimum(t, T - 1))[:, None] * sx + k[None, :]
    wp = w_ptr + r[None, :] * sw + k[:, None]
    acc = tl.zeros([BT, BN], tl.float32)
    prefetch_l2(w_ptr + r * sw, K, 256)  # (decode chain A/B: 256 B > 128, 512, 1024)
    gdc_wait()
    for _ in range(0, K, BK):  # K % BK == 0 (asserted by the caller)
        xv = tl.load(xp, mask=tm[:, None], other=0.) if BT <= 64 else tl.load(xp)
        acc = mma(xv, tl.load(wp).to(tl.bfloat16), acc)
        xp += BK
        wp += BK
    gdc_launch_dependents()
    if HAS_S:
        acc = acc * tl.load(s_ptr + r, mask=nm, other=0.)[None, :]
    if GLU:
        g, u = tl.split(tl.permute(tl.reshape(acc, [BT, 2, BN // 2]), [0, 2, 1]))
        acc = silu(g) * u
        n = pn * (BN // 2) + tl.arange(0, BN // 2)
        nm = n < N
    tl.store(y_ptr + t[:, None] * sy + n[None, :], cvt(acc, y_ptr.dtype.element_ty), mask=tm[:, None] & nm[None, :])


@triton.jit
def _gemv_part(x_ptr, w_ptr, s_ptr, y_ptr, T, N, K, sx, sw, sy, pn, pt, HAS_S: tl.constexpr,
               BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Decode rows of narrow weights (N <= 640): CUDA-core dot products, BN (= 4) rows per program for parallelism, one
    fp32 reduction over K at the end. A row's sum order doesn't depend on BT or the row block (bit-exact on sm_120)."""
    t = pt * BT + tl.arange(0, BT)
    n = pn * BN + tl.arange(0, BN)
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


@triton.jit
def _gemm_kernel(x_ptr, w_ptr, s_ptr, y_ptr, T, N, K, sx, sw, sy, HAS_S: tl.constexpr,
                 BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    _mma_part(x_ptr, w_ptr, s_ptr, y_ptr, T, N, K, sx, sw, sy, tl.program_id(0), tl.program_id(1), HAS_S, BT, BN, BK)


@triton.jit
def _gemv_kernel(x_ptr, w_ptr, s_ptr, y_ptr, T, N, K, sx, sw, sy, HAS_S: tl.constexpr,
                 BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    _gemv_part(x_ptr, w_ptr, s_ptr, y_ptr, T, N, K, sx, sw, sy, tl.program_id(0), tl.program_id(1), HAS_S, BT, BN, BK)


@triton.jit
def _pair_kernel(x_ptr, T, K, sx, w1_ptr, s1_ptr, y1_ptr, N1, sw1, sy1, w2_ptr, s2_ptr, y2_ptr, N2, sw2, sy2,
                 HAS_S1: tl.constexpr, BT1: tl.constexpr, BN1: tl.constexpr, BK1: tl.constexpr,
                 HAS_S2: tl.constexpr, BT2: tl.constexpr, BN2: tl.constexpr, BK2: tl.constexpr,
                 GLU: tl.constexpr = False):
    """gemm_pair: programs [0, P1) are the MMA tiles of projection 1 (as _gemm_kernel), the rest the GEMV
    programs of projection 2 (as _gemv_kernel): the same code per row, so both outputs match two gemm calls bit for
    bit, with one launch."""
    pid = tl.program_id(0)
    nb1 = tl.cdiv(N1, BN1 // 2 if GLU else BN1)
    p1 = nb1 * tl.cdiv(T, BT1)
    if pid < p1:
        _mma_part(x_ptr, w1_ptr, s1_ptr, y1_ptr, T, N1, K, sx, sw1, sy1, pid % nb1, pid // nb1, HAS_S1, BT1, BN1, BK1,
                  GLU)
    else:
        nb2 = tl.cdiv(N2, BN2)
        _gemv_part(x_ptr, w2_ptr, s2_ptr, y2_ptr, T, N2, K, sx, sw2, sy2, (pid - p1) % nb2, (pid - p1) // nb2, HAS_S2,
                   BT2, BN2, BK2)


def tiles(T, N=1 << 20, K=0):
    """(BT, BN, BK, num_warps[, num_stages]); BN < 16 = the GEMV kernel. Decode rows are weight-bandwidth bound (many
    narrow programs), prefill is MMA bound. T <= 16 picks the kernel by N only, never by T: spec verify (T = 2..16) and
    batched decode must give each row its T = 1 result bit for bit, and each kernel's row result is independent of T
    (the MMA's even of its tile shape; both checked on sm_120). GPU sweep 2026-12-05 (decode shapes, weights > L2): the
    GEMV wins at every T for N <= 256 and at T <= 4 up to N = 640, but is 2-3x slower than the MMA at T = 16 for
    N >= 1024 (CUDA-core bound); the 16 x 32 x 256 MMA with 4 stages reads 1.2-1.4 TB/s at any T <= 16. Sweep
    2026-12-07: BK 128 / 3 stages for N >= 8192: DeltaNet qkv|z|a|b 18.0 -> 16.5 µs (1.41 -> 1.54 TB/s), QSA q|k|v
    12.3 -> 12.0, lm_head and bf16 PLE even; bit-identical (the MMA k order doesn't depend on BK or BN). 2026-12-10, in
    a 40-layer decode graph: BN 16 for DeltaNet out / QSA o (2048 x 4096: 128 programs, not 64) -51 µs per T = 1 step,
    -20 at T = 2, even at T = 4..8; every other bit-identical tile, and a deeper L2 prefetch, was even or slower."""
    if T <= 16:
        if N <= 640:
            return min(triton.next_power_of_2(T), 4), 4, 512, 4
        if N <= 2048 and K >= 4096:
            return 16, 16, 256, 4, 4
        return (16, 32, 128, 4, 3) if N >= 8192 else (16, 32, 256, 4, 4)
    if T <= 64:
        return 64, 64, 64, 4
    return 128, 128, 32, 8


def gemm(x, q, s=None, out=None, tile=None):
    T, K = x.shape
    N = q.shape[0]
    out = torch.empty(T, N, dtype=torch.bfloat16, device=x.device) if out is None else out
    BT, BN, BK, nw, *st = tile or tiles(T, N, K)
    BK = min(BK, K) if BN < 16 else BK
    assert K % BK == 0 and x.stride(1) == 1 and q.stride(1) == 1 and out.stride(1) == 1
    (_gemv_kernel if BN < 16 else _gemm_kernel)[(triton.cdiv(N, BN), triton.cdiv(T, BT))](
        x, q, s if s is not None else q, out, T, N, K, x.stride(0), q.stride(0), out.stride(0), HAS_S=s is not None,
        BT=BT, BN=BN, BK=BK, num_warps=nw, num_stages=st[0] if st else 3, launch_pdl=PDL)
    return out


def gemm_pair(x, a, b, glu=False):
    """Two projections of the same x in one launch: a, b = (q, s, out) as gemm's arguments (out given); a must take
    the MMA kernel at this T and b the GEMV (else: two gemm calls). Bit-identical to gemm(x, *a), gemm(x, *b).
    glu: a's q is [2N, K] gate | up and its out [T, N] gets silu(gate) * up (the shared expert's down-proj input), bit
    for bit common.silu_mul(gemm(x, q, s, fp32 out)) cast to out's dtype."""
    T, K = x.shape
    ta, tb = tiles(T, a[0].shape[0]), tiles(T, b[0].shape[0])
    if ta[1] < 16 or tb[1] >= 16 or ta[3] != tb[3]:
        if glu:
            a[2].copy_(silu_mul(gemm(x, a[0], a[1], torch.empty(T, a[0].shape[0], device=x.device))))
            return a[2], gemm(x, b[0], b[1], b[2])
        return gemm(x, a[0], a[1], a[2]), gemm(x, b[0], b[1], b[2])
    (q1, s1, y1), (q2, s2, y2) = a, b
    BK2 = min(tb[2], K)
    assert K % ta[2] == 0 and K % BK2 == 0 and x.stride(1) == 1 and q1.stride(1) == q2.stride(1) == 1
    assert y1.stride(1) == y2.stride(1) == 1 and q2.shape[1] == q1.shape[1] == K
    N1, N2 = q1.shape[0] // (2 if glu else 1), q2.shape[0]
    assert y1.shape[1] == N1 and y2.shape[1] == N2
    grid = (triton.cdiv(N1, ta[1] // (2 if glu else 1)) * triton.cdiv(T, ta[0]) +
            triton.cdiv(N2, tb[1]) * triton.cdiv(T, tb[0]))
    _pair_kernel[(grid,)](x, T, K, x.stride(0), q1, q1 if s1 is None else s1, y1, N1, q1.stride(0), y1.stride(0),
                          q2, q2 if s2 is None else s2, y2, N2, q2.stride(0), y2.stride(0),
                          HAS_S1=s1 is not None, BT1=ta[0], BN1=ta[1], BK1=ta[2],
                          HAS_S2=s2 is not None, BT2=tb[0], BN2=tb[1], BK2=BK2, GLU=glu,
                          num_warps=ta[3], num_stages=(ta + (3,))[4], launch_pdl=PDL)
    return y1, y2


def compile_cases():
    for T, N, K in ((1, 256, 0), (4, 256, 0), (16, 256, 0), (1, 2048, 0), (16, 2048, 0), (1, 2048, 4096),
                    (16, 2048, 4096), (1, 12352, 0), (64, 2048, 0), (4096, 2048, 0)):
        BT, BN, BK, nw, *st = tiles(T, N, K)
        for w in ('*fp8e4nv', '*bf16'):
            yield (f'fp8.gemm T={T} N={N}{f" K={K}" if K else ""} w={w[1:]}', _gemv_kernel if BN < 16 else _gemm_kernel,
                   dict(x_ptr='*bf16', w_ptr=w, s_ptr='*fp32', y_ptr='*bf16', T='i32', N='i32', K='i32', sx='i32',
                        sw='i32', sy='i32'),
                   dict(HAS_S=w != '*bf16', BT=BT, BN=BN, BK=BK), dict(num_warps=nw, num_stages=st[0] if st else 3))
    # gemm_pair: qsa q|k|v + indexer qk, shared silu(gate) * up + router
    for T, N1, N2, glu in ((1, 9216, 640, False), (1, 1024, 257, True), (16, 1024, 257, True)):
        (BT1, BN1, BK1, nw, st), (BT2, BN2, BK2, _) = tiles(T, N1), tiles(T, N2)
        yield (f'fp8.gemm_pair T={T} N={N1}+{N2}{" glu" if glu else ""}', _pair_kernel,
               dict(x_ptr='*bf16', T='i32', K='i32', sx='i32', w1_ptr='*fp8e4nv', s1_ptr='*fp32', y1_ptr='*bf16',
                    N1='i32', sw1='i32', sy1='i32', w2_ptr='*bf16', s2_ptr='*fp32', y2_ptr='*fp32', N2='i32',
                    sw2='i32', sy2='i32'),
               dict(HAS_S1=True, BT1=BT1, BN1=BN1, BK1=BK1, HAS_S2=False, BT2=BT2, BN2=BN2, BK2=BK2, GLU=glu),
               dict(num_warps=nw, num_stages=st))
