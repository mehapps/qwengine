"""Shared Triton helpers.

The Triton CPU interpreter (TRITON_INTERPRET=1, used by the tests) gets three things wrong that the GPU does right:
bf16 tl.dot returns garbage, fp32 -> bf16 casts truncate, and fp32 -> e4m3 casts don't round to nearest even. Every
kernel goes through these helpers, which take the native path on the GPU and an exact emulation in the interpreter.
"""
import os

import torch
import triton
import triton.language as tl

INTERP = os.environ.get('TRITON_INTERPRET') == '1'
_I: tl.constexpr = tl.constexpr(INTERP)

# Programmatic dependent launch: a kernel launched with launch_pdl=PDL may start while the previous kernel in the stream
# is still running (decode graphs: ~700 small launches per token, so the launch gap and prologue overlap the previous
# tail). Rule for every such kernel: each program calls gdc_wait() unconditionally, before its first load of anything
# an earlier kernel writes (activations, states, slots, positions, routing) and before its first store or atomic; only
# static data (weights, scales) may be read before it. gdc_launch_dependents() lets the next kernel launch early (it
# still waits for this one to finish at its own gdc_wait). Both are no-ops without launch_pdl. QW_PDL=0 turns it off.
PDL = os.environ.get('QW_PDL', '1') != '0' and not INTERP
_PDL: tl.constexpr = tl.constexpr(PDL)

# QW_PROF_PREFILL=1: GPU time per prefill stage (CUDA events at stage boundaries), one log line per chunk. Callers guard
# with `if PROF`, so it costs nothing when off; on, it syncs once per chunk.
PROF = os.environ.get('QW_PROF_PREFILL') == '1' and torch.cuda.is_available()
_prof = None  # [(stage, event)] while a prefill chunk is profiled


def _ev():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def prof_begin():
    global _prof
    _prof = [('', _ev())]


def prof_mark(stage):
    """The GPU time since the previous mark goes to stage (only between prof_begin and prof_end)."""
    if _prof is not None:
        _prof.append((stage, _ev()))


def prof_end(tag):
    global _prof
    p, _prof = _prof, None
    if not p or len(p) < 2:
        return
    p[-1][1].synchronize()
    agg = {}
    for (_, a), (s, b) in zip(p, p[1:]):
        agg[s] = agg.get(s, 0.0) + a.elapsed_time(b)
    tot = p[0][1].elapsed_time(p[-1][1])
    print(f'prof {tag} gpu_ms {tot:.1f} | ' + ' '.join(f'{k}={v:.1f}' for k, v in sorted(agg.items(), key=lambda x: -x[1])),
          flush=True)
if INTERP:  # (the interpreter has no griddepcontrol; it runs launches one at a time anyway)
    @triton.jit
    def gdc_wait():
        pass

    @triton.jit
    def gdc_launch_dependents():
        pass
else:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait  # noqa: F401


@triton.jit
def prefetch_l2(rows, n, NB: tl.constexpr):
    """Hint the first min(NB bytes, n elements) after each pointer in rows [R] into L2: a PDL kernel's static weights,
    issued before gdc_wait so their DRAM latency overlaps the previous kernel's tail. No-op without PDL."""
    if _PDL:
        E: tl.constexpr = 1024 // rows.dtype.element_ty.primitive_bitwidth  # elements per 128-B line
        p = rows[:, None] + tl.minimum(tl.arange(0, NB // 128) * E, n - 1)[None, :]
        tl.inline_asm_elementwise('prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;', '=r,l', [p], dtype=tl.int32,
                                  is_pure=False, pack=1)


@triton.jit
def mma(a, b, acc):
    """acc + a @ b with fp32 accumulate (bf16/fp16 tensor cores on the GPU)."""
    if _I:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc)
    return tl.dot(a, b, acc)


@triton.jit
def _tf32(x):
    b = x.to(tl.uint32, bitcast=True)
    return ((b + 0x1000) & 0xFFFFE000).to(tl.float32, bitcast=True)  # cvt.rna.tf32.f32: nearest, ties away


@triton.jit
def mma32(a, b, acc):
    """acc + a @ b for fp32 operands on tf32 tensor cores (operands rounded to 10 mantissa bits, fp32 accumulate);
    the interpreter rounds the operands the same way, so CPU tests see the real tf32 error."""
    if _I:
        return tl.dot(_tf32(a), _tf32(b), acc)
    return tl.dot(a, b, acc, input_precision='tf32')


@triton.jit
def rne(x):
    """Round fp32 to the nearest integer, ties to even (|x| < 2^22)."""
    return (x + 12582912.0) - 12582912.0


@triton.jit
def to_bf16(x):
    if _I:
        b = x.to(tl.uint32, bitcast=True)
        b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
        return b.to(tl.float32, bitcast=True).to(tl.bfloat16)
    return x.to(tl.bfloat16)


@triton.jit
def to_e4m3(x):
    """fp32 -> e4m3 (fn), round to nearest even, saturating at +-448."""
    if _I:
        a = tl.minimum(tl.abs(x), 448.0)
        b = a.to(tl.uint32, bitcast=True)
        b = (b + 0x7FFFF + ((b >> 20) & 1)) & 0xFFF00000  # 3 mantissa bits
        r = tl.where(a < 0.015625, rne(a * 512.0) / 512.0, b.to(tl.float32, bitcast=True))  # subnormals: 2^-9 steps
        r = tl.minimum(r, 448.0)
        return tl.where(x < 0, -r, r).to(tl.float8e4nv)
    return x.to(tl.float8e4nv)


@triton.jit
def e2m1(c):
    """NVFP4 code (bit 3 = sign, 2 exponent bits, 1 mantissa bit) -> fp32: 0, .5, 1, 1.5, 2, 3, 4, 6."""
    c = c.to(tl.int32)
    m = c & 7
    bits = tl.where(m < 2, m * (126 << 23), (((m >> 1) + 126) << 23) | ((m & 1) << 22)) | ((c & 8) << 28)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def sigmoid(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def silu(x):
    return x / (1.0 + tl.exp(-x))


@triton.jit
def cvt(x, dt: tl.constexpr):
    """x.to(dt) with round-to-nearest-even for bf16 / e4m3 (interpreter-safe); pass ptr.dtype.element_ty."""
    if dt == tl.bfloat16:
        return to_bf16(x)
    elif dt == tl.float8e4nv:
        return to_e4m3(x)
    else:
        return x.to(dt)


@triton.jit
def _hist_kernel(h_ptr, hs, r_ptr, rb, rt, slots_ptr, cnt_ptr, n, C, K: tl.constexpr, KP: tl.constexpr,
                 HAS_CNT: tl.constexpr, BC: tl.constexpr):
    """Per (channel block, sequence): the K kept rows of hist ++ rows[:cnt], all loaded before any store."""
    b = tl.program_id(1)
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    gdc_wait()
    h = h_ptr + tl.load(slots_ptr + b).to(tl.int64) * hs
    cnt = n
    if HAS_CNT:
        cnt = tl.load(cnt_ptr + b)
    i = tl.arange(0, KP)
    src = cnt + i  # row of hist ++ rows
    old = (i < K) & (src < K)
    new = (i < K) & (src >= K)
    x = tl.where(old[:, None], tl.load(h + src[:, None] * C + c[None, :], mask=old[:, None], other=0.),
                 tl.load(r_ptr + b.to(tl.int64) * rb + (src - K)[:, None].to(tl.int64) * rt + c[None, :],
                         mask=new[:, None], other=0.).to(h_ptr.dtype.element_ty))
    gdc_launch_dependents()
    tl.store(h + i[:, None] * C + c[None, :], x, mask=(i < K)[:, None])


def commit_hist(hist, slots, rows, counts=None):
    """hist [S, K, C] pool: hist[slots[b]] = the last K rows of (hist[slots[b]] ++ rows[b, :counts[b]]); rows [B, n, C]
    (any row strides, same dtype as hist). One launch."""
    B, n, C = rows.shape
    K = hist.shape[1]
    assert hist.stride(1) == C and hist.stride(2) == 1 and rows.stride(2) == 1 and rows.dtype == hist.dtype
    BC = 512 if C % 512 == 0 else C
    _hist_kernel[(C // BC, B)](hist, hist.stride(0), rows, rows.stride(0), rows.stride(1), slots,
                               counts if counts is not None else slots, n, C, K=K, KP=triton.next_power_of_2(K),
                               HAS_CNT=counts is not None, BC=BC, num_warps=4, launch_pdl=PDL)


@triton.jit
def _edit_row(y, b_ptr, s, d):
    """y - s * B (B^T y) for one fp32 row y [D], B [D, 2] fp32."""
    b0, b1 = tl.load(b_ptr + d * 2), tl.load(b_ptr + d * 2 + 1)
    c0, c1 = tl.sum(y * b0, 0), tl.sum(y * b1, 0)
    return y - s * (c0 * b0 + c1 * b1)


@triton.jit
def _edit_kernel(y_ptr, b_ptr, s, D: tl.constexpr):
    """One row: y -= s * B (B^T y), B [D, 2] fp32."""
    y_row = y_ptr + tl.program_id(0).to(tl.int64) * D
    d = tl.arange(0, D)
    gdc_wait()
    gdc_launch_dependents()
    tl.store(y_row + d, cvt(_edit_row(tl.load(y_row + d).to(tl.float32), b_ptr, s, d), y_ptr.dtype.element_ty))


def edit(y, B, s):
    """QWEN_EDIT's output projection in place: y [T, D] (contiguous) -= s * (y B) B^T, B [D, 2] fp32. One launch per
    call (cuBLAS takes 3, and picks its kernels by T: rows would round differently with the batch size). -> y"""
    T, D = y.shape
    assert y.is_contiguous() and B.shape == (D, 2) and B.is_contiguous()
    _edit_kernel[(T,)](y, B, float(s), D=D, num_warps=4, launch_pdl=PDL)
    return y


@triton.jit
def _silu_mul_kernel(gu_ptr, sg, o_ptr, N: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, N)
    gdc_wait()
    gdc_launch_dependents()
    g = tl.load(gu_ptr + t * sg + i).to(tl.float32)
    u = tl.load(gu_ptr + t * sg + N + i).to(tl.float32)
    tl.store(o_ptr + t * N + i, cvt(silu(g) * u, o_ptr.dtype.element_ty))


def silu_mul(gu):
    """gu [T, 2N] (gate | up) -> silu(gate) * up [T, N] bf16 (the shared expert's down-proj input). One launch."""
    T, N2 = gu.shape
    assert gu.stride(1) == 1
    o = torch.empty(T, N2 // 2, dtype=torch.bfloat16, device=gu.device)
    _silu_mul_kernel[(T,)](gu, gu.stride(0), o, N=N2 // 2, num_warps=4, launch_pdl=PDL)
    return o


@triton.jit
def _moe_out_kernel(y_ptr, w_ptr, sh_ptr, g_ptr, sg, eb_ptr, es, sb_ptr, ss, o_ptr, D: tl.constexpr,
                    NK: tl.constexpr, EE: tl.constexpr, SE: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    gdc_wait()
    gdc_launch_dependents()
    if NK == 1:
        r = tl.load(y_ptr + t * D + d)
    else:
        r = tl.zeros([D], tl.float32)
        for k in tl.static_range(NK):  # slot order: deterministic, and a row never depends on the others
            r += tl.load(y_ptr + (t * NK + k) * D + d) * tl.load(w_ptr + t * NK + k)
    if EE:
        r = _edit_row(r, eb_ptr, es, d)
    sh = tl.load(sh_ptr + t * D + d).to(tl.float32)
    if SE:
        sh = _edit_row(sh, sb_ptr, ss, d)
    tl.store(o_ptr + t * D + d, r + sigmoid(tl.load(g_ptr + t * sg).to(tl.float32)) * sh)


def moe_out(y, wts, sh, gate, ee=None, se=None):
    """The MoE block output in one launch: sum_k wts[t, k] y[8 t + k] (routed pairs y [8 T, D] fp32, wts [T, 8] fp32;
    or wts None: y [T, D] already combined), edited by ee = (B, s) (QWEN_EDIT on the experts' sum; None: none), plus
    sigmoid(gate[t]) times the shared expert sh [T, D] fp32 edited by se. gate: [T] view (any stride) of the shared
    expert gate logit. -> [T, D] fp32."""
    T, D = sh.shape
    NK = 1 if wts is None else 8
    assert y.shape == (NK * T, D) and y.is_contiguous() and sh.is_contiguous()
    assert wts is None or wts.is_contiguous()
    o = torch.empty(T, D, device=sh.device)
    _moe_out_kernel[(T,)](y, y if wts is None else wts, sh, gate, gate.stride(0), ee[0] if ee else y,
                          float(ee[1]) if ee else 0., se[0] if se else y, float(se[1]) if se else 0., o, D=D, NK=NK,
                          EE=ee is not None, SE=se is not None, num_warps=4, launch_pdl=PDL)
    return o


def compile_cases():
    yield 'common.edit', _edit_kernel, dict(y_ptr='*fp32', b_ptr='*fp32', s='fp32'), dict(D=2048), 4
    yield ('common.hist', _hist_kernel, dict(h_ptr='*bf16', hs='i64', r_ptr='*bf16', rb='i64', rt='i64',
                                             slots_ptr='*i32', cnt_ptr='*i32', n='i32', C='i32'),
           dict(K=3, KP=4, HAS_CNT=True, BC=512), 4)
    yield 'common.silu_mul', _silu_mul_kernel, dict(gu_ptr='*fp32', sg='i32', o_ptr='*bf16'), dict(N=512), 4
    yield ('common.moe_out', _moe_out_kernel, dict(y_ptr='*fp32', w_ptr='*fp32', sh_ptr='*fp32', g_ptr='*fp32',
                                                   sg='i32', eb_ptr='*fp32', es='fp32', sb_ptr='*fp32', ss='fp32',
                                                   o_ptr='*fp32'),
           dict(D=2048, NK=8, EE=True, SE=True), 4)
