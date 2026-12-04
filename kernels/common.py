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


def commit_hist(hist, slots, rows, counts=None):
    """hist [S, K, C] pool: hist[slots[b]] = the last K rows of (hist[slots[b]] ++ rows[b, :counts[b]])."""
    B, n = rows.shape[:2]
    K = hist.shape[1]
    if counts is None:  # every sequence advances by all n rows: 4 launches, and no copy of a long prefill chunk
        sl, r = slots.long(), rows[:, max(0, n - K):].to(hist.dtype)
        hist.index_copy_(0, sl, torch.cat([hist[sl], r], 1)[:, r.shape[1]:])
        return
    e = torch.cat([hist[slots.long()], rows.to(hist.dtype)], 1)  # [B, K + n, C]
    cnt = torch.full((B,), n, device=rows.device) if counts is None else counts.long()
    idx = (cnt[:, None] + torch.arange(K, device=rows.device))[:, :, None].expand(B, K, e.shape[2])
    hist.index_copy_(0, slots.long(), e.gather(1, idx))


@triton.jit
def _edit_kernel(y_ptr, b_ptr, s, D: tl.constexpr):
    """One row: y -= s * B (B^T y), B [D, 2] fp32."""
    y_row = y_ptr + tl.program_id(0).to(tl.int64) * D
    d = tl.arange(0, D)
    y = tl.load(y_row + d).to(tl.float32)
    b0, b1 = tl.load(b_ptr + d * 2), tl.load(b_ptr + d * 2 + 1)
    c0, c1 = tl.sum(y * b0, 0), tl.sum(y * b1, 0)
    tl.store(y_row + d, cvt(y - s * (c0 * b0 + c1 * b1), y_ptr.dtype.element_ty))


def edit(y, B, s):
    """QWEN_EDIT's output projection in place: y [T, D] (contiguous) -= s * (y B) B^T, B [D, 2] fp32. One launch per
    call (cuBLAS takes 3, and picks its kernels by T: rows would round differently with the batch size). -> y"""
    T, D = y.shape
    assert y.is_contiguous() and B.shape == (D, 2) and B.is_contiguous()
    _edit_kernel[(T,)](y, B, float(s), D=D, num_warps=4)
    return y


def compile_cases():
    yield 'common.edit', _edit_kernel, dict(y_ptr='*fp32', b_ptr='*fp32', s='fp32'), dict(D=2048), 4
