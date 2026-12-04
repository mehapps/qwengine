"""Gated DeltaNet (ref.deltanet after the projections): causal conv (k 4) + SiLU, q/k l2norm, the gated delta rule
with an fp32 state [32 heads, 128 (k), 128 (v)], then RMSNorm(o) * w * sigmoid(z) (weight w, not 1 + w).

Prefill (one sequence) is the chunked WY form of flash-linear-attention's chunk_gated_delta_rule
(https://github.com/fla-org/flash-linear-attention, MIT, Copyright Songlin Yang, Yu Zhang): per 64-token chunk,
A = tril(beta k k^T * decay, -1), (I + A)^-1, w = (I + A)^-1 (beta exp(G) k), u = (I + A)^-1 (beta v); then a sequential
scan over chunks for the states, and a parallel pass for the outputs. Same kernel split as FLA (kkt + solve_tril +
recompute_w_u, fwd_h, fwd_o); the triangular inverse is plain forward substitution over the 64 rows, and the conv /
gates / output norm are fused in.

Decode (B sequences x n tokens) is one kernel: per (sequence, head) the state stays in registers for the n tokens.
It also serves speculative verify and commit (ARCHITECTURE §5) with no extra kernel: verify = step(write_state=False)
over the n draft tokens, keeping the layer's raw inputs (qkv, a, b: ~16.5 KB per token, the "record"); commit =
step(those inputs, counts=accepted) from the untouched pre-verify state. write_state is a runtime flag, so decode,
verify and commit run the same compiled code and a committed state is bit-identical to plain decode's.

Raw inputs are the projection outputs: qkv [*, 8192] bf16 (q 2048 | k 2048 | v 4096, before the conv), a, b [*, 32]
(in_proj_a / in_proj_b; rows may be strided, e.g. column views of one fused a|b GEMM output), z [*, 4096]. State
pools are slot-indexed views: state [S, 32, 128, 128] fp32 and conv
[S, 3, 8192] bf16 (the raw qkv of the last 3 tokens); inner dims contiguous, any slot stride.

API
    W = {'conv': [8192, 1, 4] or [8192, 4], 'A_log': [32], 'dt_bias': [32], 'norm': [128]}   (bf16 or fp32)
    o = prefill(qkv, a, b, z, W, state, conv, slot)    one sequence, qkv [T, 8192] ... -> o [T, 4096] bf16 (the
                                                       out_proj input); state[slot] and conv[slot] advanced by T
    o = step(qkv, a, b, z, W, state, conv, slots, counts=None, write_state=True)
                                                       qkv [B, n, 8192], a/b [B, n, 32], z [B, n, 4096], slots [B]
                                                       int32, counts [B] int32 (tokens per sequence, default n)
                                                       -> o [B, n, 4096] bf16; writes state[slots] if write_state.
                                                       The conv history is NOT advanced: call
                                                       common.commit_hist(conv, slots, qkv, counts) after a decode or
                                                       commit step (not after a verify).
"""
import torch
import triton
import triton.language as tl

from .common import commit_hist, mma32, sigmoid, silu, to_bf16

H, HK, DK, DV, CONV = 32, 16, 128, 128, 8192
BT, BQ = 64, 32  # chunk length; query rows per output program
SCALE = DK ** -0.5


@triton.jit
def _gates(a_ptr, b_ptr, sab, alog_ptr, dtb_ptr, row, h, mask):
    """g (log decay) and beta for rows `row`, v-head h."""
    a = tl.load(a_ptr + row * sab + h, mask=mask, other=0.).to(tl.float32) + tl.load(dtb_ptr + h).to(tl.float32)
    sp = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(tl.minimum(a, 20.0))))  # F.softplus (threshold 20)
    g = -tl.exp(tl.load(alog_ptr + h).to(tl.float32)) * sp
    beta = sigmoid(tl.load(b_ptr + row * sab + h, mask=mask, other=0.).to(tl.float32))
    return tl.where(mask, g, 0.), tl.where(mask, beta, 0.)


# ------------------------------------------------------------------------------------------------ prefill


@triton.jit
def _conv_kernel(qkv_ptr, cw_ptr, conv_ptr, cs, slot, y_ptr, T, BTC: tl.constexpr):
    """y [T, 8192] fp32 = silu(causal conv(qkv)) with the 3-row history; q, k heads l2-normed (q also scaled)."""
    t = tl.program_id(0) * BTC + tl.arange(0, BTC)
    hb = tl.program_id(1)  # 128-channel head block: 0..15 q, 16..31 k, 32..63 v
    c = hb * 128 + tl.arange(0, 128)
    tm = t < T
    hist = conv_ptr + slot.to(tl.int64) * cs
    acc = tl.zeros([BTC, 128], tl.float32)
    for j in tl.static_range(4):
        src = t - 3 + j
        x = tl.where((src >= 0)[:, None],
                     tl.load(qkv_ptr + src[:, None] * 8192 + c[None, :], mask=(tm & (src >= 0))[:, None], other=0.),
                     tl.load(hist + (3 + src[:, None]) * 8192 + c[None, :], mask=(tm & (src < 0))[:, None], other=0.))
        acc += x.to(tl.float32) * tl.load(cw_ptr + c * 4 + j).to(tl.float32)[None, :]
    y = silu(acc)
    if hb < 32:
        y = y * tl.rsqrt(tl.sum(y * y, 1) + 1e-6)[:, None]
        if hb < 16:
            y = y * 0.08838834764831845  # 128 ** -0.5
    tl.store(y_ptr + t[:, None] * 8192 + c[None, :], y, mask=tm[:, None])


@triton.jit
def _prep_kernel(y_ptr, a_ptr, b_ptr, sab, alog_ptr, dtb_ptr, w_ptr, u_ptr, gc_ptr, T, BT: tl.constexpr):
    """Per (chunk, v-head): G = cumsum(g), w and u of the WY form."""
    ch, h = tl.program_id(0), tl.program_id(1)
    t = ch * BT + tl.arange(0, BT)
    tm = t < T
    d = tl.arange(0, 128)
    g, beta = _gates(a_ptr, b_ptr, sab, alog_ptr, dtb_ptr, t, h, tm)
    G = tl.cumsum(g, 0)
    k = tl.load(y_ptr + t[:, None] * 8192 + 2048 + (h // 2) * 128 + d[None, :], mask=tm[:, None], other=0.)
    v = tl.load(y_ptr + t[:, None] * 8192 + 4096 + h * 128 + d[None, :], mask=tm[:, None], other=0.)
    i = tl.arange(0, BT)
    lower = i[:, None] > i[None, :]
    decay = tl.exp(tl.where(lower, G[:, None] - G[None, :], 0.))
    A = tl.where(lower, mma32(k * beta[:, None], tl.trans(k), tl.zeros([BT, BT], tl.float32)) * decay, 0.)
    # (I + A)^-1 = I + X, X = -A - A X, row by row in fp32 (the closed-form product (I - A)(I + A^2)... cancels
    # catastrophically when neighbouring keys are alike, as real ones are)
    X = -A
    for r in range(1, BT):
        Ar = tl.sum(tl.where(i[:, None] == r, A, 0.), 0)  # row r of A
        X = tl.where(i[:, None] == r, (-Ar - tl.sum(Ar[:, None] * X, 0))[None, :], X)
    Ti = X + tl.where(i[:, None] == i[None, :], 1.0, 0.0)
    w = mma32(Ti, k * (beta * tl.exp(G))[:, None], tl.zeros([BT, 128], tl.float32))
    u = mma32(Ti, v * beta[:, None], tl.zeros([BT, 128], tl.float32))
    off = (t[:, None] * 32 + h) * 128 + d[None, :]
    tl.store(w_ptr + off, w, mask=tm[:, None])
    tl.store(u_ptr + off, u, mask=tm[:, None])
    tl.store(gc_ptr + t * 32 + h, G, mask=tm)


@triton.jit
def _scan_kernel(y_ptr, w_ptr, u_ptr, gc_ptr, st_ptr, ss, slot, hs_ptr, vn_ptr, T, NCH,
                 BT: tl.constexpr, BV: tl.constexpr):
    """Per (v-head, BV columns of v): the chunk recurrence. Stores the state at each chunk start (hs) and v_new."""
    h, vb = tl.program_id(0), tl.program_id(1)
    dk = tl.arange(0, 128)
    dv = vb * BV + tl.arange(0, BV)
    sp = st_ptr + slot.to(tl.int64) * ss + h * (128 * 128) + dk[:, None] * 128 + dv[None, :]
    S = tl.load(sp)
    i = tl.arange(0, BT)
    for ch in range(0, NCH):
        t = ch * BT + i
        tm = t < T
        tl.store(hs_ptr + ((ch * 32 + h) * 128 + dk[:, None]).to(tl.int64) * 128 + dv[None, :], S)
        off = (t[:, None] * 32 + h) * 128
        w = tl.load(w_ptr + off + dk[None, :], mask=tm[:, None], other=0.)
        vn = tl.load(u_ptr + off + dv[None, :], mask=tm[:, None], other=0.)
        vn -= mma32(w, S, tl.zeros([BT, BV], tl.float32))
        tl.store(vn_ptr + off + dv[None, :], vn, mask=tm[:, None])
        G = tl.load(gc_ptr + t * 32 + h, mask=tm, other=0.)
        Gl = tl.load(gc_ptr + (tl.minimum(ch * BT + BT, T) - 1) * 32 + h)  # G at the chunk's last token
        k = tl.load(y_ptr + t[:, None] * 8192 + 2048 + (h // 2) * 128 + dk[None, :], mask=tm[:, None], other=0.)
        kd = k * tl.where(tm, tl.exp(Gl - G), 0.)[:, None]
        S = S * tl.exp(Gl) + mma32(tl.trans(kd), vn, tl.zeros([128, BV], tl.float32))
    tl.store(sp, S)


@triton.jit
def _half(qd, decay, hs_ptr, vn_ptr, ch, h, tk, km, v0: tl.constexpr):
    """Output columns v0..v0+63: (q exp(G)) @ h_chunk + (q k^T * decay) @ v_new."""
    dk = tl.arange(0, 128)
    dv = v0 + tl.arange(0, 64)
    hh = tl.load(hs_ptr + ((ch * 32 + h) * 128 + dk[:, None]).to(tl.int64) * 128 + dv[None, :])
    vn = tl.load(vn_ptr + (tk[:, None] * 32 + h) * 128 + dv[None, :], mask=km[:, None], other=0.)
    return mma32(qd, hh, mma32(decay, vn, tl.zeros([qd.shape[0], 64], tl.float32)))


@triton.jit
def _gate_store(o, z_ptr, nw_ptr, o_ptr, t, tm, h, v0: tl.constexpr):
    c = h * 128 + v0 + tl.arange(0, 64)
    z = tl.load(z_ptr + t[:, None] * 4096 + c[None, :], mask=tm[:, None], other=0.).to(tl.float32)
    nw = tl.load(nw_ptr + v0 + tl.arange(0, 64)).to(tl.float32)
    tl.store(o_ptr + t[:, None] * 4096 + c[None, :], to_bf16(o * nw[None, :] * sigmoid(z)), mask=tm[:, None])


@triton.jit
def _out_kernel(y_ptr, gc_ptr, hs_ptr, vn_ptr, z_ptr, nw_ptr, o_ptr, T, BT: tl.constexpr, BQ: tl.constexpr):
    """Per (BQ query rows of a chunk, v-head): outputs, RMSNorm * w * sigmoid(z)."""
    ch, sub, h = tl.program_id(0) // (BT // BQ), tl.program_id(0) % (BT // BQ), tl.program_id(1)
    tq = ch * BT + sub * BQ + tl.arange(0, BQ)
    tk = ch * BT + tl.arange(0, BT)
    qm, km = tq < T, tk < T
    dk = tl.arange(0, 128)
    Gq = tl.load(gc_ptr + tq * 32 + h, mask=qm, other=0.)
    Gk = tl.load(gc_ptr + tk * 32 + h, mask=km, other=0.)
    q = tl.load(y_ptr + tq[:, None] * 8192 + (h // 2) * 128 + dk[None, :], mask=qm[:, None], other=0.)
    k = tl.load(y_ptr + tk[:, None] * 8192 + 2048 + (h // 2) * 128 + dk[None, :], mask=km[:, None], other=0.)
    causal = tq[:, None] >= tk[None, :]
    decay = tl.where(causal, mma32(q, tl.trans(k), tl.zeros([BQ, BT], tl.float32)) *
                     tl.exp(tl.where(causal, Gq[:, None] - Gk[None, :], 0.)), 0.)
    qd = q * tl.exp(Gq)[:, None]
    o1 = _half(qd, decay, hs_ptr, vn_ptr, ch, h, tk, km, 0)
    o2 = _half(qd, decay, hs_ptr, vn_ptr, ch, h, tk, km, 64)
    rs = tl.rsqrt((tl.sum(o1 * o1, 1) + tl.sum(o2 * o2, 1)) / 128 + 1e-6)
    _gate_store(o1 * rs[:, None], z_ptr, nw_ptr, o_ptr, tq, qm, h, 0)
    _gate_store(o2 * rs[:, None], z_ptr, nw_ptr, o_ptr, tq, qm, h, 64)


def _sab(a, b):
    """The shared row stride of a and b: rows of 32 at row * stride ([B, n, 32]: row b * n + t; a size-1 dim's own
    stride is arbitrary, so it comes from dim 0)."""
    st = [x.stride(0) // (x.shape[1] if x.dim() == 3 else 1) for x in (a, b)]
    assert a.stride(-1) == b.stride(-1) == 1 and st[0] == st[1] and a.shape[-1] == b.shape[-1] == 32
    assert a.dim() == 2 or a.shape[1] == 1 or a.stride(1) == st[0]
    return st[0]


def prefill(qkv, a, b, z, W, state, conv, slot):
    T = qkv.shape[0]
    dev = qkv.device
    nch = triton.cdiv(T, BT)
    cw = W['conv'].reshape(CONV, 4).contiguous()
    assert conv.stride(1) == CONV and state.stride(1) == 128 * 128
    y = torch.empty(T, CONV, device=dev)
    _conv_kernel[(triton.cdiv(T, 16), 64)](qkv, cw, conv, conv.stride(0), slot, y, T, BTC=16, num_warps=4)
    w = torch.empty(T, H, DK, device=dev)
    u = torch.empty(T, H, DV, device=dev)
    gc = torch.empty(T, H, device=dev)
    _prep_kernel[(nch, H)](y, a, b, _sab(a, b), W['A_log'], W['dt_bias'], w, u, gc, T, BT=BT, num_warps=8)
    hs = torch.empty(nch, H, DK, DV, device=dev)
    vn = torch.empty(T, H, DV, device=dev)
    BV = 32
    _scan_kernel[(H, DV // BV)](y, w, u, gc, state, state.stride(0), slot, hs, vn, T, nch, BT=BT, BV=BV, num_warps=4,
                                num_stages=1)
    o = torch.empty(T, H * DV, dtype=torch.bfloat16, device=dev)
    _out_kernel[(nch * (BT // BQ), H)](y, gc, hs, vn, z, W['norm'], o, T, BT=BT, BQ=BQ, num_warps=8)
    slots = torch.full((1,), slot, dtype=torch.int32, device=dev)  # (torch.tensor(..., device) would sync the host)
    commit_hist(conv, slots, qkv[None])
    return o


# ------------------------------------------------------------------------------------------------ decode / verify


@triton.jit
def _conv1(qkv_ptr, hist, cw_ptr, bi, n, t, c):
    """silu(causal conv) at token t of sequence bi for channels c (rows before the step come from the history)."""
    j = tl.arange(0, 4)
    src = t - 3 + j
    row = tl.where(src >= 0, qkv_ptr + (bi * n + src) * 8192, hist + (3 + src) * 8192)
    x = tl.load(row[:, None] + c[None, :]).to(tl.float32) * tl.load(cw_ptr + c[None, :] * 4 + j[:, None]).to(tl.float32)
    return silu(tl.sum(x, 0))


@triton.jit
def _update(S, q, k, v, e, beta):
    """One token of the gated delta rule on a [128 (k), 64 (v)] half of the state -> (state, q @ state)."""
    delta = (v - tl.sum(k[:, None] * S, 0) * e) * beta
    S = S * e + k[:, None] * delta[None, :]
    return S, tl.sum(q[:, None] * S, 0)


@triton.jit
def _step_kernel(qkv_ptr, a_ptr, b_ptr, sab, z_ptr, cw_ptr, alog_ptr, dtb_ptr, nw_ptr, st_ptr, ss, conv_ptr, cs,
                 slots_ptr, cnt_ptr, o_ptr, n, write_state):
    """Per (sequence, v-head); the state is held as two [128, 64] halves (one [128, 128] tile spills)."""
    bi, h = tl.program_id(0), tl.program_id(1)
    slot = tl.load(slots_ptr + bi).to(tl.int64)
    d = tl.arange(0, 128)
    d2 = tl.arange(0, 64)
    sp = st_ptr + slot * ss + h * (128 * 128) + d[:, None] * 128 + d2[None, :]
    S1 = tl.load(sp)
    S2 = tl.load(sp + 64)
    hist = conv_ptr + slot * cs
    for t in range(0, tl.load(cnt_ptr + bi)):
        q = _conv1(qkv_ptr, hist, cw_ptr, bi, n, t, (h // 2) * 128 + d)
        k = _conv1(qkv_ptr, hist, cw_ptr, bi, n, t, 2048 + (h // 2) * 128 + d)
        q = q * tl.rsqrt(tl.sum(q * q, 0) + 1e-6) * 0.08838834764831845
        k = k * tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
        r = bi * n + t
        g, beta = _gates(a_ptr, b_ptr, sab, alog_ptr, dtb_ptr, r, h, True)
        e = tl.exp(g)
        S1, o1 = _update(S1, q, k, _conv1(qkv_ptr, hist, cw_ptr, bi, n, t, 4096 + h * 128 + d2), e, beta)
        S2, o2 = _update(S2, q, k, _conv1(qkv_ptr, hist, cw_ptr, bi, n, t, 4096 + h * 128 + 64 + d2), e, beta)
        rs = tl.rsqrt((tl.sum(o1 * o1, 0) + tl.sum(o2 * o2, 0)) / 128 + 1e-6)
        for half in tl.static_range(2):
            c = h * 128 + half * 64 + d2
            gate = tl.load(nw_ptr + half * 64 + d2).to(tl.float32)
            gate *= sigmoid(tl.load(z_ptr + r * 4096 + c).to(tl.float32))
            tl.store(o_ptr + r * 4096 + c, to_bf16(tl.where(half == 0, o1, o2) * rs * gate))
    if write_state != 0:
        tl.store(sp, S1)
        tl.store(sp + 64, S2)


def step(qkv, a, b, z, W, state, conv, slots, counts=None, write_state=True):
    B, n = qkv.shape[:2]
    if counts is None:
        counts = torch.full((B,), n, dtype=torch.int32, device=qkv.device)
    assert conv.stride(1) == CONV and state.stride(1) == 128 * 128
    o = torch.empty(B, n, H * DV, dtype=torch.bfloat16, device=qkv.device)
    _step_kernel[(B, H)](qkv, a, b, _sab(a, b), z, W['conv'].reshape(CONV, 4).contiguous(), W['A_log'], W['dt_bias'],
                         W['norm'],
                         state, state.stride(0), conv, conv.stride(0), slots, counts, o, n, int(write_state),
                         num_warps=8)
    return o


def compile_cases():
    t = dict(a_ptr='*bf16', b_ptr='*bf16', sab='i32', alog_ptr='*bf16', dtb_ptr='*bf16')
    yield 'dn.conv', _conv_kernel, dict(qkv_ptr='*bf16', cw_ptr='*bf16', conv_ptr='*bf16', cs='i64', slot='i32',
                                        y_ptr='*fp32', T='i32'), dict(BTC=16), 4
    yield 'dn.prep', _prep_kernel, dict(t, y_ptr='*fp32', w_ptr='*fp32', u_ptr='*fp32', gc_ptr='*fp32', T='i32'), \
        dict(BT=BT), 8
    yield 'dn.scan', _scan_kernel, dict(y_ptr='*fp32', w_ptr='*fp32', u_ptr='*fp32', gc_ptr='*fp32', st_ptr='*fp32',
                                        ss='i64', slot='i32', hs_ptr='*fp32', vn_ptr='*fp32', T='i32', NCH='i32'), \
        dict(BT=BT, BV=32), dict(num_warps=4, num_stages=1)
    yield 'dn.out', _out_kernel, dict(y_ptr='*fp32', gc_ptr='*fp32', hs_ptr='*fp32', vn_ptr='*fp32', z_ptr='*bf16',
                                      nw_ptr="*bf16", o_ptr="*bf16", T="i32"), dict(BT=BT, BQ=BQ), 8
    yield 'dn.step', _step_kernel, dict(t, qkv_ptr='*bf16', z_ptr='*bf16', cw_ptr='*bf16', nw_ptr='*bf16',
                                        st_ptr='*fp32', ss='i64', conv_ptr='*bf16', cs='i64', slots_ptr='*i32',
                                        cnt_ptr='*i32', o_ptr='*bf16', n='i32', write_state='i32'), {}, 8
