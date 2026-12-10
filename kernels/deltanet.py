"""Gated DeltaNet (ref.deltanet after the projections): causal conv (k 4) + SiLU, q/k l2norm, the gated delta rule
with an fp32 state [32 heads, 128 (k), 128 (v)], then RMSNorm(o) * w * sigmoid(z) (weight w, not 1 + w).

Prefill (one sequence) is the chunked WY form of flash-linear-attention's chunk_gated_delta_rule
(https://github.com/fla-org/flash-linear-attention, MIT, Copyright Songlin Yang, Yu Zhang): per 64-token chunk,
A = tril(beta k k^T * decay, -1), (I + A)^-1, w = (I + A)^-1 (beta exp(G) k), u = (I + A)^-1 (beta v); then a sequential
scan over chunks for the states, and a parallel pass for the outputs. Same kernel split as FLA (kkt + solve_tril +
recompute_w_u, fwd_h, fwd_o); the triangular inverse is plain forward substitution over the 64 rows, and the conv /
gates / output norm are fused in.

Decode (B sequences x n tokens) is one kernel: per (sequence, head, slice of NV of the 128 v columns) the state slice
stays in registers for the n tokens; the head's last slice to finish applies the output norm (an atomic count).
It also serves speculative verify and commit (ARCHITECTURE §5) with no extra kernel: verify = step(write_state=False)
over the n draft tokens, keeping the layer's raw inputs (qkv, a, b: ~16.5 KB per token, the "record"); commit =
step(those inputs, counts=accepted) from the untouched pre-verify state. write_state is a runtime flag, so decode,
verify and commit run the same compiled code and a committed state is bit-identical to plain decode's (so is out,
which lets the commit skip the outputs nobody reads). The token loop issues the next token's loads before the update.

Raw inputs are the projection outputs: qkv [*, 8192] bf16 (q 2048 | k 2048 | v 4096, before the conv), a, b [*, 32]
(in_proj_a / in_proj_b), z [*, 4096]; rows may be strided (column views of one fused qkv|z|a|b GEMM output). State
pools are slot-indexed views: state [S, 32, 128, 128] fp32 and conv
[S, 3, 8192] bf16 (the raw qkv of the last 3 tokens); inner dims contiguous, any slot stride.

API
    W = {'conv': [8192, 1, 4] or [8192, 4], 'A_log': [32], 'dt_bias': [32], 'norm': [128]}   (bf16 or fp32)
    o = prefill(qkv, a, b, z, W, state, conv, slot)    one sequence, qkv [T, 8192] ... -> o [T, 4096] bf16 (the
                                                       out_proj input); state[slot] and conv[slot] advanced by T
    o = step(qkv, a, b, z, W, state, conv, slots, counts=None, write_state=True, nv=NV, hist=False, out=True)
                                                       qkv [B, n, 8192], a/b [B, n, 32], z [B, n, 4096], slots [B]
                                                       int32, counts [B] int32 (tokens per sequence, default n)
                                                       -> o [B, n, 4096] bf16; writes state[slots] if write_state.
                                                       hist=True (decode / commit, needs write_state) also advances
                                                       the conv history, bit-identical to calling
                                                       common.commit_hist(conv, slots, qkv, counts) after it (one
                                                       launch less); otherwise it is NOT advanced.
                                                       out=False (commit replay): skips q, the outputs and their norm
                                                       (o is left unwritten); state and history bits are unchanged.
"""
import torch
import triton
import triton.language as tl

from .common import PDL, commit_hist, gdc_launch_dependents, gdc_wait, mma32, sigmoid, silu, to_bf16

H, HK, DK, DV, CONV = 32, 16, 128, 128, 8192
BT, BQ = 64, 32  # chunk length; query rows per output program
DNP = dict(BV=16, NW=4)  # prefill scan: value columns per program (16: 256 programs, ~4% faster prefill, same bits), warps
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
def _conv_kernel(qkv_ptr, sq, cw_ptr, conv_ptr, cs, slot, y_ptr, T, BTC: tl.constexpr):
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
                     tl.load(qkv_ptr + src[:, None] * sq + c[None, :], mask=(tm & (src >= 0))[:, None], other=0.),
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
def _gate_store(o, z_ptr, sz, nw_ptr, o_ptr, t, tm, h, v0: tl.constexpr):
    c = h * 128 + v0 + tl.arange(0, 64)
    z = tl.load(z_ptr + t[:, None] * sz + c[None, :], mask=tm[:, None], other=0.).to(tl.float32)
    nw = tl.load(nw_ptr + v0 + tl.arange(0, 64)).to(tl.float32)
    tl.store(o_ptr + t[:, None] * 4096 + c[None, :], to_bf16(o * nw[None, :] * sigmoid(z)), mask=tm[:, None])


@triton.jit
def _out_kernel(y_ptr, gc_ptr, hs_ptr, vn_ptr, z_ptr, sz, nw_ptr, o_ptr, T, BT: tl.constexpr, BQ: tl.constexpr):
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
    _gate_store(o1 * rs[:, None], z_ptr, sz, nw_ptr, o_ptr, tq, qm, h, 0)
    _gate_store(o2 * rs[:, None], z_ptr, sz, nw_ptr, o_ptr, tq, qm, h, 64)


def _rs(x):
    """Row stride of x [rows, C] or [B, n, C] (row b * n + t at its multiple; a size-1 dim's own stride is
    arbitrary, so it comes from dim 0)."""
    st = x.stride(0) // (x.shape[1] if x.dim() == 3 else 1)
    assert x.stride(-1) == 1 and (x.dim() == 2 or x.shape[1] == 1 or x.stride(1) == st)
    return st


def _sab(a, b):
    """The shared row stride of a and b (rows of 32)."""
    assert _rs(a) == _rs(b) and a.shape[-1] == b.shape[-1] == 32
    return _rs(a)


def prefill(qkv, a, b, z, W, state, conv, slot):
    T = qkv.shape[0]
    dev = qkv.device
    nch = triton.cdiv(T, BT)
    cw = W['conv'].reshape(CONV, 4).contiguous()
    assert conv.stride(1) == CONV and state.stride(1) == 128 * 128
    y = torch.empty(T, CONV, device=dev)
    _conv_kernel[(triton.cdiv(T, 16), 64)](qkv, _rs(qkv), cw, conv, conv.stride(0), slot, y, T, BTC=16, num_warps=4)
    w = torch.empty(T, H, DK, device=dev)
    u = torch.empty(T, H, DV, device=dev)
    gc = torch.empty(T, H, device=dev)
    _prep_kernel[(nch, H)](y, a, b, _sab(a, b), W['A_log'], W['dt_bias'], w, u, gc, T, BT=BT, num_warps=8)
    hs = torch.empty(nch, H, DK, DV, device=dev)
    vn = torch.empty(T, H, DV, device=dev)
    BV = DNP['BV']
    _scan_kernel[(H, DV // BV)](y, w, u, gc, state, state.stride(0), slot, hs, vn, T, nch, BT=BT, BV=BV,
                                num_warps=DNP['NW'], num_stages=1)
    o = torch.empty(T, H * DV, dtype=torch.bfloat16, device=dev)
    _out_kernel[(nch * (BT // BQ), H)](y, gc, hs, vn, z, _rs(z), W['norm'], o, T, BT=BT, BQ=BQ, num_warps=8)
    slots = torch.full((1,), slot, dtype=torch.int32, device=dev)  # (torch.tensor(..., device) would sync the host)
    commit_hist(conv, slots, qkv[None])
    return o


# ------------------------------------------------------------------------------------------------ decode / verify


@triton.jit
def _rows(qkv_ptr, sq, hist, bi, n, t, c, on):
    """The raw conv input rows [4, C] (bf16) at token t of sequence bi for channels c (rows before the step come from
    the history; masked off: 0)."""
    j = tl.arange(0, 4)
    src = t - 3 + j
    row = tl.where(src >= 0, qkv_ptr + (bi * n + src) * sq, hist + (3 + src) * 8192)
    return tl.load(row[:, None] + c[None, :], mask=(c < on * 8192)[None, :], other=0.)


@triton.jit
def _raw(qkv_ptr, sq, a_ptr, b_ptr, sab, hist, bi, n, t, h, cq, ck, cv, q_on):
    """Everything token t reads from memory (issued a token ahead in the loop: the loads overlap the update)."""
    r = bi * n + t
    return (_rows(qkv_ptr, sq, hist, bi, n, t, cq, q_on), _rows(qkv_ptr, sq, hist, bi, n, t, ck, 1),
            _rows(qkv_ptr, sq, hist, bi, n, t, cv, 1), tl.load(a_ptr + r * sab + h), tl.load(b_ptr + r * sab + h))


@triton.jit
def _conv_w(cw_ptr, c):
    j = tl.arange(0, 4)
    return tl.load(cw_ptr + c[None, :] * 4 + j[:, None])


@triton.jit
def _conv(x, cw_ptr, c):
    """silu(causal conv) from the raw rows. The weights load here, in the loop: hoisted, the bf16 x bf16 + f32 fma
    the compiler fuses into the conv's cross-thread sum is lost (other bits)."""
    j = tl.arange(0, 4)
    return silu(tl.sum(x.to(tl.float32) * tl.load(cw_ptr + c[None, :] * 4 + j[:, None]).to(tl.float32), 0))


@triton.jit
def _conv_h(x, w, cw_ptr, c, NV: tl.constexpr):
    """_conv with weights loaded once before the loop (q, k at NV > 1: per-thread sums, same bits; at NV = 1 the
    hoisted weights change the bits, so they load in the loop there)."""
    if NV == 1:
        return _conv(x, cw_ptr, c)
    return silu(tl.sum(x.to(tl.float32) * w.to(tl.float32), 0))


@triton.jit
def _gates1(a, b, alog, dtb):
    """_gates for one row from its loaded a, b (same expressions)."""
    a = a.to(tl.float32) + dtb.to(tl.float32)
    sp = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(tl.minimum(a, 20.0))))  # F.softplus (threshold 20)
    return -tl.exp(alog.to(tl.float32)) * sp, sigmoid(b.to(tl.float32))


@triton.jit
def _update(S, q, k, v, e, beta):
    """One token of the gated delta rule on a [128 (k), BV (v)] slice of the state -> (state, q @ state)."""
    delta = (v - tl.sum(k[:, None] * S, 0) * e) * beta
    S = S * e + k[:, None] * delta[None, :]
    return S, tl.sum(q[:, None] * S, 0)


@triton.jit
def _update_s(S, k, v, e, beta):
    """_update without the output (commit replay)."""
    delta = (v - tl.sum(k[:, None] * S, 0) * e) * beta
    return S * e + k[:, None] * delta[None, :]


@triton.jit
def _gated(o, rs, z_ptr, nw_ptr, o_ptr, r, sz, h, dv):
    gate = tl.load(nw_ptr + dv).to(tl.float32) * sigmoid(tl.load(z_ptr + r * sz + h * 128 + dv).to(tl.float32))
    tl.store(o_ptr + r * 4096 + h * 128 + dv, to_bf16(o * rs * gate))


@triton.jit
def _hist_load(hist, qkv_ptr, sq, bi, n, cnt, c, on):  # on: 0 / 1
    """The new conv history rows of channels c: the last 3 of (hist ++ the sequence's rows[:cnt]) (masked off: 0)."""
    on = c < on * 8192  # (a tensor mask: the interpreter rejects a scalar one)
    x0 = tl.load(tl.where(cnt < 3, hist + cnt * 8192, qkv_ptr + (bi * n + cnt - 3) * sq) + c, mask=on, other=0.)
    x1 = tl.load(tl.where(cnt < 2, hist + (cnt + 1) * 8192, qkv_ptr + (bi * n + cnt - 2) * sq) + c, mask=on, other=0.)
    x2 = tl.load(tl.where(cnt < 1, hist + (cnt + 2) * 8192, qkv_ptr + (bi * n + cnt - 1) * sq) + c, mask=on, other=0.)
    return x0, x1, x2


@triton.jit
def _hist_store(hist, c, x0, x1, x2):
    tl.store(hist + c, x0)
    tl.store(hist + 8192 + c, x1)
    tl.store(hist + 2 * 8192 + c, x2)


@triton.jit
def _norm_head(po_ptr, z_ptr, nw_ptr, o_ptr, sz, bi, n, cnt, h, d, NV: tl.constexpr, TP: tl.constexpr = 8):
    """RMSNorm * w * sigmoid(z) of head h's rows from the NV slices' partial outputs, TP rows at a time (all loads in
    flight at once). The NV sums of squares add in the order the 1-row shuffle reduction used, spelled out
    (whatever the tile layout): NV = 2 s0 + s1, NV = 4 (s0 + s2) + (s1 + s3)."""
    tl.static_assert(NV == 2 or NV == 4, 'the spelled-out sum of squares is for NV = 2 or 4')
    for t0 in range(0, cnt, TP):
        t = t0 + tl.arange(0, TP)
        m = t < cnt
        r = bi * n + t
        row = po_ptr + (r * 32 + h).to(tl.int64) * (128 + NV)
        s0 = tl.load(row + 128, mask=m, other=0., volatile=True)
        s1 = tl.load(row + 129, mask=m, other=0., volatile=True)
        if NV == 4:
            s0 += tl.load(row + 130, mask=m, other=0., volatile=True)
            s1 += tl.load(row + 131, mask=m, other=0., volatile=True)
        rs = tl.rsqrt((s0 + s1) / 128 + 1e-6)
        x = tl.load(row[:, None] + d[None, :], mask=m[:, None], other=0., volatile=True)
        z = tl.load(z_ptr + r[:, None] * sz + h * 128 + d[None, :], mask=m[:, None], other=0.).to(tl.float32)
        gate = tl.load(nw_ptr + d).to(tl.float32)[None, :] * sigmoid(z)
        tl.store(o_ptr + r[:, None] * 4096 + h * 128 + d[None, :], to_bf16(x * rs[:, None] * gate), mask=m[:, None])


@triton.jit
def _step_kernel(qkv_ptr, sq, a_ptr, b_ptr, sab, z_ptr, sz, cw_ptr, alog_ptr, dtb_ptr, nw_ptr, st_ptr, ss, conv_ptr,
                 cs, slots_ptr, cnt_ptr, o_ptr, po_ptr, lock_ptr, n, write_state, hist_on, out_on,
                 NV: tl.constexpr):
    """Per (sequence, v-head, v slice of 128 / NV columns): the state slice stays in registers for the tokens. NV > 1:
    each slice stores its unnormalized outputs and sums of squares (po); the head's last slice to finish (an atomic
    count per (sequence, head), reset by it) applies RMSNorm * w * sigmoid(z) to the whole head in fixed order.
    hist_on: each program also advances the conv history of its own v channels (only it reads them); the q / k
    channels of a k-head are read by both its v-heads' 2 * NV programs, so the count is per (sequence, k-head)
    instead, and its last program advances those and normalizes both heads (the new rows are loaded up front)."""
    bi, h, vb = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    gdc_wait()
    slot = tl.load(slots_ptr + bi).to(tl.int64)
    d = tl.arange(0, 128)
    dv = vb * (128 // NV) + tl.arange(0, 128 // NV)
    sp = st_ptr + slot * ss + h * (128 * 128) + d[:, None] * 128 + dv[None, :]
    S = tl.load(sp)
    hist = conv_ptr + slot * cs
    # the token count always comes from memory: decode (n = 1), verify and commit run one binary (a constant trip
    # count compiles differently: plain decode would stop matching verify bit for bit)
    cnt = tl.load(cnt_ptr + bi)
    hv0, hv1, hv2 = _hist_load(hist, qkv_ptr, sq, bi, n, cnt, 4096 + h * 128 + dv, hist_on)
    hq0, hq1, hq2 = _hist_load(hist, qkv_ptr, sq, bi, n, cnt, (h // 2) * 128 + d, hist_on)
    hk0, hk1, hk2 = _hist_load(hist, qkv_ptr, sq, bi, n, cnt, 2048 + (h // 2) * 128 + d, hist_on)
    cq, ck, cv = (h // 2) * 128 + d, 2048 + (h // 2) * 128 + d, 4096 + h * 128 + dv
    wq, wk = _conv_w(cw_ptr, cq), _conv_w(cw_ptr, ck)
    alog, dtb = tl.load(alog_ptr + h), tl.load(dtb_ptr + h)
    xq, xk, xv, xa, xb = _raw(qkv_ptr, sq, a_ptr, b_ptr, sab, hist, bi, n, 0, h, cq, ck, cv, out_on)
    for t in range(0, cnt):
        # the next token's loads first (the last token reloads row n - 1: always in bounds)
        nq, nk, nv, na, nb = _raw(qkv_ptr, sq, a_ptr, b_ptr, sab, hist, bi, n, tl.minimum(t + 1, n - 1), h, cq, ck,
                                  cv, out_on)
        k = _conv_h(xk, wk, cw_ptr, ck, NV)
        k = k * tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
        g, beta = _gates1(xa, xb, alog, dtb)
        if out_on == 0:
            S = _update_s(S, k, _conv(xv, cw_ptr, cv), tl.exp(g), beta)
        else:
            q = _conv_h(xq, wq, cw_ptr, cq, NV)
            q = q * tl.rsqrt(tl.sum(q * q, 0) + 1e-6) * 0.08838834764831845
            S, o = _update(S, q, k, _conv(xv, cw_ptr, cv), tl.exp(g), beta)
            r = bi * n + t
            if NV == 1:
                _gated(o, tl.rsqrt(tl.sum(o * o, 0) / 128 + 1e-6), z_ptr, nw_ptr, o_ptr, r, sz, h, dv)
            else:
                row = po_ptr + (r * 32 + h).to(tl.int64) * (128 + NV)
                tl.store(row + dv, o)
                tl.store(row + 128 + vb, tl.sum(o * o, 0))
        xq, xk, xv, xa, xb = nq, nk, nv, na, nb
    gdc_launch_dependents()
    if write_state != 0:
        tl.store(sp, S)
    # every thread's partial stores precede the release below, its history reads (the loop) the history stores
    tl.debug_barrier()
    if hist_on != 0:
        _hist_store(hist, 4096 + h * 128 + dv, hv0, hv1, hv2)
        lk = lock_ptr + 128 * 32 + bi * 16 + h // 2
        if tl.atomic_add(lk, 1, sem='acq_rel', scope='gpu') == 2 * NV - 1:
            _hist_store(hist, (h // 2) * 128 + d, hq0, hq1, hq2)
            _hist_store(hist, 2048 + (h // 2) * 128 + d, hk0, hk1, hk2)
            if NV > 1 and out_on != 0:
                _norm_head(po_ptr, z_ptr, nw_ptr, o_ptr, sz, bi, n, cnt, h // 2 * 2, d, NV)
                _norm_head(po_ptr, z_ptr, nw_ptr, o_ptr, sz, bi, n, cnt, h // 2 * 2 + 1, d, NV)
            tl.store(lk, 0)
    elif NV > 1 and out_on != 0:
        if tl.atomic_add(lock_ptr + bi * 32 + h, 1, sem='acq_rel', scope='gpu') == NV - 1:
            _norm_head(po_ptr, z_ptr, nw_ptr, o_ptr, sz, bi, n, cnt, h, d, NV)
            tl.store(lock_ptr + bi * 32 + h, 0)


NV = 4  # v slices per head in step: 3.6 vs 5.4 µs at T = 1, 19 vs 25 at n = 16 (sm_120, 4 warps; 8 slices no faster)
_LOCKS, _COUNTS = {}, {}


def _cached(cache, key, make):
    """A per-device constant tensor, made once (outside any graph capture: a capture's warm-up run comes first)."""
    t = cache.get(key)
    if t is None:
        t = cache[key] = make()
    return t


def step(qkv, a, b, z, W, state, conv, slots, counts=None, write_state=True, nv=None, hist=False, out=True):
    B, n = qkv.shape[:2]
    nv = nv or NV
    assert conv.stride(1) == CONV and state.stride(1) == 128 * 128
    o = torch.empty(B, n, H * DV, dtype=torch.bfloat16, device=qkv.device)
    po = torch.empty(B * n * H, DV + nv, device=qkv.device) if nv > 1 else o
    assert B <= 128 and (write_state or not hist)
    # (left 0) per (sequence, head) for the output norm, then per (sequence, k-head) for the history
    lock = _cached(_LOCKS, qkv.device, lambda: torch.zeros(128 * (H + HK), dtype=torch.int32, device=qkv.device))
    if counts is None:
        counts = _cached(_COUNTS, (qkv.device, n), lambda: torch.full((128,), n, dtype=torch.int32, device=qkv.device))
    _step_kernel[(B, H, nv)](qkv, _rs(qkv), a, b, _sab(a, b), z, _rs(z), W['conv'].reshape(CONV, 4), W['A_log'],
                             W['dt_bias'], W['norm'], state, state.stride(0), conv, conv.stride(0), slots,
                             counts, o, po, lock, n, int(write_state), int(hist), int(out), NV=nv,
                             num_warps=8 if nv == 1 else 4, launch_pdl=PDL)
    return o


def compile_cases():
    t = dict(a_ptr='*bf16', b_ptr='*bf16', sab='i32', alog_ptr='*bf16', dtb_ptr='*bf16')
    yield 'dn.conv', _conv_kernel, dict(qkv_ptr='*bf16', sq='i32', cw_ptr='*bf16', conv_ptr='*bf16', cs='i64',
                                        slot='i32', y_ptr='*fp32', T='i32'), dict(BTC=16), 4
    yield 'dn.prep', _prep_kernel, dict(t, y_ptr='*fp32', w_ptr='*fp32', u_ptr='*fp32', gc_ptr='*fp32', T='i32'), \
        dict(BT=BT), 8
    yield 'dn.scan', _scan_kernel, dict(y_ptr='*fp32', w_ptr='*fp32', u_ptr='*fp32', gc_ptr='*fp32', st_ptr='*fp32',
                                        ss='i64', slot='i32', hs_ptr='*fp32', vn_ptr='*fp32', T='i32', NCH='i32'), \
        dict(BT=BT, BV=DNP['BV']), dict(num_warps=DNP['NW'], num_stages=1)
    yield 'dn.out', _out_kernel, dict(y_ptr='*fp32', gc_ptr='*fp32', hs_ptr='*fp32', vn_ptr='*fp32', z_ptr='*bf16',
                                      sz='i32', nw_ptr="*bf16", o_ptr="*bf16", T="i32"), dict(BT=BT, BQ=BQ), 8
    for nv in (1, NV):
        yield f'dn.step NV={nv}', _step_kernel, dict(t, qkv_ptr='*bf16', sq='i32', z_ptr='*bf16', sz='i32',
                                                     cw_ptr='*bf16', nw_ptr='*bf16', st_ptr='*fp32', ss='i64',
                                                     conv_ptr='*bf16', cs='i64', slots_ptr='*i32', cnt_ptr='*i32',
                                                     o_ptr='*bf16', po_ptr='*fp32', lock_ptr='*i32', n='i32',
                                                     write_state='i32', hist_on='i32', out_on='i32'), dict(NV=nv), \
            8 if nv == 1 else 4
