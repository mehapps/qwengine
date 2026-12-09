"""Qwen Sparse Attention (ref.qsa / ref.indexer) over the paged pool: 16 query heads, 2 KV heads (GQA 8), head dim
256, RoPE on the first 64 dims, sigmoid output gate; an indexer that keeps the top 512 finished 4-token groups plus the
query's unfinished tail group.

Page format (kvpool.PAGE_LAYOUT; one page = 256 positions of all 10 QSA layers), default (kvpool's env picks others):
  k, v   [page, 256, layer, kv head, 128] u8     int4 codes, two per byte, low nibble = even dim, two's complement
  ks, vs [page, 256, layer, kv head, 16] e4m3    scale per 16 dims: s = e4m3(amax / 7), code = clamp(rne(x / s), -7, 7)
                                                 (s = 0 -> codes 0); value = code * s. K is stored after norm + RoPE.
  ik  [page, 64, layer, 128] e4m3                indexer key of each finished group (mean of 4 raw keys, norm, RoPE at
  iks [page, 64, layer] fp32                     the group's first position) / its scale amax / 448
A code times its e4m3 scale has <= 7 significant bits, so K/V dequantize to bf16 exactly.
Other formats (FMT, from kvpool's QW_KV_* / QW_IK): int4 scales per 8 dims (ks/vs [.., 32]); fp8 K or V (k/v [.., 256]
e4m3, ks/vs [.., 1] fp32 power of two: exact in bf16 too); a Hadamard rotation of the int4 K / V rows in blocks of
RK / RV dims before quantizing (q is rotated the same way, the output back: the normalized Sylvester matrix is its own
inverse); bf16 indexer keys (ik bf16, no iks).

Batch shape [B, n] (decode n = 1, verify n = k + 1, prefill B = 1): rows are sequence-major, row (b, t) is at position
P0[b] + t (P0 [B] int32); tbl [B, W] int64 holds each sequence's page ids (kvpool Table.t rows); slots [B] int32. The unfinished group's raw indexer
keys and the cos/sin at its first position live in slot pools itail [S, 3, 128] bf16 and irope [S, 2, 64] fp32
(advanced by commit_tail, like common.commit_hist).

API (W = {'q_norm', 'k_norm': [256], 'iq_norm', 'ik_norm': [128]}, the checkpoint's q_norm / k_norm /
     indexer.q_layernorm / indexer.k_layernorm; pool = kvpool.KVPool.t, the page tensors by name)
    write(k, v, ik, cos, sin, W, pool, layer, tbl, P0, itail, irope, slots)
        k, v [B*n, 512] raw k_proj / v_proj outputs, ik [B*n, 128] raw indexer key (index_qk_proj[:, 512:]); rows
        may be strided (column views of a fused GEMM output; k and v share one row stride),
        cos/sin [B*n, 64]: quantizes K/V into the pages and writes every indexer group finished by these rows;
        irope_next (decode, n = 1 only): also commit_tail(itail, irope_next, ...) in the same launch
    commit_tail(itail, irope, slots, ik, cos, sin, P0, counts=None)     advance the tail state by counts[b] tokens
    sel = select(iq, cos, sin, W, pool, layer, tbl, P0, n, ng=None)
        iq [B*n, 512] raw indexer queries; ng = groups to scan (>= the finished groups of every row; default reads
        P0 from the device once) -> [B*n, 512] int32 selected group ids, ascending, -1 padded. Rows with
        <= 512 finished groups don't need it (attention reads all their groups). Decode / verify (n <= 16): up to four
        launches, no host sync: _scan_kernel (scores + histograms of their top 16 bits), _refine_kernel
        (histograms of the low 16 bits in the threshold bin), _count_kernel (exact threshold, per-block counts) and
        _compact_kernel (ascending writes, ties -> lower groups); all parallel over 1,024-group blocks (NG <= 1024:
        _refine_kernel does all three). Larger n
        (prefill, B = 1): select_prefill (a sampled lower bound, one scoring pass keeping the keys above it, a radix
        select per row; see there). select_ref (waves of <= WAVE_BYTES of int64 sort keys, then torch.topk) is the
        reference; all give the same ids bit for bit.
    o = attention(qg, cos, sin, W, pool, layer, tbl, P0, n, sel=None, dense=False, splits=None)
        qg [B*n, 8192] raw q_proj output (per head: 256 query | 256 gate) -> o [B*n, 4096] bf16 = gated attention
        output (the o_proj input); qg's row stride may be any multiple of 512 (a view of the fused q|k|v GEMM
        output). dense=True (prefill, every position <= 2050): causal over all tokens, 8 queries
        share each K/V tile. Otherwise one query per program: its finished groups (all of them when <= 512, else
        sel) in ascending order, then the tail group; split over `splits` programs (default: 8 for small batches).
"""
import os

import torch
import triton
import triton.language as tl

import kvpool
import ref
from .common import PDL, PROF, _I, gdc_launch_dependents, gdc_wait, mma, prof_mark, rne, sigmoid, to_bf16, to_e4m3

NH, NKV, HD, ROT, IH, ID = 16, 2, 256, 64, 4, 128
TOPK = 512  # groups (2,048 tokens)
DENSE_MAX = 4 * TOPK + 2  # positions <= this see every earlier token
WAVE_BYTES = 256 << 20
# the configured formats as kernel constexprs: K / V format (0 int4, 1 fp8), int4 scale group, rotation blocks of the
# stored int4 K / V (0 none), bf16 indexer keys (the tests swap this dict to run other formats)
FMT = dict(KF=int(kvpool.KV_FMT['k'] == 'fp8'), VF=int(kvpool.KV_FMT['v'] == 'fp8'), GS=kvpool.KV_GS,
           RK=kvpool.KV_ROT * (kvpool.KV_FMT['k'] == 'int4'), RV=kvpool.KV_ROT * (kvpool.KV_FMT['v'] == 'int4'),
           IKB=int(kvpool.IK_FMT == 'bf16'))
_ID, _IH, _IK_G = tl.constexpr(ID), tl.constexpr(IH), tl.constexpr(10 * ID)  # (indexer key row stride)


@triton.jit
def _fwht(x, M: tl.constexpr, R: tl.constexpr):
    """x [M, 256] fp32 -> each block of R dims times the normalized R x R Sylvester Hadamard matrix (butterflies)."""
    for i in tl.static_range(8):
        if (1 << i) < R:
            y = tl.permute(tl.reshape(x, [M, 128 >> i, 2, 1 << i]), (0, 1, 3, 2))
            a, b = tl.split(y)
            x = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), [M, 256])
    return x * (R ** -0.5)


@triton.jit
def _norm_rope(raw_ptr, w_ptr, cos_ptr, sin_ptr, off, crow, D: tl.constexpr):
    """RMSNorm (weight 1 + w) then rotate-half RoPE on the first 64 dims, for the D-dim vectors starting at element
    offsets `off` [R] of raw_ptr whose positions' cos/sin are rows `crow` -> fp32 [R, D]. Rotate-half loads the
    partner dims (d +- 32) instead of moving registers."""
    d = tl.arange(0, D)
    x = tl.load(raw_ptr + off[:, None] + d[None, :]).to(tl.float32)
    rs = tl.rsqrt(tl.sum(x * x, 1) / D + 1e-6)[:, None]
    pd = tl.where(d < 32, d + 32, d - 32)
    xp = tl.load(raw_ptr + off[:, None] + pd[None, :], mask=(d < 64)[None, :], other=0.).to(tl.float32)
    wp = 1.0 + tl.load(w_ptr + pd, mask=d < 64, other=0.).to(tl.float32)
    xp = tl.where((d < 32)[None, :], -xp, xp) * wp[None, :]
    xn = x * (1.0 + tl.load(w_ptr + d).to(tl.float32))[None, :]
    c = tl.load(cos_ptr + crow[:, None] * 64 + d[None, :], mask=(d < 64)[None, :], other=1.)
    s = tl.load(sin_ptr + crow[:, None] * 64 + d[None, :], mask=(d < 64)[None, :], other=0.)
    return (xn * c + xp * s) * rs


@triton.jit
def _store(x, ptr, sptr, tok, layer, j, F: tl.constexpr, GS: tl.constexpr):
    """x fp32 [256] (one head row) -> the page format at token pool row tok: int4 codes (128 bytes) + e4m3 scales
    (256 / GS), or (F = 1) e4m3 values + the power-of-two fp32 scale (the smallest 2^e > amax / 448)."""
    if F == 0:
        g = tl.reshape(x, [256 // GS, GS])
        s = to_e4m3(tl.max(tl.abs(g), 1) / 7.0)
        sf = s.to(tl.float32)
        c = tl.where(sf[:, None] > 0, tl.minimum(tl.maximum(rne(g / sf[:, None]), -7.0), 7.0), 0.).to(tl.int32)
        lo, hi = tl.split(tl.reshape(c, [128, 2]))
        tl.store(ptr + tok * 2560 + layer * 256 + j * 128 + tl.arange(0, 128), ((lo & 15) | ((hi & 15) << 4)).to(tl.uint8))
        tl.store(sptr + tok * (20 * 256 // GS) + (layer * 2 + j) * (256 // GS) + tl.arange(0, 256 // GS), s)
    else:
        a = (tl.max(tl.abs(x), 0) / 448.0).to(tl.uint32, bitcast=True)
        s = ((a & 0x7F800000) + 0x00800000).to(tl.float32, bitcast=True)
        tl.store(ptr + tok * 5120 + layer * 512 + j * 256 + tl.arange(0, 256), to_e4m3(x / s))
        tl.store(sptr + tok * 20 + layer * 2 + j, s)


@triton.jit
def _write_kernel(k_ptr, v_ptr, ik_ptr, sx, sik, cos_ptr, sin_ptr, kw_ptr, ikw_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr,
                  ikp_ptr, iks_ptr, layer, tbl_ptr, tw, trow_ptr, p0_ptr, itail_ptr, its, irope_ptr, irs, slots_ptr,
                  irn_ptr, n,
                  KF: tl.constexpr, VF: tl.constexpr, GS: tl.constexpr, RK: tl.constexpr, RV: tl.constexpr,
                  IKB: tl.constexpr, TAIL: tl.constexpr):
    b, t = tl.program_id(0) // n, tl.program_id(0) % n
    r = b * n + t
    gdc_wait()
    gdc_launch_dependents()
    P0 = tl.load(p0_ptr + b)
    pos = P0 + t
    tb = tbl_ptr + tl.load(trow_ptr + b) * tw
    page = tl.load(tb + pos // 256)
    tok = page * 256 + pos % 256
    for j in tl.static_range(2):
        rr = tl.full([1], r, tl.int32)
        kx = _norm_rope(k_ptr, kw_ptr, cos_ptr, sin_ptr, rr * sx + j * 256, rr, 256)
        if RK:
            kx = _fwht(kx, 1, RK)
        _store(tl.reshape(kx, [256]), kp_ptr, ks_ptr, tok, layer, j, KF, GS)
        vx = tl.load(v_ptr + r * sx + j * 256 + tl.arange(0, 256)).to(tl.float32)
        if RV:
            vx = tl.reshape(_fwht(tl.reshape(vx, [1, 256]), 1, RV), [256])
        _store(vx, vp_ptr, vs_ptr, tok, layer, j, VF, GS)
    if pos % 4 == 3:  # this token finishes group pos // 4: mean of the 4 raw keys, norm, RoPE at the group start
        slot = tl.load(slots_ptr + b).to(tl.int64)
        d = tl.arange(0, _ID)
        pd = tl.where(d < 32, d + 32, d - 32)  # rotate-half partner dims
        m = tl.zeros([_ID], tl.float32)
        mp = tl.zeros([_ID], tl.float32)
        for i in tl.static_range(4):
            p = pos - 3 + i
            src = tl.where(p >= P0, ik_ptr + (r - 3 + i) * sik, itail_ptr + slot * its + (p % 4) * _ID)
            m += tl.load(src + d).to(tl.float32)
            mp += tl.load(src + pd).to(tl.float32)
        m, mp = m / 4, mp / 4
        start = pos - 3
        cs = tl.where(start >= P0, cos_ptr + (r - 3) * 64, irope_ptr + slot * irs)
        sn = tl.where(start >= P0, sin_ptr + (r - 3) * 64, irope_ptr + slot * irs + 64)
        rs = tl.rsqrt(tl.sum(m * m, 0) / _ID + 1e-6)
        mp = tl.where(d < 32, -mp, mp) * (1.0 + tl.load(ikw_ptr + pd).to(tl.float32))
        xn = m * (1.0 + tl.load(ikw_ptr + d).to(tl.float32))
        c = tl.load(cs + d, mask=d < 64, other=1.)
        sv = tl.load(sn + d, mask=d < 64, other=0.)
        key = (xn * c + tl.where(d < 64, mp, 0.) * sv) * rs
        g = pos // 4
        gpage = tl.load(tb + g // 64)
        grow = gpage * 64 + g % 64
        if IKB:
            tl.store(ikp_ptr + grow * _IK_G + layer * _ID + d, to_bf16(key))
        else:
            sc = tl.maximum(tl.max(tl.abs(key), 0) / 448.0, 1e-30)
            tl.store(ikp_ptr + grow * _IK_G + layer * _ID + d, to_e4m3(key / sc))
            tl.store(iks_ptr + grow * 10 + layer, sc)

    if TAIL:  # decode (n = 1): this program is the sequence's only one, so it also commits the tail (into irn)
        tl.debug_barrier()  # the group-finish reads of itail above precede the tail's stores
        _tail(itail_ptr, its, irn_ptr, irs, tl.load(slots_ptr + b).to(tl.int64), ik_ptr, sik, sik, cos_ptr, sin_ptr,
              P0, 1, 1, b)


_ROWS = {}


def _trow(trow, P0):
    """The tbl row of each sequence: trow [B] int32 (e.g. the slots, with tbl the whole slot-indexed table: no
    per-step gather), default 0..B-1."""
    if trow is not None:
        return trow
    r = _ROWS.get(P0.device)
    if r is None or len(r) < len(P0):
        r = _ROWS[P0.device] = torch.arange(max(128, len(P0)), dtype=torch.int32, device=P0.device)
    return r


def write(k, v, ik, cos, sin, W, pool, layer, tbl, P0, itail, irope, slots, irope_next=None, trow=None):
    B = len(P0)
    n = k.shape[0] // B
    assert irope_next is None or (n == 1 and irope_next.stride(0) == irope.stride(0))
    assert itail.stride(1) == ID and irope.stride(1) == 64 and tbl.stride(1) == 1
    sx = k.stride(0)  # k, v: one row stride (column views of one GEMM output are fine), ik its own
    assert v.stride(0) == sx and k.stride(1) == v.stride(1) == ik.stride(1) == 1
    _write_kernel[(B * n,)](k, v, ik, sx, ik.stride(0), cos.contiguous(), sin.contiguous(),
                            W['k_norm'], W['ik_norm'], pool['k'], pool['ks'], pool['v'], pool['vs'], pool['ik'],
                            pool.get('iks', pool['ik']), layer, tbl, tbl.stride(0), _trow(trow, P0), P0, itail,
                            itail.stride(0), irope,
                            irope.stride(0), slots, irope if irope_next is None else irope_next, n, **FMT,
                            TAIL=irope_next is not None, num_warps=4, launch_pdl=PDL)


@triton.jit
def _tail(it_ptr, its, ir_ptr, irs, slot, ik_ptr, sib, sit, cos_ptr, sin_ptr, P0, cnt, n, b):
    """commit_tail of sequence b (slot `slot`): its last cnt of n rows advance the tail."""
    start = (P0 + cnt) // 4 * 4
    i = tl.arange(0, 4)  # tail rows 0..2
    d = tl.arange(0, _ID)
    q = start + i
    m = ((i < 3) & (q >= P0))[:, None]  # rows before P0 belong to the old tail (same group): kept
    src = tl.minimum(tl.maximum(q - P0, 0), n - 1)
    x = tl.load(ik_ptr + b.to(tl.int64) * sib + src[:, None].to(tl.int64) * sit + d[None, :], mask=m, other=0.)
    tl.store(it_ptr + slot * its + i[:, None] * _ID + d[None, :], x.to(it_ptr.dtype.element_ty), mask=m)
    if (start >= P0) & (start < P0 + cnt):  # the new tail starts in this step (else: irope may be live, see _k_core)
        e = tl.arange(0, 64)
        row = b * n + tl.minimum(start - P0, n - 1)
        tl.store(ir_ptr + slot * irs + e, tl.load(cos_ptr + row * 64 + e))
        tl.store(ir_ptr + slot * irs + 64 + e, tl.load(sin_ptr + row * 64 + e))


@triton.jit
def _tail_kernel(it_ptr, its, ir_ptr, irs, slots_ptr, ik_ptr, sib, sit, cos_ptr, sin_ptr, p0_ptr, cnt_ptr, n,
                 HAS_CNT: tl.constexpr):
    b = tl.program_id(0)
    gdc_wait()
    gdc_launch_dependents()
    cnt = n
    if HAS_CNT:
        cnt = tl.load(cnt_ptr + b)
    _tail(it_ptr, its, ir_ptr, irs, tl.load(slots_ptr + b).to(tl.int64), ik_ptr, sib, sit, cos_ptr, sin_ptr,
          tl.load(p0_ptr + b), cnt, n, b)


def commit_tail(itail, irope, slots, ik, cos, sin, P0, counts=None):
    """itail[s] = raw indexer keys of the positions 4 * (end // 4) .. end - 1 (end = P0 + counts), irope[s] = cos / sin
    at 4 * (end // 4) when that row is in this step; ik [B, n, 128] (any row strides, itail's dtype), cos/sin
    [B, n, 64]. One launch, graph-safe."""
    B, n = ik.shape[:2]
    assert ik.stride(2) == 1 and ik.dtype == itail.dtype and itail.stride(1) == ID and irope.stride(1) == 64
    _tail_kernel[(B,)](itail, itail.stride(0), irope, irope.stride(0), slots, ik, ik.stride(0), ik.stride(1),
                       cos.contiguous(), sin.contiguous(), P0, slots if counts is None else counts, n,
                       HAS_CNT=counts is not None, num_warps=1, launch_pdl=PDL)


@triton.jit
def _qk(q, k):
    """q @ k, fp32 [M, N] (bf16 tensor cores). The interpreter sums the exact products in fp64 instead: its fp32 matmul
    rounds differently per row and shape, and the scores of select and select_ref must match bit for bit."""
    if _I:
        return tl.sum(q.to(tl.float64)[:, :, None] * k.to(tl.float64)[None, :, :], 1).to(tl.float32)
    return mma(q, k, tl.zeros([q.shape[0], k.shape[1]], tl.float32))


@triton.jit
def _score_kernel(iq_ptr, si, cos_ptr, sin_ptr, qw_ptr, ikp_ptr, iks_ptr, layer, tbl_ptr, tw, trow_ptr, p0_ptr, key_ptr,
                  kb, n,
                  NG, q0, BQ: tl.constexpr, BG: tl.constexpr, IKB: tl.constexpr):
    """int64 sort keys [rows, NG] for the rows of one sequence: (score bits << 20) | (2^20 - 1 - group), -1 where the
    group isn't finished yet. Scores are >= 0 (sum of ReLUs), so their fp32 bits order like the scores; the low bits
    make ties pick the lower group. kb: the key tensor's sequence stride ([B, m, NG])."""
    b = tl.program_id(2)
    t = q0 + tl.program_id(1) * BQ + tl.arange(0, BQ)
    tm = t < n
    rows = b * n + tl.minimum(t, n - 1)
    gdc_wait()
    done = (tl.load(p0_ptr + b) + t + 1) // 4
    g = tl.program_id(0) * BG + tl.arange(0, BG)
    gm = g < NG
    page = tl.load(tbl_ptr + tl.load(trow_ptr + b) * tw + tl.minimum(g, NG - 1) // 64, mask=gm, other=0)
    grow = page * 64 + g % 64
    d = tl.arange(0, _ID)
    k = tl.load(ikp_ptr + grow[None, :] * _IK_G + layer * _ID + d[:, None], mask=gm[None, :], other=0.).to(tl.bfloat16)
    acc = tl.zeros([BQ, BG], tl.float32)
    for h in tl.static_range(_IH):
        q = _norm_rope(iq_ptr, qw_ptr, cos_ptr, sin_ptr, rows * si + h * _ID, rows, _ID)
        acc += tl.maximum(_qk(to_bf16(q), k), 0.)
    gdc_launch_dependents()
    if IKB:
        score = acc * 0.08838834764831845
    else:
        score = acc * (tl.load(iks_ptr + grow * 10 + layer, mask=gm, other=0.) * 0.08838834764831845)[None, :]
    key = (score.to(tl.int32, bitcast=True).to(tl.int64) << 20) | (1048575 - g)[None, :]
    key = tl.where(g[None, :] < done[:, None], key, -1)
    tl.store(key_ptr + b.to(tl.int64) * kb + (t - q0)[:, None].to(tl.int64) * NG + g[None, :], key,
             mask=tm[:, None] & gm[None, :])


@triton.jit
def _hist_add(ptr, key, ok):
    """ptr[key] += 1 for each key with ok: one atomic per run of equal keys after an in-block sort (-first index at
    the run's head, last index + 1 at its tail), as equal keys' atomics would serialize on one address."""
    N: tl.constexpr = key.shape[0]
    x = tl.sort(tl.where(ok, key, 2147483647))
    i = tl.arange(0, N)
    v = x < 2147483647
    head = v & ((i == 0) | (x != tl.gather(x, tl.maximum(i - 1, 0), 0)))
    tail = v & ((i == N - 1) | (x != tl.gather(x, tl.minimum(i + 1, N - 1), 0)))
    tl.atomic_add(ptr + x, tl.where(head, -i, 0) + tl.where(tail, i + 1, 0), mask=head | tail, sem='relaxed')


@triton.jit
def _scan_kernel(iq_ptr, si, cos_ptr, sin_ptr, qw_ptr, ikp_ptr, iks_ptr, layer, tbl_ptr, tw, trow_ptr, p0_ptr, sb_ptr,
                 hc_ptr, hf_ptr, n, NG, NR: tl.constexpr, NV: tl.constexpr, BG: tl.constexpr, IKB: tl.constexpr):
    """select's fused path, program (BG groups, sequence b; n <= NR rows, NR >= 4): _score_kernel's
    scores as int32 bits sb [B * n, NG] (finished groups only; programs past every row's finished groups exit early)
    plus each row's histograms of bits >> 24 (hc [rows, 128]) and bits >> 16 (hf [rows, 32768]), atomically (zero on
    entry; _compact_kernel zeroes them again). One MMA for all heads: q row m = head m // NR of query row m % NR; the
    heads' ReLUs are then summed in _score_kernel's order (bit-identical scores). NV (power of two >= n): the rows
    histogrammed."""
    b = tl.program_id(1)
    t = tl.arange(0, NR)
    tm = t < n
    m = tl.arange(0, 4 * NR)
    gdc_wait()
    P0 = tl.load(p0_ptr + b)
    done = (P0 + t + 1) // 4
    lim = tl.minimum((P0 + n) // 4, NG)  # the last row's finished groups
    g = tl.program_id(0) * BG + tl.arange(0, BG)
    if tl.program_id(0) * BG < lim:
        tb = tbl_ptr + tl.load(trow_ptr + b) * tw
        qr = b * n + tl.minimum(m % NR, n - 1)
        q = to_bf16(_norm_rope(iq_ptr, qw_ptr, cos_ptr, sin_ptr, qr * si + (m // NR) * _ID, qr, _ID))
        d = tl.arange(0, _ID)
        r = b * n + t  # scratch row
        gm = g < lim
        grow = tl.load(tb + g // 64, mask=gm, other=0) * 64 + g % 64
        k = tl.load(ikp_ptr + grow[None, :] * _IK_G + layer * _ID + d[:, None], mask=gm[None, :],
                    other=0.).to(tl.bfloat16)
        x = tl.maximum(_qk(q, k), 0.)  # [head, row, group]
        x = tl.reshape(tl.permute(tl.reshape(x, [2, 2, NR, BG]), (2, 3, 0, 1)), [NR, BG, 2, 2])
        e, o = tl.split(x)  # heads 0, 2 | 1, 3
        h0, h2 = tl.split(e)
        h1, h3 = tl.split(o)
        acc = h0 + h1 + h2 + h3
        if IKB:
            score = acc * 0.08838834764831845
        else:
            score = acc * (tl.load(iks_ptr + grow * 10 + layer, mask=gm, other=0.) * 0.08838834764831845)[None, :]
        bits = score.to(tl.int32, bitcast=True)
        fin = tm[:, None] & (g[None, :] < done[:, None])
        tl.store(sb_ptr + r[:, None].to(tl.int64) * NG + g[None, :], bits, mask=fin)
        # fine bin keys (row * 32768 + bits >> 16, -1: none; -0.0 is never picked, as the int64 keys drop it) of the
        # first NV rows only (NV >= n: rows past them are padding)
        key = tl.reshape(tl.where(fin & (bits >= 0), t[:, None] * 32768 + (bits >> 16), -1), [NR // NV, NV * BG])
        if NV < NR:
            key = tl.max(tl.where((tl.arange(0, NR // NV) == 0)[:, None], key, -1), 0)
        key = tl.reshape(key, [NV * BG])
        _hist_add(hf_ptr + b * n * 32768, key, key >= 0)
        hcl = tl.histogram(key >> 8, NV * 128, mask=key >= 0)  # (row * 128 + bits >> 24)
        gdc_launch_dependents()
        i = tl.arange(0, NV * 128)
        tl.atomic_add(hc_ptr + b * n * 128 + i, hcl, mask=hcl > 0, sem='relaxed')


@triton.jit
def _suffix(h, above, need):
    """Histogram h [N] (bins ascending) of the values below `above` larger ones -> (the bin holding the need-th
    largest value, the count of values in higher bins, `above` included)."""
    i = tl.arange(0, h.shape[0])
    suf = tl.sum(h, 0) - tl.cumsum(h, 0) + h + above  # values in bins >= i
    sb = tl.max(tl.where(suf >= need, i, -1), 0)
    return sb, above + tl.sum(tl.where(i > sb, h, 0), 0)


@triton.jit
def _bin16(hc_ptr, hf_ptr, r):
    """-> (more than 512 groups to choose from, b1 = the bin of bits >> 16 holding the row's 512th largest score,
    the count of groups above b1), from _scan_kernel's histograms."""
    hc = tl.load(hc_ptr + r * 128 + tl.arange(0, 128))
    c0, above = _suffix(hc, 0, 512)
    c0 = tl.maximum(c0, 0)
    b1, above = _suffix(tl.load(hf_ptr + r * 32768 + c0 * 256 + tl.arange(0, 256)), above, 512)
    return tl.sum(hc, 0) > 512, c0 * 256 + b1, above


@triton.jit
def _rows(sb_ptr, p0_ptr, n, NG, BB: tl.constexpr):
    """Program (block of BB groups, row r) of the select launches after the scan -> (r, the row's finished groups,
    the block's groups, their score bits: -0.0's bits past `done`, never picked)."""
    blk, r = tl.program_id(0), tl.program_id(1)
    done = tl.minimum((tl.load(p0_ptr + r // n) + r % n + 1) // 4, NG)
    g = blk * BB + tl.arange(0, BB)
    return r, done, g, tl.load(sb_ptr + r.to(tl.int64) * NG + g, mask=g < done, other=-2147483648)


@triton.jit
def _thresh(hc_ptr, hf_ptr, gc_ptr, gf_ptr, r):
    """-> the score bits T of the row's 512th largest and need = how many of the groups scoring exactly T to take (the
    lowest ones: ties pick the lower group); no cut: T = -1, need = 0."""
    cut, b1, above = _bin16(hc_ptr, hf_ptr, r)
    i = tl.arange(0, 256)
    c1, above = _suffix(tl.load(gc_ptr + r * 256 + i, cache_modifier='.cg'), above, 512)
    c1 = tl.maximum(c1, 0)
    t2, above = _suffix(tl.load(gf_ptr + r * 65536 + c1 * 256 + i, cache_modifier='.cg'), above, 512)
    return tl.where(cut, (b1 << 16) | (c1 << 8) | t2, -1), tl.where(cut, 512 - above, 0)


@triton.jit
def _emit(sel_ptr, hc_ptr, hf_ptr, gc_ptr, gf_ptr, pr, r, g, bits, T, need, tp, base, blk, nb):
    """Block blk of nb: writes its picks (scores above T, and ties at T while the row's earlier ones (tp) stay within
    need) to sel's row from base on; the last block pads with -1. Then zeroes the histograms (the next select starts
    with zeroed scratch): few blocks, the bins of their groups; else (scattered stores cost ~1 us per 32k groups) a
    slice per program of the fine bins under nonzero coarse bins (copies of hc, gc in pr + 128, pr + 256)."""
    up = bits > T
    at = bits == T
    ch = up | (at & (tp + tl.cumsum(at.to(tl.int32), 0) <= need))
    tl.store(sel_ptr + r * 512 + base + tl.cumsum(ch.to(tl.int32), 0) - 1, g, mask=ch)
    i512 = tl.arange(0, 512)
    if blk == nb - 1:
        tl.store(sel_ptr + r * 512 + i512, -1, mask=i512 >= base + tl.sum(ch.to(tl.int32), 0))
    if blk == 0:
        tl.store(hc_ptr + r * 128 + tl.arange(0, 128), 0)
        tl.store(gc_ptr + r * 256 + tl.arange(0, 256), 0)
    if nb < 16:
        tl.store(hf_ptr + r * 32768 + (bits >> 16), 0, mask=bits >= 0)
        tl.store(gf_ptr + r * 65536 + (bits & 0xFFFF), 0, mask=(bits >= 0) & ((bits >> 16) == (T >> 16)))
    else:
        j = tl.arange(0, 1024)
        for o in range(blk * 1024, 32768, nb * 1024):
            f = o + j
            tl.store(hf_ptr + r * 32768 + f, 0, mask=tl.load(pr + 128 + (f >> 8)) > 0)
        if T >= 0:
            for o in range(blk * 1024, 65536, nb * 1024):
                f = o + j
                tl.store(gf_ptr + r * 65536 + f, 0, mask=tl.load(pr + 256 + (f >> 8)) > 0)


@triton.jit
def _refine_kernel(sb_ptr, p0_ptr, hc_ptr, hf_ptr, gc_ptr, gf_ptr, prm_ptr, sel_ptr, n, NG, BB: tl.constexpr,
                   ALL: tl.constexpr):
    """Histograms of the low 16 score bits of the groups in bin b1 (gc [rows, 256] of bits 8..15, gf [rows, 65536]
    of bits 0..15), atomically. With _scan_kernel's they pin the exact score bits of the 512th largest. ALL (one
    block per row): then also _count_kernel's and _compact_kernel's work."""
    gdc_wait()
    gdc_launch_dependents()
    r, done, g, bits = _rows(sb_ptr, p0_ptr, n, NG, BB)
    cut, b1, above = _bin16(hc_ptr, hf_ptr, r)
    if cut & (tl.program_id(0) * BB < done):
        at = (bits >> 16) == b1
        na = tl.sum(at.to(tl.int32), 0)
        if na > 16:
            _hist_add(gf_ptr + r * 65536, bits & 0xFFFF, at)
            h = tl.histogram((bits >> 8) & 255, 256, mask=at)
            tl.atomic_add(gc_ptr + r * 256 + tl.arange(0, 256), h, mask=h > 0, sem='relaxed')
        elif na > 0:  # (usual: few groups of the block in bin b1) plain atomics, at most 16 per address
            tl.atomic_add(gf_ptr + r * 65536 + (bits & 0xFFFF), 1, mask=at, sem='relaxed')
            tl.atomic_add(gc_ptr + r * 256 + ((bits >> 8) & 255), 1, mask=at, sem='relaxed')
    if ALL:
        tl.debug_barrier()
        if tl.atomic_add(prm_ptr + r * 512 + 3, 0, sem='acq_rel') >= 0:  # (a fence: the adds above, the reads below)
            T, need = _thresh(hc_ptr, hf_ptr, gc_ptr, gf_ptr, r)
            _emit(sel_ptr, hc_ptr, hf_ptr, gc_ptr, gf_ptr, prm_ptr + r * 512, r, g, bits, T, need, 0, 0, 0, 1)


@triton.jit
def _count_kernel(sb_ptr, p0_ptr, hc_ptr, hf_ptr, gc_ptr, gf_ptr, pc_ptr, prm_ptr, n, NG, BB: tl.constexpr):
    """Every program finds the row's T and need (_thresh) and stores its block's counts of groups above T and at T
    (pc [rows, 1024] int64: above << 32 | at); program 0 stores T, need and copies of the coarse histograms hc, gc
    for _compact_kernel (prm [rows, 512]: T, need, -, -, hc at 128, gc at 256)."""
    gdc_wait()
    gdc_launch_dependents()
    r, done, g, bits = _rows(sb_ptr, p0_ptr, n, NG, BB)
    T, need = _thresh(hc_ptr, hf_ptr, gc_ptr, gf_ptr, r)
    up = tl.sum((bits > T).to(tl.int64), 0)
    at = tl.sum((bits == T).to(tl.int64), 0)
    tl.store(pc_ptr + r * 1024 + tl.program_id(0), (up << 32) | at)
    if tl.program_id(0) == 0:
        tl.store(prm_ptr + r * 512, T)
        tl.store(prm_ptr + r * 512 + 1, need)
        tl.store(prm_ptr + r * 512 + 128 + tl.arange(0, 128), tl.load(hc_ptr + r * 128 + tl.arange(0, 128)))
        tl.store(prm_ptr + r * 512 + 256 + tl.arange(0, 256), tl.load(gc_ptr + r * 256 + tl.arange(0, 256)))


@triton.jit
def _compact_kernel(sb_ptr, p0_ptr, hc_ptr, hf_ptr, gc_ptr, gf_ptr, pc_ptr, prm_ptr, sel_ptr, n, NG,
                    BB: tl.constexpr):
    """The row's picks in group order (_emit): each block's offset is the earlier blocks' picks (from pc)."""
    gdc_wait()
    gdc_launch_dependents()
    r, done, g, bits = _rows(sb_ptr, p0_ptr, n, NG, BB)
    blk, nb = tl.program_id(0), tl.num_programs(0)
    T = tl.load(prm_ptr + r * 512)
    need = tl.load(prm_ptr + r * 512 + 1)
    j = tl.arange(0, 1024)
    pc = tl.load(pc_ptr + r * 1024 + j, mask=j < blk, other=0)
    tp = tl.sum((pc & 0xFFFFFFFF).to(tl.int32), 0)  # ties in earlier blocks
    base = tl.sum((pc >> 32).to(tl.int32), 0) + tl.minimum(tp, need)
    _emit(sel_ptr, hc_ptr, hf_ptr, gc_ptr, gf_ptr, prm_ptr + r * 512, r, g, bits, T, need, tp, base, blk, nb)


_SCRATCH = {}
_OLD = []  # outgrown scratch: graphs captured with it still use it
BB = 1024


def _scratch(dev, rows):
    """Per-row histograms (zeroed, kept zero between calls by _compact_kernel; select calls run in stream order: one
    scratch for all layers and graphs) and the block counts / thresholds (written before read)."""
    s = _SCRATCH.get(dev)
    if s is None or s[0].shape[0] < rows:
        assert not torch.cuda.is_current_stream_capturing(), 'select: grow the scratch outside graph capture'
        R = max(rows, 32)
        _OLD.append(s)
        z = lambda *a: torch.zeros(R, *a, dtype=torch.int32, device=dev)  # noqa: E731
        s = _SCRATCH[dev] = (z(128), z(32768), z(256), z(65536), torch.empty(R, 1024, dtype=torch.int64, device=dev),
                             z(512))
    return s


def select(iq, cos, sin, W, pool, layer, tbl, P0, n, ng=None, trow=None):
    """Decode / verify (n <= 16): score kernel + histograms, then refine / count / compact; == select_ref bit for
    bit. Every launch is parallel over the row's blocks: the cost doesn't depend on the score distribution."""
    if n > 16:
        if len(P0) != 1 or ng is None or ng <= TOPK:
            return select_ref(iq, cos, sin, W, pool, layer, tbl, P0, n, ng, trow)
        sel = select_prefill(iq, cos, sin, W, pool, layer, tbl, P0, n, ng, trow)
        if SEL_CHECK:
            _nsel[0] += 1
            if _nsel[0] % SEL_CHECK == 0:  # (a mismatch serves the reference)
                want = select_ref(iq, cos, sin, W, pool, layer, tbl, P0, n, ng, trow)
                bad = int((sel != want).any(1).sum())
                print(f'sel check: layer {layer} P0 {int(P0[0])} rows {n} groups {ng}: {bad} rows differ', flush=True)
                sel = want if bad else sel
                if PROF:
                    prof_mark('sel_check')
        return sel
    B = len(P0)
    dev = iq.device
    NG = int((P0.max() + n) // 4) if ng is None else ng
    assert NG <= 1024 * BB
    rows = B * n
    sel = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)
    if NG == 0:
        return sel.fill_(-1)
    hc, hf, gc, gf, pc, prm = _scratch(dev, rows)
    sb = torch.empty(rows, NG, dtype=torch.int32, device=dev)
    NV = triton.next_power_of_2(n)
    # long scans: 256 histogrammed scores per program (fewer runs -> fewer atomics, same sort size); short ones keep
    # more programs
    BG = max(64, 256 // NV) if NG >= 65536 else 64
    _scan_kernel[(triton.cdiv(NG, BG), B)](
        iq, iq.stride(0), cos.contiguous(), sin.contiguous(), W['iq_norm'], pool['ik'], pool.get('iks', pool['ik']),
        layer, tbl, tbl.stride(0), _trow(trow, P0), P0, sb, hc, hf, n, NG, NR=max(4, NV), NV=NV, BG=BG,
        IKB=FMT['IKB'], num_warps=8, launch_pdl=PDL)
    grid = (triton.cdiv(NG, BB), rows)
    _refine_kernel[grid](sb, P0, hc, hf, gc, gf, prm, sel, n, NG, BB=BB, ALL=NG <= BB, num_warps=8, launch_pdl=PDL)
    if NG <= BB:
        return sel
    _count_kernel[grid](sb, P0, hc, hf, gc, gf, pc, prm, n, NG, BB=BB, num_warps=8, launch_pdl=PDL)
    _compact_kernel[grid](sb, P0, hc, hf, gc, gf, pc, prm, sel, n, NG, BB=BB, num_warps=8, launch_pdl=PDL)
    return sel


@triton.jit(do_not_specialize=['q0', 'm', 'NJ', 'KS', 'C', 'SEG'])  # (no recompiles as the shapes move)
def _pscore_kernel(iq_ptr, si, cos_ptr, sin_ptr, qw_ptr, ikp_ptr, iks_ptr, layer, tbl_ptr, tw, trow_ptr, p0_ptr,
                   lb_ptr, out_ptr, cnt_ptr, act_ptr, q0, m, NJ, KS, C, SEG,
                   BQ: tl.constexpr, BG: tl.constexpr, IKB: tl.constexpr, SAMPLE: tl.constexpr, ONE: tl.constexpr):
    """select_prefill's scoring pass, program (SEG group indices j, BQ rows) over rows q0..q0+m of one sequence: the
    scores of _score_kernel (same ops, same order: bit-identical), never stored whole. SAMPLE: out [m, NJ] int32 =
    the score bits of groups j * KS (-1: not finished). Else (KS = 1): appends each finished group's int64 sort key
    (_score_kernel's) >= lb[row] to out [m, C] (unordered; cnt [m] counts every append, those past C aren't stored);
    rows with act[row] == 0 are skipped. ONE: the 4 heads in one MMA (q row r = head r // BQ of row r % BQ), their
    ReLUs summed in the same order (as _scan_kernel; the MMA's sum per element doesn't depend on the tile)."""
    i = tl.program_id(1) * BQ + tl.arange(0, BQ)  # row of the wave
    im = i < m
    t = q0 + tl.minimum(i, m - 1)  # row of the chunk (B = 1)
    gdc_wait()
    done = tl.where(im, (tl.load(p0_ptr) + t + 1) // 4, 0)
    if SAMPLE:
        hi = NJ
        lb = tl.zeros([BQ], tl.int64)
    else:
        done = tl.where(tl.load(act_ptr + i, mask=im, other=0) != 0, done, 0)
        lb = tl.load(lb_ptr + i, mask=im, other=0)
        hi = tl.minimum(tl.max(done, 0), NJ)  # (KS = 1) groups past every active row's finished ones: skipped
    j0 = tl.program_id(0) * SEG
    if j0 < hi:
        lim = tl.max(done, 0)
        tb = tbl_ptr + tl.load(trow_ptr) * tw
        d = tl.arange(0, _ID)
        if ONE:
            r4 = tl.arange(0, 4 * BQ)
            t4 = q0 + tl.minimum(tl.program_id(1) * BQ + r4 % BQ, m - 1)
            q4 = to_bf16(_norm_rope(iq_ptr, qw_ptr, cos_ptr, sin_ptr, t4 * si + (r4 // BQ) * _ID, t4, _ID))
        else:
            qa = to_bf16(_norm_rope(iq_ptr, qw_ptr, cos_ptr, sin_ptr, t * si, t, _ID))
            qb = to_bf16(_norm_rope(iq_ptr, qw_ptr, cos_ptr, sin_ptr, t * si + _ID, t, _ID))
            qc = to_bf16(_norm_rope(iq_ptr, qw_ptr, cos_ptr, sin_ptr, t * si + 2 * _ID, t, _ID))
            qd = to_bf16(_norm_rope(iq_ptr, qw_ptr, cos_ptr, sin_ptr, t * si + 3 * _ID, t, _ID))
        for jj in range(j0, tl.minimum(j0 + SEG, hi), BG):
            j = jj + tl.arange(0, BG)
            g = j * KS
            gm = (j < hi) & (g < lim)
            grow = tl.load(tb + g // 64, mask=gm, other=0) * 64 + g % 64
            k = tl.load(ikp_ptr + grow[None, :] * _IK_G + layer * _ID + d[:, None], mask=gm[None, :],
                        other=0.).to(tl.bfloat16)
            if ONE:
                x = tl.maximum(_qk(q4, k), 0.)  # [head, row, group]
                x = tl.reshape(tl.permute(tl.reshape(x, [2, 2, BQ, BG]), (2, 3, 0, 1)), [BQ, BG, 2, 2])
                e, o = tl.split(x)  # heads 0, 2 | 1, 3
                h0, h2 = tl.split(e)
                h1, h3 = tl.split(o)
                acc = h0 + h1 + h2 + h3
            else:
                acc = tl.zeros([BQ, BG], tl.float32)
                acc += tl.maximum(_qk(qa, k), 0.)
                acc += tl.maximum(_qk(qb, k), 0.)
                acc += tl.maximum(_qk(qc, k), 0.)
                acc += tl.maximum(_qk(qd, k), 0.)
            if IKB:
                score = acc * 0.08838834764831845
            else:
                score = acc * (tl.load(iks_ptr + grow * 10 + layer, mask=gm, other=0.) * 0.08838834764831845)[None, :]
            bits = score.to(tl.int32, bitcast=True)
            fin = g[None, :] < done[:, None]
            if SAMPLE:
                tl.store(out_ptr + i[:, None].to(tl.int64) * NJ + j[None, :], tl.where(fin, bits, -1),
                         mask=im[:, None] & (j < NJ)[None, :])
            else:
                key = (bits.to(tl.int64) << 20) | (1048575 - g)[None, :]
                ok = fin & (key >= lb[:, None])  # (lb >= 0: drops -0.0, as select_ref's val >= 0)
                c = tl.sum(ok.to(tl.int32), 1)
                base = tl.atomic_add(cnt_ptr + i, c, mask=c > 0, sem='relaxed')
                pos = base[:, None] + tl.cumsum(ok.to(tl.int32), 1) - 1
                tl.store(out_ptr + i[:, None].to(tl.int64) * C + pos, key, mask=ok & (pos < C))


@triton.jit
def _kth_level(xp, nv, prefix, above, T, go, LV: tl.constexpr, BITS: tl.constexpr, BT: tl.constexpr):
    """One digit (11 bits, high to low) of _kth's radix select."""
    SH: tl.constexpr = BITS - 11 * (LV + 1) if BITS - 11 * (LV + 1) > 0 else 0
    WD: tl.constexpr = BITS - 11 * LV - SH
    if go:
        ar = tl.arange(0, BT)
        h = tl.zeros([2048], tl.int32)
        for t0 in range(0, nv, BT):
            x = tl.load(xp + t0 + ar, mask=t0 + ar < nv, other=-1).to(tl.int64)
            ok = (x >= 0) & ((x >> (SH + WD)) == prefix)
            h += tl.histogram(((x >> SH) & ((1 << WD) - 1)).to(tl.int32), 2048, mask=ok)
        b, ab = _suffix(h, above, 512)
        b = tl.maximum(b, 0)
        np_ = (prefix << WD) | b.to(tl.int64)
        if LV == 0:
            small = tl.sum(h, 0) <= 512
        else:
            small = tl.sum(h, 0) < 0
        stop = small | (ab + tl.sum(tl.where(tl.arange(0, 2048) == b, h, 0), 0) == 512)
        if SH == 0:  # (the last digit fixes T)
            stop = b >= 0
        T = tl.where(small, 0, tl.where(stop, np_ << SH, T))
        prefix, above, go = np_, ab, ~stop
    return prefix, above, T, go


@triton.jit
def _kth(xp, nv, BITS: tl.constexpr, BT: tl.constexpr):
    """The 512th largest of the valid values in xp[0:nv] (int32 / int64, valid = 0 .. 2^BITS - 1, negative = not):
    radix select over 11-bit digits, high to low, stopping once the digits so far fix the 512 largest (then the
    smallest value with that prefix); 0 when <= 512 are valid. Values >= the result: the 512 largest (more on ties)."""
    prefix = tl.full([], 0, tl.int64)
    above = tl.full([], 0, tl.int32)
    T = tl.full([], 0, tl.int64)
    go = nv > 0
    for lv in tl.static_range((BITS + 10) // 11):
        prefix, above, T, go = _kth_level(xp, nv, prefix, above, T, go, lv, BITS, BT)
    return T


@triton.jit(do_not_specialize=['N', 'C', 'q0'])
def _ptop_kernel(x_ptr, N, cnt_ptr, C, lb_ptr, act_ptr, sel_ptr, q0,
                 BITS: tl.constexpr, MODE: tl.constexpr, BT: tl.constexpr):
    """select_prefill's selections, one program per row r of x [m, N]. MODE 0: lb[r] = (the 512th largest sample score
    bits) << 20: >= 512 groups score at least that, so no group below it is picked. MODE 1, rows whose candidates
    overflowed (cnt > C): lb[r] = the 512th largest of the C kept keys (a tighter bound, the same argument), act[r] = 1,
    cnt[r] = 0 (to redo); act[r] = 0 for the others. MODE 2: sel[q0 + r] = the ascending group ids of the 512 largest
    candidate keys (all when fewer), -1 padded."""
    r = tl.program_id(0)
    gdc_wait()
    xp = x_ptr + r.to(tl.int64) * N
    if MODE == 0:
        T = _kth(xp, N, BITS, BT)
        tl.store(lb_ptr + r, T << 20)
    elif MODE == 1:
        c = tl.load(cnt_ptr + r)
        tl.store(act_ptr + r, (c > C).to(tl.int32))
        if c > C:
            tl.store(lb_ptr + r, _kth(xp, C, BITS, BT))
            tl.store(cnt_ptr + r, 0)
    else:
        nv = tl.minimum(tl.load(cnt_ptr + r), C)
        T = _kth(xp, nv, BITS, BT)
        ar = tl.arange(0, BT)
        sp = sel_ptr + (q0 + r).to(tl.int64) * 512
        base = tl.full([], 0, tl.int32)
        for t0 in range(0, nv, BT):
            x = tl.load(xp + t0 + ar, mask=t0 + ar < nv, other=-1)
            ch = (x >= T) & (x >= 0)
            pos = base + tl.cumsum(ch.to(tl.int32), 0) - 1
            tl.store(sp + pos, (1048575 - (x & 1048575)).to(tl.int32), mask=ch & (pos < 512))
            base += tl.sum(ch.to(tl.int32), 0)
        tl.debug_barrier()
        i = tl.arange(0, 512)
        v = tl.sort(tl.load(sp + i, mask=i < base, other=2147483647))
        tl.store(sp + i, tl.where(i < base, v, -1))


PCAP = 16384  # candidate keys kept per row by select_prefill (more: a retry with a tighter bound)
PS = dict(BQ=16, BG=128, SEG=2048, NW=4, ONE=1)  # select_prefill's scoring tiles (rows, groups per MMA, groups per
#                                                program, warps, all 4 heads in one MMA)
SEL_CHECK = int(os.environ.get('QW_SEL_CHECK', 0))  # N > 0: every Nth prefill select is compared with select_ref
_nsel = [0]


def select_prefill(iq, cos, sin, W, pool, layer, tbl, P0, n, ng, trow=None):
    """Prefill selection (B = 1, ng > 512 groups), == select_ref bit for bit, without its [rows, ng] int64 keys or
    torch.topk: per wave of rows, (1) the scores of every KS-th group give each row a lower bound lb (the 512th
    largest of them: at least 512 groups score that much, so a group below can't be picked), (2) one scoring pass
    over all groups keeps the keys >= lb (~512 * KS per row, cap PCAP; an overflowing row is redone with the bound the
    kept keys give), (3) a radix select picks the 512 largest keys of each row. One host sync per wave (overflow
    check)."""
    dev = iq.device
    NG = ng
    sel = torch.empty((n, TOPK), dtype=torch.int32, device=dev)
    KS = min(12, max(2, NG // 4096))
    S = triton.cdiv(NG, KS) if NG > PCAP else 0  # no sample needed when every group fits the candidates
    m = max(16, min(n, WAVE_BYTES // (8 * PCAP + 4 * S)) // 16 * 16)
    rows = min(m, n)
    keys = torch.empty(rows, PCAP, dtype=torch.int64, device=dev)
    samp = torch.empty(rows, S, dtype=torch.int32, device=dev) if S else keys
    cnt = torch.empty(rows, dtype=torch.int32, device=dev)
    lb = torch.zeros(rows, dtype=torch.int64, device=dev)
    act = torch.empty(rows, dtype=torch.int32, device=dev)
    BQ, BG, SEG, NW, ONE = PS['BQ'], PS['BG'], PS['SEG'], PS['NW'], PS['ONE']
    common = (iq, iq.stride(0), cos.contiguous(), sin.contiguous(), W['iq_norm'], pool['ik'],
              pool.get('iks', pool['ik']), layer, tbl, tbl.stride(0), _trow(trow, P0), P0, lb)
    for q0 in range(0, n, m):
        mm = min(m, n - q0)
        if S:
            _pscore_kernel[(triton.cdiv(S, SEG), triton.cdiv(mm, BQ))](
                *common, samp, cnt, act, q0, mm, S, KS, 0, SEG, BQ=BQ, BG=BG, IKB=FMT['IKB'], SAMPLE=True, ONE=ONE,
                num_warps=NW)
            _ptop_kernel[(mm,)](samp, S, cnt, PCAP, lb, act, sel, q0, BITS=31, MODE=0, BT=1024, num_warps=8)
            if PROF:
                prof_mark('sel_sample')
        cnt.zero_()
        act.fill_(1)
        for tries in range(8):
            _pscore_kernel[(triton.cdiv(NG, SEG), triton.cdiv(mm, BQ))](
                *common, keys, cnt, act, q0, mm, NG, 1, PCAP, SEG, BQ=BQ, BG=BG, IKB=FMT['IKB'], SAMPLE=False,
                ONE=ONE, num_warps=NW)
            _ptop_kernel[(mm,)](keys, PCAP, cnt, PCAP, lb, act, sel, q0, BITS=51, MODE=1, BT=1024, num_warps=8)
            if PROF:
                prof_mark('sel_cand')
            if not bool(act[:mm].any()):  # (host sync)
                break
            print(f'select_prefill: {int(act[:mm].sum())} of {mm} rows overflowed {PCAP} candidates (layer {layer}, '
                  f'{NG} groups), retry {tries + 1}', flush=True)
        else:  # (never seen; bounded anyway)
            return select_ref(iq, cos, sin, W, pool, layer, tbl, P0, n, ng, trow)
        _ptop_kernel[(mm,)](keys, PCAP, cnt, PCAP, lb, act, sel, q0, BITS=51, MODE=2, BT=1024, num_warps=8)
        if PROF:
            prof_mark('sel_final')
    return sel


def select_ref(iq, cos, sin, W, pool, layer, tbl, P0, n, ng=None, trow=None):
    """The int64-key path (prefill waves; the reference of select's fused path)."""
    B = len(P0)
    dev = iq.device
    NG = int((P0.max() + n) // 4) if ng is None else ng  # ng: a fixed group count (decode graphs: no host read)
    sel = torch.full((B * n, TOPK), -1, dtype=torch.int32, device=dev)
    if NG == 0:
        return sel
    wave = max(16, min(n, WAVE_BYTES // (8 * NG * B)) // 16 * 16)
    BQ, BG = 16, 64
    for q0 in range(0, n, wave):
        m = min(wave, n - q0)
        keys = torch.empty(B, m, NG, dtype=torch.int64, device=dev)
        _score_kernel[(triton.cdiv(NG, BG), triton.cdiv(m, BQ), B)](
            iq, iq.stride(0), cos.contiguous(), sin.contiguous(), W['iq_norm'], pool['ik'],
            pool.get('iks', pool['ik']), layer, tbl, tbl.stride(0), _trow(trow, P0), P0, keys, keys.stride(0), n, NG,
            q0, BQ=BQ, BG=BG,
            IKB=FMT['IKB'], num_warps=4, launch_pdl=PDL)
        val, idx = keys.topk(min(TOPK, NG), -1)
        idx = torch.where(val >= 0, idx, 1 << 30).sort(-1).values  # ascending group order; invalid ones last
        part = torch.where(idx < (1 << 30), idx, -1).int()
        sel.view(B, n, TOPK)[:, q0:q0 + m, :part.shape[-1]] = part
    return sel


@triton.jit
def _tile(ptr, sptr, tok, valid, layer, j, F: tl.constexpr, GS: tl.constexpr):
    """Dequantized K or V (page tensor ptr, scales sptr, format F / GS as _store) of kv head j for token pool rows
    tok [64] -> bf16 [64, 256] (exact)."""
    if F == 0:
        c = tl.load(ptr + tok[:, None] * 2560 + layer * 256 + j * 128 + tl.arange(0, 128)[None, :],
                    mask=valid[:, None], other=0).to(tl.int32)
        lo = ((c & 15) ^ 8) - 8
        hi = ((c >> 4) ^ 8) - 8
        s = tl.load(sptr + tok[:, None] * (20 * 256 // GS) + (layer * 2 + j) * (256 // GS) +
                    tl.arange(0, 256 // GS)[None, :], mask=valid[:, None], other=0.).to(tl.float32)
        s = tl.reshape(tl.broadcast_to(s[:, :, None], [64, 256 // GS, GS]), [64, 256])
        return (tl.interleave(lo, hi).to(tl.float32) * s).to(tl.bfloat16)
    else:
        c = tl.load(ptr + tok[:, None] * 5120 + layer * 512 + j * 256 + tl.arange(0, 256)[None, :],
                    mask=valid[:, None], other=0.)
        s = tl.load(sptr + tok * 20 + layer * 2 + j, mask=valid, other=0.)  # a power of two: exact in bf16
        if _I:  # (the interpreter has no bf16 arithmetic)
            return to_bf16(c.to(tl.float32) * s[:, None])
        return c.to(tl.bfloat16) * s.to(tl.bfloat16)[:, None]  # (via fp32 it spills)


@triton.jit
def _block(q, acc, m_i, l_i, kp, ks, vp, vs, tok, ok, layer, j, KF: tl.constexpr, VF: tl.constexpr,
           GS: tl.constexpr):
    """One 64-token block of online softmax. ok [M, 64]: which (row, token) pairs are visible."""
    k = _tile(kp, ks, tok, tl.max(ok.to(tl.int32), 0) > 0, layer, j, KF, GS)
    s = mma(q, tl.trans(k), tl.zeros([q.shape[0], 64], tl.float32)) * 0.0625  # 256 ** -0.5
    s = tl.where(ok, s, -float('inf'))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_safe = tl.where(m_new == -float('inf'), 0., m_new)
    alpha = tl.exp(m_i - m_safe)
    p = tl.exp(s - m_safe[:, None])
    v = _tile(vp, vs, tok, tl.max(ok.to(tl.int32), 0) > 0, layer, j, VF, GS)
    acc = mma(to_bf16(p), v, acc * alpha[:, None])
    return acc, m_new, l_i * alpha + tl.sum(p, 1)


@triton.jit
def _attn_kernel(qg_ptr, qn_ptr, cos_ptr, sin_ptr, qw_ptr, kp, ks, vp, vs, layer, tbl_ptr, tw, trow_ptr, p0_ptr,
                 sel_ptr, o_ptr,
                 po_ptr, pm_ptr, n, NQB, SQ: tl.constexpr, DENSE: tl.constexpr, BQ: tl.constexpr, M: tl.constexpr,
                 NS: tl.constexpr, KF: tl.constexpr, VF: tl.constexpr, GS: tl.constexpr, RK: tl.constexpr,
                 RV: tl.constexpr):
    """Program = (BQ queries of one sequence, kv head j, split). Rows r of the q tile: query r // 8, head 8j + r % 8."""
    qb, j, sp = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b = qb // NQB
    t0 = (qb % NQB) * BQ
    r = tl.arange(0, M)
    qi = r // 8
    rm = (qi < BQ) & (t0 + qi < n)
    trow = b * n + tl.minimum(t0 + qi, n - 1)
    gdc_wait()
    tb = tbl_ptr + tl.load(trow_ptr + b) * tw
    P0 = tl.load(p0_ptr + b)
    pos = P0 + tl.minimum(t0 + qi, n - 1)
    # q: rows of 256 dims inside the q_proj row ([16 heads x 512], row stride SQ, a multiple of 512): hrow is the
    # query's index in 256-blocks, hrow + 1 its gate's
    hrow = (trow * (SQ // 512) + 8 * j + r % 8) * 2
    if RK:  # K is stored rotated: q.k = (Hq).(Hk), Hq from attention() (normed, roped; in here it spills)
        q = tl.load(qn_ptr + (trow * 16 + 8 * j + r % 8)[:, None] * 256 + tl.arange(0, 256)[None, :])
    else:
        q = to_bf16(_norm_rope(qg_ptr, qw_ptr, cos_ptr, sin_ptr, hrow * 256, trow, 256))
    acc = tl.zeros([M, 256], tl.float32)
    m_i = tl.full([M], -float('inf'), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    i64 = tl.arange(0, 64)
    if DENSE:
        hi = tl.max(tl.where(rm, pos, 0), 0) + 1
        for k0 in range(0, hi, 64):
            p = k0 + i64
            tok = tl.load(tb + p // 256, mask=p < hi, other=0) * 256 + p % 256
            ok = (p[None, :] <= pos[:, None]) & rm[:, None]
            acc, m_i, l_i = _block(q, acc, m_i, l_i, kp, ks, vp, vs, tok, ok, layer, j, KF, VF, GS)
    else:
        qpos = P0 + t0  # BQ == 1: one query (rows 8..15 are padding)
        done = (qpos + 1) // 4
        full = done <= 512
        per = tl.cdiv(33, NS)
        for blk in range(sp * per, tl.minimum(sp * per + per, 33)):
            if blk < 32:
                gi = blk * 16 + i64 // 4
                if full:
                    g = tl.where(gi < done, gi, -1)
                else:
                    g = tl.load(sel_ptr + (b * n + t0).to(tl.int64) * 512 + gi)
                p = 4 * g + i64 % 4
                valid = g >= 0
            else:  # the unfinished tail group, up to and including the query
                p = 4 * done + i64
                valid = (i64 < 4) & (p <= qpos)
            pc = tl.maximum(p, 0)
            tok = tl.load(tb + pc // 256, mask=valid, other=0) * 256 + pc % 256
            ok = valid[None, :] & rm[:, None]
            acc, m_i, l_i = _block(q, acc, m_i, l_i, kp, ks, vp, vs, tok, ok, layer, j, KF, VF, GS)
    gdc_launch_dependents()
    d = tl.arange(0, 256)
    if RV:  # V is stored rotated: un-rotate the (linear) accumulator
        acc = _fwht(acc, M, RV)
    if NS == 1:
        o = acc / l_i[:, None]
        gate = tl.load(qg_ptr + (hrow + 1)[:, None] * 256 + d[None, :], mask=rm[:, None], other=0.).to(tl.float32)
        tl.store(o_ptr + (trow * 16 + 8 * j + r % 8)[:, None] * 256 + d[None, :], to_bf16(o * sigmoid(gate)),
                 mask=rm[:, None])
    else:
        pr = ((trow * 16 + 8 * j + r % 8) * NS + sp)
        tl.store(po_ptr + pr[:, None].to(tl.int64) * 256 + d[None, :], acc, mask=rm[:, None])
        tl.store(pm_ptr + pr * 2, m_i, mask=rm)
        tl.store(pm_ptr + pr * 2 + 1, l_i, mask=rm)


@triton.jit
def _combine_kernel(qg_ptr, po_ptr, pm_ptr, o_ptr, SQ: tl.constexpr, NS: tl.constexpr):
    """Merge the NS split partials of one (row, head) and apply the sigmoid gate."""
    rh = tl.program_id(0)  # row * 16 + head
    s = tl.arange(0, NS)
    gdc_wait()
    gdc_launch_dependents()
    m = tl.load(pm_ptr + (rh * NS + s) * 2)
    l = tl.load(pm_ptr + (rh * NS + s) * 2 + 1)
    mx = tl.max(m, 0)
    w = tl.where(m == -float('inf'), 0., tl.exp(m - mx))
    d = tl.arange(0, 256)
    acc = tl.sum(tl.load(po_ptr + (rh * NS + s)[:, None].to(tl.int64) * 256 + d[None, :]) * w[:, None], 0)
    gate = tl.load(qg_ptr + (rh // 16) * SQ + (rh % 16) * 512 + 256 + d).to(tl.float32)
    tl.store(o_ptr + rh * 256 + d, to_bf16(acc / tl.sum(l * w, 0) * sigmoid(gate)))


AT = dict(NW=8, ST=None)  # prefill (n > 16) sparse attention: num_warps, num_stages (None: Triton's default)


def dense_bq(f):
    """Queries per dense tile: 8, or 4 with fp8 K / 8-dim scales (8 go over the shared memory or spill)."""
    return 4 if f['KF'] or f['GS'] == 8 else 8


def attention(qg, cos, sin, W, pool, layer, tbl, P0, n, sel=None, dense=False, splits=None, trow=None):
    B = len(P0)
    rows = B * n
    dev = qg.device
    cos, sin = cos.contiguous(), sin.contiguous()
    f = {k: FMT[k] for k in ('KF', 'VF', 'GS', 'RK', 'RV')}
    if f['RK'] and dense:  # (the dense rotated-K tile spills with a strided q row: 36 B at SQ 9216 on sm_120)
        qg = qg.contiguous()
    assert qg.stride(1) == 1 and qg.stride(0) % 512 == 0
    o = torch.empty(rows, NH * HD, dtype=torch.bfloat16, device=dev)
    BQ = dense_bq(FMT) if dense else 1
    NS = 1 if dense else (splits or (8 if rows < 64 else 1))
    nqb = triton.cdiv(n, BQ)
    po = torch.empty(rows * NH * NS, HD, device=dev) if NS > 1 else o
    pm = torch.empty(rows * NH * NS, 2, device=dev) if NS > 1 else o
    selp = sel if sel is not None else P0  # (unread)
    nw, st = (AT['NW'], AT['ST']) if n > 16 and not dense else (8, None)  # (prefill's sparse tiles: AT)
    qn = qg
    if f['RK']:
        q = ref.rms_norm(qg.unflatten(1, (NH, 2, HD))[:, :, 0].float(), W['q_norm'].float())
        qn = kvpool.hadamard(ref.apply_rope(q, cos, sin), f['RK']).bfloat16().contiguous()
    _attn_kernel[(B * nqb, NKV, NS)](qg, qn, cos, sin, W['q_norm'], pool['k'], pool['ks'], pool['v'], pool['vs'], layer,
                                     tbl, tbl.stride(0), _trow(trow, P0), P0, selp, o, po, pm, n, nqb,
                                     SQ=qg.stride(0), DENSE=dense,
                                     BQ=BQ, M=max(16, BQ * 8), NS=NS, **f, num_warps=nw, launch_pdl=PDL,
                                     **({} if st is None else dict(num_stages=st)))
    if NS > 1:
        _combine_kernel[(rows * NH,)](qg, po, pm, o, SQ=qg.stride(0), NS=NS, num_warps=4, launch_pdl=PDL)
    return o


VARIANTS = {'default': dict(KF=0, VF=0, GS=16, RK=0, RV=0, IKB=0), 'rot256': dict(KF=0, VF=0, GS=16, RK=256, RV=256, IKB=0),
            'rot16 gs8': dict(KF=0, VF=0, GS=8, RK=16, RV=16, IKB=0),
            'k fp8 v rot256 ik bf16': dict(KF=1, VF=0, GS=16, RK=0, RV=256, IKB=1),
            'fp8': dict(KF=1, VF=1, GS=16, RK=0, RV=0, IKB=0)}


def compile_cases():
    pool = dict(kp='*u8', ks='*fp8e4nv', vp='*u8', vs='*fp8e4nv', layer='i32', tbl_ptr='*i64', tw='i32',
                trow_ptr='*i32', p0_ptr='*i32')
    for vn, f in VARIANTS.items():
        tag = '' if vn == 'default' else f' [{vn}]'
        types = {}
        for n, F in (('k', f['KF']), ('v', f['VF'])):
            types[n + 'p'], types[n + 's'] = ('*fp8e4nv', '*fp32') if F else ('*u8', '*fp8e4nv')
        ik = '*bf16' if f['IKB'] else '*fp8e4nv'
        yield ('qsa.write' + tag, _write_kernel,
               dict(k_ptr='*bf16', v_ptr='*bf16', ik_ptr='*bf16', sx='i32', sik='i32', cos_ptr='*fp32', sin_ptr='*fp32',
                    kw_ptr='*bf16',
                    ikw_ptr='*bf16', kp_ptr=types['kp'], ks_ptr=types['ks'], vp_ptr=types['vp'], vs_ptr=types['vs'],
                    ikp_ptr=ik, iks_ptr='*fp32', layer='i32', tbl_ptr='*i64', tw='i32', trow_ptr='*i32', p0_ptr='*i32',
                    itail_ptr='*bf16', its='i64', irope_ptr='*fp32', irs='i64', slots_ptr='*i32', irn_ptr='*fp32',
                    n='i32'), dict(f, TAIL=True), 4)
        yield ('qsa.score' + tag, _score_kernel,
               dict(iq_ptr='*bf16', si='i32', cos_ptr='*fp32', sin_ptr='*fp32', qw_ptr='*bf16', ikp_ptr=ik,
                    iks_ptr='*fp32',
                    layer='i32', tbl_ptr='*i64', tw='i32', trow_ptr='*i32', p0_ptr='*i32', key_ptr='*i64', kb='i64',
                    n='i32', NG='i32',
                    q0='i32'), dict(BQ=16, BG=64, IKB=f['IKB']), 4)
        yield ('qsa.scan' + tag, _scan_kernel,
               dict(iq_ptr='*bf16', si='i32', cos_ptr='*fp32', sin_ptr='*fp32', qw_ptr='*bf16', ikp_ptr=ik,
                    iks_ptr='*fp32', layer='i32', tbl_ptr='*i64', tw='i32', trow_ptr='*i32', p0_ptr='*i32',
                    sb_ptr='*i32', hc_ptr='*i32', hf_ptr='*i32', n='i32', NG='i32'),
               dict(NR=4, NV=1, BG=64, IKB=f['IKB']), 8)
        if vn == 'default':
            for nr, nv, bg in ((4, 1, 256), (4, 2, 64), (4, 2, 128), (4, 4, 64), (8, 8, 64), (16, 16, 64)):  # n > 1: verify
                yield (f'qsa.scan NR={nr} NV={nv} BG={bg}', _scan_kernel,
                       dict(iq_ptr='*bf16', si='i32', cos_ptr='*fp32', sin_ptr='*fp32', qw_ptr='*bf16', ikp_ptr=ik,
                            iks_ptr='*fp32', layer='i32', tbl_ptr='*i64', tw='i32', trow_ptr='*i32', p0_ptr='*i32',
                            sb_ptr='*i32', hc_ptr='*i32', hf_ptr='*i32', n='i32', NG='i32'),
                       dict(NR=nr, NV=nv, BG=bg, IKB=0), 8)
            sp = dict(sb_ptr='*i32', p0_ptr='*i32', hc_ptr='*i32', hf_ptr='*i32', gc_ptr='*i32', gf_ptr='*i32', n='i32', NG='i32')
            for a in (0, 1):
                yield f'qsa.refine ALL={a}', _refine_kernel, dict(sp, prm_ptr='*i32', sel_ptr='*i32'), \
                    dict(BB=BB, ALL=a), 8
            for smp in (True, False):
                yield (f'qsa.pscore SAMPLE={smp}', _pscore_kernel,
                       dict(iq_ptr='*bf16', si='i32', cos_ptr='*fp32', sin_ptr='*fp32', qw_ptr='*bf16', ikp_ptr=ik,
                            iks_ptr='*fp32', layer='i32', tbl_ptr='*i64', tw='i32', trow_ptr='*i32', p0_ptr='*i32',
                            lb_ptr='*i64', out_ptr='*i32' if smp else '*i64', cnt_ptr='*i32', act_ptr='*i32',
                            q0='i32', m='i32', NJ='i32', KS='i32', C='i32', SEG='i32'),
                       dict(BQ=PS['BQ'], BG=PS['BG'], IKB=0, SAMPLE=smp, ONE=PS['ONE']), PS['NW'])
            for mode in (0, 1, 2):
                yield (f'qsa.ptop MODE={mode}', _ptop_kernel,
                       dict(x_ptr='*i32' if mode == 0 else '*i64', N='i32', cnt_ptr='*i32', C='i32', lb_ptr='*i64',
                            act_ptr='*i32', sel_ptr='*i32', q0='i32'),
                       dict(BITS=31 if mode == 0 else 51, MODE=mode, BT=1024), 8)
            yield 'qsa.count', _count_kernel, dict(sp, pc_ptr='*i64', prm_ptr='*i32'), dict(BB=BB), 8
            yield ('qsa.compact', _compact_kernel, dict(sp, pc_ptr='*i64', prm_ptr='*i32', sel_ptr='*i32'),
                   dict(BB=BB), 8)
        at = dict(pool, **types, qg_ptr='*bf16', qn_ptr='*bf16', cos_ptr='*fp32', sin_ptr='*fp32', qw_ptr='*bf16', sel_ptr='*i32',
                  o_ptr='*bf16', po_ptr='*fp32', pm_ptr='*fp32', n='i32', NQB='i32')
        fa = {k: f[k] for k in ('KF', 'VF', 'GS', 'RK', 'RV')}
        bq = dense_bq(f)
        yield ('qsa.attn dense' + tag, _attn_kernel, at,
               dict(SQ=8192 if f['RK'] else 9216, DENSE=True, BQ=bq, M=8 * bq, NS=1, **fa), 8)
        yield 'qsa.attn sparse' + tag, _attn_kernel, at, dict(SQ=9216, DENSE=False, BQ=1, M=16, NS=1, **fa), 8
        yield 'qsa.attn sparse split' + tag, _attn_kernel, at, dict(SQ=9216, DENSE=False, BQ=1, M=16, NS=8, **fa), 8
    yield ('qsa.tail', _tail_kernel, dict(it_ptr='*bf16', its='i64', ir_ptr='*fp32', irs='i64', slots_ptr='*i32',
                                          ik_ptr='*bf16', sib='i64', sit='i64', cos_ptr='*fp32', sin_ptr='*fp32',
                                          p0_ptr='*i32', cnt_ptr='*i32', n='i32'), dict(HAS_CNT=True), 1)
    yield 'qsa.combine', _combine_kernel, dict(qg_ptr='*bf16', po_ptr='*fp32', pm_ptr='*fp32', o_ptr='*bf16'), \
        dict(SQ=9216, NS=8), 4
