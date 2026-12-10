"""DFlash2 drafter for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2): plain torch, the reference for a later kernel.

The math restates SGLang's DFlash2 draft model and its speculative worker (https://github.com/sgl-project/sglang at
c19e9c7d, the commit the checkpoint was converted for: python/sglang/srt/models/dflash.py `DFlashGroupedConv`,
`DFlashDecoderLayer`, `DFlashDraftModel`, `CandidateSelector`, `DFlash2DraftModel`; speculative/dflash_worker_v2.py
block input and `_SelectorDraftSampler`; Apache-2.0, Copyright the SGLang Team), checked against it in
tests/test_dflash2.py. inkgine's port for another target (same authors) was the starting point.

One round, anchor x0 at sequence position p (the token the target just emitted; its own taps are not in the context):
    context row t < p:  c_t = RMSNorm(fc([tap_19 | tap_23 | tap_27 | tap_31 | tap_35]_t); hidden_norm)     [2048]
                        per layer: K_t = rope(k_norm(c_t Wk), t), V_t = c_t Wv   (no input norm, no conv)
    block:              X = embed([x0, MASK x 7]) at positions p .. p+7 (the target's raw embedding rows)
    5 layers:           a = conv_in(input_norm(X));  attention over the context rows t with q_pos - t < 2048 and
                        the block rows up to itself (causal; 16 q heads, 2 KV heads, head_dim 128, NeoX RoPE 1e7);
                        X += conv_out(attn Wo);  a = conv_in(post_norm(X));  X += conv_out(SwiGLU(a))
    h = RMSNorm(X; norm), rows 1..7 propose positions p+1 .. p+7
    selector:           per row j: the target lm_head's top-16 (ids, raw logits u_j), g_j = h_j P^T [256];
                        S_j[a, c] = u_j[c] + <A[pred_a] * g_j, B[cand_c]>, pred = x0 for row 1, row j-1's candidates
                        after; walk: i_1 from S_1[0], i_j from S_j[i_{j-1}] (argmax, or softmax(S / T) draws)
    draft d_j = cand_j[i_j]; q_j = softmax(S_j[i_{j-1}] / T) on cand_j is the exact law d_j was drawn from (one-hot
    when greedy), so speculative sampling with it is exact (spec.accept).
The conv (kernel 2, groups of 16 channels) runs along the 8 block rows only: out_i = c_i0 * y_i + c_i1 * y_{i-1}
(i >= 1), c_ij[ch] = base[side, j, ch] + delta_i[side, j, ch // 16], delta = a @ kernel_projection^T from the
sublayer's normed input a (side 0 convolves that input, side 1 the sublayer output). RMSNorms are x * w (not 1 + w).

Taps (ARCHITECTURE §8's open question): tap i is the 2048-wide attention input of target layer TAP_LAYERS[i] + 1, i.e.
the hyper-connection read ref.hc_mix(layer L+1 attn_hyper_connection, x) of the 4 x 2048 residual x after layer L, for
L = 19, 23, 27, 31, 35 (input rows of layers 20, 24, 28, 32, 36). Where: SGLang captures DFlash taps at the input of
layer id + 1 (models/qwen3_vl.py `set_dflash_layers_to_capture([val + 1 ...])`) through the layer boundary's
`capture_gathered` collector, documented as "a collector on the attention's compute-input rows"
(layers/layer_boundary/stage.py `prepare`); the Qwen4 layers of upstream SGLang don't pass it on (qwen4_exp.py), and
the model card names the fork that does (radixark/sglang-day0-qwen4 @ e5465283), which is not public. So it is settled
by measurement (spec_eval.py, teacher-forced first-draft acceptance on recorded taps): this read beats the stream
mean and every single stream (long code prompt: a1 0.43 vs 0.28 mean, 0.03-0.05 one stream; tool prompt 0.14 vs 0.10).
tap() gives the residual-only variants that lost (eval only).

    df = DFlash2(lm_head=W_lm, embed=W_emb)          # target's lm_head [V, 2048] (or a callable h -> logits) + embed
    st = df.state(); df.extend(st, taps)              # taps [n, 5 x 2048] of the prompt (any n, e.g. per chunk)
    d = df.draft(st, x0, k=7, temperature=t)          # Draft: ids, cand, q, conf
    ... target verifies [x0] + d.ids, n accepted ...
    df.extend(st, verify_taps[:n + 1])                # the anchor + accepted drafts only
"""
import os
import weakref
from types import SimpleNamespace

import torch
import torch.nn.functional as F

H, NQ, NKV, HD, NL, WIN, K, R, BLOCK = 2048, 16, 2, 128, 5, 2048, 16, 256, 8
THETA, MASK, EPS, GROUP = 1e7, 248077, 1e-6, 16
TAP_LAYERS = (19, 23, 27, 31, 35)
SPLIT = 8  # (WIN + BLOCK) % SPLIT == 0
LANES = 4  # draft_batch's most sequences per round (spec.BMAX); lane 0's ring is also draft()'s graph ring
# QW_DRAFT_VOCAB = N > 0 (CUDA graph rounds, with the target's FP8 head given as head8): score only ids < N plus up to
# XTRA tokens of the request's own text (DFlash2._sub_init); 0 = the full vocabulary. 98304: head 329 -> 146 us a round,
# teacher-forced acceptance unchanged on 2,128 code / prose anchors (65536: -1.6% code)
VOCAB, XTRA = int(os.environ.get('QW_DRAFT_VOCAB', '98304')), 1024  # (a 4.4k-token code prompt: 37 such tokens)
SPECIAL = 248044  # chat.FIRST_SPECIAL: ids from here on are special tokens (test_dflash2 checks)
TAP = 'mix'  # the next layer's attention read (module doc); tap() / spec_eval.taps_of name the alternatives
PATH = os.environ.get('QW_DFLASH2', os.path.expanduser('~/llm/models/Qwen4-35B-A3B-Dflash2'))


def tap(x, mode=TAP):
    """Residual-only tap variants (eval only; the drafter uses TAP = 'mix'): x [n, 4 x 2048] after a tap layer,
    stream-major -> 'mean' of the 4 hyper-connection streams, or 's0'..'s3' one stream."""
    x = x.unflatten(-1, (4, H))
    return x.mean(-2) if mode == 'mean' else x[..., int(mode[1]), :]


def rms(x, w):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.float()


def rope(x, pos):
    """NeoX (rotate-half) RoPE over all 128 dims, theta 1e7: x [..., heads, 128], pos [...] sequence positions."""
    return rot(x, *cos_sin(pos, x.device))


_INV = {}


def cos_sin(pos, dev):
    """rope's tables for positions pos [...] -> (cos, sin) [..., 1, 64], shared by every rot() at those positions."""
    f = pos.to(dev)[..., None, None].float() * _inv(dev)
    return f.cos(), f.sin()


def _inv(dev):
    dev = torch.device(dev)
    inv = _INV.get(dev)
    if inv is None:  # (kept per device once made outside a graph capture: 4 launches a call otherwise)
        inv = THETA ** (-torch.arange(0, HD, 2, dtype=torch.float32, device=dev) / HD)
        if dev.type != 'cuda' or not torch.cuda.is_current_stream_capturing():
            _INV[dev] = inv
    return inv


def rot(x, c, s):
    a, b = x.float()[..., :HD // 2], x.float()[..., HD // 2:]
    return torch.cat((a * c - b * s, b * c + a * s), -1)


# On the GPU the round's small elementwise chains (RMSNorm, + RoPE, the block conv, + residual) are one Triton kernel
# each: a round is ~600 tiny launches otherwise, which bound its time inside the CUDA graph. QW_DRAFT_FUSE=0: torch.
FUSE = os.environ.get('QW_DRAFT_FUSE', '1') != '0'
try:
    import triton
    import triton.language as tl
except ImportError:  # (CPU-only installs: the torch path)
    triton, FUSE = None, False

if triton is not None:
    from triton.language.extra.cuda import libdevice
    from kernels.common import PDL, gdc_launch_dependents, gdc_wait
    # every kernel here waits for the previous one before any load (PDL: the next launches early, ARCH §7 rule)

    @triton.jit
    def _norm_k(x_ptr, w_ptr, c_ptr, s_ptr, y_ptr, y2_ptr, sr, so, si, O, I, D: tl.constexpr, WPER: tl.constexpr,
                ROPE: tl.constexpr, EPS: tl.constexpr, Y2: tl.constexpr):
        """Row r, head h = (o, i) of x [R, O, I, D]: rms * w[o] (or w), then NeoX RoPE with row r's tables (Y2: also
        a copy in y2's dtype)."""
        gdc_wait()
        gdc_launch_dependents()
        r, h = tl.program_id(0), tl.program_id(1)
        o, i = h // I, h % I
        j = tl.arange(0, D // 2)
        xp = x_ptr + r * sr + o * so + i * si
        a = tl.load(xp + j).to(tl.float32)
        b = tl.load(xp + D // 2 + j).to(tl.float32)
        inv = tl.rsqrt((tl.sum(a * a, 0) + tl.sum(b * b, 0)) / D + EPS)
        wp = w_ptr + o * D if WPER else w_ptr
        a = a * inv * tl.load(wp + j).to(tl.float32)
        b = b * inv * tl.load(wp + D // 2 + j).to(tl.float32)
        if ROPE:
            c = tl.load(c_ptr + r * (D // 2) + j)
            s = tl.load(s_ptr + r * (D // 2) + j)
            a, b = a * c - b * s, b * c + a * s
        yp = y_ptr + (r * O * I + h) * D
        tl.store(yp + j, a.to(y_ptr.dtype.element_ty))
        tl.store(yp + D // 2 + j, b.to(y_ptr.dtype.element_ty))
        if Y2:
            yp = y2_ptr + (r * O * I + h) * D
            tl.store(yp + j, a.to(y_ptr.dtype.element_ty).to(y2_ptr.dtype.element_ty))
            tl.store(yp + D // 2 + j, b.to(y_ptr.dtype.element_ty).to(y2_ptr.dtype.element_ty))

    @triton.jit
    def _conv_k(y_ptr, d_ptr, b_ptr, r_ptr, o_ptr, w_ptr, a_ptr, a2_ptr, sd, st, HN: tl.constexpr, G: tl.constexpr,
                RES: tl.constexpr, NORM: tl.constexpr, EPS: tl.constexpr, BLK: tl.constexpr):
        """Row i of DFlash2.conv (+ the residual r; NORM: also the row's RMSNorm * w into a, a2); rows i // BLK are
        separate blocks (draft_batch's lanes)."""
        gdc_wait()
        gdc_launch_dependents()
        i = tl.program_id(0)
        c = tl.arange(0, HN)
        y = tl.load(y_ptr + i * HN + c).to(tl.float32)
        yp = tl.load(y_ptr + (i - 1) * HN + c, mask=(c < HN) & (i % BLK > 0), other=0.).to(tl.float32)
        d0 = tl.load(d_ptr + i * sd + c // G).to(tl.float32)
        d1 = tl.load(d_ptr + i * sd + st + c // G).to(tl.float32)
        out = (tl.load(b_ptr + c).to(tl.float32) + d0) * y + (tl.load(b_ptr + HN + c).to(tl.float32) + d1) * yp
        if RES:
            out += tl.load(r_ptr + i * HN + c)
        out = out.to(o_ptr.dtype.element_ty)
        tl.store(o_ptr + i * HN + c, out)
        if NORM:
            x = out.to(tl.float32)
            x = x * tl.rsqrt(tl.sum(x * x, 0) / HN + EPS) * tl.load(w_ptr + c).to(tl.float32)
            tl.store(a_ptr + i * HN + c, x.to(a_ptr.dtype.element_ty))
            tl.store(a2_ptr + i * HN + c, x.to(a_ptr.dtype.element_ty).to(a2_ptr.dtype.element_ty))

    @triton.jit
    def _silu_k(g_ptr, o_ptr, N, BS: tl.constexpr):
        """silu_mul's block c of row t."""
        gdc_wait()
        gdc_launch_dependents()
        t, c = tl.program_id(0), tl.program_id(1)
        j = c * BS + tl.arange(0, BS)
        m = j < N
        a = tl.load(g_ptr + t * 2 * N + j, mask=m, other=0.).to(tl.float32)
        b = tl.load(g_ptr + t * 2 * N + N + j, mask=m, other=0.).to(tl.float32)
        tl.store(o_ptr + t * N + j, (a / (1. + tl.exp(-a)) * b).to(o_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _walk_k(s_ptr, cand_ptr, g_ptr, t_ptr, ids_ptr, q_ptr, conf_ptr, pk_ptr, st_t, spk, KN: tl.constexpr,
                C: tl.constexpr, SAMPLED: tl.constexpr, PACK: tl.constexpr):
        """DFlash2._walk, program b = lane b's KN rows (temperature t_ptr + b * st_t, pk + b * spk): row j =
        S[j, i_{j-1}] -> conf, the next index (argmax, or Gumbel-max of row / T; a lane with T <= 0 is greedy), q, the
        draft id. PACK: also fp64 [ids | conf | cand | q] into pk (the round's one host read)."""
        gdc_wait()
        gdc_launch_dependents()
        b = tl.program_id(0)
        s_ptr += b * KN * C * C
        cand_ptr += b * KN * C
        g_ptr += b * KN * C
        q_ptr += b * KN * C
        ids_ptr += b * KN
        conf_ptr += b * KN
        pk_ptr += b * spk
        c = tl.arange(0, C)
        i = tl.zeros((), tl.int32)
        if SAMPLED:
            t = tl.load(t_ptr + b * st_t)
            hot = t > 0
            t = tl.where(hot, t, 1.0)
        for j in tl.static_range(KN):
            row = tl.load(s_ptr + j * C * C + i * C + c)
            cf = 1.0 / tl.sum(tl.exp(row - tl.max(row, 0)), 0)
            tl.store(conf_ptr + j, cf)
            if SAMPLED:
                lq = row / t
                lq = lq - tl.max(lq, 0)
                lq = lq - tl.log(tl.sum(tl.exp(lq), 0))
                i = tl.where(hot, tl.argmax(lq + tl.load(g_ptr + j * C + c), 0).to(tl.int32),
                             tl.argmax(row, 0).to(tl.int32))
                qr = tl.where(hot, tl.exp(lq), (c == i).to(tl.float32))
            else:
                i = tl.argmax(row, 0).to(tl.int32)
                qr = (c == i).to(tl.float32)
            tl.store(q_ptr + j * C + c, qr)
            cr = tl.load(cand_ptr + j * C + c)
            d = tl.load(cand_ptr + j * C + i)
            tl.store(ids_ptr + j, d)
            if PACK:
                tl.store(pk_ptr + j, d.to(tl.float64))
                tl.store(pk_ptr + KN + j, cf.to(tl.float64))
                tl.store(pk_ptr + 2 * KN + j * C + c, cr.to(tl.float64))
                tl.store(pk_ptr + 2 * KN + KN * C + j * C + c, qr.to(tl.float64))


if triton is not None:
    @triton.jit
    def _attn_k(q_ptr, k_ptr, v_ptr, kn_ptr, vn_ptr, cpos_ptr, p0_ptr, m_ptr, l_ptr, a_ptr, sq, skt, svt, skn, svn,
                skb, svb, scb, spb, scale, WIN: tl.constexpr, BLK: tl.constexpr, G: tl.constexpr, NKV: tl.constexpr,
                HD: tl.constexpr, BS: tl.constexpr):
        """attend's partial for kv head h over keys sp * BS .. of lane b: index t < WIN is ring slot t, WIN + j the
        block's row j. Rows r = g * BLK + i (q head h * G + g, block row i) -> unnormalized (max m, sum l, P V acc)."""
        gdc_wait()
        gdc_launch_dependents()
        h, sp, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        q_ptr += b * BLK * sq
        k_ptr += b * skb
        v_ptr += b * svb
        kn_ptr += b * BLK * skn
        vn_ptr += b * BLK * svn
        cpos_ptr += b * scb
        p0_ptr += b * spb
        m_ptr += b * NKV * tl.num_programs(1) * G * BLK
        l_ptr += b * NKV * tl.num_programs(1) * G * BLK
        a_ptr += b * NKV * tl.num_programs(1) * G * BLK * HD
        r = tl.arange(0, G * BLK)
        g, i = r // BLK, r % BLK
        d = tl.arange(0, HD)
        q = tl.load(q_ptr + i[:, None] * sq + (h * G + g)[:, None] * HD + d[None, :])
        t = sp * BS + tl.arange(0, BS)
        ring, new = t < WIN, (t >= WIN) & (t < WIN + BLK)
        tr, tn = tl.where(ring, t, 0), tl.where(new, t - WIN, 0)
        rd, rm, nm = h * HD + d[None, :], ring[:, None], new[:, None]
        kk = tl.where(rm, tl.load(k_ptr + tr[:, None] * skt + rd, mask=rm, other=0.),
                      tl.load(kn_ptr + tn[:, None] * skn + rd, mask=nm, other=0.))
        s = tl.dot(q, tl.trans(kk)) * scale
        p0 = tl.load(p0_ptr)
        cp = tl.load(cpos_ptr + tr, mask=ring, other=-1)
        ok = (ring[None, :] & (cp[None, :] >= 0) & (cp[None, :] < p0) & (p0 + i[:, None] - cp[None, :] < WIN)) | \
            (new[None, :] & (tn[None, :] <= i[:, None]))
        s = tl.where(ok, s, float('-inf'))
        m = tl.max(s, 1)
        p = tl.exp(s - tl.where(m == float('-inf'), 0., m)[:, None])
        vv = tl.where(rm, tl.load(v_ptr + tr[:, None] * svt + rd, mask=rm, other=0.),
                      tl.load(vn_ptr + tn[:, None] * svn + rd, mask=nm, other=0.))
        acc = tl.dot(p, vv.to(tl.float32), input_precision='ieee')
        o = (h * tl.num_programs(1) + sp) * G * BLK + r
        tl.store(m_ptr + o, m)
        tl.store(l_ptr + o, tl.sum(p, 1))
        tl.store(a_ptr + o[:, None] * HD + d[None, :], acc)

    @triton.jit
    def _attn_c(m_ptr, l_ptr, a_ptr, o_ptr, NSP: tl.constexpr, NSP2: tl.constexpr, BLK: tl.constexpr,
                G: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr):
        """attend's combine: row r of kv head h over lane b's NSP partials -> o[i, (h * G + g) * HD ..] in o's dtype."""
        gdc_wait()
        gdc_launch_dependents()
        h, r, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        m_ptr += b * NKV * NSP * G * BLK
        l_ptr += b * NKV * NSP * G * BLK
        a_ptr += b * NKV * NSP * G * BLK * HD
        o_ptr += b * BLK * NKV * G * HD
        sp = tl.arange(0, NSP2)
        live = sp < NSP
        o = (h * NSP + sp) * G * BLK + r
        m = tl.load(m_ptr + o, mask=live, other=float('-inf'))
        w = tl.where(m == float('-inf'), 0., tl.exp(m - tl.max(m, 0)))
        lsum = tl.sum(w * tl.load(l_ptr + o, mask=live, other=0.), 0)
        d = tl.arange(0, HD)
        acc = tl.sum(w[:, None] * tl.load(a_ptr + o[:, None] * HD + d[None, :], mask=live[:, None], other=0.), 0)
        g, i = r // BLK, r % BLK
        tl.store(o_ptr + i * (NKV * G * HD) + (h * G + g) * HD + d, (acc / lsum).to(o_ptr.dtype.element_ty))


if triton is not None:
    @triton.jit
    def _ring_k(k_ptr, v_ptr, ck_ptr, cv_ptr, cp_ptr, d0_ptr, dn_ptr, skl, skr, svl, svr, sckb, sckl, scks, scvb,
                scvl, scvs, scpb, sd0, sdn, NL: tl.constexpr, W: tl.constexpr, WIN: tl.constexpr, BLK: tl.constexpr):
        """DFlash2._fold's ring write, program r = lane b's waiting row i: when i < dn[b], every layer's K / V row
        r (k / v [NL, rows, W]) into ring slot (d0[b] + i) % WIN of lane b, and that position into cpos."""
        gdc_wait()
        gdc_launch_dependents()
        r = tl.program_id(0)
        b, i = r // BLK, r % BLK
        if i < tl.load(dn_ptr + b * sdn):
            p = tl.load(d0_ptr + b * sd0) + i
            s = p % WIN
            c = tl.arange(0, W)
            for n in tl.static_range(NL):
                tl.store(ck_ptr + b * sckb + n * sckl + s * scks + c, tl.load(k_ptr + n * skl + r * skr + c))
                tl.store(cv_ptr + b * scvb + n * scvl + s * scvs + c, tl.load(v_ptr + n * svl + r * svr + c))
            tl.store(cp_ptr + b * scpb + s, p)

    @triton.jit
    def _lat_k(cand_ptr, x0_ptr, g_ptr, pc_ptr, sc_ptr, a_ptr, b_ptr, spc, ssc, sx0, N: tl.constexpr, C: tl.constexpr,
               R: tl.constexpr):
        """DFlash2.lattice's operands, program (j, a): A[j, a] = pred codebook row of row j's predecessor a (lane
        j // N's anchor x0 on its first row, else candidate a of row j - 1) * g[j]; B[j, a] = successor codebook row
        of candidate a of row j. fp32 [rows, C, R] each."""
        gdc_wait()
        gdc_launch_dependents()
        j, a = tl.program_id(0), tl.program_id(1)
        r = tl.arange(0, R)
        p = tl.where(j % N == 0, tl.load(x0_ptr + (j // N) * sx0), tl.load(cand_ptr + tl.maximum(j - 1, 0) * C + a))
        o = (j * C + a) * R + r
        tl.store(a_ptr + o, tl.load(pc_ptr + p * spc + r).to(tl.float32) * tl.load(g_ptr + j * R + r).to(tl.float32))
        tl.store(b_ptr + o, tl.load(sc_ptr + tl.load(cand_ptr + j * C + a) * ssc + r).to(tl.float32))

    @triton.jit
    def _pro_k(p0_ptr, d0_ptr, inv_ptr, x0_ptr, mk_ptr, x_ptr, t_ptr, sp, sd, sx, R, src_ptr, dst_ptr, NW,
               HN: tl.constexpr, HD2: tl.constexpr, BLK: tl.constexpr, CW: tl.constexpr, COPY: tl.constexpr):
        """A graph round's prologue, program r = lane l's block row i: the block input X[r] (the anchor's row x0[l],
        or the mask row) and the RoPE tables of position p0[l] + i (the block) and d0[l] + i (the fold's waiting rows):
        t [4, R, HD2] = cos, sin, fold cos, fold sin; cos_sin's arithmetic, bit for bit (libdevice = torch's cosf).
        COPY: also words r * CW .. of the round's staging src (pinned host memory, read over the bus: p0 / d0 / x0
        then point into it too) into dst (the device inputs every later kernel reads), in place of an H2D."""
        gdc_wait()
        gdc_launch_dependents()
        r = tl.program_id(0)
        if COPY:
            w = r * CW + tl.arange(0, CW)
            tl.store(dst_ptr + w, tl.load(src_ptr + w, mask=w < NW), mask=w < NW)
        l, i = r // BLK, r % BLK
        j = tl.arange(0, HD2)
        inv = tl.load(inv_ptr + j)
        f = (tl.load(p0_ptr + l * sp) + i).to(tl.float32) * inv
        tl.store(t_ptr + r * HD2 + j, libdevice.cos(f))
        tl.store(t_ptr + (R + r) * HD2 + j, libdevice.sin(f))
        f = (tl.load(d0_ptr + l * sd) + i).to(tl.float32) * inv
        tl.store(t_ptr + (2 * R + r) * HD2 + j, libdevice.cos(f))
        tl.store(t_ptr + (3 * R + r) * HD2 + j, libdevice.sin(f))
        c = tl.arange(0, HN)
        tl.store(x_ptr + r * HN + c, tl.load(x0_ptr + l * sx + c) if i == 0 else tl.load(mk_ptr + c))


ABS = 32  # attend's keys per program
TCH = 4096  # top()'s columns per first-stage program
# its warps, stage 1 and 2 (graph, 98304 + 1024 columns, 7 / 28 rows: 8, 4 -> 4, 1 with the merge's id gathers after
# its loop: 14.4 -> 10.4 / 24.7 -> 18.8 us; picks identical to the old kernels on tie-heavy rows)
TW1, TW2 = 4, 1


if triton is not None:
    @triton.jit
    def _top1_k(x_ptr, sx, N, lim_ptr, slim, RPL, LIM0, v_ptr, i_ptr, CH: tl.constexpr, KK: tl.constexpr,
                LIM: tl.constexpr):
        """top()'s first stage: the KK largest of row r's columns c * CH .. (< N, and < LIM0 + lim[r // RPL] when
        LIM)."""
        gdc_wait()
        gdc_launch_dependents()
        r, c = tl.program_id(0), tl.program_id(1)
        j = tl.arange(0, CH)
        n = tl.minimum(N, LIM0 + tl.load(lim_ptr + r // RPL * slim)) if LIM else N
        x = tl.load(x_ptr + r * sx + c * CH + j, mask=c * CH + j < n, other=float('-inf'))
        o = (r * tl.num_programs(1) + c) * KK
        for t in tl.static_range(KK):
            a = tl.argmax(x, 0)
            tl.store(v_ptr + o + t, tl.max(x, 0))
            tl.store(i_ptr + o + t, tl.minimum(c * CH + a, n - 1))  # (a NaN row could pick a padded column)
            x = tl.where(j == a, float('-inf'), x)

    @triton.jit
    def _top2_k(v_ptr, i_ptr, M, map_ptr, smap, RPL, ov_ptr, oi_ptr, MP: tl.constexpr, KK: tl.constexpr,
                MAP: tl.constexpr):
        """top()'s merge: the KK largest of row r's M first-stage values, descending, ids mapped through map row
        r // RPL."""
        gdc_wait()
        gdc_launch_dependents()
        r = tl.program_id(0)
        j = tl.arange(0, MP)
        tk = tl.arange(0, KK)
        x = tl.load(v_ptr + r * M + j, mask=j < M, other=float('-inf'))
        sel = tl.zeros([KK], tl.int32)
        for t in tl.static_range(KK):
            a = tl.argmax(x, 0)
            tl.store(ov_ptr + r * KK + t, tl.max(x, 0))
            sel = tl.where(tk == t, a, sel)
            x = tl.where(j == a, float('-inf'), x)
        i = tl.load(i_ptr + r * M + sel)  # (the picks' ids gathered once after the loop: 2 dependent loads, not 32)
        tl.store(oi_ptr + r * KK + tk, tl.load(map_ptr + r // RPL * smap + i) if MAP else i.to(tl.int64))


def top(lg, lim=None, ids=None):
    """lg [R, N] fp32 -> top-K (values descending [R, K], ids [R, K]) as torch.topk (ties: either), in two launches on
    the GPU (torch's radix top-k is ~6 launches: 25-50 us at the drafter's widths). lim = (n0, t): only columns
    < n0 + t (t a 0-d device tensor); ids: map the column picked to ids[column]. Lanes (draft_batch): t [L] and
    ids [L, M], rows split evenly, block l taking t[l] and ids[l]."""
    R, N = lg.shape
    L = len(ids) if ids is not None and ids.dim() == 2 else 1
    if not (FUSE and lg.is_cuda):
        if lim is not None:
            t = lim[1].view(-1, 1).repeat_interleave(R // L, 0) if lim[1].dim() else lim[1]
            lg = lg.masked_fill(torch.arange(N, device=lg.device) >= lim[0] + t, float('-inf'))
        u, j = lg.topk(K, -1)
        return u, (j if ids is None else ids[j] if L == 1 else
                   ids[torch.arange(R, device=j.device)[:, None] // (R // L), j])
    assert lg.stride(1) == 1
    nc = triton.cdiv(N, TCH)
    v = torch.empty(R, nc * K, device=lg.device)
    i = torch.empty(R, nc * K, dtype=torch.int32, device=lg.device)
    _top1_k[(R, nc)](lg, lg.stride(0), N, lim[1] if lim else lg, lim[1].stride(0) if lim and lim[1].dim() else 0,
                     R // L, lim[0] if lim else 0, v, i, CH=TCH, KK=K, LIM=lim is not None, num_warps=TW1,
                     launch_pdl=PDL)
    u = torch.empty(R, K, device=lg.device)
    j = torch.empty(R, K, dtype=torch.long, device=lg.device)
    _top2_k[(R,)](v, i, nc * K, ids if ids is not None else lg, ids.stride(0) if L > 1 else 0, R // L, u, j,
                  MP=triton.next_power_of_2(nc * K), KK=K, MAP=ids is not None, num_warps=TW2, launch_pdl=PDL)
    return u, j


def attend(q, ck, cv, k, v, cpos, p0, dt):
    """DFlash2._attend on the GPU in two launches (split over the WIN + 8 keys, then combine): q [8, NQ, HD], ring
    ck / cv [WIN, NKV, HD] with positions cpos [WIN], the block's k / v [8, NKV, HD] at p0 .. p0 + 7 -> [8, NQ x HD].
    Lanes (draft_batch): p0 [L], ck / cv [L, WIN, NKV, HD], cpos [L, WIN], q / k / v L blocks of 8 rows
    -> [L x 8, ..]."""
    if p0.dim() == 0:
        ck, cv, cpos, p0 = ck[None], cv[None], cpos[None], p0[None]
    L, G, nsp = len(p0), NQ // NKV, (WIN + BLOCK + ABS - 1) // ABS
    assert q.stride(2) == 1 and q.stride(1) == HD and ck.stride(2) == cv.stride(2) == HD
    assert k.stride(1) == v.stride(1) == HD
    m = torch.empty(L, NKV, nsp, G * BLOCK, device=q.device)
    lsum = torch.empty_like(m)
    acc = torch.empty(L, NKV, nsp, G * BLOCK, HD, device=q.device)
    _attn_k[(NKV, nsp, L)](q, ck, cv, k, v, cpos, p0, m, lsum, acc, q.stride(0), ck.stride(1), cv.stride(1),
                           k.stride(0), v.stride(0), ck.stride(0), cv.stride(0), cpos.stride(0), p0.stride(0),
                           HD ** -0.5, WIN=WIN, BLK=BLOCK, G=G, NKV=NKV, HD=HD, BS=ABS, num_warps=4,
                           launch_pdl=PDL)
    o = torch.empty(L * BLOCK, NQ * HD, dtype=dt, device=q.device)
    _attn_c[(NKV, G * BLOCK, L)](m, lsum, acc, o, NSP=nsp, NSP2=triton.next_power_of_2(nsp), BLK=BLOCK, G=G, NKV=NKV,
                                 HD=HD, num_warps=4, launch_pdl=PDL)
    return o


def silu_mul(gu):
    """gu [T, 2N] (gate | up) -> silu(gate) * up [T, N] in gu's dtype (one launch on the GPU)."""
    N = gu.shape[1] // 2
    if not (FUSE and gu.is_cuda):
        return F.silu(gu[:, :N]) * gu[:, N:]
    assert gu.is_contiguous()
    o = torch.empty(len(gu), N, dtype=gu.dtype, device=gu.device)
    _silu_k[(len(gu), triton.cdiv(N, 1024))](gu, o, N, BS=1024, num_warps=4, launch_pdl=PDL)
    return o


def norm(x, w, cs=None, dt=torch.float32, dt2=None):
    """rms(x, w) (w [D], or [O, 1, D] per x's dim -3), then RoPE with cs = cos_sin(pos) tables of x's rows when given,
    as dtype dt. x [R, D], [R, heads, D] or [R, O, I, D] with unit stride in D. dt2: -> (y, y.to(dt2)) in one launch."""
    if not (FUSE and x.is_cuda):
        y = rms(x, w)
        y = (rot(y, *cs) if cs is not None else y).to(dt)
        return y if dt2 is None else (y, y.to(dt2))
    x4 = x[:, None, None] if x.dim() == 2 else x[:, None] if x.dim() == 3 else x
    R, O, I, D = x4.shape
    assert x4.stride(3) == 1
    y = torch.empty(x.shape, dtype=dt, device=x.device)
    y2 = y if dt2 is None else torch.empty(x.shape, dtype=dt2, device=x.device)
    c, s = (t.reshape(-1, D // 2).contiguous() for t in cs) if cs is not None else (x4, x4)
    _norm_k[(R, O * I)](x4, w, c, s, y, y2, x4.stride(0), x4.stride(1), x4.stride(2), O, I, D=D, WPER=w.dim() > 1,
                        ROPE=cs is not None, EPS=EPS, Y2=dt2 is not None, num_warps=1 if D <= 128 else 8,
                        launch_pdl=PDL)
    return y if dt2 is None else (y, y2)


class Draft:
    """k drafts after an anchor. ids [k]; cand [k, 16] the candidates of each row; q [k, 16] the law each draft was
    drawn from over its row's candidates (one-hot when greedy); conf [k] = max softmax of that row at T = 1, a function
    of the drafts before it only (spec.Gate). The graph round hands cand / q as fp64 numpy rows, made tensors on first
    use (most rounds never read them)."""

    def __init__(self, ids, cand, q, conf):
        self.ids, self.conf, self._cand, self._q = ids, conf, cand, q

    @property
    def cand(self):
        if not torch.is_tensor(self._cand):
            self._cand = torch.from_numpy(self._cand.astype('int64'))
        return self._cand

    @property
    def q(self):
        if not torch.is_tensor(self._q):
            self._q = torch.from_numpy(self._q.astype('float32'))
        return self._q


class State:
    """Per-sequence drafter context: per layer a ring of the last WIN context rows' K (normed, roped) and V, slot
    pos % WIN, with the position held in each slot (-1 = empty); n = context length (= the next anchor's position).
    Bounded at any context length: 5 x 2 x 2048 x 2 x 128 x 2 B = 10 MiB in bf16. With the drafter graph, up to
    BLOCK appended rows wait as taps (pt[:dn], positions n - dn .. n - 1) and the next round's graph writes them; a
    state that drafted lately holds one lane of the graphs' static rings as its k / v / pos / pt (DFlash2._own)."""

    def __init__(self, dev, dt, start=0):
        # the vocab-subset head's per-request state (DFlash2.note): extra tokens, counts, full head instead
        self.extra, self.xset, self.nt, self.nx, self.wide = [], set(), 0, 0, False
        self.k = torch.zeros(NL, WIN, NKV, HD, dtype=dt, device=dev)
        self.v = torch.zeros(NL, WIN, NKV, HD, dtype=dt, device=dev)
        self.pos = torch.full((WIN,), -1, dtype=torch.int64, device=dev)
        self.n, self.pt, self.dn = start, None, 0
        self.own = None  # its own ring while k / v / pos / pt are the drafter graph's (DFlash2._own)
        self.lane = None  # the graph lane whose static ring it holds (_own)


class DFlash2:
    io = False  # (_buffers)

    def __init__(self, lm_head, embed, path=PATH, device='cpu', dtype=torch.bfloat16, head8=None):
        """lm_head: the target's [V, 2048] weight, or a callable h [N, 2048] -> logits [N, V]; embed: the target's
        token embedding [V, 2048] (may stay on the host: rows are gathered). head8: the target's FP8 lm_head (codes
        [V, 2048], scales [V]) on the device, for the graph round's vocab-subset head (QW_DRAFT_VOCAB)."""
        import ref
        ck = ref.Checkpoint([os.path.join(path, 'model.safetensors')])
        self.dev, self.dt = torch.device(device), dtype
        self.w = {n: ck.raw(n).to(dtype) for n in ck.loc}  # (host first: merged, then moved one by one)
        for L in range(NL):  # one GEMM for q, k, v
            p = f'layers.{L}.self_attn.'
            self.w[p + 'qkv'] = torch.cat([self.w.pop(p + f'{n}_proj.weight') for n in 'qkv'])
        # context rows: every layer's K | V in one GEMM, k_norm weights stacked (extend / _fold)
        self.w['kv'] = torch.cat([self.w[f'layers.{L}.self_attn.qkv'][NQ * HD:] for L in range(NL)])
        for L in range(NL):  # gate | up in one GEMM
            p = f'layers.{L}.mlp.'
            self.w[p + 'gu'] = torch.cat([self.w.pop(p + 'gate_proj.weight'), self.w.pop(p + 'up_proj.weight')])
        # QW_DRAFT_FP8 (CUDA): the backbone's projections as FP8 e4m3 + per-row scale through kernels/fp8.gemm, half
        # the bytes a round reads (drafts change by the weight rounding, outputs never do: spec.settle)
        self.w8, fp8, self.fp8 = {}, None, None
        if self.dev.type == 'cuda':
            from kernels import fp8 as k8
            self.fp8 = k8  # (draft_batch's GEMMs over > 16 rows: 32-row tiles, _tile)
        if self.dev.type == 'cuda' and os.environ.get('QW_DRAFT_FP8', '1') != '0':
            from kernels import fp8
            self.gemm8 = fp8.gemm
        for n in list(self.w):
            if fp8 is not None and (n in ('fc.weight', 'kv') or n.startswith('layers.') and n.endswith(
                    ('kernel_projection.weight', 'qkv', 'o_proj.weight', 'gu', 'down_proj.weight'))):
                self.w8[n] = fp8.quant_w(self.w.pop(n).to(self.dev), rows=1024)  # (~3 x 8 MB fp32 temporaries)
            else:
                self.w[n] = self.w[n].to(self.dev)
        self.mm = lambda x, w: x @ w.T  # x [n, in] bf16 @ w [out, in].T; Runner gives the GPU its GEMM kernel
        self.w['k_norm'] = torch.stack([self.w[f'layers.{L}.self_attn.k_norm.weight'] for L in range(NL)])[:, None]
        for L in range(NL):  # _backbone's per-head q | k norm weights [NQ + NKV, 1, HD]
            p = f'layers.{L}.self_attn.'
            self.w[f'layers.{L}.qk_norm'] = torch.cat((self.w[p + 'q_norm.weight'].expand(NQ, HD),
                                                       self.w[p + 'k_norm.weight'].expand(NKV, HD)))[:, None]
        self.lm_head, self.embed, self.V, self.head8 = lm_head, embed, len(embed), head8
        self.mask_row = self.rows(torch.tensor([MASK]))[0]
        # drafter round as a CUDA graph (QW_DRAFT_GRAPH=0: eager): static inputs / outputs, one graph per sampling mode
        self.graph = self.dev.type == 'cuda' and os.environ.get('QW_DRAFT_GRAPH', '1') != '0'
        self.graphs = {}
        self.sub, self.lanes = None, [None] * LANES  # lanes[l]: weakref to the State holding lane l's ring (_own)
        if self.graph:
            self._buffers()
            if head8 is not None and VOCAB:
                self._sub_init(*head8)

    def _sub_init(self, q, s):
        """QW_DRAFT_VOCAB = N: the graph round scores token ids < N (BPE merge order ~ frequency; a view of the
        target's head, no copy) plus up to XTRA tokens of the request's own text (its prompt and anchors: note()),
        gathered into extra rows when it starts drafting. Drafts outside that set are never proposed."""
        from kernels import fp8
        N, dev = min(VOCAB, len(q)), self.dev
        xq, xs = torch.zeros(LANES, XTRA, H, dtype=q.dtype, device=dev), torch.zeros(LANES, XTRA, device=dev)
        ids = torch.arange(N + XTRA, device=dev).repeat(LANES, 1)  # per lane (draft_batch); draft() uses lane 0's
        self.sub = SimpleNamespace(q=q, s=s, N=N, gemm=fp8.gemm, XQ=xq, XS=xs, ID=ids, xq=xq[0], xs=xs[0], id=ids[0],
                                   done=[0] * LANES)
        self.gb.hx = self.gb.inb[H * 4:].view(torch.int64)[7]  # extra rows in use

    def note(self, st, ids):
        """Tokens of st's text (prompt ids, anchors): the vocab-subset head scores them from the next round on."""
        if self.sub is None:
            return
        N, x, xs = self.sub.N, st.extra, st.xset
        for t in ids:
            st.nt += 1
            if t >= N:
                st.nx += t < SPECIAL  # (chat specials, ~7 per chat prompt, aren't text outside the subset)
                if t not in xs and len(x) < XTRA:  # shortcut: the first XTRA such tokens only; long agent contexts
                    xs.add(t)                      # past that would want an LRU of rows
                    x.append(t)
        # text mostly outside ids < N (CJK, Cyrillic: ~35-50% of their tokens are >= 98304) keeps the full head
        st.wide = st.wide or (st.nx > 8 and st.nx > 0.05 * st.nt)

    def _sub_push(self, st):
        """Gather st's not yet gathered extra tokens' head rows into its lane's (st holds that lane) -> rows in use."""
        b, l = self.sub, st.lane
        a = b.done[l]
        if a < len(st.extra):
            i = torch.tensor(st.extra[a:], device=self.dev)
            b.XQ[l, a:len(st.extra)] = b.q[i]
            b.XS[l, a:len(st.extra)] = b.s[i]
            b.ID[l, b.N + a:b.N + len(st.extra)] = i
            b.done[l] = len(st.extra)
        return b.done[l]

    def _sub_top(self, h, hx):
        """Top-K of h's logits over the vocab subset -> (logits [k, K] fp32, ids [k, K]). Lanes (hx [L]): h is L blocks
        of rows, block l scored with lane l's extra rows."""
        b = self.sub
        lg = torch.empty(len(h), b.N + XTRA, device=h.device)
        hb = h.to(torch.bfloat16).contiguous()  # (a no-op from lattice: h is bf16 there)
        L = len(hx) if hx.dim() else 1
        n = len(h) // L
        cur = torch.cuda.current_stream()
        self.side.wait_stream(cur)  # the extra rows' small GEMMs (one per lane) beside the head's
        with torch.cuda.stream(self.side):
            for l in range(L):
                b.gemm(hb[l * n:(l + 1) * n], b.XQ[l], b.XS[l], out=lg[l * n:(l + 1) * n, b.N:])
        b.gemm(hb, b.q[:b.N], b.s[:b.N], out=lg[:, :b.N], tile=self._tile(len(hb), b.N, H))
        cur.wait_stream(self.side)
        return top(lg, (b.N, hx), b.id if hx.dim() == 0 else b.ID[:L])

    def _tile(self, T, N, K):
        """fp8.gemm's tile for draft_batch's 17-32 rows: the 16-row choice with 32-row MMA tiles (16-row tiles read
        the weight twice; the 64-row prefill tiles change the rounding); None (the default) up to 16 rows. The GEMV
        (N <= 640: kernel / hidden projections) at any T takes 8 output columns a program, not 4: each row bit for bit
        the same, 3.7 -> 3.4 us at 8 rows, 7.2 -> 6.2 at 32 (sm_120, in a graph); 32-row BN 16 tiles (down, fc) with
        5 stages: 14.1 -> 13.4 / 21.3 -> 20.6 us, same bits (the k order doesn't depend on stages). 2026-12-10 sweep,
        weights cold (cycled past L2), in a graph, every tile bit-identical: down / fc (K >= 6144) BN 32 (8 rows 5
        stages 9.83 -> 9.59 / 16.05 -> 15.68 us; 32 rows 4 stages 13.34 -> 12.83 / 22.94 -> 20.41), the subset head
        (N >= 65536; 57k rows: 7 rows 4 stages 74.6 -> 73.0 us, 28 rows BN 64 79.7 -> 76.0), gate|up at 32 rows BN 64
        4 stages 20.21 -> 18.93."""
        if self.fp8 is None:
            return None
        t = self.fp8.tiles(min(T, 16), N, K)
        if t[1] < 16:
            return (t[0], 8) + tuple(t[2:])
        big = T > 16
        if K >= 6144:
            return (32, 32, 256, 4, 4) if big else (16, 32, 256, 4, 5)
        if N >= 65536:
            return (32, 64, 128, 4, 3) if big else (16, 32, 128, 4, 4)
        if not big:
            return None
        return (32, 64, 128, 4, 4) if N >= 8192 else (32,) + tuple(t[1:4]) + ((5,) if t[1] == 16 else tuple(t[4:]))

    def _mmt(self, x, w):
        """self.mm (bf16 weight) at draft_batch's row counts: fp8.gemm with _tile's tiles over 16 rows."""
        return self.mm(x, w) if len(x) <= 16 or self.fp8 is None else self.fp8.gemm(x, w, tile=self._tile(
            len(x), len(w), x.shape[1]))

    def _buffers(self):
        """The graph round's static buffers. Its inputs reach the device in one H2D from a pinned staging buffer: the
        anchor's embedding row x0row (fp32 [1, H]), then the int64 scalars d0, dn, p0, x0, seed, step and temp (fp32,
        the low half of slot 6). Its outputs come back in one D2H: pk fp64 [ids 7 | conf 7 | cand 7 x 16 | q 7 x 16].
        (With the embedding on the host, self.io: no copies; the graph reads the staging and writes pk in place.)
        The ring k / v / pos and the waiting rows pt are the drafting request's own (_own)."""
        dev, n, nb = self.dev, BLOCK - 1, H * 4 + 64
        # draft_batch's lanes: LANES static rings (lane 0 is draft()'s), anchors' rows and per-lane scalars d0, dn, p0,
        # x0, seed, step, hx (int64 [7, LANES]) then temperatures (fp32 [LANES]) in one H2D, outputs pk [LANES, ..]
        pt = torch.zeros(LANES, BLOCK, len(TAP_LAYERS) * H, dtype=self.dt, device=dev)
        lk, lv = (torch.zeros(LANES, NL, WIN, NKV, HD, dtype=self.dt, device=dev) for _ in range(2))
        lpos = torch.full((LANES, WIN), -1, dtype=torch.int64, device=dev)
        bnb = LANES * (H * 4 + 7 * 8 + 4)
        binb = torch.zeros(bnb, dtype=torch.uint8, device=dev)
        self.pin_b = torch.zeros(bnb, dtype=torch.uint8, pin_memory=True)
        o1, o2 = LANES * H * 4, LANES * (H * 4 + 56)
        self.pin_bx0 = self.pin_b[:o1].view(torch.float32).view(LANES, H)
        self.np_b = self.pin_b[o1:o2].numpy().view('int64').reshape(7, LANES)
        self.np_bt = self.pin_b[o2:].numpy().view('float32')
        bsc = binb[o1:o2].view(torch.int64).view(7, LANES)
        self.pkb = torch.zeros(LANES, 2 * n + 2 * n * K, dtype=torch.float64, device=dev)
        self.pin_pkb = torch.zeros(self.pkb.shape, dtype=torch.float64, pin_memory=True)
        # io (the embedding on the host, as served): a round's graph pulls the pinned staging in itself (_pro) and its
        # walk writes pk straight into pinned memory: no H2D / D2H calls (-9 us host a round), no copy nodes (~-10 us)
        self.io = FUSE and self.embed.device.type == 'cpu'  # (_pro, which pulls the staging in, is FUSE-only)
        hsc = self.pin_b[o1:o2].view(torch.int64).view(7, LANES)
        self.hb = SimpleNamespace(x0row=self.pin_bx0, d0=hsc[0], p0=hsc[2])
        self.lb = SimpleNamespace(k=lk, v=lv, pos=lpos, pt=pt, inb=binb,
                                  x0row=binb[:o1].view(torch.float32).view(LANES, H),
                                  d0=bsc[0], dn=bsc[1], p0=bsc[2], x0=bsc[3], seed=bsc[4], step=bsc[5], hx=bsc[6],
                                  temp=binb[o2:].view(torch.float32), pk=self.pin_pkb if self.io else self.pkb)
        self.bpool = None  # (the drafter's graphs share one memory pool: never replayed at once)
        st = SimpleNamespace(k=lk[0], v=lv[0], pos=lpos[0])
        inb = torch.zeros(nb, dtype=torch.uint8, device=dev)
        self.pin_in = torch.zeros(nb, dtype=torch.uint8, pin_memory=True)
        self.pin_x0 = self.pin_in[:H * 4].view(torch.float32).view(1, H)
        self.np_sc = self.pin_in[H * 4:].numpy().view('int64')
        self.np_sc.view('float32')[12] = 1.0
        sc = inb[H * 4:].view(torch.int64)
        self.pk = torch.zeros(2 * n + 2 * n * K, dtype=torch.float64, device=dev)
        self.pin_pk = torch.zeros(len(self.pk), dtype=torch.float64, pin_memory=True)
        self.np_pk = self.pin_pk.numpy()
        hsc = self.pin_in[H * 4:].view(torch.int64)
        self.hg = SimpleNamespace(x0row=self.pin_x0, d0=hsc[0], p0=hsc[2])
        self.gb = SimpleNamespace(k=st.k, v=st.v, pos=st.pos, inb=inb, x0row=inb[:H * 4].view(torch.float32).view(1, H),
                                  d0=sc[0], dn=sc[1], p0=sc[2], x0=sc[3], seed=sc[4], step=sc[5],
                                  temp=sc.view(torch.float32)[12], pk=self.pin_pk if self.io else self.pk,
                                  G=torch.zeros(n, len(self.embed), device=dev),  # host-sampled requests' noise rows
                                  pt=pt[0])
        inb.copy_(self.pin_in)
        self.pin_fold, self.ev_fold = torch.zeros(2, dtype=torch.int64, pin_memory=True), torch.cuda.Event()
        self.side = torch.cuda.Stream()

    def _mm(self, x, n):
        """x [rows, in] @ weight n's transpose: FP8 (w8) or self.mm."""
        if n in self.w8:
            q, s = self.w8[n]
            return self.gemm8(x, q, s, tile=self._tile(len(x), len(q), x.shape[1]))
        return self._mmt(x, self.w[n])

    def rows(self, ids):
        return self.embed[ids.cpu() if self.embed.device.type == 'cpu' else ids].to(self.dev, torch.float32)

    def state(self, start=0, ids=()):
        """A request's context; ids: its prompt ids (the vocab-subset head's extra tokens)."""
        st = State(self.dev, self.dt, start)
        self.note(st, ids)
        return st

    # ---------------------------------------------------------------- context
    @torch.no_grad()
    def extend(self, st, taps, n=None):
        """Append context rows for positions st.n .. st.n + n - 1: taps [n, 5 x 2048] (TAP_LAYERS order; [n, 5, 2048]
        works too). Rows older than the window are skipped. n > len(taps): taps are the last rows of n (a long prefill
        chunk needs only its last WIN rows' taps)."""
        n = len(taps) if n is None else n
        if self.graph and 0 < n == len(taps) <= BLOCK:  # wait for the next round's graph (State)
            if st.dn + n > BLOCK:
                self._settle(st)
            if st.pt is None:
                st.pt = torch.empty(BLOCK, len(TAP_LAYERS) * H, dtype=self.dt, device=self.dev)
            st.pt[st.dn:st.dn + n].copy_(taps.reshape(n, -1))
            st.dn, st.n = st.dn + n, st.n + n
            return
        self._settle(st)
        taps = taps.reshape(len(taps), -1)[len(taps) - min(len(taps), n, WIN):]
        if len(taps):
            self._write(st, taps, torch.arange(st.n + n - len(taps), st.n + n, device=self.dev))
        st.n += n

    def _ctx(self, taps):
        """Context rows c = RMSNorm(fc(taps)) [n, H] (self.dt)."""
        return norm(self._mm(taps.to(self.dev, self.dt).contiguous(), 'fc.weight'), self.w['hidden_norm.weight'],
                    dt=self.dt)

    def _kv(self, taps, pos, cs=None, c=None):
        """Context rows' K (normed, roped) and V of every layer: taps [n, 5 x 2048], pos [n] (or cs, its RoPE tables
        [n, 64] x 2 from _pro; c: their _ctx) -> [NL, n, NKV, HD] x 2."""
        c = self._ctx(taps) if c is None else c
        kv = self._mm(c, 'kv').view(-1, NL, 2, NKV, HD)
        k = norm(kv[:, :, 0], self.w['k_norm'], cs if cs is not None else cos_sin(pos[:, None], self.dev), self.dt)
        return k.transpose(0, 1), kv[:, :, 1].transpose(0, 1)

    def _write(self, st, taps, pos):
        slot = pos % WIN
        st.k[:, slot], st.v[:, slot] = self._kv(taps, pos)
        st.pos[slot] = pos

    def _settle(self, st):
        """Write st's waiting rows now: the graph's own fold when st holds lane 0 (draft()'s; one launch, not ~50),
        else eager (into its ring, wherever it lives)."""
        if st.dn and self.graph and st.lane == 0 and self.graphs.get('fold', 1) is not None:
            self.ev_fold.synchronize()  # (the last such H2D has read pin_fold)
            self.pin_fold[0], self.pin_fold[1] = st.n - st.dn, st.dn
            self.gb.inb[H * 4:H * 4 + 16].copy_(self.pin_fold.view(torch.uint8), non_blocking=True)
            self.ev_fold.record()
            if 'fold' not in self.graphs:  # (after the inputs: the capture's warm-up run folds these rows)
                self.graphs['fold'] = self._capture('fold')
            if self.graphs['fold'] is not None:
                self.graphs['fold'].replay()
                st.dn = 0
                return
        if st.dn:
            d, st.dn = st.dn, 0
            self._write(st, st.pt[:d], torch.arange(st.n - d, st.n, device=self.dev))

    def _fold(self, ck, cv, cpos, pt, d0, dn, cs=None, c=None):
        """extend() on tensors only (the graph round): the first dn rows of pt [BLOCK, 5 x 2048] at positions d0 ..;
        the others leave their slots as they are (BLOCK consecutive positions: distinct slots). Lanes: d0 / dn [L],
        pt [L, BLOCK, ..], rings [L, ..] (one K / V GEMM over all rows). cs: those rows' RoPE tables (_pro), c their
        _ctx when made already."""
        if FUSE and pt.is_cuda:  # (the ring write as one launch: ~9 per lane in torch, on the fold's critical path)
            L = len(d0) if d0.dim() else 1
            pos = None if cs is not None else (d0.view(-1, 1) + torch.arange(BLOCK, device=self.dev)).reshape(-1)
            k, v = self._kv(pt.reshape(L * BLOCK, -1), pos, cs, c)
            ck, cv, cpos = (ck, cv, cpos) if d0.dim() else (ck[None], cv[None], cpos[None])
            assert k.stride(3) == v.stride(3) == 1 and k.stride(2) == v.stride(2) == HD and ck.stride(4) == 1
            _ring_k[(L * BLOCK,)](k, v, ck, cv, cpos, d0, dn, k.stride(0), k.stride(1), v.stride(0), v.stride(1),
                                  ck.stride(0), ck.stride(1), ck.stride(2), cv.stride(0), cv.stride(1), cv.stride(2),
                                  cpos.stride(0), d0.stride(0) if d0.dim() else 0, dn.stride(0) if dn.dim() else 0,
                                  NL=NL, W=NKV * HD, WIN=WIN, BLK=BLOCK, num_warps=1, launch_pdl=PDL)
            return
        if d0.dim():
            L = len(d0)
            pos = d0[:, None] + torch.arange(BLOCK, device=self.dev)
            k, v = self._kv(pt.reshape(L * BLOCK, -1), pos.reshape(-1))
            for l in range(L):
                slot, ok = pos[l] % WIN, torch.arange(BLOCK, device=self.dev) < dn[l]
                m = ok[None, :, None, None]
                kl, vl = k[:, l * BLOCK:(l + 1) * BLOCK], v[:, l * BLOCK:(l + 1) * BLOCK]
                ck[l].index_copy_(1, slot, torch.where(m, kl, ck[l].index_select(1, slot)))
                cv[l].index_copy_(1, slot, torch.where(m, vl, cv[l].index_select(1, slot)))
                cpos[l].index_copy_(0, slot, torch.where(ok, pos[l], cpos[l].index_select(0, slot)))
            return
        pos = d0 + torch.arange(BLOCK, device=self.dev)
        slot, ok = pos % WIN, torch.arange(BLOCK, device=self.dev) < dn
        k, v = self._kv(pt, pos)
        m = ok[None, :, None, None]
        ck.index_copy_(1, slot, torch.where(m, k, ck.index_select(1, slot)))
        cv.index_copy_(1, slot, torch.where(m, v, cv.index_select(1, slot)))
        cpos.index_copy_(0, slot, torch.where(ok, pos, cpos.index_select(0, slot)))

    # ---------------------------------------------------------------- backbone
    def conv(self, y, delta, base, res=None, dt=torch.float32, nw=None):
        """Two-tap grouped conv along the block: y [8, H], delta [8, 2 taps, H / 16], base [2 taps, H] (+ res [8, H]
        fp32) -> dt. nw: -> (out, norm(out, nw), that in self.dt), the residual stream's next RMSNorm in the same
        launch."""
        if FUSE and y.is_cuda:
            assert y.is_contiguous() and base.is_contiguous() and delta.stride(2) == 1
            out = torch.empty(len(y), H, dtype=dt, device=y.device)
            a, a2 = (out, out) if nw is None else (torch.empty_like(out), torch.empty(len(y), H, dtype=self.dt,
                                                                                         device=y.device))
            _conv_k[(len(y),)](y, delta, base, res if res is not None else y, out, nw if nw is not None else base, a,
                               a2, delta.stride(0), delta.stride(1), HN=H, G=GROUP, RES=res is not None,
                               NORM=nw is not None, EPS=EPS, BLK=BLOCK, num_warps=8, launch_pdl=PDL)
            return out if nw is None else (out, a, a2)
        out = self._conv(y, delta, base)
        out = (out if res is None else res + out).to(dt)
        return out if nw is None else (out, *norm(out, nw, dt2=self.dt))

    def _conv(self, y, delta, base):
        c = base.float().view(2, H // GROUP, GROUP) + delta.float()[..., None]       # [8, 2, groups, 16]
        y = y.float().view(-1, BLOCK, H // GROUP, GROUP)
        prev = torch.cat((torch.zeros_like(y[:, :1]), y[:, :-1]), 1).flatten(0, 1)
        return (c[:, 0] * y.flatten(0, 1) + c[:, 1] * prev).view(-1, H)

    @torch.no_grad()
    def backbone(self, st, x0):
        """-> normed h [8, H] fp32 for anchor x0 at position st.n."""
        self._settle(st)
        return self._backbone(st.k, st.v, st.pos, torch.tensor(st.n, device=self.dev), self.rows(torch.tensor([x0])))

    def _backbone(self, ck, cv, cpos, p0, x0row, join=None, pre=None, bf16=False):
        """backbone() on tensors only (no host values: the drafter's CUDA graph runs it): context ring ck / cv / cpos,
        p0 the anchor position (0-d int64), x0row its embedding row [1, H] fp32. join(): called before the ring is
        first read (the graph's side-stream fold). Lanes (draft_batch, fused path): p0 [L], x0row [L, H], rings
        [L, NL, ..] -> [L x 8, H]. pre: (X, cs) from _pro (fused path); bf16: h as self.dt (the last norm's own
        cast, what lattice casts it to)."""
        w, dt, mm = self.w, self.dt, self._mm
        L = len(p0) if p0.dim() else 0
        if pre is not None:
            X, cs = pre
        else:
            pos = (p0[:, None] + torch.arange(BLOCK, device=self.dev)).reshape(-1) if L else \
                p0 + torch.arange(BLOCK, device=self.dev)
            cs = cos_sin(pos, self.dev)  # (every layer's q and k rows sit at these positions)
            X = torch.cat((x0row[:, None], self.mask_row.expand(L, BLOCK - 1, H)), 1).reshape(L * BLOCK, H) if L \
                else torch.cat((x0row, self.mask_row.expand(BLOCK - 1, H)))
        fused = FUSE and X.is_cuda  # (attend: one split-key kernel + its combine; drafts differ by fp32 rounding)
        assert fused or not L
        if not fused:  # context visibility: slot filled, before the anchor, inside each query's window (2047 left)
            if join is not None:
                join, _ = None, join()
            ok = (cpos >= 0) & (cpos < p0) & (pos[:, None] - cpos[None] < WIN)        # [8, WIN]
            ok = torch.cat((ok, torch.ones(BLOCK, BLOCK, dtype=torch.bool, device=self.dev).tril()), 1)
        a, a2 = norm(X, w['layers.0.input_layernorm.weight'], dt2=dt)
        for li in range(NL):
            P = f'layers.{li}.'
            delta = mm(a2, P + 'attention_conv.kernel_projection.weight').view(-1, 2, 2, H // GROUP)
            base = w[P + 'attention_conv.base_kernel']
            a = self.conv(a, delta[:, 0], base[0], dt=dt)
            qkv = mm(a, P + 'self_attn.qkv')
            v = qkv[:, (NQ + NKV) * HD:].view(-1, NKV, HD)
            if fused:  # q and k heads normed + roped in one launch (per-head weights: w[P + 'qk_norm'])
                qk = norm(qkv[:, :(NQ + NKV) * HD].view(-1, NQ + NKV, 1, HD), w[P + 'qk_norm'], cs, dt)[:, :, 0]
                q, k = qk[:, :NQ], qk[:, NQ:]
            else:
                q, k = qkv[:, :(NQ + NKV) * HD].split([NQ * HD, NKV * HD], -1)
                q = norm(q.view(-1, NQ, HD), w[P + 'self_attn.q_norm.weight'], cs, dt)
                k = norm(k.view(-1, NKV, HD), w[P + 'self_attn.k_norm.weight'], cs, dt)
            if join is not None and li == 0:
                join()
            o = attend(q, ck[:, li] if L else ck[li], cv[:, li] if L else cv[li], k, v, cpos, p0, dt) if fused else \
                self._attend(q, ck[li], cv[li], k, v, ok, dt)
            o = mm(o, P + 'self_attn.o_proj.weight')
            X, a, a2 = self.conv(o, delta[:, 1], base[1], res=X, nw=w[P + 'post_attention_layernorm.weight'])
            delta = mm(a2, P + 'mlp_conv.kernel_projection.weight').view(-1, 2, 2, H // GROUP)
            base = w[P + 'mlp_conv.base_kernel']
            a = self.conv(a, delta[:, 0], base[0], dt=dt)
            gu = mm(a, P + 'mlp.gu')
            y = mm(silu_mul(gu), P + 'mlp.down_proj.weight')
            X, a, a2 = self.conv(y, delta[:, 1], base[1], res=X,
                                 nw=w[f'layers.{li + 1}.input_layernorm.weight' if li + 1 < NL else 'norm.weight'])
        return a2 if bf16 and fused else a

    def _pro(self, p0, d0, x0row, io=None):
        """The graph round's prologue in one launch (~10 small ones in torch): -> (X, block cs), fold cs, as _backbone
        and _fold would build them from p0 / d0 (0-d, or [L] lanes) and the anchors' rows x0row [L, H] fp32. io =
        (src, dst): first the staging src (pinned) into the device inputs dst (uint8, same size; p0 / d0 / x0row then
        views of src)."""
        L = len(p0) if p0.dim() else 1
        X = torch.empty(L * BLOCK, H, device=self.dev)
        t = torch.empty(4, L * BLOCK, HD // 2, device=self.dev)
        assert x0row.stride(1) == 1 and self.mask_row.is_contiguous()
        src, dst = (a.view(torch.int32) for a in io) if io else (X, X)
        assert src.shape == dst.shape
        nw = triton.next_power_of_2(triton.cdiv(len(src), L * BLOCK))
        _pro_k[(L * BLOCK,)](p0, d0, _inv(self.dev), x0row, self.mask_row, X, t, p0.stride(0) if p0.dim() else 0,
                             d0.stride(0) if d0.dim() else 0, x0row.stride(0), L * BLOCK, src, dst, len(src), HN=H,
                             HD2=HD // 2, BLK=BLOCK, CW=nw, COPY=io is not None, num_warps=4, launch_pdl=PDL)
        return (X, (t[0], t[1])), (t[2], t[3])

    @staticmethod
    def _attend(q, ck, cv, k, v, ok, dt):
        """The block's attention, torch: q [8, NQ, HD], ring ck / cv [WIN, NKV, HD], the block's k / v [8, NKV, HD],
        visibility ok [8, WIN + 8] -> [8, NQ x HD] in dtype dt."""
        # GQA as [kv head, (q head in group, row), d] batches, so keys aren't repeated per q head
        keys = torch.cat((ck, k)).float().permute(1, 2, 0)                      # [NKV, 128, WIN + 8]
        vals = torch.cat((cv, v)).float().transpose(0, 1)                       # [NKV, WIN + 8, 128]
        G = NQ // NKV
        qg = q.float().view(BLOCK, NKV, G, HD).permute(1, 2, 0, 3).reshape(NKV, G * BLOCK, HD)
        s = (qg @ keys * HD ** -0.5).view(NKV, G, BLOCK, -1).masked_fill(~ok, float('-inf')).softmax(-1)
        # P V split along the keys into SPLIT batches summed after (one [64, 2056] x [2056, 128] product per head
        # filled ~8 CTAs: 60 -> 25 us per layer on the GPU)
        n = s.shape[-1] // SPLIT
        o = torch.bmm(s.view(NKV, G * BLOCK, SPLIT, n).transpose(1, 2).reshape(NKV * SPLIT, G * BLOCK, n),
                      vals.reshape(NKV * SPLIT, n, HD)).view(NKV, SPLIT, G * BLOCK, HD).sum(1)
        return o.view(NKV, G, BLOCK, HD).permute(2, 0, 1, 3).reshape(BLOCK, NQ * HD).to(dt)

    # ---------------------------------------------------------------- selector
    def logits(self, h):
        if callable(self.lm_head):
            return self.lm_head(h).float()
        return (h.to(self.lm_head.dtype) @ self.lm_head.T).float()

    def lattice(self, h, x0, hx=None):
        """h [k, H] draft rows (positions p+1 ..), x0 -> (cand [k, 16], S [k, 16, 16]): S[j, a, c] scores candidate c of
        row j after candidate a of row j - 1 (row 0: every predecessor is x0). hx: the graph round's extra-row count
        (the vocab-subset head, when on). Lanes (draft_batch): x0 [L] (and hx [L]), h L blocks of k rows."""
        hb = h.to(torch.bfloat16).contiguous()  # (one cast for the head and the hidden projection)
        hp = lambda: self._mmt(hb if self.dt == torch.bfloat16 else h.to(self.dt).contiguous(),  # noqa: E731
                               self.w['candidate_selector.hidden_projection.weight'])
        side = getattr(self, 'side', None) if FUSE and h.is_cuda else None
        if side is not None:  # the hidden projection beside the head's GEMM (joined before the head's top-k)
            cur = torch.cuda.current_stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                g = hp()
            g.record_stream(cur)
        if hx is not None:
            u, cand = self._sub_top(hb, hx)
        elif len(h) > 16 and self.head8 is not None:  # (draft_batch: the head's own GEMM with _tile's tiles)
            lg = torch.empty(len(h), len(self.head8[0]), device=h.device)
            lg = self.fp8.gemm(hb, *self.head8, out=lg, tile=self._tile(len(h), len(lg[0]), H))
            if side is not None:
                cur.wait_stream(side)
            u, cand = top(lg)
        else:
            lg = self.logits(h)
            if side is not None:
                cur.wait_stream(side)
            u, cand = top(lg)
        if side is None:
            g = hp()
        x0 = torch.as_tensor(x0, device=cand.device)
        L = len(x0) if x0.dim() else 1
        if FUSE and cand.is_cuda:  # (A and B gathered, widened, A scaled, in one launch: ~8 in torch; g widened there)
            pc, sc = (self.w[f'candidate_selector.{s}_codebook'] for s in ('predecessor', 'successor'))
            A, B = (torch.empty(len(cand), K, R, device=cand.device) for _ in range(2))
            assert cand.is_contiguous() and g.is_contiguous() and pc.stride(1) == sc.stride(1) == 1
            _lat_k[(len(cand), K)](cand, x0, g, pc, sc, A, B, pc.stride(0), sc.stride(0),
                                   x0.stride(0) if x0.dim() else 0, N=len(cand) // L, C=K, R=R, num_warps=1,
                                   launch_pdl=PDL)
            return cand, u[:, None, :] + A @ B.transpose(1, 2)
        g = g.float()
        pred = torch.cat((x0.view(L, 1, 1).expand(L, 1, K), cand.view(L, -1, K)[:, :-1]), 1).view(-1, K)  # x0: int, 0-d
        A = self.w['candidate_selector.predecessor_codebook'].index_select(0, pred.reshape(-1)).view(*pred.shape, R) \
            .float() * g[:, None]                                                                         # [k, 16, R]
        B = self.w['candidate_selector.successor_codebook'].index_select(0, cand.reshape(-1)).view(*cand.shape, R) \
            .float()                                                                                       # [k, 16, R]
        return cand, u[:, None, :] + A @ B.transpose(1, 2)

    @torch.no_grad()
    def draft(self, st, x0, k=BLOCK - 1, temperature=0.0, gen=None, noise=None):
        """k <= 7 drafts after anchor x0 at position st.n: the greedy walk, or draws at the temperature. noise: the
        target sampler's own Gumbel noise, so a draft agrees with the target's sample whenever the two distributions do
        (spec.Runner): (seed, step0) = spec.gumbel(seed, step0 + j, ids) for draft row j, or a callable noise(k) ->
        Gumbel rows [k, V] on the device (the host sampler's); None: drawn from gen. On CUDA the round is one CUDA graph
        (_graph_draft) unless sampled from gen. The walk runs on the device with one host read at the end."""
        assert 0 < k < BLOCK
        if temperature > 0 and callable(noise):
            noise = noise(k)
        if self.graph and (temperature <= 0 or noise is not None):
            return self._graph_draft(st, x0, k, temperature, noise)
        cand, S = self.lattice(self.backbone(st, x0)[1:1 + k], x0)
        G = None
        if temperature > 0 and noise is not None:
            j = torch.arange(k, device=cand.device)[:, None]
            G = noise[:k].gather(1, cand) if torch.is_tensor(noise) else _gumbel(noise[0], noise[1] + j, cand)
        ids, q, conf = self._walk(cand, S, k, temperature, G, gen)
        out = torch.cat((ids.double(), conf.double())).tolist()  # the one host read
        return Draft([int(t) for t in out[:k]], cand.cpu(), q.cpu(), out[k:])

    def _walk(self, cand, S, k, temperature, G, gen, pk=None, L=1):
        """Candidate walk on the device -> (ids [k], q [k, 16], conf [k]); temperature: float, or a 0-d tensor (graph,
        sampled); G: Gumbel noise [k, 16] or None (then drawn from gen when sampling). pk: also fp64
        [ids | conf | cand | q] written into it (the graph round's host read). L lanes (draft_batch, fused): L blocks
        of k rows walked apart, temperature [L] (a lane at <= 0 greedy), pk [L, ..]."""
        sampled = torch.is_tensor(temperature) or temperature > 0
        if FUSE and cand.is_cuda and (G is not None or not sampled):
            S, dev = S.float().contiguous(), cand.device
            ids, q, conf = torch.empty(L * k, dtype=torch.long, device=dev), torch.empty(L * k, K, device=dev), \
                torch.empty(L * k, device=dev)
            t = temperature if torch.is_tensor(temperature) else S if not sampled else \
                torch.full((), float(temperature), device=dev)  # (greedy: t unread)
            _walk_k[(L,)](S, cand.contiguous(), G.float().contiguous() if G is not None else S, t, ids, q, conf,
                          pk if pk is not None else conf, t.stride(0) if t.dim() else 0,
                          pk.stride(0) if pk is not None and pk.dim() > 1 else 0, KN=k, C=K, SAMPLED=sampled,
                          PACK=pk is not None, num_warps=1, launch_pdl=PDL)
            return ids, q, conf
        assert L == 1
        ids, q, conf = self._walk_torch(cand, S, k, temperature, G, gen, sampled)
        if pk is not None:
            pk.copy_(torch.cat((ids.double(), conf.double(), cand.double().flatten(), q.double().flatten())))
        return ids, q, conf

    def _walk_torch(self, cand, S, k, temperature, G, gen, sampled):
        i = torch.zeros((), dtype=torch.long, device=cand.device)
        path, qs, conf = [], [], []
        for j in range(k):
            row = S[j].index_select(0, i.view(1))[0]  # (S[j, i] with a 0-d tensor index calls .item(): a sync)
            conf.append(row.softmax(-1).max())
            if not sampled:
                i = row.argmax()
                qs.append(torch.zeros(K, device=cand.device).scatter_(0, i.view(1), 1.0))  # (one_hot syncs on CUDA)
            else:
                lq = (row / temperature).log_softmax(-1)
                g = G[j] if G is not None else -torch.empty(K).exponential_(generator=gen).log().to(lq.device)
                i = (lq + g).argmax()  # Gumbel-max: an exact draw from softmax(row / T)
                qs.append(lq.exp())
            path.append(i)
        return cand.gather(1, torch.stack(path)[:, None])[:, 0], torch.stack(qs), torch.stack(conf)

    # ---------------------------------------------------------------- CUDA graph of a drafter round
    def _graph_draft(self, st, x0, k, temperature, noise, wait=True):
        """draft() as one CUDA graph replay (greedy, or sampled with (seed, step0) noise or noise rows [k, V]): the
        request's ring already lives in the static buffers (_own), the anchor's embedding row and the scalars go in
        with one H2D, then all 7 rows are drafted and the first k returned (row j never depends on later rows, or on
        their noise, so the first k equal a k-row draft) through one D2H."""
        sampled = temperature > 0 and ('host' if torch.is_tensor(noise) else True)
        b, n = self.gb, BLOCK - 1
        if st.lane != 0:
            self._own(st, 0)
        if self.sub is not None:
            self.note(st, (x0,))
            self.np_sc[7] = self._sub_push(st)
        key = (sampled, 'sub') if self.sub is not None and not st.wide else sampled  # (the graph: _gbody)
        dn, sc = st.dn, self.np_sc
        sc[0], sc[1], sc[2], sc[3] = st.n - dn, dn, st.n, x0
        if sampled:
            sc.view('float32')[12] = temperature
        if sampled == 'host':
            b.G[:k].copy_(noise[:k])
        elif sampled:
            sc[4], sc[5] = noise[0] & 0x7FFFFFFFFFFFFFFF, noise[1]
        host = self.embed.device.type == 'cpu'
        if host:
            self.pin_x0.copy_(self.embed[x0])
        if not self.io:  # (else the graph reads the staging itself; pinned staging is safe to rewrite: synced below)
            b.inb.copy_(self.pin_in, non_blocking=True)
        if not host:
            b.x0row.copy_(self.embed[x0])
        if key not in self.graphs:  # (after the inputs: the capture's warm-up run folds st's waiting rows)
            self._capture_all(key)
            if 'fold' not in self.graphs:  # (_settle's; captured here so Engine's warm-up rounds include it)
                self.graphs['fold'] = self._capture('fold')
        g = self.graphs[key]
        if g is None:  # capture failed: eager (from st's ring, not the staged inputs)
            return Draft(*self._eager_from_graph_inputs(st, x0, k, temperature, noise))
        g.replay()
        st.dn = 0  # (the graph wrote the waiting rows into the ring, which is st's)
        if not self.io:
            self.pin_pk.copy_(self.pk, non_blocking=True)
        return self.finish(k) if wait else k

    @torch.no_grad()
    def launch(self, st, x0, k=BLOCK - 1, temperature=0.0, noise=None):
        """draft()'s graph round queued without its host read (spec.Runner: the next round's drafter runs while the host
        finishes the current one) -> a handle for finish(), which must come before any other round of this drafter
        (the staging is shared). None: no graph round here (call draft())."""
        assert 0 < k < BLOCK
        if not self.graph or temperature > 0 and (noise is None or callable(noise)):
            return None
        return self._graph_draft(st, x0, k, temperature, noise, wait=False)

    def finish(self, h):
        """launch()'s Draft: waits for its round (the one host read; pinned: rewritten next round)."""
        if isinstance(h, Draft):  # (capture failed: the eager round's)
            return h
        k, n = h, BLOCK - 1
        torch.cuda.current_stream().synchronize()
        o = self.np_pk.copy()
        return Draft(o[:k].astype('int64').tolist(), o[2 * n:2 * n + n * K].reshape(n, K)[:k],
                     o[2 * n + n * K:].reshape(n, K)[:k], o[n:n + k].tolist())

    @torch.no_grad()
    def draft_batch(self, sts, x0s, temps, noises, k=BLOCK - 1):
        """draft() for L = 1..LANES distinct states in one round (spec.Runner's batched speculation): x0s their anchors
        (at positions st.n), temps their temperatures (<= 0: greedy), noises (seed, step0) per sampled lane (row j:
        spec.gumbel(seed, step0 + j)) or None for a greedy one -> L Drafts (draft()'s, first k rows). Each lane's
        waiting rows are folded first. On CUDA one graph per (L, sampled, subset head) over lanes 0 .. L - 1 (_bbody):
        a state keeps the lane it holds when that is < L (no copy), else takes a free one (_own); the GEMMs run over
        all L x 8 rows (17-32: _tile's 32-row tiles). Elsewhere (no graph, QW_DRAFT_FUSE=0, sampling without noise): a
        loop of draft()."""
        L = len(sts)
        assert 0 < k < BLOCK and 0 < L <= LANES and len({id(s) for s in sts}) == L
        if L == 1:
            return [self.draft(sts[0], x0s[0], k, temps[0], None, noises[0])]
        if not (self.graph and FUSE) or any(t > 0 and nz is None for t, nz in zip(temps, noises)):
            return [self.draft(s, x, k, t, None, nz) for s, x, t, nz in zip(sts, x0s, temps, noises)]
        lane = [s.lane if s.lane is not None and s.lane < L else None for s in sts]
        free = [l for l in range(L) if l not in lane]
        for i, s in enumerate(sts):
            if lane[i] is None:
                lane[i] = free.pop(0)
                self._own(s, lane[i])
        sampled = any(t > 0 for t in temps)
        sc, host = self.np_b, self.embed.device.type == 'cpu'
        for s, x0, t, nz, l in zip(sts, x0s, temps, noises, lane):
            if self.sub is not None:
                self.note(s, (x0,))
                sc[6, l] = self._sub_push(s)
            sc[0, l], sc[1, l], sc[2, l], sc[3, l] = s.n - s.dn, s.dn, s.n, x0
            sc[4, l], sc[5, l] = (nz[0] & 0x7FFFFFFFFFFFFFFF, nz[1]) if t > 0 else (0, 0)
            self.np_bt[l] = t if t > 0 else 0.0
            if host:
                self.pin_bx0[l].copy_(self.embed[x0])
        sub = self.sub is not None and not any(s.wide for s in sts)  # (after note(): it may widen one)
        b = self.lb
        if not self.io:  # (else the graph reads the staging and writes pk itself)
            b.inb.copy_(self.pin_b, non_blocking=True)  # (pinned staging: every round ends synced on its read below)
        if not host:
            b.x0row[lane] = self.embed[torch.tensor(x0s, device=self.embed.device)].float()
        key = ('b', L, sampled, sub)
        if key not in self.graphs:  # (after the inputs: the capture's warm-up run folds the waiting rows)
            self._capture_all(key)
        g = self.graphs[key]
        if g is None:  # capture failed: the same body eager
            self._bbody(key)
        else:
            g.replay()
        for s in sts:
            s.dn = 0  # (the round wrote the waiting rows into the lanes' rings, which are theirs)
        if not self.io:
            self.pin_pkb.copy_(self.pkb, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        o, n = self.pin_pkb.numpy().copy(), BLOCK - 1
        return [Draft(o[l, :k].astype('int64').tolist(), o[l, 2 * n:2 * n + n * K].reshape(n, K)[:k],
                      o[l, 2 * n + n * K:].reshape(n, K)[:k], o[l, n:n + k].tolist()) for l in lane]

    def _bbody(self, key):
        """draft_batch's round over lanes 0 .. L - 1 (key ('b', L, sampled, sub)): _gbody with a leading lane axis."""
        _, L, sampled, sub = key
        b, n = self.lb, BLOCK - 1
        self.side.wait_stream(torch.cuda.current_stream())  # the folds beside the first layer's work (as _gbody)
        with torch.cuda.stream(self.side):
            c = self._ctx(b.pt[:L].reshape(L * BLOCK, -1))
        h_ = self.hb if self.io else b  # (io: the prologue reads its inputs from the staging and copies it in)
        pre, fcs = self._pro(h_.p0[:L], h_.d0[:L], h_.x0row[:L], (self.pin_b, b.inb) if self.io else None)
        self.side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.side):
            self._fold(b.k[:L], b.v[:L], b.pos[:L], b.pt[:L], b.d0[:L], b.dn[:L], fcs, c)
        join = lambda: torch.cuda.current_stream().wait_stream(self.side)  # noqa: E731
        h = self._backbone(b.k[:L], b.v[:L], b.pos[:L], b.p0[:L], b.x0row[:L], join, pre,
                           bf16=sub and self.dt == torch.bfloat16)  # (the subset head reads h as bf16 only)
        h = h.view(L, BLOCK, H)[:, 1:].reshape(L * n, H)
        cand, S = self.lattice(h, b.x0[:L], b.hx[:L] if sub else None)
        G = None
        if sampled:
            step = (b.step[:L, None] + torch.arange(n, device=self.dev)).reshape(-1, 1)
            G = _gumbel(b.seed[:L].repeat_interleave(n)[:, None], step, cand)
        self._walk(cand, S, n, b.temp[:L] if sampled else 0.0, G, None, b.pk[:L], L)

    def _own(self, st, l=0):
        """Give st lane l's static ring (st.k / v / pos / pt become its views), so a request drafting round after
        round copies nothing in or out; lane l's previous holder, if still alive, gets its ring back in its own
        tensors. A state moving from another lane is copied lane to lane (one ring copy) and frees that lane."""
        b = self.lb
        o = self.lanes[l]() if self.lanes[l] is not None else None
        if o is not None and o is not st and o.lane == l:
            self._park(o)
        if st.lane == l:
            return
        b.k[l].copy_(st.k), b.v[l].copy_(st.v), b.pos[l].copy_(st.pos)
        if st.dn:
            b.pt[l, :st.dn].copy_(st.pt[:st.dn])
        if st.lane is None:
            st.own = (st.k, st.v, st.pos, st.pt)
        else:
            self.lanes[st.lane] = None
        st.k, st.v, st.pos, st.pt, st.lane = b.k[l], b.v[l], b.pos[l], b.pt[l], l
        self.lanes[l] = weakref.ref(st)
        if self.sub is not None:
            self.sub.done[l] = 0  # (st's own extra rows go in next)

    def _park(self, o):
        """o's ring back from its lane into its own tensors."""
        k, v, pos, pt = o.own
        k.copy_(o.k), v.copy_(o.v), pos.copy_(o.pos)
        if o.dn:
            pt = torch.empty_like(o.pt) if pt is None else pt
            pt[:o.dn].copy_(o.pt[:o.dn])
        self.lanes[o.lane] = None
        o.k, o.v, o.pos, o.pt, o.own, o.lane = k, v, pos, pt, None, None

    def _eager_from_graph_inputs(self, st, x0, k, temperature, noise):
        self._settle(st)
        cand, S = self.lattice(self.backbone(st, x0)[1:1 + k], x0)
        G = None
        if temperature > 0:
            G = noise[:k].gather(1, cand) if torch.is_tensor(noise) else \
                _gumbel(noise[0], noise[1] + torch.arange(k, device=cand.device)[:, None], cand)
        ids, q, conf = self._walk(cand, S, k, temperature, G, None)
        out = torch.cat((ids.double(), conf.double())).tolist()
        return [int(t) for t in out[:k]], cand.cpu(), q.cpu(), out[k:]

    def _gbody(self, key):
        """The graph round; key: sampled (False / True / 'host'), or (sampled, 'sub') with the vocab-subset head."""
        sampled, sub = (key[0], True) if isinstance(key, tuple) else (key, False)
        b, n = self.gb, BLOCK - 1
        join, pre, fcs, c = None, None, None, None
        if hasattr(b, 'pt') and self.dev.type == 'cuda':  # (the fold's context GEMM first: it reads only pt)
            self.side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.side):
                c = self._ctx(b.pt)
        if FUSE and self.dev.type == 'cuda':
            h_ = self.hg if self.io else b  # (io: the prologue reads its inputs from the staging and copies it in)
            pre, fcs = self._pro(h_.p0, h_.d0 if hasattr(b, 'pt') else h_.p0, h_.x0row,
                                 (self.pin_in, b.inb) if self.io else None)
        if hasattr(b, 'pt') and self.dev.type == 'cuda':
            # the fold on a side stream, beside the first layer's work up to its attention (the ring's first reader)
            self.side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.side):
                self._fold(b.k, b.v, b.pos, b.pt, b.d0, b.dn, fcs, c)
            join = lambda: torch.cuda.current_stream().wait_stream(self.side)  # noqa: E731
        elif hasattr(b, 'pt'):  # (tests build gb without the waiting-row inputs)
            self._fold(b.k, b.v, b.pos, b.pt, b.d0, b.dn)
        h = self._backbone(b.k, b.v, b.pos, b.p0, b.x0row, join, pre, bf16=sub and self.dt == torch.bfloat16)[1:]
        cand, S = self.lattice(h, b.x0, b.hx if sub else None)
        G = b.G.gather(1, cand) if sampled == 'host' else \
            _gumbel(b.seed, b.step + torch.arange(n, device=self.dev)[:, None], cand) if sampled else None
        ids, q, conf = self._walk(cand, S, n, b.temp if sampled else 0.0, G, None, getattr(b, 'pk', None))
        if not hasattr(b, 'pk'):  # (tests' gb: separate outputs)
            b.ids.copy_(ids), b.q.copy_(q), b.conf.copy_(conf), b.cand.copy_(cand)

    def _capture_all(self, key):
        """Capture key's graph and, with the vocab-subset head on, its full-head twin (a wide request's: else its first
        round would pay a capture mid-decode). Each warm-up run rewrites the same waiting rows and outputs."""
        twin = None
        if self.sub is not None and key != 'fold':
            twin = (key[:3] + (not key[3],) if key[0] == 'b' else key[0]) if isinstance(key, tuple) else \
                (key, 'sub') if key != 'host' else None
        for k in (key, twin):
            if k is not None and k not in self.graphs:
                self.graphs[k] = self._capture(k)

    def _capture(self, sampled):
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            b = self.gb
            body = (lambda: self._fold(b.k, b.v, b.pos, b.pt, b.d0, b.dn)) if sampled == 'fold' else \
                (lambda: self._bbody(sampled)) if isinstance(sampled, tuple) and sampled[0] == 'b' else \
                (lambda: self._gbody(sampled))
            # one pool for every drafter graph (never replayed at once); a new one once no graph holds it (tests clear)
            if self.bpool is None or all(g is None for g in self.graphs.values()):
                self.bpool = torch.cuda.graph_pool_handle()
            with torch.cuda.stream(side):  # first launches (compiles, lazy inits) outside the capture
                body()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.empty_cache()  # (the warm-up run's cached blocks, before the pool takes its own: VRAM is tight)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.bpool, capture_error_mode='thread_local'):
                body()
            return g
        except Exception as e:
            print(f'drafter graph capture (sampled={sampled}) failed, running eager: {type(e).__name__}: {e}'[:300],
                  flush=True)
            return None


def _gumbel(seed, step, ids):
    import spec
    return spec.gumbel(seed, step, ids)
