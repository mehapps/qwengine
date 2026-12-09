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
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn.functional as F

H, NQ, NKV, HD, NL, WIN, K, R, BLOCK = 2048, 16, 2, 128, 5, 2048, 16, 256, 8
THETA, MASK, EPS, GROUP = 1e7, 248077, 1e-6, 16
TAP_LAYERS = (19, 23, 27, 31, 35)
SPLIT = 8  # (WIN + BLOCK) % SPLIT == 0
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


def cos_sin(pos, dev):
    """rope's tables for positions pos [...] -> (cos, sin) [..., 1, 64], shared by every rot() at those positions."""
    inv = THETA ** (-torch.arange(0, HD, 2, dtype=torch.float32, device=dev) / HD)
    f = pos.to(dev)[..., None, None].float() * inv
    return f.cos(), f.sin()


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
    @triton.jit
    def _norm_k(x_ptr, w_ptr, c_ptr, s_ptr, y_ptr, sr, so, si, O, I, D: tl.constexpr, WPER: tl.constexpr,
                ROPE: tl.constexpr, EPS: tl.constexpr):
        """Row r, head h = (o, i) of x [R, O, I, D]: rms * w[o] (or w), then NeoX RoPE with row r's tables."""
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

    @triton.jit
    def _conv_k(y_ptr, d_ptr, b_ptr, r_ptr, o_ptr, sd, st, HN: tl.constexpr, G: tl.constexpr, RES: tl.constexpr):
        """Block row i of DFlash2.conv (+ the residual r)."""
        i = tl.program_id(0)
        c = tl.arange(0, HN)
        y = tl.load(y_ptr + i * HN + c).to(tl.float32)
        yp = tl.load(y_ptr + (i - 1) * HN + c, mask=(c < HN) & (i > 0), other=0.).to(tl.float32)
        d0 = tl.load(d_ptr + i * sd + c // G).to(tl.float32)
        d1 = tl.load(d_ptr + i * sd + st + c // G).to(tl.float32)
        out = (tl.load(b_ptr + c).to(tl.float32) + d0) * y + (tl.load(b_ptr + HN + c).to(tl.float32) + d1) * yp
        if RES:
            out += tl.load(r_ptr + i * HN + c)
        tl.store(o_ptr + i * HN + c, out.to(o_ptr.dtype.element_ty))

    @triton.jit
    def _walk_k(s_ptr, cand_ptr, g_ptr, t_ptr, ids_ptr, q_ptr, conf_ptr, KN: tl.constexpr, C: tl.constexpr,
                SAMPLED: tl.constexpr):
        """DFlash2._walk in one program: row j = S[j, i_{j-1}] -> conf, the next index (argmax, or Gumbel-max of
        row / T), q, the draft id."""
        c = tl.arange(0, C)
        i = tl.zeros((), tl.int32)
        for j in tl.static_range(KN):
            row = tl.load(s_ptr + j * C * C + i * C + c)
            tl.store(conf_ptr + j, 1.0 / tl.sum(tl.exp(row - tl.max(row, 0)), 0))
            if SAMPLED:
                lq = row / tl.load(t_ptr)
                lq = lq - tl.max(lq, 0)
                lq = lq - tl.log(tl.sum(tl.exp(lq), 0))
                i = tl.argmax(lq + tl.load(g_ptr + j * C + c), 0).to(tl.int32)
                tl.store(q_ptr + j * C + c, tl.exp(lq))
            else:
                i = tl.argmax(row, 0).to(tl.int32)
                tl.store(q_ptr + j * C + c, (c == i).to(tl.float32))
            tl.store(ids_ptr + j, tl.load(cand_ptr + j * C + i))


def norm(x, w, cs=None, dt=torch.float32):
    """rms(x, w) (w [D], or [O, 1, D] per x's dim -3), then RoPE with cs = cos_sin(pos) tables of x's rows when given,
    as dtype dt. x [R, D], [R, heads, D] or [R, O, I, D] with unit stride in D."""
    if not (FUSE and x.is_cuda):
        y = rms(x, w)
        return (rot(y, *cs) if cs is not None else y).to(dt)
    x4 = x[:, None, None] if x.dim() == 2 else x[:, None] if x.dim() == 3 else x
    R, O, I, D = x4.shape
    assert x4.stride(3) == 1
    y = torch.empty(x.shape, dtype=dt, device=x.device)
    c, s = (t.reshape(-1, D // 2).contiguous() for t in cs) if cs is not None else (x4, x4)
    _norm_k[(R, O * I)](x4, w, c, s, y, x4.stride(0), x4.stride(1), x4.stride(2), O, I, D=D, WPER=w.dim() > 1,
                        ROPE=cs is not None, EPS=EPS, num_warps=1 if D <= 128 else 8)
    return y


@dataclass
class Draft:
    """k drafts after an anchor. ids [k]; cand [k, 16] the candidates of each row; q [k, 16] the law each draft was
    drawn from over its row's candidates (one-hot when greedy); conf [k] = max softmax of that row at T = 1, a function
    of the drafts before it only (spec.Gate)."""
    ids: list
    cand: torch.Tensor
    q: torch.Tensor
    conf: list


class State:
    """Per-sequence drafter context: per layer a ring of the last WIN context rows' K (normed, roped) and V, slot
    pos % WIN, with the position held in each slot (-1 = empty); n = context length (= the next anchor's position).
    Bounded at any context length: 5 x 2 x 2048 x 2 x 128 x 2 B = 10 MiB in bf16. With the drafter graph, up to
    BLOCK appended rows wait as taps (pt[:dn], positions n - dn .. n - 1) and the next round's graph writes them."""

    def __init__(self, dev, dt, start=0):
        self.k = torch.zeros(NL, WIN, NKV, HD, dtype=dt, device=dev)
        self.v = torch.zeros(NL, WIN, NKV, HD, dtype=dt, device=dev)
        self.pos = torch.full((WIN,), -1, dtype=torch.int64, device=dev)
        self.n, self.pt, self.dn = start, None, 0


class DFlash2:
    def __init__(self, lm_head, embed, path=PATH, device='cpu', dtype=torch.bfloat16):
        """lm_head: the target's [V, 2048] weight, or a callable h [N, 2048] -> logits [N, V]; embed: the target's
        token embedding [V, 2048] (may stay on the host: rows are gathered)."""
        import ref
        ck = ref.Checkpoint([os.path.join(path, 'model.safetensors')])
        self.dev, self.dt = torch.device(device), dtype
        self.w = {n: ck.raw(n).to(self.dev, dtype) for n in ck.loc}
        for L in range(NL):  # one GEMM for q, k, v
            p = f'layers.{L}.self_attn.'
            self.w[p + 'qkv'] = torch.cat([self.w.pop(p + f'{n}_proj.weight') for n in 'qkv'])
        # context rows: every layer's K | V in one GEMM, k_norm weights stacked (extend / _fold)
        self.w['kv'] = torch.cat([self.w[f'layers.{L}.self_attn.qkv'][NQ * HD:] for L in range(NL)])
        for L in range(NL):  # gate | up in one GEMM
            p = f'layers.{L}.mlp.'
            self.w[p + 'gu'] = torch.cat([self.w.pop(p + 'gate_proj.weight'), self.w.pop(p + 'up_proj.weight')])
        self.mm = lambda x, w: x @ w.T  # x [n, in] bf16 @ w [out, in].T; Runner gives the GPU its GEMM kernel
        self.w['k_norm'] = torch.stack([self.w[f'layers.{L}.self_attn.k_norm.weight'] for L in range(NL)])[:, None]
        self.lm_head, self.embed, self.V = lm_head, embed, len(embed)
        self.mask_row = self.rows(torch.tensor([MASK]))[0]
        # drafter round as a CUDA graph (QW_DRAFT_GRAPH=0: eager): static inputs / outputs, one graph per sampling mode
        self.graph = self.dev.type == 'cuda' and os.environ.get('QW_DRAFT_GRAPH', '1') != '0'
        self.graphs = {}
        if self.graph:
            z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=self.dev)  # noqa: E731
            st = State(self.dev, dtype)
            self.gb = SimpleNamespace(k=st.k, v=st.v, pos=st.pos, x0row=z(1, H), p0=z((), dt=torch.long),
                                      x0=z((), dt=torch.long), temp=z(()) + 1, seed=z((), dt=torch.long),
                                      step=z((), dt=torch.long), ids=z(BLOCK - 1, dt=torch.long), q=z(BLOCK - 1, K),
                                      conf=z(BLOCK - 1), cand=z(BLOCK - 1, K, dt=torch.long),
                                      G=z(BLOCK - 1, len(embed)),  # host-sampled requests' noise rows (7 MB)
                                      pt=z(BLOCK, len(TAP_LAYERS) * H, dt=dtype), d0=z((), dt=torch.long), dn=z((), dt=torch.long))

    def rows(self, ids):
        return self.embed[ids.cpu() if self.embed.device.type == 'cpu' else ids].to(self.dev, torch.float32)

    def state(self, start=0):
        return State(self.dev, self.dt, start)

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

    def _kv(self, taps, pos):
        """Context rows' K (normed, roped) and V of every layer: taps [n, 5 x 2048], pos [n] -> [NL, n, NKV, HD] x 2."""
        c = norm(self.mm(taps.to(self.dev, self.dt).contiguous(), self.w['fc.weight']), self.w['hidden_norm.weight'],
                 dt=self.dt)
        kv = self.mm(c, self.w['kv']).view(-1, NL, 2, NKV, HD)
        k = norm(kv[:, :, 0], self.w['k_norm'], cos_sin(pos[:, None], self.dev), self.dt)
        return k.transpose(0, 1), kv[:, :, 1].transpose(0, 1)

    def _write(self, st, taps, pos):
        slot = pos % WIN
        st.k[:, slot], st.v[:, slot] = self._kv(taps, pos)
        st.pos[slot] = pos

    def _settle(self, st):
        """Write st's waiting rows now (eager)."""
        if st.dn:
            d, st.dn = st.dn, 0
            self._write(st, st.pt[:d], torch.arange(st.n - d, st.n, device=self.dev))

    def _fold(self, ck, cv, cpos, pt, d0, dn):
        """extend() on tensors only (the graph round): the first dn rows of pt [BLOCK, 5 x 2048] at positions d0 ..;
        the others leave their slots as they are (BLOCK consecutive positions: distinct slots)."""
        pos = d0 + torch.arange(BLOCK, device=self.dev)
        slot, ok = pos % WIN, torch.arange(BLOCK, device=self.dev) < dn
        k, v = self._kv(pt, pos)
        m = ok[None, :, None, None]
        ck[:, slot], cv[:, slot] = torch.where(m, k, ck[:, slot]), torch.where(m, v, cv[:, slot])
        cpos[slot] = torch.where(ok, pos, cpos[slot])

    # ---------------------------------------------------------------- backbone
    def conv(self, y, delta, base, res=None, dt=torch.float32):
        """Two-tap grouped conv along the block: y [8, H], delta [8, 2 taps, H / 16], base [2 taps, H] (+ res [8, H]
        fp32) -> dt."""
        if FUSE and y.is_cuda:
            assert y.is_contiguous() and base.is_contiguous() and delta.stride(2) == 1
            out = torch.empty(BLOCK, H, dtype=dt, device=y.device)
            _conv_k[(BLOCK,)](y, delta, base, res if res is not None else y, out, delta.stride(0), delta.stride(1),
                              HN=H, G=GROUP, RES=res is not None, num_warps=8)
            return out
        out = self._conv(y, delta, base)
        return (out if res is None else res + out).to(dt)

    def _conv(self, y, delta, base):
        c = base.float().view(2, H // GROUP, GROUP) + delta.float()[..., None]       # [8, 2, groups, 16]
        y = y.float().view(BLOCK, H // GROUP, GROUP)
        prev = torch.cat((torch.zeros_like(y[:1]), y[:-1]))
        return (c[:, 0] * y + c[:, 1] * prev).view(BLOCK, H)

    @torch.no_grad()
    def backbone(self, st, x0):
        """-> normed h [8, H] fp32 for anchor x0 at position st.n."""
        self._settle(st)
        return self._backbone(st.k, st.v, st.pos, torch.tensor(st.n, device=self.dev), self.rows(torch.tensor([x0])))

    def _backbone(self, ck, cv, cpos, p0, x0row):
        """backbone() on tensors only (no host values: the drafter's CUDA graph runs it): context ring ck / cv / cpos,
        p0 the anchor position (0-d int64), x0row its embedding row [1, H] fp32."""
        w, dt, mm = self.w, self.dt, self.mm
        pos = p0 + torch.arange(BLOCK, device=self.dev)
        cs = cos_sin(pos, self.dev)  # (every layer's q and k rows sit at these positions)
        X = torch.cat((x0row, self.mask_row.expand(BLOCK - 1, H)))
        # context visibility: slot filled, before the anchor, inside each query's window (window_left = 2047)
        ok = (cpos >= 0) & (cpos < p0) & (pos[:, None] - cpos[None] < WIN)        # [8, WIN]
        ok = torch.cat((ok, torch.ones(BLOCK, BLOCK, dtype=torch.bool, device=self.dev).tril()), 1)
        for L in range(NL):
            P = f'layers.{L}.'
            a = norm(X, w[P + 'input_layernorm.weight'])
            delta = mm(a.to(dt), w[P + 'attention_conv.kernel_projection.weight']).view(BLOCK, 2, 2, H // GROUP)
            base = w[P + 'attention_conv.base_kernel']
            a = self.conv(a, delta[:, 0], base[0], dt=dt)
            q, k, v = mm(a, w[P + 'self_attn.qkv']).split([NQ * HD, NKV * HD, NKV * HD], -1)
            q = norm(q.view(BLOCK, NQ, HD), w[P + 'self_attn.q_norm.weight'], cs, dt)
            k = norm(k.view(BLOCK, NKV, HD), w[P + 'self_attn.k_norm.weight'], cs, dt)
            # GQA as [kv head, (q head in group, row), d] batches, so keys aren't repeated per q head
            keys = torch.cat((ck[L], k)).float().permute(1, 2, 0)                      # [NKV, 128, WIN + 8]
            vals = torch.cat((cv[L], v.view(BLOCK, NKV, HD))).float().transpose(0, 1)   # [NKV, WIN + 8, 128]
            G = NQ // NKV
            qg = q.float().view(BLOCK, NKV, G, HD).permute(1, 2, 0, 3).reshape(NKV, G * BLOCK, HD)
            s = (qg @ keys * HD ** -0.5).view(NKV, G, BLOCK, -1).masked_fill(~ok, float('-inf')).softmax(-1)
            # P V split along the keys into SPLIT batches summed after (one [64, 2056] x [2056, 128] product per head
            # filled ~8 CTAs: 60 -> 25 us per layer on the GPU)
            n = s.shape[-1] // SPLIT
            o = torch.bmm(s.view(NKV, G * BLOCK, SPLIT, n).transpose(1, 2).reshape(NKV * SPLIT, G * BLOCK, n),
                          vals.reshape(NKV * SPLIT, n, HD)).view(NKV, SPLIT, G * BLOCK, HD).sum(1)
            o = o.view(NKV, G, BLOCK, HD).permute(2, 0, 1, 3)
            o = mm(o.reshape(BLOCK, NQ * HD).to(dt), w[P + 'self_attn.o_proj.weight'])
            X = self.conv(o, delta[:, 1], base[1], res=X)
            a = norm(X, w[P + 'post_attention_layernorm.weight'])
            delta = mm(a.to(dt), w[P + 'mlp_conv.kernel_projection.weight']).view(BLOCK, 2, 2, H // GROUP)
            base = w[P + 'mlp_conv.base_kernel']
            a = self.conv(a, delta[:, 0], base[0], dt=dt)
            gu = mm(a, w[P + 'mlp.gu'])
            y = mm(F.silu(gu[:, :gu.shape[1] // 2]) * gu[:, gu.shape[1] // 2:], w[P + 'mlp.down_proj.weight'])
            X = self.conv(y, delta[:, 1], base[1], res=X)
        return norm(X, w['norm.weight'])

    # ---------------------------------------------------------------- selector
    def logits(self, h):
        if callable(self.lm_head):
            return self.lm_head(h).float()
        return (h.to(self.lm_head.dtype) @ self.lm_head.T).float()

    def lattice(self, h, x0):
        """h [k, H] draft rows (positions p+1 ..), x0 -> (cand [k, 16], S [k, 16, 16]): S[j, a, c] scores candidate c of
        row j after candidate a of row j - 1 (row 0: every predecessor is x0)."""
        u, cand = self.logits(h).topk(K, -1)
        g = self.mm(h.to(self.dt).contiguous(), self.w['candidate_selector.hidden_projection.weight']).float()       # [k, R]
        pred = torch.cat((torch.as_tensor(x0, device=cand.device).expand(1, K), cand[:-1]))  # x0: int or 0-d
        A = self.w['candidate_selector.predecessor_codebook'][pred].float() * g[:, None]           # [k, 16, R]
        B = self.w['candidate_selector.successor_codebook'][cand].float()                          # [k, 16, R]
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

    def _walk(self, cand, S, k, temperature, G, gen):
        """Candidate walk on the device -> (ids [k], q [k, 16], conf [k]); temperature: float, or a 0-d tensor (graph,
        sampled); G: Gumbel noise [k, 16] or None (then drawn from gen when sampling)."""
        sampled = torch.is_tensor(temperature) or temperature > 0
        if FUSE and cand.is_cuda and (G is not None or not sampled):
            S, dev = S.float().contiguous(), cand.device
            ids, q, conf = torch.empty(k, dtype=torch.long, device=dev), torch.empty(k, K, device=dev), \
                torch.empty(k, device=dev)
            t = temperature if torch.is_tensor(temperature) else torch.full((), float(temperature or 1.0), device=dev)
            _walk_k[(1,)](S, cand.contiguous(), G.float().contiguous() if G is not None else S, t, ids, q, conf, KN=k,
                          C=K, SAMPLED=sampled, num_warps=1)
            return ids, q, conf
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
    def _graph_draft(self, st, x0, k, temperature, noise):
        """draft() as one CUDA graph replay (greedy, or sampled with (seed, step0) noise or noise rows [k, V]): the
        request's context ring is copied into static buffers (~10 MiB), the anchor's embedding row and the scalars
        filled, then all 7 rows are drafted and the first k returned (row j never depends on later rows, or on their
        noise, so the first k equal a k-row draft)."""
        sampled = temperature > 0 and ('host' if torch.is_tensor(noise) else True)
        if sampled not in self.graphs:
            self.graphs[sampled] = self._capture(sampled)
        g = self.graphs[sampled]
        if g is None:  # capture failed: eager
            return Draft(*self._eager_from_graph_inputs(st, x0, k, temperature, noise))
        b, dn = self.gb, st.dn
        b.k.copy_(st.k), b.v.copy_(st.v), b.pos.copy_(st.pos)
        if dn:  # the waiting rows: the graph writes them into the ring before drafting
            b.pt[:dn].copy_(st.pt[:dn])
        b.d0.fill_(st.n - dn), b.dn.fill_(dn)
        b.x0row.copy_(self.rows(torch.tensor([x0])))
        b.p0.fill_(st.n), b.x0.fill_(x0)
        if sampled == 'host':
            b.temp.fill_(temperature), b.G[:k].copy_(noise[:k])
        elif sampled:
            b.temp.fill_(temperature), b.seed.fill_(noise[0] & 0x7FFFFFFFFFFFFFFF), b.step.fill_(noise[1])
        g.replay()
        if dn:  # (the ring with the rows written goes back to the request)
            st.k.copy_(b.k), st.v.copy_(b.v), st.pos.copy_(b.pos)
            st.dn = 0
        out = torch.cat((b.ids.double(), b.conf.double())).tolist()  # the one host read
        return Draft([int(t) for t in out[:k]], b.cand[:k].cpu(), b.q[:k].cpu(), out[BLOCK - 1:BLOCK - 1 + k])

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

    def _gbody(self, sampled):
        b, n = self.gb, BLOCK - 1
        if hasattr(b, 'pt'):  # (tests build gb without the waiting-row inputs)
            self._fold(b.k, b.v, b.pos, b.pt, b.d0, b.dn)
        h = self._backbone(b.k, b.v, b.pos, b.p0, b.x0row)[1:]
        cand, S = self.lattice(h, b.x0)
        G = b.G.gather(1, cand) if sampled == 'host' else \
            _gumbel(b.seed, b.step + torch.arange(n, device=self.dev)[:, None], cand) if sampled else None
        ids, q, conf = self._walk(cand, S, n, b.temp if sampled else 0.0, G, None)
        b.ids.copy_(ids), b.q.copy_(q), b.conf.copy_(conf), b.cand.copy_(cand)

    def _capture(self, sampled):
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):  # first launches (compiles, lazy inits) outside the capture
                self._gbody(sampled)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, capture_error_mode='thread_local'):
                self._gbody(sampled)
            return g
        except Exception as e:
            print(f'drafter graph capture (sampled={sampled}) failed, running eager: {type(e).__name__}: {e}'[:300],
                  flush=True)
            return None


def _gumbel(seed, step, ids):
    import spec
    return spec.gumbel(seed, step, ids)
