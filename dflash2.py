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
    inv = THETA ** (-torch.arange(0, HD, 2, dtype=torch.float32, device=x.device) / HD)
    f = pos.to(x.device)[..., None, None].float() * inv
    c, s = f.cos(), f.sin()
    a, b = x.float()[..., :HD // 2], x.float()[..., HD // 2:]
    return torch.cat((a * c - b * s, b * c + a * s), -1)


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
    Bounded at any context length: 5 x 2 x 2048 x 2 x 128 x 2 B = 10 MiB in bf16."""

    def __init__(self, dev, dt, start=0):
        self.k = torch.zeros(NL, WIN, NKV, HD, dtype=dt, device=dev)
        self.v = torch.zeros(NL, WIN, NKV, HD, dtype=dt, device=dev)
        self.pos = torch.full((WIN,), -1, dtype=torch.int64, device=dev)
        self.n = start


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
                                      G=z(BLOCK - 1, len(embed)))  # host-sampled requests' noise rows (7 MB)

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
        taps = taps.reshape(len(taps), -1)[len(taps) - min(len(taps), n, WIN):]
        pos = torch.arange(st.n + n - len(taps), st.n + n, device=self.dev)
        if len(taps):
            c = rms(taps.to(self.dev, self.dt) @ self.w['fc.weight'].T, self.w['hidden_norm.weight']).to(self.dt)
            slot = pos % WIN
            for L in range(NL):
                p = f'layers.{L}.self_attn.'
                kv = (c @ self.w[p + 'qkv'][NQ * HD:].T).view(-1, 2, NKV, HD)
                st.k[L, slot] = rope(rms(kv[:, 0], self.w[p + 'k_norm.weight']), pos).to(self.dt)
                st.v[L, slot] = kv[:, 1]
            st.pos[slot] = pos
        st.n += n

    # ---------------------------------------------------------------- backbone
    def conv(self, y, delta, base):
        """Two-tap grouped conv along the block: y [8, H], delta [8, 2 taps, H / 16], base [2 taps, H]."""
        c = base.float().view(2, H // GROUP, GROUP) + delta.float()[..., None]       # [8, 2, groups, 16]
        y = y.float().view(BLOCK, H // GROUP, GROUP)
        prev = torch.cat((torch.zeros_like(y[:1]), y[:-1]))
        return (c[:, 0] * y + c[:, 1] * prev).view(BLOCK, H)

    @torch.no_grad()
    def backbone(self, st, x0):
        """-> normed h [8, H] fp32 for anchor x0 at position st.n."""
        return self._backbone(st.k, st.v, st.pos, torch.tensor(st.n, device=self.dev), self.rows(torch.tensor([x0])))

    def _backbone(self, ck, cv, cpos, p0, x0row):
        """backbone() on tensors only (no host values: the drafter's CUDA graph runs it): context ring ck / cv / cpos,
        p0 the anchor position (0-d int64), x0row its embedding row [1, H] fp32."""
        w, dt = self.w, self.dt
        pos = p0 + torch.arange(BLOCK, device=self.dev)
        X = torch.cat((x0row, self.mask_row.expand(BLOCK - 1, H)))
        # context visibility: slot filled, before the anchor, inside each query's window (window_left = 2047)
        ok = (cpos >= 0) & (cpos < p0) & (pos[:, None] - cpos[None] < WIN)        # [8, WIN]
        ok = torch.cat((ok, torch.ones(BLOCK, BLOCK, dtype=torch.bool, device=self.dev).tril()), 1)
        for L in range(NL):
            P = f'layers.{L}.'
            a = rms(X, w[P + 'input_layernorm.weight'])
            delta = (a.to(dt) @ w[P + 'attention_conv.kernel_projection.weight'].T).view(BLOCK, 2, 2, H // GROUP)
            base = w[P + 'attention_conv.base_kernel']
            a = self.conv(a, delta[:, 0], base[0]).to(dt)
            q, k, v = (a @ w[P + 'self_attn.qkv'].T).split([NQ * HD, NKV * HD, NKV * HD], -1)
            q = rope(rms(q.view(BLOCK, NQ, HD), w[P + 'self_attn.q_norm.weight']), pos).to(dt)
            k = rope(rms(k.view(BLOCK, NKV, HD), w[P + 'self_attn.k_norm.weight']), pos).to(dt)
            rep = lambda t: t[:, :, None].expand(-1, NKV, NQ // NKV, HD).reshape(-1, NQ, HD)  # noqa: E731 (GQA)
            keys = rep(torch.cat((ck[L], k)))                                           # [WIN + 8, 16, 128]
            vals = rep(torch.cat((cv[L], v.view(BLOCK, NKV, HD))))
            s = torch.einsum('qhd,khd->hqk', q.float(), keys.float()) * HD ** -0.5
            o = torch.einsum('hqk,khd->qhd', s.masked_fill(~ok, float('-inf')).softmax(-1), vals.float())
            o = o.reshape(BLOCK, NQ * HD).to(dt) @ w[P + 'self_attn.o_proj.weight'].T
            X = X + self.conv(o, delta[:, 1], base[1])
            a = rms(X, w[P + 'post_attention_layernorm.weight'])
            delta = (a.to(dt) @ w[P + 'mlp_conv.kernel_projection.weight'].T).view(BLOCK, 2, 2, H // GROUP)
            base = w[P + 'mlp_conv.base_kernel']
            a = self.conv(a, delta[:, 0], base[0]).to(dt)
            y =(F.silu(a @ w[P + 'mlp.gate_proj.weight'].T) * (a @ w[P + 'mlp.up_proj.weight'].T)) \
                @ w[P + 'mlp.down_proj.weight'].T
            X = X + self.conv(y, delta[:, 1], base[1])
        return rms(X, w['norm.weight'])

    # ---------------------------------------------------------------- selector
    def logits(self, h):
        if callable(self.lm_head):
            return self.lm_head(h).float()
        return (h.to(self.lm_head.dtype) @ self.lm_head.T).float()

    def lattice(self, h, x0):
        """h [k, H] draft rows (positions p+1 ..), x0 -> (cand [k, 16], S [k, 16, 16]): S[j, a, c] scores candidate c of
        row j after candidate a of row j - 1 (row 0: every predecessor is x0)."""
        u, cand = self.logits(h).topk(K, -1)
        g = (h.to(self.dt) @ self.w['candidate_selector.hidden_projection.weight'].T).float()       # [k, R]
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
        b = self.gb
        b.k.copy_(st.k), b.v.copy_(st.v), b.pos.copy_(st.pos)
        b.x0row.copy_(self.rows(torch.tensor([x0])))
        b.p0.fill_(st.n), b.x0.fill_(x0)
        if sampled == 'host':
            b.temp.fill_(temperature), b.G[:k].copy_(noise[:k])
        elif sampled:
            b.temp.fill_(temperature), b.seed.fill_(noise[0] & 0x7FFFFFFFFFFFFFFF), b.step.fill_(noise[1])
        g.replay()
        out = torch.cat((b.ids.double(), b.conf.double())).tolist()  # the one host read
        return Draft([int(t) for t in out[:k]], b.cand[:k].cpu(), b.q[:k].cpu(), out[BLOCK - 1:BLOCK - 1 + k])

    def _eager_from_graph_inputs(self, st, x0, k, temperature, noise):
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
