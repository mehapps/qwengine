"""The engine's Qwen4-35B-A3B forward: one sequence, a chunk of T tokens at a time, over its recurrent state (Seq) and
its page-table row into the 4-bit KV pool (kvpool.PAGE_LAYOUT). The math is ref.py's (the oracle; read it first),
restated over carried state: conv histories, DeltaNet states, the PLE n-gram context and conv history, the indexer's
unfinished group, KV and indexer keys in the pool. Phase 3 batches several sequences through the same ops.

Weights (ARCHITECTURE §3-4, §7): routed experts stay packed NVFP4 (mmap views on CPU, stacked on the GPU); dense
projections, shared experts, hyper-connection mixes and lm_head become FP8 e4m3 with a per-row scale at load (QW_FP8=0
keeps them BF16, for the per-conversion KL gate); routers, norms, PLE projections, indexer, inject weights stay BF16;
the token embedding and the PLE n-gram table stay on the host as mmap views of the checkpoint (§14.1: the CPU gathers
PLE rows; `ple_rows` is the one function a pinned-memory GPU gather would replace). MTP is not loaded. QWEN_EDIT
applies ref.edited's output projection y - s B (B^T y) after each edited writer.

Two paths over the same math. Torch (`core`, ops in OPS: fp32, runs on CPU; each op's docstring is the contract the
kernel matches) and, on CUDA (or the Triton interpreter), the kernels of kernels/ (`_k_core`): bf16 activations, fp32
residual, hyper-connection write-backs fused into the next mix. The kernel path runs prefill one sequence at a time and
decode batched over slots (Decoder: one CUDA graph per batch size, indexer scan bucket and sampler variant; the only
host step is reading the sampled tokens and fetching their embedding and PLE rows, see Decoder).
Indexer and attention: every query attends to the top budget/4 finished 4-token groups by indexer score (FP8 group keys
read back from the pool) plus its unfinished tail group, as ref.indexer; K/V are always read back from the 4-bit pool,
so a prompt gives the same result however it is chunked.
"""
import math
import os
from itertools import chain
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import ref
from kvpool import GROUP, IK_FMT, KV_FMT, KV_GS, KV_ROT, PAGE, PAGE_LAYOUT, QSA, hadamard

HID, HC, VOCAB, EOS, IMAGE_PAD = ref.HIDDEN, ref.HC, ref.VOCAB, ref.EOS, ref.IMAGE_PAD
LM = ref.LM
F8 = torch.float8_e4m3fn
BUDGET = 2048  # tokens each query attends to besides its tail group (top 512 groups)
FP8_DENSE = os.environ.get('QW_FP8', '1') != '0'
GRAPH = os.environ.get('QW_GRAPH', '1') != '0'  # 0: decode runs eager (debugging)
PROF = os.environ.get('QW_PROF_PREFILL') == '1'  # GPU time per prefill stage in the log (kernels/common.py prof_*)
TAPS = (20, 24, 28, 32, 36)  # DFlash2's taps: the attention input (after hc mix) of these layers (dflash2.TAP_LAYERS + 1)
TAP_ROWS = 2048              # a prefill chunk hands the drafter only its last rows (dflash2.WIN)
VMAX = 16                    # rows of one speculative verify: the anchor + up to 15 drafts (spec.COPY_K)
# n per sequence of a batched verify (Decoder.verify_multi) of B = 2..4 sequences: B * n <= VMAX keeps every kernel in
# its T <= 16 configuration (fp8.tiles, hc.cfg, the MoE per-pair GEMV), so each row is bit-identical to B = 1
BSPEC_WIDTHS = {2: (4, 5, 6, 7, 8), 3: (3, 4, 5), 4: (2, 3, 4)}
LPK = 20                     # top logprobs a decode row returns (OpenAI's max top_logprobs; server.py checks it)
# K/V of the last QW_KV_BF16_WINDOW positions before each query read from a per-sequence bf16 ring instead of the 4-bit
# pool (torch path only; 0 = off). The ring holds window + one prefill chunk (QW_CHUNK) positions: ~20 KB per position.
KV_WINDOW = int(os.environ.get('QW_KV_BF16_WINDOW', 0))
RING = KV_WINDOW + int(os.environ.get('QW_CHUNK', 4096)) if KV_WINDOW else 0
ROT = {n: KV_ROT if KV_FMT[n] == 'int4' else 0 for n in 'kv'}  # Hadamard block of the stored K / V (kvpool QW_KV_ROT)
# dense weights that run as FP8 per-row (§7); every other matrix stays BF16
FP8_NAMES = ('linear_attn.in_proj_qkv.', 'linear_attn.in_proj_z.', 'linear_attn.out_proj.', 'linear_attn.in_proj_a.',
             'linear_attn.in_proj_b.', 'self_attn.q_proj.', 'self_attn.k_proj.', 'self_attn.v_proj.',
             'self_attn.o_proj.', 'shared_expert.gate_proj.', 'shared_expert.up_proj.', 'shared_expert.down_proj.',
             'input_mix_weight_down.', 'input_mix_weight_up.', 'lm_head.')
E2M1 = ref.E2M1

rms_norm, l2norm, apply_rope, layer_norm = ref.rms_norm, ref.l2norm, ref.apply_rope, ref.layer_norm


def dn_index(layer):  # DeltaNet state slot of a linear layer
    return layer - layer // 4


# ---------------------------------------------------------------------------------------------------------------------
# weights

class Lin:
    """A dense weight [out, in]: FP8 e4m3 codes q + per-row fp32 scale s, or BF16 w (q None)."""

    def __init__(self, w, dev, fp8):
        self.q = self.s = None
        if not fp8:
            self.w = w.to(dev)
            return
        q, s = [], []
        for i in range(0, len(w), 16384):  # row blocks: lm_head would be a 2 GB fp32 temp at once
            b = w[i:i + 16384].float()
            sb = b.abs().amax(1).clamp_min(1e-30) / 448
            q.append((b / sb[:, None]).to(F8))
            s.append(sb)
        self.q, self.s, self.w = torch.cat(q).to(dev), torch.cat(s).to(dev), None

    def __len__(self):
        return len(self.w if self.q is None else self.q)


class Experts:
    """One layer's 256 routed NVFP4 experts: per projection the packed e2m1 codes [E, out, in/2], e4m3 scales per 16
    [E, out, in/16] and the fp32 global scale [E]. CPU: lists of mmap views (nothing copied); GPU: stacked tensors.
    With the MoE kernel (kmoe: kernels/moe.py) only its stacked layout `k` is kept."""

    def __init__(self, ck, layer, dev, kmoe=None):
        p = f'{LM}layers.{layer}.mlp.experts'
        self.stacked, self.w, self.k = dev.type != 'cpu', {}, None
        if kmoe is not None:
            self.k = {n: t.to(dev) for n, t in kmoe.stack(ck.raw, layer, LM).items()}
            return
        for n in ('gate_proj', 'up_proj', 'down_proj'):
            codes = [ck.raw(f'{p}.{e}.{n}.weight') for e in range(256)]
            scale = [ck.raw(f'{p}.{e}.{n}.weight_scale') for e in range(256)]
            if self.stacked:
                codes, scale = torch.stack(codes).to(dev), torch.stack(scale).to(dev)
            g = torch.stack([ck.raw(f'{p}.{e}.{n}.weight_scale_2').float() for e in range(256)]).to(dev)
            self.w[n] = (codes, scale, g)
        self.e2m1 = E2M1.to(dev)

    def deq(self, n, e):
        """fp32 weights of expert e (an int) or experts e (an int64 tensor -> [len(e), out, in])."""
        codes, scale, g = self.w[n]
        if not torch.is_tensor(e):
            codes, scale, g = codes[e], scale[e], g[e]
        else:
            if self.stacked:
                codes, scale = codes[e], scale[e]
            else:
                codes, scale = (torch.stack([x[i] for i in e.tolist()]) for x in (codes, scale))
            g = g[e][:, None, None]
        c = torch.stack([codes & 15, codes >> 4], -1).flatten(-2).long()
        return self.e2m1[c] * scale.float().repeat_interleave(16, -1) * g


def load_layer(ck, layer, dev, edit):
    """Layer weights keyed as in ref.load_layer: matrices as Lin, small tensors fp32, edits under 'edit/<name>'."""
    p = f'{LM}layers.{layer}.'
    W = {}
    for n in ck.loc:
        if not n.startswith(p) or '.mlp.experts.' in n or 'ngram_embedding' in n:
            continue
        k, t = n[len(p):], ck.raw(n)
        if not t.is_floating_point():
            W[k] = t.clone().to(dev)
        elif t.dim() == 2:
            W[k] = Lin(t, dev, FP8_DENSE and any(f in k for f in FP8_NAMES))
        else:
            W[k] = t.float().to(dev)
    for n, e in edit.items():
        if n.startswith(p):
            # edit.pt stores B as transposed views (stride (1, 2048)); common.edit reads it row-major
            W['edit/' + n[len(p):]] = {'B': e['B'].float().contiguous().to(dev), 's': float(e['s'])}
    return W


# ---------------------------------------------------------------------------------------------------------------------
# ops: torch fallbacks (the contract for kernels.<name>)

OPS = {}


def op(fn):
    OPS[fn.__name__] = fn
    return fn


JIT = []  # Triton kernels this process compiled or loaded from disk, in order (mid-serving: a stall, server.py)


def _jit_hook(fn, **_):
    JIT.append(f'{fn.module.rsplit(".", 1)[-1]}.{fn.name}')


def use_kernels(dev):
    """The phase-2a kernels (kernels/, each module's docstring is its API) on CUDA, or on CPU under the Triton
    interpreter (TRITON_INTERPRET=1, tests); QW_KERNELS=0 keeps torch. Model then runs _k_core (the state layout
    changes with it: Seq(kern=True)). -> namespace of the modules, or None."""
    if os.environ.get('QW_KERNELS', '1') == '0' or (dev.type != 'cuda' and os.environ.get('TRITON_INTERPRET') != '1'):
        return None
    try:
        from kernels import common, deltanet, fp8, hc, moe, ple, qsa, sample
    except ImportError:
        return None
    import triton
    if triton.knobs.runtime.jit_post_compile_hook is None:
        triton.knobs.runtime.jit_post_compile_hook = _jit_hook
    return SimpleNamespace(common=common, deltanet=deltanet, fp8=fp8, hc=hc, moe=moe, ple=ple, qsa=qsa, sample=sample)


@op
def dense(x, lin):
    """x [T, in] fp32 @ lin.T -> [T, out] fp32 (FP8: codes times the per-row scale; BF16 as stored)."""
    if lin.q is None:
        return x @ lin.w.T.float()
    out = [(x @ lin.q[i:i + 16384].T.float()) * lin.s[i:i + 16384] for i in range(0, len(lin.q), 16384)]
    return out[0] if len(out) == 1 else torch.cat(out, 1)


@op
def causal_conv(x, hist, w, dilation=1):
    """Depthwise causal conv + SiLU of x [T, C] after history hist [(K-1)*d, C] (updated in place to the last rows)."""
    full = torch.cat([hist, x])
    hist.copy_(full[len(full) - len(hist):])
    return F.silu(F.conv1d(full.T[None], w, groups=x.shape[1], dilation=dilation)[0].T)


@op
def gated_delta(q, k, v, g, beta, S):
    """ref.gated_delta_rule from state S [H, 128, 128] (updated in place): one recurrent step for T = 1, else the
    chunked (WY) form, 64 tokens a chunk (transformers' torch_chunk_gated_delta_rule / flash-linear-attention's chunk
    kernels, as tests/test_ref.py). -> outputs [T, H, 128]."""
    if len(q) == 1:
        St = S * g[0].exp()[:, None, None]
        delta = (v[0] - torch.einsum('hk,hkv->hv', k[0], St)) * beta[0][:, None]
        St = St + k[0][:, :, None] * delta[:, None, :]
        S.copy_(St)
        return torch.einsum('hk,hkv->hv', q[0], St)[None]
    q, k, v, g, beta = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), g.T, beta.T
    St, out, T = S.clone(), [], q.shape[1]
    for a in range(0, T, 64):
        qc, kc, vc, gc, bc = q[:, a:a + 64], k[:, a:a + 64], v[:, a:a + 64], g[:, a:a + 64], beta[:, a:a + 64]
        n = qc.shape[1]
        G = gc.cumsum(-1)
        mask = torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1)
        decay = (G[:, :, None] - G[:, None, :]).masked_fill(mask, float('-inf')).exp()
        kb = kc * bc[..., None]
        A = torch.eye(n, device=q.device) + ((kb @ kc.transpose(-1, -2)) * decay).tril(-1)
        u = torch.linalg.solve_triangular(A, vc * bc[..., None], upper=False)
        w = torch.linalg.solve_triangular(A, kb * G.exp()[..., None], upper=False)
        vn = u - w @ St
        out.append((qc * G.exp()[..., None]) @ St + ((qc @ kc.transpose(-1, -2)) * decay) @ vn)
        St = St * G[:, -1:].exp()[..., None] + (kc * (G[:, -1:] - G).exp()[..., None]).transpose(-1, -2) @ vn
    S.copy_(St)
    return torch.cat(out, 1).transpose(0, 1)


@op
def experts(x, E, idx, w):
    """Routed experts: x [T, 2048], idx / w [T, 8] (renormalized weights) -> sum_j w_j expert_j(x) [T, 2048], W4A16.
    Few tokens: the chosen experts gathered (static shapes on the GPU); else one pass per expert used."""
    T = len(x)
    if T * 8 <= 64:
        e = idx.flatten()
        h = x.repeat_interleave(8, 0)[:, None, :]
        y = (F.silu(h @ E.deq('gate_proj', e).mT) * (h @ E.deq('up_proj', e).mT)) @ E.deq('down_proj', e).mT
        return (y.view(T, 8, -1) * w[..., None]).sum(1)
    out = torch.zeros_like(x)
    for e in idx.unique().tolist():
        tok, slot = (idx == e).nonzero(as_tuple=True)
        h = x[tok]
        y = (F.silu(h @ E.deq('gate_proj', e).T) * (h @ E.deq('up_proj', e).T)) @ E.deq('down_proj', e).T
        out.index_add_(0, tok, y * w[tok, slot, None])
    return out


def kv_quant(x, gs=16):
    """[..., 256] -> int4 codes [..., 128] uint8 (two's complement, low nibble = even element) and e4m3 scales
    [..., 256 / gs]: s = e4m3(amax / 7) per gs values, code = clamp(rne(x / s), -7, 7), 0 where s = 0 (ARCHITECTURE
    §14.8, the format kernels/qsa.py writes)."""
    g = x.unflatten(-1, (-1, gs))
    s = (g.abs().amax(-1) / 7).to(F8)
    sf = s.float()[..., None]
    c = torch.where(sf > 0, g / sf, 0).round().clamp(-7, 7).to(torch.int8).flatten(-2).view(torch.uint8) & 15
    return c[..., 0::2] | (c[..., 1::2] << 4), s


def kv_dequant(c, s):
    q = torch.stack([c & 15, c >> 4], -1).flatten(-2).to(torch.int8)
    q = torch.where(q > 7, q - 16, q).float()
    return (q.unflatten(-1, (s.shape[-1], -1)) * s.float()[..., None]).flatten(-2)


def f8_quant(x):
    """[..., 256] -> e4m3 values and a power-of-two fp32 scale [..., 1] per row: the smallest 2^e > amax / 448."""
    a = (x.abs().amax(-1, keepdim=True) / 448).float()
    s = ((a.view(torch.int32) & 0x7F800000) + 0x00800000).view(torch.float32)
    return (x / s).to(F8), s


def _flat(t, rpp, r):
    """Pool row index of sequence rows r (int64 device tensor) through page table t."""
    return t[r // rpp] * rpp + r % rpp


def _u8(x):
    return x.view(torch.uint8)


def _rows(pool, n, r, layer):
    """Layer `layer` of rows r of page tensor n, as a uint8 view (CPU indexing has no float8 kernels)."""
    return _u8(pool.t[n].view(-1, *PAGE_LAYOUT[n][1]))[r, layer]


@op
def kv_write(pool, t, layer, p, k, v):
    """Write K, V [T, 2, 256] of QSA layer `layer` at positions p [T] (device) into the pool in the kvpool.KV_FMT
    formats (already rotated: Model.qsa applies ROT)."""
    r = _flat(t, PAGE, p)
    for n, x in (('k', k), ('v', v)):
        c, s = kv_quant(x, KV_GS) if KV_FMT[n] == 'int4' else f8_quant(x)
        for name, y in ((n, c), (n + 's', s)):
            _u8(pool.t[name].view(-1, *PAGE_LAYOUT[name][1]))[r, layer] = _u8(y)


def kv_read(pool, t, layer, pos):
    """K, V fp32 [*pos.shape, 2, 256] at positions pos (device int64)."""
    r, out = _flat(t, PAGE, pos), []
    for n in 'kv':
        c, s = (_rows(pool, x, r, layer).view(pool.t[x].dtype) for x in (n, n + 's'))
        out.append(kv_dequant(c, s) if KV_FMT[n] == 'int4' else c.float() * s)
    return out


def ik_write(pool, t, layer, g, key):
    """Indexer group keys key [n, 128] (fp32) at groups g [n]: FP8 e4m3 with a per-key fp32 scale (amax / 448), or
    bf16 (QW_IK=bf16)."""
    r = _flat(t, PAGE // GROUP, g)
    ik = _u8(pool.t['ik'].view(-1, QSA, 128))
    if IK_FMT == 'bf16':
        ik[r, layer] = _u8(key.bfloat16())
        return
    s = key.abs().amax(-1).clamp_min(1e-30) / 448
    ik[r, layer] = _u8((key / s[:, None]).to(F8))
    pool.t['iks'].view(-1, QSA)[r, layer] = s


def ik_read(pool, t, layer, G):
    r = _flat(t, PAGE // GROUP, torch.arange(G, device=t.device))
    q = _rows(pool, 'ik', r, layer).view(pool.t['ik'].dtype).float()
    return q if IK_FMT == 'bf16' else q * pool.t['iks'].view(-1, QSA)[r, layer][:, None]


@op
def sparse_attn(pool, t, layer, q, qi, p, G, budget=BUDGET, ring=None):
    """QSA attention for queries q [T, 16, 256] (normed, roped) at positions p [T] (device), indexer queries qi
    [T, 4, 128], over the first G groups of the sequence (groups at or past a query's (p + 1) // 4 are masked):
    ref.indexer's selection (top budget/4 finished groups + the tail group) and softmax over those tokens' K/V.
    Queries in blocks so no [T, S, ...] K/V copy or [T, G] score matrix is ever whole. ring: the layer's bf16 ring
    [RING, 2, 2, 256] (KV_WINDOW): positions less than KV_WINDOW before the query are read from it. -> [T, 16, 256]."""
    T, K = len(q), min(budget // GROUP, G)
    done = (p + 1) // GROUP
    kg = ik_read(pool, t, layer, G) if G > K else None
    S = GROUP * K + GROUP - 1
    out, blk = [], max(1, (1 << 24) // (S * 512 + 4 * G))
    ar4 = torch.arange(GROUP, device=q.device)
    for a in range(0, T, blk):
        d, pb = done[a:a + blk], p[a:a + blk]
        if kg is None:  # every finished group is in budget: plain causal over [0, G)
            grp = torch.arange(K, device=q.device).expand(len(d), K)
        else:
            sc = torch.relu(torch.einsum('thd,gd->thg', qi[a:a + blk], kg)).sum(1) / math.sqrt(128)
            sc = sc.masked_fill(torch.arange(G, device=q.device)[None] >= d[:, None], float('-inf'))
            grp = sc.topk(K, -1).indices
        pos = torch.cat([(grp[..., None] * GROUP + ar4).flatten(1), GROUP * d[:, None] + ar4[:GROUP - 1]], 1)
        ok = torch.cat([(grp < d[:, None]).repeat_interleave(GROUP, 1), pos[:, GROUP * K:] <= pb[:, None]], 1)
        pos = torch.where(ok, pos, 0)
        k, v = kv_read(pool, t, layer, pos)  # [b, S, 2, 256]
        if ring is not None:
            near = (pb[:, None] - pos < KV_WINDOW)[..., None, None]
            kr = ring[pos % RING].float()
            k, v = torch.where(near, kr[..., 0, :, :], k), torch.where(near, kr[..., 1, :, :], v)
        qh = q[a:a + blk].unflatten(1, (2, 8))  # GQA: kv head j serves q heads 8j..8j+7
        s = torch.einsum('bjhd,bsjd->bjhs', qh, k) * 256 ** -0.5
        s = s.masked_fill(~ok[:, None, None], float('-inf')).softmax(-1)
        out.append(torch.einsum('bjhs,bsjd->bjhd', s, v).flatten(1, 2))
    return torch.cat(out)


@op
def sample(lg, temperature, top_p, top_k, noise):
    """One row: logits lg [V] fp32 -> token id (int64 [1], on device). temperature <= 0: greedy; else top-k, then
    top-p (drop tokens whose exclusive cumulative probability exceeds p), then argmax(p / noise) with noise [V] Exp(1)
    in vocab order (an exact draw from p; the noise depends only on seed and position: see engine.pos_noise)."""
    if not temperature or temperature <= 0:
        return lg.argmax(-1, keepdim=True)
    x, idx = lg.float() / temperature, None
    if top_k and 0 < top_k < len(x):
        x, idx = x.topk(top_k)
    if top_p and top_p < 1.0:
        if idx is None:
            x, idx = x.sort(descending=True)
        pr = torch.softmax(x, -1)
        pr = pr.masked_fill(pr.cumsum(-1) - pr > top_p, 0)
    else:
        pr = torch.softmax(x, -1)
    j = (pr / (noise if idx is None else noise[idx])).argmax(-1, keepdim=True)
    return j if idx is None else idx.gather(-1, j)


def edited(W, name, y):
    e = W.get('edit/' + name)
    return y if e is None else torch.addmm(y, y @ e['B'], e['B'].T, alpha=-e['s'])  # y - s (y B) B^T, 2 launches


def hc_mix(W, p, x):
    """ref.hc_mix with the mixes through `dense`."""
    xn = rms_norm(x, W[p + 'hc_norm.weight'], group=HID)
    d = OPS['dense']
    mix = torch.sigmoid(d(F.silu(d(xn, W[p + 'input_mix_weight_down.weight']) / HC), W[p + 'input_mix_weight_up.weight']))
    mixed = (mix * xn).unflatten(-1, (HC, HID)).mean(-2)
    inj = W.get(p + 'block_inject_weight.weight')
    return mixed, None if inj is None else 2 * torch.sigmoid(d(xn, inj) / HC)


def hc_write(x, out, inject):
    return x + (out[:, None, :] * inject[:, :, None]).flatten(1)


# ---------------------------------------------------------------------------------------------------------------------
# per-sequence state

class State:
    """Recurrent state of S sequences (ARCHITECTURE §5), one tensor per kind with a leading slot dim. Torch path: fp32
    throughout, so a chunk boundary changes nothing. Kernel path (kern): the kernels' layout (kvpool.STATE_LAYOUT):
    bf16 conv histories, a 3-row bf16 indexer tail, plus irope_next (scratch: the tail rope commit_tail writes)."""

    def __init__(self, dev, S, kern=False):
        z = lambda *s, dt=torch.float32: torch.zeros(S, *s, dtype=dt, device=dev)  # noqa: E731
        bf = torch.bfloat16
        self.dn, self.irope = z(30, 32, 128, 128), z(2, 64)
        if kern:
            self.conv, self.pconv = z(30, 3, 8192, dt=bf), z(9, HC * HID, dt=bf)
            self.itail = z(QSA, GROUP - 1, 128, dt=bf)
            self.irope_next = z(2, 64)
        else:
            self.conv, self.pconv, self.itail = z(30, 3, 8192), z(9, HC * HID), z(QSA, GROUP, 128)
        self.ring = z(QSA, RING, 2, 2, 256, dt=bf) if RING else None


class Seq:
    """One sequence: its recurrent state (slot `slot` of `state`, or a State of its own) and page-table row t (a
    kvpool.Table's .t). pos: tokens done; rpos: the next text token's mRoPE position (ahead of pos after images); ple:
    the 2 previous ids of the PLE n-gram hash (host ints). itail: raw indexer keys of the unfinished group by slot
    pos % 4; irope: cos / sin at its start."""

    def __init__(self, dev, t, kern=False, state=None, slot=0):
        st = State(dev, 1, kern) if state is None else state
        self.t, self.pos, self.rpos, self.ple, self.ring = t, 0, 0, (EOS, EOS), None
        for n in self.TENSORS + (('irope_next',) if kern else ()):
            setattr(self, n, getattr(st, n)[slot])

    TENSORS = ('dn', 'conv', 'pconv', 'itail', 'irope') + (('ring',) if RING else ())

    def load(self, o):
        """Copy o's state into this one's tensors (fixed addresses: a captured decode graph keeps working)."""
        for n in self.TENSORS:
            getattr(self, n).copy_(getattr(o, n))
        self.t.copy_(o.t)
        self.pos, self.rpos, self.ple = o.pos, o.rpos, o.ple


def mrope_positions(ids, grids=()):
    """ref.mrope_positions without a Python step per text token (a 1M prompt is mostly text). -> [3, T] int64."""
    ids = torch.as_tensor(ids)
    pads = (ids == IMAGE_PAD).nonzero().flatten().tolist()
    out = torch.empty(3, len(ids), dtype=torch.long)
    cur = i = j = 0  # next token, index into pads
    for t, h, w in grids:
        h, w, k = h // 2, w // 2, pads[j]
        n = t * h * w
        out[:, i:k] = torch.arange(cur, cur + k - i)
        cur += k - i
        tt, hh, ww = torch.meshgrid(torch.arange(t), torch.arange(h), torch.arange(w), indexing='ij')
        out[:, k:k + n] = torch.stack([tt.flatten(), hh.flatten(), ww.flatten()]) + cur
        cur, i, j = cur + max(h, w), k + n, j + n
    out[:, i:] = torch.arange(cur, cur + len(ids) - i)
    return out


def stack_taps(d, n, dev):
    """Torch path: core's taps {layer: [T, 2048]} -> the last n rows [n, 5, 2048] bf16 (zeros for a layer a truncated
    test model lacks)."""
    out = torch.zeros(n, len(TAPS), HID, dtype=torch.bfloat16, device=dev)
    for j, L in enumerate(TAPS):
        if L in d:
            out[:, j] = d[L][len(d[L]) - n:]
    return out


def ngram_rows(ids, prev, mult, sizes, offsets):
    """ref.ngram_rows continuing from prev = (id at t-2, id at t-1). -> rows [T, 16], the new prev."""
    p2, p1, (a, b) = [], [], prev
    for t in ids:
        p2.append(a)
        p1.append(b)
        a, b = (EOS, EOS) if t == EOS else (b, t)
    return torch.from_numpy(_ngram_hash(ids, p1, p2, mult, sizes, offsets)), (a, b)


def ngram_rows_multi(seqs, prevs, mult, sizes, offsets):
    """ngram_rows of several sequences (lists of ids), each continuing from its own prev, in one hash pass.
    -> (rows np.int64 [sum of lengths, 16], sequence-major; after[b][i] = sequence b's prev after its row i)."""
    p2, p1, after = [], [], []
    for ids, (a, b) in zip(seqs, prevs):
        af = []
        for t in ids:
            p2.append(a)
            p1.append(b)
            a, b = (EOS, EOS) if t == EOS else (b, t)
            af.append((a, b))
        after.append(af)
    return _ngram_hash(list(chain.from_iterable(seqs)), p1, p2, mult, sizes, offsets), after


def _ngram_hash(ids, p1, p2, mult, sizes, offsets):
    # numpy: a decode step's row costs ~5 us, torch's ~35 (the Decoder passes the hash constants as numpy already)
    m, z, o = (x if isinstance(x, np.ndarray) else x.numpy() for x in (mult, sizes, offsets))
    e = np.array([ids, p1, p2], np.int64).reshape(3, -1)
    h2 = e[0] * m[0] ^ e[1] * m[1]  # (int64 array products wrap, as torch's)
    h = np.empty((e.shape[1], 16), np.int64)
    h[:, :8], h[:, 8:] = h2[:, None], (h2 ^ e[2] * m[2])[:, None]
    return h % z + o  # % == torch.remainder


# ---------------------------------------------------------------------------------------------------------------------
# the model

class Model:
    def __init__(self, model_dir, dev='cpu', pool=None, edit=None, budget=BUDGET, layers=40):
        """pool: the kvpool.KVPool the QSA layers read and write. edit: ref.load_edit's dict (None: $QWEN_EDIT).
        layers < 40: only the first ones (tests)."""
        self.dev, self.pool, self.budget = torch.device(dev), pool, budget
        ck = self.ck = ref.Checkpoint.from_dir(model_dir)
        edit = ref.load_edit() if edit is None else edit
        self.K = use_kernels(self.dev)
        self.kernels = [] if self.K is None else ['fp8.gemm', 'hc.mix', 'ple.gate/conv', 'moe.moe',
                                                  'deltanet.prefill/step', 'qsa.write/select/attention', 'sample']
        self.L = [load_layer(ck, i, self.dev, edit) for i in range(layers)]
        self.E = [Experts(ck, i, self.dev, self.K and self.K.moe) for i in range(layers)]
        self.final = {k: Lin(v, self.dev, FP8_DENSE and 'input_mix' in k) if v.dim() == 2 else v.float().to(self.dev)
                      for k, v in ((k, ck.raw(LM + 'hyper_connection_mixer.' + k))
                                   for k in ('hc_norm.weight', 'input_mix_weight_down.weight',
                                             'input_mix_weight_up.weight'))}
        self.lm_head = Lin(ck.raw('lm_head.weight'), self.dev, FP8_DENSE)
        self.embed_w = ck.raw(LM + 'embed_tokens.weight')  # host mmap view (§3.4)
        e = LM + 'layers.1.ple.ple_embedding.'
        self.ple_hash = [ck.raw(e + n).clone() for n in ('layer_multipliers', 'ngram_heads_vocab_sizes',
                                                         'ngram_heads_offsets')]
        if self.K is not None:
            self._kernel_weights(model_dir)
        self.vdt = torch.float32 if self.dev.type == 'cpu' else torch.bfloat16
        V = 'model.visual.'
        self.V = {n[len(V):]: ck.raw(n).to(self.dev) for n in ck.loc if n.startswith(V)}

    def _kernel_weights(self, model_dir):
        """The kernel path's views of the weights (bf16 norms, (codes, scale) pairs), the PLE table as raw FP8 bytes
        and the per-step constants. Projections that read the same input are stacked into one matrix (one launch;
        exact: the scales are per row): shared expert gate|up, router|shared expert gate (BF16), DeltaNet
        qkv|z|a|b, QSA q|k|v."""
        K, dev, bf = self.K, self.dev, torch.bfloat16

        def cat_rows(*ls):  # one Lin of the stacked rows (exact: the FP8 scales are per row)
            assert len({x.q is None for x in ls}) == 1
            c = Lin.__new__(Lin)
            c.w, c.q, c.s = ((None, torch.cat([x.q for x in ls]), torch.cat([x.s for x in ls])) if ls[0].q is not None
                             else (torch.cat([x.w for x in ls]), None, None))
            return c

        def mixw(W, p):
            qs = lambda lin: (lin.w, torch.ones(len(lin), device=dev)) if lin.q is None else (lin.q, lin.s)  # noqa
            inj = W.get(p + 'block_inject_weight.weight')
            return {'norm': W[p + 'hc_norm.weight'].to(bf), 'down': qs(W[p + 'input_mix_weight_down.weight']),
                    'up': qs(W[p + 'input_mix_weight_up.weight']), 'inject': None if inj is None else inj.w}
        for W in self.L:
            W['k/attn'], W['k/mlp'] = mixw(W, 'attn_hyper_connection.'), mixw(W, 'mlp_hyper_connection.')
            W['k/shared_gu'] = cat_rows(*(W.pop(f'mlp.shared_expert.{n}_proj.weight') for n in ('gate', 'up')))
            W['k/router'] = cat_rows(W.pop('mlp.gate.weight'), W.pop('mlp.shared_expert_gate.weight'))  # both BF16
            a = 'linear_attn.'
            if a + 'A_log' in W:
                W['k/dn_in'] = cat_rows(*(W.pop(f'{a}in_proj_{n}.weight') for n in ('qkv', 'z', 'a', 'b')))
                W['k/dn'] = {'conv': W[a + 'conv1d.weight'], 'A_log': W[a + 'A_log'], 'dt_bias': W[a + 'dt_bias'],
                             'norm': W[a + 'norm.weight']}
            else:
                a = 'self_attn.'
                W['k/qsa_in'] = cat_rows(*(W.pop(f'{a}{n}_proj.weight') for n in 'qkv'))
                W['k/qsa'] = {'q_norm': W[a + 'q_norm.weight'], 'k_norm': W[a + 'k_norm.weight'],
                              'iq_norm': W[a + 'indexer.q_layernorm.weight'],
                              'ik_norm': W[a + 'indexer.k_layernorm.weight']}
        self.final_k = mixw(self.final, '')
        if len(self.L) > 1:
            W = self.L[1]
            W['k/ple'] = {n: W[f'ple.{n}.weight'].to(bf) for n in ('norm_key', 'norm_query', 'norm_conv', 'conv1d')}
            W['k/ple_kv'] = cat_rows(W.pop('ple.key_proj.weight'), W.pop('ple.value_proj.weight'))  # (BF16)
        self.ple_table = K.ple.Table(model_dir)
        self.ple_s = torch.full((HC * HID + HID,), self.ple_table.scale, device=dev)  # (key | value rows)
        self.slot0 = torch.zeros(1, dtype=torch.int32, device=dev)

    # ------------------------------------------------------------------ host side
    def ple_rows(self, rows):
        """PLE n-gram rows [T, 16] -> [T, 16 * 128] fp32: gathered by the CPU from the mmapped FP8 table (§14.1)."""
        return self.ck.ple_rows(rows).flatten(1)

    def prefetch(self, s, ids):
        """Start reading the PLE rows of s's next chunk ids from the SSD in the background (kernel path)."""
        if self.K is not None:
            self.ple_table.prefetch(ngram_rows(list(ids), s.ple, *self.ple_hash)[0].flatten().numpy())

    def _up(self, t):
        """Host tensor -> the device without a host sync (pinned staging; torch's copy from pageable memory waits for
        the GPU, which would drain the prefill pipeline every chunk)."""
        return t.pin_memory().to(self.dev, non_blocking=True) if self.dev.type == 'cuda' else t.to(self.dev)

    def prep(self, s, ids, pos3, img=None):
        """Host part of a step: embedding rows (image pads replaced by img = (features [n, 2048], chunk rows [n])),
        PLE rows, mRoPE cos / sin for positions pos3 [3, T]. -> (x [T, 2048] fp32, PLE rows, cos, sin, new PLE
        context) on the device; PLE rows are [T, 2048] fp32 (torch path) or the raw e4m3 bytes (kernel path)."""
        x = self._up(self.embed_w[torch.as_tensor(ids)]).float()
        if img is not None:
            x[img[1].to(self.dev)] = img[0].float()
        rows, ple = ngram_rows(list(ids), s.ple, *self.ple_hash)
        cos, sin = ref.mrope_cos_sin(pos3)
        pe = self.ple_rows(rows) if self.K is None else \
            torch.from_numpy(self.ple_table.gather(rows.flatten().numpy())).view(len(ids), -1)
        return x, self._up(pe), self._up(cos), self._up(sin), ple

    def forward(self, s, ids, pos3, img=None, logits='last', taps=False):
        """Prefill a chunk: ids (host ints) at positions s.pos.., pos3 [3, T] their mRoPE positions. Updates s.
        -> logits [1 or T, VOCAB] fp32 (logits='all': every position); taps=True: (logits, the drafter taps of the
        last min(T, TAP_ROWS) rows [n, 5, 2048] bf16)."""
        x, emb, cos, sin, ple = self.prep(s, ids, pos3, img)
        T = len(ids)
        tp = None
        if self.K is not None:
            tp = torch.zeros(min(T, TAP_ROWS), len(TAPS), HID, dtype=torch.bfloat16, device=self.dev) if taps else None
            st = SimpleNamespace(dn=s.dn[None], conv=s.conv[None], pconv=s.pconv[None], itail=s.itail[None],
                                 irope=s.irope[None], irope_next=s.irope_next[None], slots=self.slot0, tbl=s.t[None],
                                 P0=torch.full((1,), s.pos, dtype=torch.int32, device=self.dev), B=1, n=T,
                                 decode=False, last=s.pos + T - 1, taps=tp, verify=False)
            if PROF:
                self.K.common.prof_begin()
            out = self._k_core(st, x, emb, cos, sin, last=logits != 'all')
            if PROF:
                self.K.common.prof_end(f'pos={s.pos} n={T}')
        else:
            p = torch.arange(s.pos, s.pos + T, device=self.dev)
            td = {} if taps else None
            out = self.core(s, x, emb, cos, sin, p, decode=False, all_logits=logits == 'all', taps=td)
            tp = stack_taps(td, min(T, TAP_ROWS), self.dev) if taps else None
        self.post(s, T, pos3, ple)
        return (out, tp) if taps else out

    @staticmethod
    def post(s, T, pos3, ple):
        s.pos, s.rpos, s.ple = s.pos + T, int(pos3[:, -1].max()) + 1, ple

    def decode_pos(self, s):
        return torch.full((3, 1), s.rpos)

    # ------------------------------------------------------------------ device side
    def core(self, s, x, emb, cos, sin, p, decode, all_logits=False, taps=None):
        """Torch path: all layers + lm_head. decode: the T = 1 step (static shapes, no host sync); p [T] device
        positions; taps: a dict that gets {layer: attention input [T, 2048]} of the TAPS layers. -> logits [1 or T,
        VOCAB]."""
        if decode:  # a group starting here: its rope for the indexer tail
            s.irope.copy_(torch.where(p % GROUP == 0, torch.stack([cos[0], sin[0]]), s.irope))
        x = x.repeat(1, HC)
        for i, W in enumerate(self.L):
            if i == 1:
                x = x + self.ple(W, s, x, emb)
            a, inj = hc_mix(W, 'attn_hyper_connection.', x)
            if taps is not None and i in TAPS:
                taps[i] = a
            y = self.deltanet(W, s, i, a, decode) if ref.is_linear(i) else self.qsa(W, s, i, a, cos, sin, p, decode)
            x = hc_write(x, y, inj)
            a, inj = hc_mix(W, 'mlp_hyper_connection.', x)
            x = hc_write(x, self.moe(W, i, a), inj)
        if not decode:
            self._tail_rope(s, cos, sin, len(x))
        h = hc_mix(self.final, '', x if all_logits else x[-1:])[0]
        return OPS['dense'](h, self.lm_head)

    # ------------------------------------------------------------------ device side, kernel path
    def _k_core(self, st, x, pe, cos, sin, last=True, out=None):
        """Kernel path: all layers + lm_head over the batch view st (B sequences of n tokens, rows sequence-major):
        slot pools dn / conv / pconv / itail / irope / irope_next [S, ...], slots [B] int32, P0 [B] int32 (first
        position of each sequence's rows), tbl [., pages] int64 page tables (sequence b's: row slots[b]), decode
        (n = 1, static: scans st.ng groups; one: ones [B] int32) or prefill (B = 1, host ints n and last). x [rows,
        2048] fp32 embeddings, pe [rows, 2048] e4m3 PLE bytes, cos / sin [rows, 64]. Each block's write-back into the
        residual is fused into the next mix (hc.mix prev). last: logits of each sequence's last row only (prefill),
        else of every row. -> logits [B or rows, VOCAB] fp32 (into out)."""
        # prefill: commit_tail writes the new tail's rope into irope_next (write() reads the old one). Decode (n = 1)
        # writes irope in place (fused into write: a slot's tail rope is written at pos % 4 == 0 and read at
        # pos % 4 == 3, never both in one step) and a verify not at all: no copies
        tail_next = not st.decode or (st.n > 1 and not getattr(st, 'verify', False))
        if tail_next:
            st.irope_next.copy_(st.irope)
        x0, pend = x, None
        x = torch.empty(len(x0), HC * HID, device=x0.device)
        x.view(-1, HC, HID).copy_(x0[:, None])  # the 4 residual streams start as the embedding (one launch)
        taps = getattr(st, 'taps', None)
        for i, W in enumerate(self.L):
            if i == 1:  # PLE adds to the whole residual: ple.gate settles the pending write first (in place)
                self._k_ple(W, st, x, pe, pend)
                pend = None
                if PROF:
                    self.K.common.prof_mark('ple')
            tap = taps is not None and i in TAPS
            direct = tap and len(taps) == len(x)  # (decode, verify: the mix writes the drafter tap itself)
            a, inj, x = self._mix(W['k/attn'], x, pend, taps[:, TAPS.index(i)] if direct else None)
            if tap and not direct:
                taps[:, TAPS.index(i)].copy_(a[len(a) - len(taps):])
            if PROF:
                self.K.common.prof_mark('hc')
            y = self._k_deltanet(W, st, i, a) if ref.is_linear(i) else self._k_qsa(W, st, i, a, cos, sin)
            a, inj, x = self._mix(W['k/mlp'], x, (y, inj))
            if PROF:
                self.K.common.prof_mark('hc')
            pend = (self._k_moe(W, i, a), inj)
        if tail_next:
            st.irope.copy_(st.irope_next)
        if last and st.n > 1:
            if isinstance(pend[0], tuple):  # (an unsummed moe_out: settle it before slicing rows)
                pend = (self.K.common.moe_out(*pend[0]), pend[1])
            x, pend = x[st.n - 1::st.n], tuple(t[st.n - 1::st.n].contiguous() for t in pend)
        h = self._mix(self.final_k, x.contiguous(), pend)[0]
        if PROF:
            self.K.common.prof_mark('hc')
        return self._g(h, self.lm_head, out=out)

    def _g(self, x, lin, dt=torch.float32, s=None, out=None):
        """x [T, in] bf16 @ lin.T through fp8.gemm -> [T, out] in dtype dt (or into out); s overrides lin's scale."""
        out = torch.empty(len(x), len(lin), dtype=dt, device=x.device) if out is None else out
        return self.K.fp8.gemm(x, lin.w if lin.q is None else lin.q, lin.s if s is None else s, out=out)

    def _g2(self, x, la, lb, dt=torch.float32, out_b=None, glu=False):
        """(_g(x, la), _g(x, lb)) in one launch where fp8.gemm_pair can (decode rows; bit-identical). glu: la is
        gate | up and the first output is silu(gate) * up, bf16 (== common.silu_mul(_g(x, la)))."""
        o = [torch.empty(len(x), len(la) // 2, dtype=torch.bfloat16, device=x.device) if glu else
             torch.empty(len(x), len(la), dtype=dt, device=x.device),
             torch.empty(len(x), len(lb), dtype=dt, device=x.device) if out_b is None else out_b]
        return self.K.fp8.gemm_pair(x, *((lin.w if lin.q is None else lin.q, lin.s, y) for lin, y in zip((la, lb), o)),
                                    glu=glu)

    def _edited(self, W, name, y):
        """edited() through common.edit (one launch, the same rounding at every batch size)."""
        e = W.get('edit/' + name)
        return y if e is None else self.K.common.edit(y, e['B'], e['s'])

    def _mix(self, Wm, x, pend, a=None):
        """hc.mix of residual x, first adding the pending block output pend = (y, inject) (into a new residual);
        a: where the block input goes (default a new tensor)."""
        if pend is None:
            return (*self.K.hc.mix(x, Wm, a=a), x)
        xo = torch.empty_like(x)
        return (*self.K.hc.mix(x, Wm, pend, xo, a), xo)

    def _k_ple(self, W, st, x, pe, pend=None):
        """kernels/ple.py: x += PLE (projections of the 16 rows, gate, dilated conv over the slot's history)."""
        P, bf, Wp = self.K.ple, torch.bfloat16, W['k/ple']
        e = pe.view(F8).to(bf)  # e4m3 -> bf16 is exact; the table's scalar scale goes on the GEMM outputs
        kv = self._g(e, W['k/ple_kv'], bf, self.ple_s)  # key | value in one GEMM (bit-identical: rows independent)
        kp, v = kv[:, :HC * HID], kv[:, HC * HID:]
        verify = getattr(st, 'verify', False)  # Decoder.commit advances the history by the accepted rows (recorded)
        gated, normed = P.gate(kp, v, x, Wp['norm_key'], Wp['norm_query'], Wp['norm_conv'],
                               st.rec.pn[:len(x)] if verify else None, pend)
        P.conv(x, gated, normed, Wp['conv1d'], st.pconv, st.slots)
        if not verify:
            P.commit_hist(st.pconv, st.slots, normed.view(st.B, st.n, -1))

    def _k_deltanet(self, W, st, layer, x):
        """kernels/deltanet.py: conv + delta rule + gated norm over the slot pools (prefill: slot 0 of a 1-pool)."""
        a, g, bf, K = 'linear_attn.', self._g, torch.bfloat16, self.K
        verify = getattr(st, 'verify', False)  # a verify's projections are the record commit() replays
        # qkv | z | a | b in one GEMM; the deltanet kernels read the column views
        p = g(x, W['k/dn_in'], bf, out=st.rec.p[dn_index(layer), :len(x)] if verify else None)
        if PROF:
            K.common.prof_mark('dense')
        qkv, z, ab = p[:, :8192], p[:, 8192:12288], p[:, 12288:]
        ga, gb = ab[:, :32], ab[:, 32:]
        S, cv = st.dn[:, dn_index(layer)], st.conv[:, dn_index(layer)]
        if st.decode:  # n = 1, or a speculative verify's n rows (state untouched; inputs recorded for commit)
            r = lambda t: t.view(st.B, st.n, -1)  # noqa: E731
            o = K.deltanet.step(r(qkv), r(ga), r(gb), r(z), W['k/dn'], S, cv, st.slots,
                                write_state=not verify, hist=not verify).view(len(x), -1)  # (+ the conv history)
        else:
            o = K.deltanet.prefill(qkv, ga, gb, z, W['k/dn'], S, cv, 0)
        if PROF:
            K.common.prof_mark('deltanet')
        o = self._edited(W, a + 'out_proj.weight', g(o, W[a + 'out_proj.weight']))
        if PROF:
            K.common.prof_mark('dense')
        return o

    def _k_qsa(self, W, st, layer, x, cos, sin):
        """kernels/qsa.py: write K/V + finished indexer groups, select, attention; the tail advances (see _k_core).
        Decode scans st.ng groups (a static bucket >= every row's finished groups; <= 512: no selection needed)."""
        a, g, bf, K, li = 'self_attn.', self._g, torch.bfloat16, self.K.qsa, layer // 4
        verify = getattr(st, 'verify', False)  # Decoder.commit advances the tail by the accepted rows (recorded)
        # q | k | v in one GEMM (FP8); the indexer's projection is BF16: its own matrix, in the same launch
        p, iqk = self._g2(x, W['k/qsa_in'], W[a + 'indexer.index_qk_proj.weight'], bf,
                          out_b=st.rec.iqk[li, :len(x)] if verify else None)
        qg, kr, v = p[:, :8192], p[:, 8192:8704], p[:, 8704:]
        Wk, pool, it, B, n = W['k/qsa'], self.pool.t, st.itail[:, li], st.B, st.n
        if PROF:
            self.K.common.prof_mark('dense')
        fused = st.decode and n == 1 and not verify  # write() also commits the tail
        K.write(kr, v, iqk[:, 512:], cos, sin, Wk, pool, li, st.tbl, st.P0, it, st.irope, st.slots,
                st.irope if fused else None, trow=st.slots)  # (tbl rows by slot)
        if PROF:
            self.K.common.prof_mark('qsa_write')
        ng = st.ng if st.decode else (st.last + 1) // GROUP
        sel = K.select(iqk[:, :512], cos, sin, Wk, pool, li, st.tbl, st.P0, n, ng=ng, trow=st.slots) \
            if ng > K.TOPK else None
        o = K.attention(qg, cos, sin, Wk, pool, li, st.tbl, st.P0, n, sel=sel,
                        dense=not st.decode and st.last <= K.DENSE_MAX, trow=st.slots)
        if PROF:
            self.K.common.prof_mark('attn')
        if not verify and not fused:
            K.commit_tail(it, st.irope_next, st.slots, iqk.view(B, n, -1)[:, :, 512:], cos.view(B, n, -1),
                          sin.view(B, n, -1), st.P0)
        o = self._edited(W, a + 'o_proj.weight', g(o, W[a + 'o_proj.weight']))
        if PROF:
            self.K.common.prof_mark('dense')
        return o

    # Triton specializes each int argument as == 1, divisible by 16 or neither (and pointers on 16-byte alignment), so
    # one representative per class reaches every variant: rows n (+ next_power_of_2(n) for the scan), indexer groups
    # (<= 1024: one refine pass; >= 65536: wider scan programs; > 16384 with n > 16: sampled bound), dense tile
    # counts, DeltaNet chunks of 64, layer 0 / 1 / other.
    WARM_SHORT_N = (1, 2, 3, 5, 9, 16)
    WARM_NG = (1000, 1024, 2048, 2049, 65536, 65537)
    WARM_LONG = ((17, 1000), (32, 1000), (64, 1000), (100, 1000), (17, 16400))  # (prefill rows, groups)
    WARM_DENSE_N = (1, 5, 16, 37, 48, 63, 121, 128)  # (63: the BQ = 4 class under QW_KV_K=fp8 / QW_KV_GS=8)
    WARM_DN_T = (1, 5, 16, 80, 100, 1000, 1024)

    @torch.no_grad()
    def warm_kernels(self, V=None):
        """Compile (or load from Triton's disk cache) the kernel variants prod reaches only past 2,048 tokens or with
        rare sampler options, so no request pays a 1-2 s compile: indexer selection (decode, verify, prefill chunks of
        any rows and group count), prefill selection's sampled bound, dense attention tiles, DeltaNet prefill chunks,
        the sampler's bias / penalty / ban / mask mixes (+ the verify's accepted count, for a stand-in model). Runs the
        real _k_qsa / _k_deltanet and kernel wrappers on throwaway inputs: a private one-page random pool (prefill
        selection sees no ties, so no overflow retries) behind an all-zero page table of the real width, private slot
        tensors, a host RNG. No serving state (pool, slots, sampler) is read or written. V: vocab (default lm_head's).
        -> kernels compiled or loaded from disk."""
        K, dev, bf, i32, n0 = self.K, self.dev, torch.bfloat16, torch.int32, len(JIT)
        # random inputs made on the host (a device RNG / cast kernel's first use loads its module: ~100 MB of VRAM)
        gen = torch.Generator().manual_seed(0)
        z = lambda *s, dt=bf: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
        pool = {k: (torch.randint(0, 255, (1, r, *s), generator=gen, dtype=dt) if dt == torch.uint8 else
                    torch.rand(1, r, *s, generator=gen).to(dt)).to(dev) for k, (r, s, dt) in PAGE_LAYOUT.items()}
        S, f32 = 4, torch.float32  # (strides: the same specialization classes as the Decoder's / a Seq's state)
        base = dict(tbl=z(S, self.pool.n, dt=torch.long), itail=z(S, QSA, GROUP - 1, 128), irope=z(S, 2, 64, dt=f32),
                    irope_next=z(S, 2, 64, dt=f32), rec=SimpleNamespace(iqk=z(QSA, VMAX, 640)),
                    dn=z(1, 1, 32, 128, 128, dt=f32), conv=z(1, 1, 3, 8192))

        def st(n, P, B=1, ng=None, verify=False):
            return SimpleNamespace(**base, slots=torch.arange(B, dtype=i32, device=dev),
                                   P0=torch.full((B,), P, dtype=i32, device=dev), B=B, n=n, decode=ng is not None,
                                   ng=ng, last=P + n - 1, verify=verify)

        def x(rows):
            return (torch.randn(rows, HID, generator=gen) * 0.5).to(bf).to(dev)

        cap = self.pool.n * 64
        qsa_layers = [i for i in range(len(self.L)) if not ref.is_linear(i)][:3]
        live, self.pool = self.pool, SimpleNamespace(t=pool, n=self.pool.n)
        try:
            for L in qsa_layers:
                def run(s):
                    rows = s.B * s.n
                    cs = torch.rand(rows, 64, generator=gen) * 2 - 1
                    self._k_qsa(self.L[L], s, L, x(rows), cs.to(dev), cs.flip(1).to(dev))
                for ng in self.WARM_NG:
                    if ng > cap:
                        continue
                    for n in self.WARM_SHORT_N:
                        run(st(n, 4 * ng - n))  # a short prefill chunk ending at group ng
                        if ng % 16 == 0 and ng >= 1024:  # decode / verify at a scan bucket
                            run(st(n, 4 * ng - n, ng=ng, verify=n > 1))
                for n, ng in self.WARM_LONG:
                    if ng <= cap:
                        run(st(n, 4 * ng - n))
                for n in self.WARM_DENSE_N:
                    run(st(n, 0))
            L = next(i for i in range(len(self.L)) if ref.is_linear(i))
            for T in self.WARM_DN_T:
                self._k_deltanet(self.L[L], st(T, 0), L, x(T))
        finally:
            self.pool = live
        K.ple.accepted(z(16, dt=torch.long), z(16, dt=torch.long), 16, z(1, dt=i32))  # (one variant for every n)
        V = V or len(self.lm_head)
        lg, bits = z(1, V, dt=f32), z(1, -(-V // 32), dt=i32)
        for pen in (False, True):  # Decoder._sample's calls
            for ban in (False, True):
                for mask in (False, True):
                    pk = dict(ban=z(1, V, dt=torch.uint8), bsel=z(1, dt=torch.long)) if ban else {}
                    if mask:
                        pk['bits'] = bits
                    if pen:
                        K.sample.process(lg, z(1, V, dt=f32), z(1, V, dt=i32), z(1, V, dt=torch.uint8),
                                         torch.ones(1, device=dev), z(1, dt=f32), z(1, dt=f32), **pk)
                    elif pk:
                        K.sample.process(lg, **pk)
        return len(JIT) - n0

    def _k_moe(self, W, layer, x):
        """moe on the kernel path: router | shared expert gate in one GEMM, kernels/moe.py routed experts, the shared
        expert (fp8.gemm), then edits, weights, gate and sum in one launch (common.moe_out). Decode past layer 0
        (whose output goes to ple.gate) without edits, T <= 4: unsummed (pairs, wts, sh, gate), combined by the next
        hc.mix in moe_out's op order (same bits); more rows: moe_out (measured per layer, sm_120: fused 5.8 / 8.2 /
        9.3 / 11.2 us vs moe_out + mix 7.6 / 8.2 / 8.5 / 8.9 at T = 1 / 4 / 6 / 8)."""
        K, g, s = self.K, self._g, 'mlp.shared_expert.'
        gu, dn, sh, hg = W['k/shared_gu'], W[s + 'down_proj.weight'], [], None
        if len(x) * 8 <= K.moe.DECODE:  # decode / verify: routing fused into the per-pair GEMVs, combined by moe_out
            s9 = (gu.q, gu.s, dn.q, dn.s) if K.moe.SHARED9 and gu.q is not None else None  # shared expert as pair 9
            if s9 is None:  # shared silu(gate) * up and router in one launch (bit-identical to 2 gemms + silu_mul)
                hg, lg = self._g2(x, gu, W['k/router'], glu=True)
            else:
                lg = g(x, W['k/router'])
            y, wts, *sh = K.moe.route_pairs(x, lg[:, :256], self.E[layer].k, s9)
        else:
            lg = g(x, W['k/router'])
            if PROF:
                K.common.prof_mark('dense')
            idx, wts = K.moe.route(lg[:, :256])
            y, wts = K.moe.moe(x, idx, wts, self.E[layer].k), None
        sh = sh[0] if sh else g(K.common.silu_mul(g(x, gu)) if hg is None else hg, dn)
        if PROF:
            K.common.prof_mark('dense')
        ed = [W.get('edit/' + n) for n in ('mlp.experts.down_proj', s + 'down_proj.weight')]
        if layer > 0 and wts is not None and ed == [None, None] and len(x) <= 4:
            return y, wts, sh, lg[:, 256]
        out = K.common.moe_out(y, wts, sh, lg[:, 256], *(e and (e['B'], e['s']) for e in ed))
        if PROF:
            K.common.prof_mark('glue')
        return out

    @staticmethod
    def _tail_rope(s, cos, sin, T):
        a, b = s.pos, s.pos + T
        start = GROUP * (b // GROUP)
        if start < b and start >= a:  # the unfinished group at the end starts inside this chunk
            s.irope.copy_(torch.stack([cos[start - a], sin[start - a]]))

    def ple(self, W, s, x, emb):
        """ref.ple over carried state: the n-gram rows came from prep; the dilated conv continues s.pconv."""
        d = OPS['dense']
        key = rms_norm(d(emb, W['ple.key_proj.weight']), W['ple.norm_key.weight'], group=HID).unflatten(-1, (HC, HID))
        value = d(emb, W['ple.value_proj.weight'])
        query = rms_norm(x, W['ple.norm_query.weight'], group=HID).unflatten(-1, (HC, HID))
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(HID)
        gate = gate.sign() * gate.abs().clamp_min(1e-6).sqrt()
        gated = (torch.sigmoid(gate) * value[:, None]).flatten(1)
        normed = rms_norm(gated, W['ple.norm_conv.weight'], group=HID)
        return gated + OPS['causal_conv'](normed, s.pconv, W['ple.conv1d.weight'], 3)

    def deltanet(self, W, s, layer, x, decode=False):
        T, a, i, d = len(x), 'linear_attn.', dn_index(layer), OPS['dense']
        qkv = OPS['causal_conv'](d(x, W[a + 'in_proj_qkv.weight']), s.conv[i], W[a + 'conv1d.weight'])
        q, k, v = qkv.split([2048, 2048, 4096], -1)
        q = l2norm(q.reshape(T, 16, 128)).repeat_interleave(2, 1) * 128 ** -0.5
        k = l2norm(k.reshape(T, 16, 128)).repeat_interleave(2, 1)
        beta = torch.sigmoid(d(x, W[a + 'in_proj_b.weight']))
        g = -W[a + 'A_log'].exp() * F.softplus(d(x, W[a + 'in_proj_a.weight']) + W[a + 'dt_bias'])
        o = OPS['gated_delta'](q, k, v.reshape(T, 32, 128), g, beta, s.dn[i])
        z = d(x, W[a + 'in_proj_z.weight']).view(T, 32, 128)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * W[a + 'norm.weight'] * torch.sigmoid(z)
        return edited(W, a + 'out_proj.weight', d(o.flatten(1), W[a + 'out_proj.weight']))

    def qsa(self, W, s, layer, x, cos, sin, p, decode):
        T, a, li, d, pool = len(x), 'self_attn.', layer // 4, OPS['dense'], self.pool
        q, gate = d(x, W[a + 'q_proj.weight']).view(T, 16, 512).split(256, -1)
        q = apply_rope(rms_norm(q, W[a + 'q_norm.weight']), cos, sin)
        k = apply_rope(rms_norm(d(x, W[a + 'k_proj.weight']).view(T, 2, 256), W[a + 'k_norm.weight']), cos, sin)
        v = d(x, W[a + 'v_proj.weight']).view(T, 2, 256)
        q, k, v = hadamard(q, ROT['k']), hadamard(k, ROT['k']), hadamard(v, ROT['v'])  # q.k unchanged
        OPS['kv_write'](pool, s.t, li, p, k, v)
        if s.ring is not None:
            assert T <= RING - KV_WINDOW, 'prefill chunk longer than QW_CHUNK: the bf16 ring would wrap'
            s.ring[li].index_copy_(0, p % RING, torch.stack([k, v], 1).bfloat16())
        qi = self.index_keys(W, s, li, x, cos, sin, p, decode)
        G = len(s.t) * (PAGE // GROUP) if decode else (s.pos + T) // GROUP  # decode: every group the table spans
        o = OPS['sparse_attn'](pool, s.t, li, q, qi, p, max(G, 1), self.budget, None if s.ring is None else s.ring[li])
        o = hadamard(o, ROT['v']).reshape(T, 4096) * torch.sigmoid(gate.reshape(T, 4096))
        return edited(W, a + 'o_proj.weight', d(o, W[a + 'o_proj.weight']))

    def index_keys(self, W, s, li, x, cos, sin, p, decode):
        """Indexer queries [T, 4, 128]; writes the group keys of groups that finish in this chunk to the pool (mean of
        the 4 raw keys, norm, RoPE at the group's first token: ref.indexer) and keeps the unfinished tail in s.itail.
        decode: the token's raw key goes to slot p % 4 and its group's key is (re)written every step, so the key is
        final when the group finishes (an unfinished group is never selected)."""
        i = 'self_attn.indexer.'
        T = len(x)
        qk = OPS['dense'](x, W[i + 'index_qk_proj.weight'])
        qi = apply_rope(rms_norm(qk[:, :512].view(T, 4, 128), W[i + 'q_layernorm.weight']), cos, sin)
        raw, tail, kn = qk[:, 512:], s.itail[li], W[i + 'k_layernorm.weight']
        if decode:
            tail.index_copy_(0, p % GROUP, raw)
            key = apply_rope(rms_norm(tail.mean(0, keepdim=True), kn)[:, None], s.irope[:1], s.irope[1:])[:, 0]
            ik_write(self.pool, s.t, li, p // GROUP, key)
            return qi
        a, b = s.pos, s.pos + T
        start = GROUP * (a // GROUP)
        allraw = torch.cat([tail[:a - start], raw])  # positions start .. b - 1
        n = (b - start) // GROUP
        if n:
            gs = torch.arange(start, start + GROUP * n, GROUP)
            cs = torch.stack([cos[(gs - a).clamp_min(0)], sin[(gs - a).clamp_min(0)]])  # [2, n, 64]
            if start < a:  # the group that started before this chunk
                cs[:, 0] = s.irope
            key = apply_rope(rms_norm(allraw[:GROUP * n].view(n, GROUP, 128).mean(1), kn)[:, None], cs[0], cs[1])[:, 0]
            ik_write(self.pool, s.t, li, (gs // GROUP).to(self.dev), key)
        left = allraw[GROUP * n:]
        tail[:len(left)] = left
        return qi

    def moe(self, W, layer, x):
        """ref.moe: softmax top-8 renormalized routed experts (one edit on their sum) + the gated shared expert."""
        d = OPS['dense']
        w, idx = d(x, W['mlp.gate.weight']).softmax(-1).topk(8, -1)
        out = edited(W, 'mlp.experts.down_proj', OPS['experts'](x, self.E[layer], idx, w / w.sum(-1, keepdim=True)))
        s = 'mlp.shared_expert.'
        sh = d(F.silu(d(x, W[s + 'gate_proj.weight'])) * d(x, W[s + 'up_proj.weight']), W[s + 'down_proj.weight'])
        return out + torch.sigmoid(d(x, W['mlp.shared_expert_gate.weight'])) * edited(W, s + 'down_proj.weight', sh)

    # ------------------------------------------------------------------ vision
    @torch.no_grad()
    def vision(self, pixels, grid):
        """ref.vision for one image (pixel_values [patches, 1536], grid (1, h, w)) with sdpa attention (fp32 on CPU,
        bf16 on the GPU). -> features [patches / 4, 2048] fp32."""
        V, dt, dev = self.V, self.vdt, self.dev
        lin = lambda x, n: F.linear(x, V[n + '.weight'].to(dt).flatten(1), V[n + '.bias'].to(dt))  # noqa: E731
        ln = lambda x, n: F.layer_norm(x, x.shape[-1:], V[n + '.weight'].to(dt), V[n + '.bias'].to(dt), 1e-6)  # noqa
        _, h, w = grid
        x = lin(pixels.to(dev, dt), 'patch_embed.proj')
        x = x + ref.vision_pos_embed(V['pos_embed.weight'].float(), h, w).to(dt)
        cos, sin = (c.to(dev, dt) for c in ref.vision_cos_sin(h, w))
        N = len(x)
        for b in range(27):
            B = f'blocks.{b}.'
            q, k, v = lin(ln(x, B + 'norm1'), B + 'attn.qkv').view(N, 3, 16, 72).unbind(1)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
            x = x + lin(o.transpose(0, 1).reshape(N, -1), B + 'attn.proj')
            x = x + lin(F.gelu(lin(ln(x, B + 'norm2'), B + 'mlp.linear_fc1'), approximate='tanh'), B + 'mlp.linear_fc2')
        x = ln(x, 'merger.norm').view(-1, 4 * 1152)
        return lin(F.gelu(lin(x, 'merger.linear_fc1')), 'merger.linear_fc2').float()


class Decoder:
    """Batched decode on the kernel path over the engine's S decode slots. A step feeds each row's token at its next
    position and samples the next one on the device (kernels/sample.py: logit_bias, penalties, the min_tokens ban, the
    grammar bitmask, temperature, top-k, top-p, min-p, seeded Gumbel noise; logprobs too); it is one CUDA graph per
    key (batch size B, indexer scan bucket ng, sort, ...), captured on first use. ng = the power of two >= every
    row's finished groups (512: no selection at all), so the scan grows with the context instead of covering the
    whole pool. Graph inputs: one packed host buffer (pinned) -> one H2D copy; outputs: static logits [S, V] and tokens
    [S]; all graphs share one memory pool (they never overlap).

    The host step, and why it stays: the token embedding (1 GB) and the PLE table (20.5 GB) are host memory (§3.4,
    §14.1), so the rows a step feeds are gathered by the CPU once its token is known. The engine reads every token
    anyway (detokenize, stops, grammars), so a step is: replay -> one event sync -> read the B tokens -> hash their
    n-grams and gather their embedding + 16 PLE rows (CPU, tens of µs) -> one H2D copy -> next replay. The n-gram hash
    runs on the host too (not ple.ngram in the graph). Grammar rows: the host fills their xgrammar bitmasks (they need
    the last token) into a pinned buffer that goes up with the step's inputs (a second H2D copy, only for those keys);
    logprobs rows: log_softmax / top-LPK in the graph, read back with the tokens (same sync). The pinned-memory GPU
    gather (§3.3) moves hash + gather into the graph and removes the sync from the step's critical path.
    Graph keys also carry whether any row uses penalties / logit_bias (else the counts and process pass are skipped),
    min-p (else no full-vocab max), the min_tokens ban, a grammar mask and logprobs. Capture:
    capture_error_mode='thread_local' (inkgine 2026-11-23); a failed capture runs that key eager (never a failed
    request). The capture warm-up runs the real step, so the rows' state
    is saved and restored around it."""
    FIELDS = dict(emb=((HID,), torch.bfloat16), pe=((HID,), torch.uint8), cos=((64,), torch.float32),
                  sin=((64,), torch.float32), P0=((), torch.int32), slots=((), torch.int32), top_k=((), torch.int32),
                  slots64=((), torch.int64), tok=((), torch.int64), seed=((), torch.int64), step=((), torch.int64),
                  temp=((), torch.float32), top_p=((), torch.float32), min_p=((), torch.float32),
                  rep=((), torch.float32), freq=((), torch.float32), pres=((), torch.float32),
                  bsel=((), torch.int64))

    SEQ_FIELDS = ('P0', 'slots', 'slots64')  # one per sequence; the rest one per row (B sequences x n rows)

    def __init__(self, m, S):
        self.m, self.S, dev = m, S, m.dev
        cuda = dev.type == 'cuda'
        R = max(S, VMAX)  # rows of a step: B slots, or a verify's anchor + drafts
        self.state = State(dev, S, kern=True)
        self.tbl = torch.zeros(S, m.pool.n, dtype=torch.long, device=dev)
        self.seqs = [Seq(dev, self.tbl[k], True, self.state, k) for k in range(S)]
        V = self.V = len(m.lm_head)
        self.bias, self.counts = torch.zeros(S, V, device=dev), torch.zeros(S, V, dtype=torch.int32, device=dev)
        self.seen = torch.zeros(R, V, dtype=torch.uint8, device=dev)  # repetition penalty: output tokens only
        self.ban = torch.zeros(S, V, dtype=torch.uint8, device=dev)  # ids min_tokens holds off, per slot
        self.bits_h = torch.zeros(R, -(-V // 32), dtype=torch.int32, pin_memory=cuda)  # rows' grammar bitmasks
        self.bits_d = torch.zeros_like(self.bits_h, device=dev)
        # logprobs per row: the sampled token's, then the top LPK ids (exact in fp32: < 2^24), then their values
        self.lpo, self.lp_h = torch.zeros(R, 1 + 2 * LPK, device=dev), torch.zeros(R, 1 + 2 * LPK, pin_memory=cuda)
        self.lps = None  # the last step's / verify's lpo rows (host lists), when its key had logprobs
        self.one = torch.ones(S, dtype=torch.int32, device=dev)
        self.lg, self.tok = torch.empty(R, V, device=dev), torch.zeros(R, dtype=torch.long, device=dev)
        self.tok_h = torch.zeros(R, dtype=torch.long, pin_memory=cuda)
        self.taps = torch.zeros(R, len(TAPS), HID, dtype=torch.bfloat16, device=dev)  # each step's drafter taps
        bf = torch.bfloat16  # a verify's recorded inputs (written there directly), replayed by commit() for the
        # accepted rows: the DeltaNet projections (qkv | z | a | b), PLE conv inputs, indexer projections
        self.rec = SimpleNamespace(p=torch.zeros(30, VMAX, 12352, dtype=bf, device=dev),
                                   pn=torch.zeros(VMAX, HC * HID, dtype=bf, device=dev),
                                   iqk=torch.zeros(QSA, VMAX, 640, dtype=bf, device=dev))
        self.has_bias = set()  # slots with a logit_bias
        self.cnt = torch.zeros(S, dtype=torch.int32, device=dev)  # commit's accepted rows per sequence (a graph input)
        self.cnt_h = torch.zeros(S, dtype=torch.int32, pin_memory=cuda)  # (commit_multi's, uploaded)
        self._vm = None  # verify_multi's (slots, n, PLE contexts after each row, toks) for commit_multi
        self._va = None  # verify's (slot, toks, PLE context before / after each row) for commit
        self._auto = None  # verify(commit=True)'s (slot, toks, count) for commit
        self.ph = [t.numpy() for t in m.ple_hash]  # the n-gram hash constants (numpy: no conversion per call)
        off, spans = 0, {}
        for n, (sh, dt) in self.FIELDS.items():
            nb = R * math.prod(sh) * dt.itemsize
            spans[n], off = (off, nb, sh, dt), off + -(-nb // 16) * 16
        self.hb = torch.zeros(off, dtype=torch.uint8, pin_memory=cuda)
        self.db = torch.zeros(off, dtype=torch.uint8, device=dev)
        views = lambda b: {n: b[o:o + nb].view(dt).view(R, *sh) for n, (o, nb, sh, dt) in spans.items()}  # noqa
        self.h, self.d = views(self.hb), views(self.db)
        self.hn = {n: (v.view(torch.int16) if v.dtype == torch.bfloat16 else v).numpy() for n, v in self.h.items()}
        self.emb_np, self.cs = m.embed_w.view(torch.int16).numpy(), {}
        self.graphs, self.gpool, self.graph = {}, None, GRAPH and cuda
        self.ev = torch.cuda.Event() if cuda else None
        self.on_launch = None  # called after each step's / verify's launch, before its sync

    def load(self, k, seq, bias=None, ban=None):
        """Slot k takes over sequence seq (state and page table copied in); sampler counts reset; bias = logit_bias
        as (ids, values), else none; ban: the ids min_tokens holds off (a row bans them while its sampler's mt > 0).
        -> the slot's Seq."""
        s = self.seqs[k]
        s.load(seq)
        self.counts[k].zero_()
        self.bias[k].zero_()
        self.ban[k].zero_()
        self.has_bias.discard(k)
        if bias is not None:
            self.bias[k].index_add_(0, bias[0].to(self.m.dev), bias[1].to(self.m.dev))
            self.has_bias.add(k)
        if ban:
            self.ban[k][torch.tensor(ban, device=self.m.dev)] = 1
        return s

    @staticmethod
    def _sp(sp):
        """Sampler tuple with its optional tail (mt, lp) = (0, None) filled in."""
        return tuple(sp) + (0, None)[len(sp) - 8:]

    def _put_bits(self, bits):
        """Rows' grammar bitmasks (int32 [V / 32] each; None: unmasked) into the pinned buffer -> any row masked."""
        if bits is None or all(b is None for b in bits):
            return False
        for i, b in enumerate(bits):
            self.bits_h[i].fill_(-1) if b is None else self.bits_h[i].copy_(b)
        return True

    def step(self, rows, bits=None):
        """rows: [(slot, token fed, sampler)], sampler = (temperature, top_p, top_k, min_p, repetition, frequency,
        presence, seed[, mt, lp]); temperature <= 0: greedy; mt > 0: the slot's ban applies (min_tokens not reached);
        lp not None: the row's logprobs go to self.lps (log_softmax of the processed + masked row, before temperature:
        [sampled token's, top LPK ids, their values]). bits: per row its grammar bitmask or None. -> (logits [B, V]
        (static, valid until the next step; bias / penalties / ban / mask applied in place), sampled tokens: B host
        ints). Advances the slots' pos / rpos / ple. The host buffer is written through numpy views
        (a torch setitem costs ~1 us, numpy's ~0.1: this prep is on every step's critical path)."""
        m, N, B = self.m, self.hn, len(rows)
        self._auto = None  # (a verify(commit=True) never committed: stale)
        need, sort, pen, minp, ban, lpf, r16 = 0, False, False, False, False, False, []
        for i, (k, t, sp) in enumerate(rows):
            s = self.seqs[k]
            r, s.ple = ngram_rows([t], s.ple, *self.ph)
            r16.append(r.numpy())
            N['emb'][i] = self.emb_np[t]
            temp, top_p, top_k, min_p, rep, freq, pres, seed, mt, lp = self._sp(sp)
            for n, v in (('P0', s.pos), ('slots', k), ('slots64', k), ('tok', t), ('step', s.pos + 1),
                         ('seed', seed & 0x7FFFFFFFFFFFFFFF), ('temp', temp), ('top_p', top_p), ('top_k', top_k),
                         ('min_p', min_p), ('rep', rep), ('freq', freq), ('pres', pres), ('bsel', k if mt > 0 else -1)):
                N[n][i] = v
            ban |= mt > 0
            lpf |= lp is not None
            N['cos'][i], N['sin'][i] = self._cos_sin(s.rpos)
            sort |= temp > 0 and (0 < top_k < self.V or top_p < 1)
            # penalties / bias: a request without them never reads its counts, so a batch with none skips them
            pen |= rep != 1 or freq != 0 or pres != 0 or k in self.has_bias
            minp |= temp > 0 and min_p > 0
            need = max(need, s.pos + 1)
        N['pe'][:B] = m.ple_table.gather(np.concatenate(r16).reshape(-1)).reshape(B, -1)
        mask = self._put_bits(bits)
        self._launch((B, self._ng(need), sort, pen, minp, ban, mask, lpf), B, mask, lpf)
        for k, _, _ in rows:
            self.seqs[k].pos += 1
            self.seqs[k].rpos += 1
        return self.lg[:B], self.tok_h[:B].tolist()

    CS = 256  # positions per cached cos / sin block

    def _cos_sin(self, p):
        """cos, sin [64] (numpy) of the text position p: ref.mrope_cos_sin's, computed a block of CS positions at a
        time (the same bits as one row: tests/test_model_ops.py); a few blocks kept (rows decode near each other)."""
        b, o = divmod(p, self.CS)
        c = self._cs_block(b)
        return c[0][o], c[1][o]

    def _cos_sin_rows(self, i, p, n):
        """Host rows i .. i + n - 1 of cos / sin = positions p .. p + n - 1: one slice of a cached block (else row
        by row)."""
        blk, o = divmod(p, self.CS)
        if o + n <= self.CS:
            c = self._cs_block(blk)
            self.hn['cos'][i:i + n], self.hn['sin'][i:i + n] = c[0][o:o + n], c[1][o:o + n]
        else:
            for j in range(n):
                self.hn['cos'][i + j], self.hn['sin'][i + j] = self._cos_sin(p + j)

    def _cs_block(self, b):
        c = self.cs.get(b)
        if c is None:
            if len(self.cs) >= 64:
                self.cs.clear()
            c = self.cs[b] = [x.numpy() for x in ref.mrope_cos_sin(torch.arange(b * self.CS, (b + 1) * self.CS)
                                                                   .expand(3, self.CS))]
        return c

    def verify(self, k, toks, sp, bits=None, commit=False):
        """Speculative verify (ARCHITECTURE §5) of toks = [anchor] + drafts in slot k: every row's logits and the
        device sampler's token for it (row i drawn as plain decoding would at position pos + i, same seed and step), and
        the rows' drafter taps. K/V rows are written (by position: rejected ones are overwritten later); the recurrent
        state, histories and positions are untouched until commit(). sp: step()'s sampler tuple; with penalties row i
        counts the slot's tokens + toks[:i + 1] (what step() would have counted there; the slot's counts are untouched
        until commit(count=True)); row i bans the slot's ban ids while i < mt (sp's min_tokens count); bits: per row its
        grammar bitmask or None; logprobs (sp's lp) as step(). -> (logits [n, V], n host ints, taps [n, 5, 2048]).
        The host buffer is written through numpy views, as step(). commit=True: the commit of spec.settle's count is
        queued behind the verify before its host sync (the count from the device's own samples: kernels/ple.accepted),
        so it runs while the host reads the tokens; the caller's commit() then only does the host bookkeeping and must
        pass that count (asserted)."""
        m, N, s, n = self.m, self.hn, self.seqs[k], len(toks)
        assert 1 < n <= VMAX
        self._auto = None  # (a verify(commit=True) never committed: stale)
        r16, after = ngram_rows_multi([toks], [s.ple], *self.ph)
        self._va = (k, list(toks), s.ple, after[0])
        N['pe'][:n] = m.ple_table.gather(r16.reshape(-1)).reshape(n, -1)
        N['emb'][:n] = self.emb_np[toks]
        temp, top_p, top_k, min_p, rep, freq, pres, seed, mt, lp = self._sp(sp)
        N['P0'][0], N['slots'][0], N['slots64'][0] = s.pos, k, k
        N['bsel'][:n] = [k if i < mt else -1 for i in range(n)]
        for name, v in (('temp', temp), ('top_p', top_p), ('top_k', top_k), ('min_p', min_p), ('rep', rep),
                        ('freq', freq), ('pres', pres), ('seed', seed & 0x7FFFFFFFFFFFFFFF), ('tok', toks)):
            N[name][:n] = v
        N['step'][:n] = np.arange(s.pos + 1, s.pos + n + 1)
        self._cos_sin_rows(0, s.rpos, n)
        sort = temp > 0 and (0 < top_k < self.V or top_p < 1)
        pen = rep != 1 or freq != 0 or pres != 0 or k in self.has_bias
        mask = self._put_bits(bits)
        self._launch(('v', n, self._ng(s.pos + n), sort, pen, temp > 0 and min_p > 0, mt > 0, mask, lp is not None), n,
                     mask, lp is not None, then=(lambda: self._commit_run(n, True)) if commit else None)
        out = self.tok_h[:n].tolist()
        if commit:  # (the device's count, by spec.settle's rule)
            a = 1
            while a < n and toks[a] == out[a - 1]:
                a += 1
            self._auto = (k, list(toks), a)
        return self.lg[:n], out, self.taps[:n]

    def verify_multi(self, items, n):
        """verify() of B = 2..4 sequences in one launch, n rows each (n in BSPEC_WIDTHS[B]). items: B tuples
        (slot k (distinct), toks (n ids: anchor + drafts + pads), sampler sp (as step()), bits (None or n entries: None
        or a grammar bitmask)). Row b * n + i (sequence-major) is bit for bit what sequence b's own verify() gives for
        its row i: positions pos_b + i, its own penalties (slot counts + its toks[:i + 1]), bias, ban (i < mt_b), seed
        and step, mask, logprobs (self.lps rows). Slot state is untouched until commit_multi(). -> (logits [B * n, V],
        B * n host ints, taps [B * n, 5, 2048]), static views as verify()'s. Host prep: per-row arrays in one numpy
        op each, one PLE gather (4 x 4, 1 CPU thread: 224 us vs 316 for a loop of verify()'s prep, 84 vs 163 without
        the gather)."""
        m, N, B, R = self.m, self.hn, len(items), len(items) * n
        self._auto = None  # (a verify(commit=True) never committed: stale)
        ks, toks = [it[0] for it in items], [it[1] for it in items]
        assert 2 <= B <= 4 and n in BSPEC_WIDTHS[B] and len(set(ks)) == B, (B, n, ks)
        assert all(len(it[1]) == n and (it[3] is None or len(it[3]) == n) for it in items)
        seqs = [self.seqs[k] for k in ks]
        temp, top_p, top_k, min_p, rep, freq, pres, seed, mt, lp = zip(*(self._sp(it[2]) for it in items))
        pos = np.array([s.pos for s in seqs], np.int64)
        ar = np.tile(np.arange(n), B)
        T = np.fromiter(chain.from_iterable(toks), np.int64, R)
        r16, after = ngram_rows_multi(toks, [s.ple for s in seqs], *self.ph)
        N['pe'][:R] = m.ple_table.gather(r16.reshape(-1)).reshape(R, -1)
        N['emb'][:R] = self.emb_np[T]
        N['tok'][:R] = T
        N['P0'][:B], N['slots'][:B], N['slots64'][:B] = pos, ks, ks
        # one value per sequence -> per row: one repeat for the float fields, one for the int ones
        (N['temp'][:R], N['top_p'][:R], N['min_p'][:R], N['rep'][:R], N['freq'][:R],
         N['pres'][:R]) = np.repeat(np.array([temp, top_p, min_p, rep, freq, pres], np.float64), n, 1)
        tk, sd, st, mt_, k_ = np.repeat(np.array([top_k, [x & 0x7FFFFFFFFFFFFFFF for x in seed], pos + 1, mt, ks],
                                                 np.int64), n, 1)
        N['top_k'][:R], N['seed'][:R], N['step'][:R], N['bsel'][:R] = tk, sd, st + ar, np.where(ar < mt_, k_, -1)
        for b, s in enumerate(seqs):
            self._cos_sin_rows(b * n, s.rpos, n)
        sort = any(t > 0 and (0 < k < self.V or p < 1) for t, k, p in zip(temp, top_k, top_p))
        pen = any(a != 1 or b != 0 or c != 0 or k in self.has_bias for a, b, c, k in zip(rep, freq, pres, ks))
        minp = any(t > 0 and p > 0 for t, p in zip(temp, min_p))
        lpf = any(x is not None for x in lp)
        mask = self._put_bits([b for it in items for b in (it[3] or [None] * n)])
        self._launch(('V', B, n, self._ng(int(pos.max()) + n), sort, pen, minp, max(mt) > 0, mask, lpf), R, mask, lpf)
        self._vm = (ks, n, after, toks)
        return self.lg[:R], self.tok_h[:R].tolist(), self.taps[:R]

    def commit_multi(self, a, count):
        """Right after verify_multi (nothing launched in between: its graph reads verify_multi's uploaded slots / P0 /
        cos / sin and recorded rows): advance sequence b's slot by its first a[b] rows (1..n), as commit() does for
        one; count[b]: those rows join its penalty counts. The per-sequence counts go up through a pinned buffer."""
        ks, n, after, toks = self._vm
        B = len(ks)
        assert len(a) == len(count) == B and all(1 <= x <= n for x in a), (a, count, n)
        self.cnt_h.numpy()[:B] = a  # (the previous upload is done: every verify_multi's launch syncs)
        self.cnt[:B].copy_(self.cnt_h[:B], non_blocking=True)
        key = ('C', B, n)
        if self.graph and key not in self.graphs:
            self.graphs[key] = self._capture(key)
        g = self.graphs.get(key) if self.graph else None
        g.replay() if g is not None else self._commit_body(n, B)
        idx = []
        for k, x, c, t, af in zip(ks, a, count, toks, after):
            s = self.seqs[k]
            s.pos, s.rpos, s.ple = s.pos + x, s.rpos + x, af[x - 1]
            if c:
                idx += [k * self.V + y for y in t[:x]]
        if idx:
            t = torch.tensor(idx, device=self.counts.device)
            self.counts.view(-1).index_add_(0, t, torch.ones_like(t, dtype=self.counts.dtype))
        self._vm = None

    def commit(self, k, toks, a, count=False):
        """After verify(k, toks): advance slot k by its first a rows (anchor + accepted drafts) from verify's recorded
        inputs: DeltaNet states replayed (deltanet.step counts=a: bit-identical to plain decode), conv / PLE /
        indexer-tail histories, positions and the PLE n-gram context. One CUDA graph per n (~100 small launches):
        a only reaches the kernels through the device count buffer. count: the a rows join the slot's penalty counts."""
        s, n = self.seqs[k], len(toks)
        assert 1 <= a <= n, (a, n)  # (the PLE context below is verify's after row a - 1)
        auto, self._auto = self._auto, None
        if auto is not None and auto[:2] == (k, list(toks)):  # verify(commit=True) already ran it
            assert a == auto[2], (a, auto[2])
        else:
            self.cnt.fill_(a)
            self._commit_run(n)
        s.pos, s.rpos = s.pos + a, s.rpos + a
        va = self._va  # (verify's contexts, unless that wasn't this slot, toks and context)
        s.ple = va[3][a - 1] if va is not None and va[:3] == (k, toks, s.ple) else ngram_rows(toks[:a], s.ple,
                                                                                                *self.ph)[1]
        self._va = None
        if count:
            t = torch.tensor(toks[:a], device=self.counts.device)
            self.counts[k].index_add_(0, t, torch.ones_like(t, dtype=self.counts.dtype))

    def _commit_run(self, n, auto=False):
        """commit()'s device part for one sequence of n verify rows (cnt[0] rows; auto: count them on the device
        first, from verify's fed and sampled tokens)."""
        if auto:
            from kernels import ple
            ple.accepted(self.d['tok'], self.tok, n, self.cnt)
        key = ('c', n)
        if self.graph and key not in self.graphs:
            self.graphs[key] = self._capture(key)
        g = self.graphs.get(key) if self.graph else None
        g.replay() if g is not None else self._commit_body(n)

    def _commit_body(self, n, B=1):
        M, K, st, d = self.m, self.m.K, self.state, self.d
        sl, cnt, R = d['slots'][:B], self.cnt[:B], B * n  # verify() / verify_multi() left the slots in slots[:B]
        r = lambda t: t[:R].view(B, n, -1)  # noqa: E731
        for i, W in enumerate(M.L):
            if ref.is_linear(i):
                p = self.rec.p[dn_index(i), :R]
                qkv, z, ga, gb = (p[:, a:b].view(B, n, -1) for a, b in ((0, 8192), (8192, 12288), (12288, 12320),
                                                                        (12320, 12352)))
                K.deltanet.step(qkv, ga, gb, z, W['k/dn'], st.dn[:, dn_index(i)], st.conv[:, dn_index(i)], sl, cnt,
                                hist=True, out=False)  # (the replay's outputs are discarded)
            else:
                K.qsa.commit_tail(st.itail[:, i // 4], st.irope, sl, self.rec.iqk[i // 4, :R, 512:].view(B, n, -1),
                                  r(d['cos']), r(d['sin']), d['P0'][:B], cnt)
        if len(M.L) > 1:
            K.ple.commit_hist(st.pconv, sl, r(self.rec.pn), cnt)

    def _ng(self, end):
        """Indexer scan bucket for rows before position end: the power of two >= their finished groups (512: none)."""
        top, need = self.m.K.qsa.TOPK, end // GROUP
        return top if need <= top else min(1 << (need - 1).bit_length(), self.tbl.shape[1] * (PAGE // GROUP))

    def _launch(self, key, rows, mask=False, lp=False, then=None):
        """The host buffer (+ the grammar bitmasks) to the device, the key's graph (captured on first use) or eager
        body, then the one host sync: the rows' sampled tokens (+ logprobs). then(): more work queued after the reads,
        before the sync (it runs on while the host goes on)."""
        self.db.copy_(self.hb, non_blocking=True)
        if mask:
            self.bits_d[:rows].copy_(self.bits_h[:rows], non_blocking=True)
        if self.graph and key not in self.graphs:
            self.graphs[key] = self._capture(key)
        g = self.graphs.get(key) if self.graph else None
        if g is None:
            self._run(key)
        else:
            g.replay()
        if self.on_launch is not None:  # (server: wake the event loop now, while the GPU runs, not during host prep)
            self.on_launch()
        self.tok_h[:rows].copy_(self.tok[:rows], non_blocking=True)
        if lp:
            self.lp_h[:rows].copy_(self.lpo[:rows], non_blocking=True)
        if self.ev is not None:
            self.ev.record()
        if then is not None:
            then()
        if self.ev is not None:
            self.ev.synchronize()
        self.lps = self.lp_h[:rows].tolist() if lp else None

    def _run(self, key):
        if key[0] == 'c':
            self._commit_body(key[1])
        elif key[0] == 'C':
            self._commit_body(key[2], key[1])
        elif key[0] == 'v':
            self._body(1, *key[2:], n=key[1], verify=True)
        elif key[0] == 'V':
            self._body(key[1], *key[3:], n=key[2], verify=True)
        else:
            self._body(*key)

    def _body(self, B, ng, sort, pen, minp, ban=False, mask=False, lp=False, n=1, verify=False):
        rows = B * n
        K, st = self.m.K, self.state
        d = {f: v[:B if f in self.SEQ_FIELDS else rows] for f, v in self.d.items()}
        sl = d['slots64']
        v = SimpleNamespace(dn=st.dn, conv=st.conv, pconv=st.pconv, itail=st.itail, irope=st.irope,
                            irope_next=st.irope_next, slots=d['slots'], P0=d['P0'], tbl=self.tbl,
                            B=B, n=n, decode=True, ng=ng, one=self.one[:B], verify=verify, rec=self.rec,
                            taps=self.taps[:rows])
        lg = self.m._k_core(v, d['emb'], d['pe'], d['cos'], d['sin'], last=False, out=self.lg[:rows])
        self._sample(d, sl, rows, B, sort, pen, minp, ban, mask, lp, verify)

    def _sample(self, d, sl, rows, B, sort, pen, minp, ban, mask, lp, verify):
        """_body's sampler over self.lg[:rows] (in place): process, sample, logprobs."""
        K, lg = self.m.K, self.lg[:rows]
        pk = dict(ban=self.ban, bsel=d['bsel']) if ban else {}
        if mask:
            pk['bits'] = self.bits_d[:rows]
        if pen and verify:  # row i counts its slot's tokens + its sequence's fed toks[:i + 1]; counts wait for commit
            n = rows // B
            cnt = torch.zeros(rows, self.V, dtype=torch.int32, device=lg.device)
            cnt.scatter_(1, d['tok'][:, None], 1)
            cnt = cnt.view(B, n, -1).cumsum(1, dtype=torch.int32) + self.counts.index_select(0, sl)[:, None]
            cnt = cnt.view(rows, -1)
            K.sample.process(lg, self.bias.index_select(0, sl[:, None].expand(B, n).reshape(-1)), cnt, self.seen[:rows],
                             d['rep'], d['freq'], d['pres'], **pk)
        elif pen:
            self.counts.view(-1).scatter_add_(0, sl * self.V + d['tok'], self.one[:B])  # the fed token is an output
            K.sample.process(lg, self.bias.index_select(0, sl), self.counts.index_select(0, sl), self.seen[:B],
                             d['rep'], d['freq'], d['pres'], **pk)
        elif pk:
            K.sample.process(lg, **pk)
        K.sample.sample(lg, d['temp'], d['top_p'], d['top_k'], d['min_p'], d['seed'], d['step'], sort, minp,
                        out=self.tok[:rows])
        if lp:  # as Engine._draw: the processed + masked row, before temperature / top-k / top-p / min-p
            K.sample.logprobs(lg, self.tok[:rows], LPK, out=self.lpo[:rows])

    def _capture(self, key):
        """CUDA graph of the key's body, or None (that key runs eager). The step's inputs are already on the device."""
        B = key[1] if key[0] in ('V', 'C') else 1 if key[0] in ('v', 'c') else key[0]
        st, sl = self.state, self.d['slots64'][:B]
        # (a verify writes no slot state, only K/V rows by position: nothing to save; at B = 4 the DeltaNet states
        # alone are 250 MB of VRAM, a lazy capture's spike)
        keep = [] if key[0] in ('v', 'V') else \
            [(t, t.index_select(0, sl)) for t in (st.dn, st.conv, st.pconv, st.itail, st.irope, self.counts)]
        cur = torch.cuda.current_stream()
        try:
            side = torch.cuda.Stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):  # first launches (compiles, lazy inits) outside the capture
                self._run(key)
            cur.wait_stream(side)
            g = torch.cuda.CUDAGraph()
            self.gpool = self.gpool or torch.cuda.graph_pool_handle()
            with torch.cuda.graph(g, pool=self.gpool, capture_error_mode='thread_local'):
                self._run(key)
            return g
        except Exception as e:
            print(f'decode graph capture {key} failed, running eager: {type(e).__name__}: {e}'[:300], flush=True)
            return None
        finally:  # (KV and indexer rows the warm-up wrote are rewritten with the same values by the real step)
            for t, v in keep:
                t.index_copy_(0, sl, v)
