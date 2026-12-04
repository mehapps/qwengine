"""Reference fp32 forward of Qwen4-35B-A3B (text + image): the oracle for every kernel.

Plain torch, one token or one tensor op at a time where that is clearer, no speed tricks. The math restates
transformers' `qwen4_moe` modeling code (Apache-2.0, Copyright The Qwen Team and The HuggingFace Inc. team) and is
checked layer by layer against it by `oracle/level1.py`.

Weights are read through mmap straight from the safetensors files: dense tensors one layer at a time, NVFP4 experts
dequantized one expert at a time when a token routes to it, PLE rows gathered from the mmapped n-gram table.
Works on both the NVFP4 checkpoint and the BF16 one (fused `gate_up_proj` experts).

Layout: the residual stream is `[T, 8192]` = 4 hyper-connection streams of 2048, stream-major.
"""

import json
import math
import os
import warnings

import numpy as np
import torch
import torch.nn.functional as F

HIDDEN, HC, VOCAB = 2048, 4, 248320
EOS = 248044  # <|endoftext|>: the token that resets the PLE n-gram history
IMAGE_PAD = 248056
LM = "model.language_model."


def is_linear(layer):  # 3 x Gated DeltaNet then 1 x QSA, repeated
    return layer % 4 != 3


# ---------------------------------------------------------------------------------------------------------------------
# checkpoint access

_DTYPES = {
    "BF16": (np.uint16, torch.bfloat16),
    "F16": (np.float16, torch.float16),
    "F32": (np.float32, torch.float32),
    "F8_E4M3": (np.uint8, torch.float8_e4m3fn),
    "U8": (np.uint8, torch.uint8),
    "I32": (np.int32, torch.int32),
    "I64": (np.int64, torch.int64),
}
# e2m1 code -> value; bit 3 is the sign
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def read_header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


class Checkpoint:
    """Tensors by name from a set of safetensors files, as zero-copy mmap views."""

    def __init__(self, files):
        self.loc = {}
        for path in files:
            header, base = read_header(path)
            for name, meta in header.items():
                self.loc[name] = (path, base, meta)
        self._maps = {}

    @classmethod
    def from_dir(cls, path):
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            files = set(json.load(f)["weight_map"].values())
        return cls(sorted(os.path.join(path, f) for f in files))

    def __contains__(self, name):
        return name in self.loc

    def raw(self, name):
        path, base, meta = self.loc[name]
        np_dtype, dtype = _DTYPES[meta["dtype"]]
        if path not in self._maps:
            self._maps[path] = np.memmap(path, np.uint8, "r")
        start, end = meta["data_offsets"]
        array = self._maps[path][base + start : base + end].view(np_dtype).reshape(meta["shape"])
        with warnings.catch_warnings():  # read-only mmap; we never write through these views
            warnings.simplefilter("ignore")
            return torch.from_numpy(array).view(dtype)

    def f32(self, name):
        return self.raw(name).float()

    def prefix(self, prefix, skip=()):
        """All tensors under `prefix` (floats as fp32, integer buffers as stored), keyed by the rest of the name."""
        out = {}
        for n in self.loc:
            if n.startswith(prefix) and not any(s in n for s in skip):
                t = self.raw(n)
                out[n[len(prefix) :]] = t.float() if t.is_floating_point() else t.clone()
        return out

    def nvfp4(self, prefix):
        """Dequantize one NVFP4 linear: e2m1 codes (two per byte, low nibble first) x e4m3 scale per 16 x fp32 scale."""
        packed = self.raw(prefix + ".weight")
        codes = torch.stack([packed & 15, packed >> 4], -1).flatten(-2).long()
        scale = self.f32(prefix + ".weight_scale").repeat_interleave(16, -1)
        return E2M1[codes] * scale * self.f32(prefix + ".weight_scale_2")

    def expert(self, layer, e):
        """(gate [512, 2048], up [512, 2048], down [2048, 512]) fp32 for one routed expert."""
        p = f"{LM}layers.{layer}.mlp.experts"
        if f"{p}.gate_up_proj" in self:  # BF16 checkpoint: experts fused per layer
            gate_up = self.raw(f"{p}.gate_up_proj")[e].float()
            return gate_up[:512], gate_up[512:], self.raw(f"{p}.down_proj")[e].float()
        return tuple(self.nvfp4(f"{p}.{e}.{name}") for name in ("gate_proj", "up_proj", "down_proj"))

    def ple_rows(self, rows):
        """Rows of the n-gram table (stored as 128 contiguous shards), fp32, shape rows.shape + (128,)."""
        p = f"{LM}layers.1.ple.ple_embedding.ngram_embedding"
        per_shard = self.loc[f"{p}.shard_0.weight"][2]["shape"][0]
        flat = rows.flatten()
        out = torch.empty(len(flat), 128)
        for shard in (flat // per_shard).unique().tolist():
            sel = flat // per_shard == shard
            table = self.raw(f"{p}.shard_{shard}.weight")
            if table.dtype == torch.float8_e4m3fn:  # CPU torch can't gather fp8: gather the bytes
                out[sel] = table.view(torch.uint8)[flat[sel] % per_shard].view(table.dtype).float()
            else:
                out[sel] = table[flat[sel] % per_shard].float()
        if f"{p}.weight_scale" in self:  # FP8 table with one scalar scale
            out *= self.f32(f"{p}.weight_scale")
        return out.view(*rows.shape, 128)


def load_edit(path=None):
    """Optional runtime weight edit (e.g. OpenUncensored's abliteration), {tensor name: {"B": [2048, r], "s": float}}.
    Defaults to the file named by $QWEN_EDIT; unset means stock weights ({})."""
    path = path or os.environ.get("QWEN_EDIT")
    return torch.load(path, weights_only=True) if path else {}


def load_layer(ckpt, layer, edit=None):
    """The dense fp32 weights of one decoder layer (routed experts and the n-gram table stay on disk), plus the
    layer's edit entries under "edit/<tensor>"."""
    p = f"{LM}layers.{layer}."
    W = ckpt.prefix(p, skip=(".mlp.experts.", "ngram_embedding"))
    for name, e in (edit or {}).items():
        if name.startswith(p):
            W["edit/" + name[len(p) :]] = e
    return W


def edited(W, name, y):
    """y - s B (B^T y): the edit W' = W - s B B^T W applied to a writer's output instead of its weight (exact, linear).
    For the routed experts one B covers all 256, so it is applied once to their combined output."""
    e = W.get("edit/" + name)
    return y if e is None else y - e["s"] * (y @ e["B"]) @ e["B"].T


# ---------------------------------------------------------------------------------------------------------------------
# small pieces


def rms_norm(x, w, eps=1e-6, group=None):
    """Qwen4 RMSNorm: scales by (1 + w). With `group`, each run of `group` features is normalized on its own."""
    shape = x.shape
    if group:
        x = x.unflatten(-1, (-1, group))
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x.reshape(shape) * (1 + w)


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def layer_norm(x, w, b):
    return F.layer_norm(x, x.shape[-1:], w, b, eps=1e-6)


def causal_conv(x, w, dilation=1):
    """Depthwise causal conv over time then SiLU. x [T, C], w [C, 1, K]; the history before x is zeros."""
    pad = (w.shape[-1] - 1) * dilation
    y = F.conv1d(F.pad(x.T[None], (pad, 0)), w, groups=x.shape[1], dilation=dilation)
    return F.silu(y[0].T)


def rotate_half(x):
    x1, x2 = x.chunk(2, -1)
    return torch.cat([-x2, x1], -1)


def apply_rope(x, cos, sin):
    """Rotate-half RoPE on the first cos.shape[-1] dims of x [T, heads, dim]; cos/sin [T, rot]."""
    rot = cos.shape[-1]
    xr, xp = x[..., :rot], x[..., rot:]
    return torch.cat([xr * cos[:, None] + rotate_half(xr) * sin[:, None], xp], -1)


# ---------------------------------------------------------------------------------------------------------------------
# positions


def mrope_positions(ids, grids=()):
    """[3, T] (t, h, w) positions. Text advances all three by 1. An image's pads get (start, start + row,
    start + col) on its merged grid, and the text after it resumes at start + max(rows, cols)."""
    grids = iter(grids)
    out, cur, i = [], 0, 0
    while i < len(ids):
        if ids[i] == IMAGE_PAD:
            t, h, w = next(grids)
            h, w = h // 2, w // 2
            tt, hh, ww = torch.meshgrid(torch.arange(t), torch.arange(h), torch.arange(w), indexing="ij")
            out.append(torch.stack([tt.flatten(), hh.flatten(), ww.flatten()]) + cur)
            cur += max(h, w)
            i += t * h * w
        else:
            out.append(torch.full((3, 1), cur))
            cur += 1
            i += 1
    return torch.cat(out, 1)


def mrope_cos_sin(pos):
    """cos, sin [T, 64] for positions [3, T]. 32 frequencies; interleaved sections: frequency i uses the h position
    when i % 3 == 1 (i < 33), w when i % 3 == 2 (i < 30), else t. fp32 throughout, as the model code does."""
    inv_freq = 1.0 / (10_000_000 ** (torch.arange(0, 64, 2, dtype=torch.float) / 64))
    freqs = pos[..., None].float() * inv_freq  # [3, T, 32]
    f = freqs[0].clone()
    f[:, 1:33:3] = freqs[1][:, 1:33:3]
    f[:, 2:30:3] = freqs[2][:, 2:30:3]
    f = torch.cat([f, f], -1)
    return f.cos(), f.sin()


# ---------------------------------------------------------------------------------------------------------------------
# PLE: hashed n-gram embedding, injected at the start of layer 1


def ngram_rows(ids, multipliers, sizes, offsets, eos=EOS):
    """Table rows [T, 16] for token ids [T]: 8 hash heads over each token's 2-gram, then 8 over its 3-gram.
    The 2 previous ids start as EOS and reset to EOS after an EOS token. The int64 multiplies wrap, as in the
    model code; the hash constants are the checkpoint's buffers."""
    prev1, prev2 = [], []
    a, b = eos, eos  # ids at t-2, t-1
    for t in ids.tolist():
        prev2.append(a)
        prev1.append(b)
        a, b = (eos, eos) if t == eos else (b, t)
    m = multipliers
    h2 = (ids.long() * m[0]) ^ (torch.tensor(prev1) * m[1])
    h3 = h2 ^ (torch.tensor(prev2) * m[2])
    return torch.cat(
        [torch.remainder(h2[:, None], sizes[:8]) + offsets[:8], torch.remainder(h3[:, None], sizes[8:]) + offsets[8:]],
        1,
    )


def ple(W, ckpt, x, ids):
    """The PLE update for the residual x [T, 8192]."""
    e = "ple.ple_embedding."
    rows = ngram_rows(ids, W[e + "layer_multipliers"], W[e + "ngram_heads_vocab_sizes"], W[e + "ngram_heads_offsets"])
    emb = ckpt.ple_rows(rows).flatten(1)  # [T, 16 x 128]
    key = rms_norm(emb @ W["ple.key_proj.weight"].T, W["ple.norm_key.weight"], group=HIDDEN).unflatten(-1, (HC, HIDDEN))
    value = emb @ W["ple.value_proj.weight"].T
    query = rms_norm(x, W["ple.norm_query.weight"], group=HIDDEN).unflatten(-1, (HC, HIDDEN))
    gate = (key * query).sum(-1, keepdim=True) / math.sqrt(HIDDEN)
    gate = gate.sign() * gate.abs().clamp_min(1e-6).sqrt()
    gated = (torch.sigmoid(gate) * value[:, None]).flatten(1)
    normed = rms_norm(gated, W["ple.norm_conv.weight"], group=HIDDEN)
    return gated + causal_conv(normed, W["ple.conv1d.weight"], dilation=3)


# ---------------------------------------------------------------------------------------------------------------------
# hyper-connections


def hc_mix(W, p, x):
    """Mix the 4 streams of x [T, 8192] into one 2048-wide input. Also returns the 4 write-back weights."""
    xn = rms_norm(x, W[p + "hc_norm.weight"], group=HIDDEN)
    mix = torch.sigmoid(F.silu(xn @ W[p + "input_mix_weight_down.weight"].T / HC) @ W[p + "input_mix_weight_up.weight"].T)
    mixed = (mix * xn).unflatten(-1, (HC, HIDDEN)).mean(-2)
    if p + "block_inject_weight.weight" not in W:
        return mixed, None
    return mixed, 2 * torch.sigmoid(xn @ W[p + "block_inject_weight.weight"].T / HC)


def hc_write(x, out, inject):
    return x + (out[:, None, :] * inject[:, :, None]).flatten(1)


# ---------------------------------------------------------------------------------------------------------------------
# Gated DeltaNet


def gated_delta_rule(q, k, v, g, beta, state=None):
    """Recurrent gated delta rule, one token at a time.
    q, k [T, H, 128] (l2-normed; q also scaled by 128^-0.5), v [T, H, 128], g (log decay) and beta [T, H].
    state [H, 128 (k), 128 (v)] fp32. Returns outputs [T, H, 128] and the final state."""
    S = torch.zeros(q.shape[1], q.shape[2], v.shape[2]) if state is None else state.clone()
    out = []
    for t in range(len(q)):
        S = S * g[t].exp()[:, None, None]
        delta = (v[t] - torch.einsum("hk,hkv->hv", k[t], S)) * beta[t][:, None]
        S = S + k[t][:, :, None] * delta[:, None, :]
        out.append(torch.einsum("hk,hkv->hv", q[t], S))
    return torch.stack(out), S


def deltanet(W, x):
    T = len(x)
    a = "linear_attn."
    qkv = causal_conv(x @ W[a + "in_proj_qkv.weight"].T, W[a + "conv1d.weight"])
    q, k, v = qkv.split([2048, 2048, 4096], -1)
    # 16 q/k heads; each serves 2 consecutive of the 32 v heads
    q = l2norm(q.view(T, 16, 128)).repeat_interleave(2, 1) * 128**-0.5
    k = l2norm(k.view(T, 16, 128)).repeat_interleave(2, 1)
    v = v.view(T, 32, 128)
    beta = torch.sigmoid(x @ W[a + "in_proj_b.weight"].T)
    g = -W[a + "A_log"].exp() * F.softplus(x @ W[a + "in_proj_a.weight"].T + W[a + "dt_bias"])
    o, _ = gated_delta_rule(q, k, v, g, beta)
    z = (x @ W[a + "in_proj_z.weight"].T).view(T, 32, 128)
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * W[a + "norm.weight"] * torch.sigmoid(z)
    return edited(W, a + "out_proj.weight", o.flatten(1) @ W[a + "out_proj.weight"].T)


# ---------------------------------------------------------------------------------------------------------------------
# Qwen Sparse Attention


def indexer(W, x, cos, sin, budget=2048):
    """visible [T, T] bool: for each query, the top budget/4 finished groups of 4 tokens by indexer score, plus the
    query's unfinished tail group (up to and including itself)."""
    T = len(x)
    i = "self_attn.indexer."
    qk = x @ W[i + "index_qk_proj.weight"].T
    q = apply_rope(rms_norm(qk[:, :512].view(T, 4, 128), W[i + "q_layernorm.weight"]), cos, sin)
    n = T // 4
    # group key: mean of the 4 raw keys, then norm, then RoPE at the group's first token
    kg = rms_norm(qk[: 4 * n, 512:].view(n, 4, 128).mean(1), W[i + "k_layernorm.weight"])
    kg = apply_rope(kg[:, None], cos[0 : 4 * n : 4], sin[0 : 4 * n : 4])[:, 0]
    scores = torch.relu(torch.einsum("thd,gd->thg", q, kg)).sum(1) / math.sqrt(128)  # [T, n]
    done = (torch.arange(T) + 1) // 4  # groups finished at each query
    scores = scores.masked_fill(torch.arange(n)[None] >= done[:, None], float("-inf"))
    top = scores.topk(min(budget // 4, n), -1)
    groups = torch.zeros(T, n + 1, dtype=torch.bool)
    groups.scatter_(1, top.indices.masked_fill(top.values == float("-inf"), n), True)
    visible = torch.zeros(T, T, dtype=torch.bool)
    visible[:, : 4 * n] = groups[:, :n].repeat_interleave(4, 1)
    s = torch.arange(T)
    return visible | ((s[None] >= 4 * done[:, None]) & (s[None] <= s[:, None]))


def qsa(W, x, cos, sin, budget=2048):
    T = len(x)
    a = "self_attn."
    q, gate = (x @ W[a + "q_proj.weight"].T).view(T, 16, 512).split(256, -1)
    q = apply_rope(rms_norm(q, W[a + "q_norm.weight"]), cos, sin)
    k = apply_rope(rms_norm((x @ W[a + "k_proj.weight"].T).view(T, 2, 256), W[a + "k_norm.weight"]), cos, sin)
    v = (x @ W[a + "v_proj.weight"].T).view(T, 2, 256)
    k, v = k.repeat_interleave(8, 1), v.repeat_interleave(8, 1)  # GQA: kv head j serves q heads 8j..8j+7
    s = torch.einsum("thd,shd->hts", q, k) * 256**-0.5
    p = s.masked_fill(~indexer(W, x, cos, sin, budget), float("-inf")).softmax(-1)
    o = torch.einsum("hts,shd->thd", p, v).reshape(T, 4096) * torch.sigmoid(gate.reshape(T, 4096))
    return edited(W, a + "o_proj.weight", o @ W[a + "o_proj.weight"].T)


# ---------------------------------------------------------------------------------------------------------------------
# MoE


def moe(W, ckpt, layer, x):
    """8 of 256 routed experts (softmax, top-8, renormalized) plus the sigmoid-gated shared expert."""
    probs = (x @ W["mlp.gate.weight"].T).softmax(-1)
    weight, idx = probs.topk(8, -1)
    weight = weight / weight.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    for e in idx.unique().tolist():
        tok, slot = (idx == e).nonzero(as_tuple=True)
        gate, up, down = ckpt.expert(layer, e)
        h = x[tok]
        out.index_add_(0, tok, ((F.silu(h @ gate.T) * (h @ up.T)) @ down.T) * weight[tok, slot, None])
    s = "mlp.shared_expert."
    shared = (F.silu(x @ W[s + "gate_proj.weight"].T) * (x @ W[s + "up_proj.weight"].T)) @ W[s + "down_proj.weight"].T
    out, shared = edited(W, "mlp.experts.down_proj", out), edited(W, s + "down_proj.weight", shared)
    return out + torch.sigmoid(x @ W["mlp.shared_expert_gate.weight"].T) * shared


# ---------------------------------------------------------------------------------------------------------------------
# the text model


class Seq:
    """One prompt: token ids [T], mRoPE cos/sin, and its residual x [T, 8192]."""

    def __init__(self, ids, grids=(), x=None):
        self.ids = torch.as_tensor(ids)
        self.cos, self.sin = mrope_cos_sin(mrope_positions(self.ids.tolist(), grids))
        self.x = x


def embed(ckpt, ids, image_features=None):
    """Token embeddings, image pads replaced by the vision features in order, copied into all 4 streams."""
    x = ckpt.raw(LM + "embed_tokens.weight")[ids].float()
    if image_features is not None:
        x[ids == IMAGE_PAD] = image_features
    return x.repeat(1, HC)


def run_layer(ckpt, layer, seqs, W=None, budget=2048, edit=None):
    """One decoder layer over every sequence, in place on seq.x."""
    W = load_layer(ckpt, layer, edit) if W is None else W
    for s in seqs:
        x = s.x
        if layer == 1:
            x = x + ple(W, ckpt, x, s.ids)
        a, inject = hc_mix(W, "attn_hyper_connection.", x)
        y = deltanet(W, a) if is_linear(layer) else qsa(W, a, s.cos, s.sin, budget)
        s.x = hc_write(x, y, inject)
    # the MoE half is per token, so all sequences go through it at once
    x = torch.cat([s.x for s in seqs])
    a, inject = hc_mix(W, "mlp_hyper_connection.", x)
    x = hc_write(x, moe(W, ckpt, layer, a), inject)
    for s, part in zip(seqs, x.split([len(s.ids) for s in seqs])):
        s.x = part


def final_hidden(ckpt, x):
    """The 2048-wide state lm_head reads: the hyper-connection mixer over the 4 streams (there is no final norm)."""
    W = ckpt.prefix(LM + "hyper_connection_mixer.")
    return hc_mix(W, "", x)[0]


def lm_head(ckpt, h, rows=32768):
    """Logits [T, 248320] fp32, reading lm_head a slice at a time."""
    w = ckpt.raw("lm_head.weight")
    return torch.cat([h @ w[i : i + rows].float().T for i in range(0, VOCAB, rows)], 1)


def forward(ckpt, seqs, image_features=None, on_layer=None, edit=None):
    """Embed and run all 40 layers. image_features: one [pads, 2048] tensor per seq (or None).
    on_layer(layer, seqs) is called after each layer. edit: see load_edit ($QWEN_EDIT when None; {} for stock).
    Returns the final hidden [T, 2048] per seq."""
    edit = load_edit() if edit is None else edit
    for i, s in enumerate(seqs):
        s.x = embed(ckpt, s.ids, image_features[i] if image_features else None)
    for layer in range(40):
        run_layer(ckpt, layer, seqs, edit=edit)
        if on_layer:
            on_layer(layer, seqs)
    return [final_hidden(ckpt, s.x) for s in seqs]


# ---------------------------------------------------------------------------------------------------------------------
# vision tower: 27 ViT blocks (hidden 1152, 16 heads of 72), then a 2x2 patch merger to 2048


def vision_pos_embed(table, h, w):
    """Bilinear (align_corners) resample of the 48 x 48 learned table to h x w patches, in 2x2 merge-block order."""
    side = int(len(table) ** 0.5)
    grid = table.view(side, side, -1).permute(2, 0, 1)[None]
    pe = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    return pe.reshape(h // 2, 2, w // 2, 2, -1).transpose(1, 2).reshape(h * w, -1)


def vision_cos_sin(h, w):
    """2-D RoPE over the full 72 dims: 18 frequencies for the row, 18 for the column, in merge-block order."""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, 36, 2, dtype=torch.float) / 36))
    rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    block = lambda p: p.reshape(h // 2, 2, w // 2, 2).transpose(1, 2).flatten()  # noqa: E731
    f = (torch.stack([block(rows), block(cols)], -1)[..., None].float() * inv_freq).flatten(1)
    f = torch.cat([f, f], -1)
    return f.cos(), f.sin()


def vision(ckpt, pixels, grids):
    """Image features [patches / 4, 2048] for pixel_values [patches, 3 * 2 * 16 * 16] and grids [(1, h, w)] in
    patches, both as produced by transformers' Qwen2VLImageProcessor (patches in 2x2 merge-block order)."""
    V = "model.visual."
    W = ckpt.prefix(V, skip=("blocks.",))
    x = pixels.float() @ W["patch_embed.proj.weight"].flatten(1).T + W["patch_embed.proj.bias"]
    x = x + torch.cat([vision_pos_embed(W["pos_embed.weight"], h, w) for _, h, w in grids])
    cos, sin = (torch.cat(c) for c in zip(*(vision_cos_sin(h, w) for _, h, w in grids)))
    sizes = [t * h * w for t, h, w in grids]
    N = len(x)
    for b in range(27):
        B = ckpt.prefix(f"{V}blocks.{b}.")
        h = layer_norm(x, B["norm1.weight"], B["norm1.bias"])
        q, k, v = (h @ B["attn.qkv.weight"].T + B["attn.qkv.bias"]).view(N, 3, 16, 72).unbind(1)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = []
        for qi, ki, vi in zip(q.split(sizes), k.split(sizes), v.split(sizes)):  # full attention within each image
            p = (torch.einsum("thd,shd->hts", qi, ki) * 72**-0.5).softmax(-1)
            out.append(torch.einsum("hts,shd->thd", p, vi).reshape(len(qi), -1))
        x = x + torch.cat(out) @ B["attn.proj.weight"].T + B["attn.proj.bias"]
        h = layer_norm(x, B["norm2.weight"], B["norm2.bias"])
        h = F.gelu(h @ B["mlp.linear_fc1.weight"].T + B["mlp.linear_fc1.bias"], approximate="tanh")
        x = x + h @ B["mlp.linear_fc2.weight"].T + B["mlp.linear_fc2.bias"]
    x = layer_norm(x, W["merger.norm.weight"], W["merger.norm.bias"]).view(-1, 4 * 1152)
    x = F.gelu(x @ W["merger.linear_fc1.weight"].T + W["merger.linear_fc1.bias"])
    return x @ W["merger.linear_fc2.weight"].T + W["merger.linear_fc2.bias"]
