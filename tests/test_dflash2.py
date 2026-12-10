"""dflash2.DFlash2 against a literal restatement of SGLang's DFlash2 draft path (CPU, the real drafter weights, fp32).

The reference below follows sglang c19e9c7d (Apache-2.0, Copyright the SGLang Team) line by line where it is plain
torch: `_grouped_conv`, `_score_edges` and `CandidateSelector.sample_path`'s CPU branch are copied (minus
torch.compile); `DFlashDecoderLayer.forward` / `DFlashDraftModel.forward` keep their (hidden, residual) fused
add + RMSNorm flow; context rows go through `project_target_hidden` + `kv_proj_only` + `apply_k_norm` /
`apply_k_rope`; attention is the TARGET_VERIFY extend with the layer's DECODER (causal) type and window_left =
sliding_window - 1, written with torch's SDPA over the full context (no ring). Checked: the block's hidden rows,
the candidates, the selector lattice, the greedy walk and the q rows of a sampled walk, with a short context and with
one longer than the 2,048-token window.
Needs the drafter checkpoint ($QW_DFLASH2) and the target's embedding ($QW_MODEL); skipped without them."""
import os
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import dflash2  # noqa: E402
import ref  # noqa: E402

MODEL = os.environ.get('QW_MODEL', os.path.expanduser('~/llm/models/Qwen4-35B-A3B-NVFP4'))
pytestmark = pytest.mark.skipif(not (os.path.exists(os.path.join(dflash2.PATH, 'model.safetensors'))
                                     and os.path.isdir(MODEL)), reason='drafter / target weights not present')
H, BS, EPS = 2048, 8, 1e-6


# ------------------------------------------------------------------ copied from sglang (see the module docstring)
def _grouped_conv(hidden_states, delta, base, block_size, num_groups, group_size, taps):
    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    out = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        shifted = torch.where((position >= tap).view(-1, 1, 1), shifted, 0)
        out = out + coefficients[:, tap] * shifted
    return out.flatten(-2)


def _score_edges(*, predecessor_table, successor_table, candidate_ids, unary_logits, hidden, anchor_token_ids, top_k):
    keys = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        [anchor_token_ids[:, None, None].expand(-1, 1, top_k), candidate_ids[:, :-1]],
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], keys
    )


def _follow_maps(maps, initial_indices, edges: int):
    index = initial_indices
    path = [index]
    for edge in range(edges):
        index = maps[:, edge].gather(-1, index[:, None])[:, 0]
        path.append(index)
    return torch.stack(path, dim=1)


def sample_path(*, top_k, candidate_ids, scores, uniforms, temperatures, greedy_mask):
    temps = temperatures.view(-1, 1)
    initial_probs = torch.softmax(scores[:, 0, 0].float() / temps, dim=-1)
    initial_indices = (
        uniforms[:, :1]
        .ge(initial_probs.cumsum(dim=-1))
        .sum(dim=-1)
        .clamp_max(top_k - 1)
    )
    transition_probs = torch.softmax(
        scores[:, 1:].float() / temps[:, :, None, None], dim=-1
    )
    local_maps = (
        uniforms[:, 1:, None, None]
        .ge(transition_probs.cumsum(dim=-1))
        .sum(dim=-1)
        .clamp_max(top_k - 1)
    )
    initial_indices = torch.where(
        greedy_mask, scores[:, 0, 0].argmax(dim=-1), initial_indices
    )
    local_maps = torch.where(
        greedy_mask[:, None, None], scores[:, 1:].argmax(dim=-1), local_maps
    )
    path_indices = _follow_maps(
        local_maps, initial_indices, int(scores.shape[1]) - 1
    )
    tokens = candidate_ids.gather(-1, path_indices.unsqueeze(-1))[:, :, 0]
    realized_rows = transition_probs.gather(
        2, path_indices[:, :-1, None, None].expand(-1, -1, 1, top_k)
    )[:, :, 0]
    q_rows = torch.cat((initial_probs.unsqueeze(1), realized_rows), dim=1)
    q_rows = torch.where(
        greedy_mask[:, None, None], F.one_hot(path_indices, top_k).float(), q_rows
    )
    return tokens, q_rows


# ------------------------------------------------------------------ the rest of the reference, restated
def norm(x, w, residual=None):
    """sglang RMSNorm (weight x, not 1 + x); with residual: the fused add, -> (out, new residual)."""
    if residual is not None:
        x = x + residual
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w
    return out if residual is None else (out, x)


def rotary(pos, x):
    """get_rope neox over head_dim 128, base 1e7: x [T, heads * 128]."""
    inv = 1.0 / (1e7 ** (torch.arange(0, 128, 2).float() / 128))
    f = pos.float()[:, None] * inv
    cos, sin = f.cos()[:, None], f.sin()[:, None]
    x = x.view(len(pos), -1, 128)
    x1, x2 = x[..., :64], x[..., 64:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1).flatten(1)


def reference(w, embed, lm_head, taps, x0, uniforms, temperature):
    """SGLang's DFlash2 round for one request whose context is taps [n, 5 x 2048] (positions 0..n-1), anchor x0 at
    position n. -> (h [8, H], cand [7, 16], scores [7, 16, 16], tokens [7], q_rows [7, 16])."""
    W = w.f32  # the checkpoint itself (bf16 -> fp32), not the drafter's fused copies
    n = len(taps)
    ctx = norm(taps.float() @ W('fc.weight').T, W('hidden_norm.weight'))          # project_target_hidden
    pos = torch.arange(n, n + BS)
    hidden_states = embed[torch.tensor([x0] + [dflash2.MASK] * 7)].float()
    residual, kpos = None, torch.cat((torch.arange(n), pos))
    # TARGET_VERIFY, DECODER attention, window_left = 2047: key j visible to query i iff j <= i and i - j <= 2047
    mask = (kpos[None] <= pos[:, None]) & (pos[:, None] - kpos[None] <= 2047)
    for L in range(5):
        p = f'layers.{L}.'
        if residual is None:
            residual, hidden_states = hidden_states, norm(hidden_states, W(p + 'input_layernorm.weight'))
        else:
            hidden_states, residual = norm(hidden_states, W(p + 'input_layernorm.weight'), residual)
        coef = (hidden_states @ W(p + 'attention_conv.kernel_projection.weight').T).reshape(BS, 2, 2, 128)
        hidden_states = _grouped_conv(hidden_states, coef[..., 0, :, :], W(p + 'attention_conv.base_kernel')[0],
                                      BS, 128, 16, 2)
        attention_kernel = coef[..., 1, :, :]
        # context K/V: kv_proj_only, apply_k_norm, apply_k_rope at the context positions
        ck = (ctx @ W(p + 'self_attn.k_proj.weight').T).view(n, 2, 128)
        ck = rotary(torch.arange(n), norm(ck, W(p + 'self_attn.k_norm.weight')).flatten(1)).view(n, 2, 128)
        cv = (ctx @ W(p + 'self_attn.v_proj.weight').T).view(n, 2, 128)
        q = norm((hidden_states @ W(p + 'self_attn.q_proj.weight').T).view(BS, 16, 128), W(p + 'self_attn.q_norm.weight'))
        k = norm((hidden_states @ W(p + 'self_attn.k_proj.weight').T).view(BS, 2, 128), W(p + 'self_attn.k_norm.weight'))
        v = (hidden_states @ W(p + 'self_attn.v_proj.weight').T).view(BS, 2, 128)
        q, k = rotary(pos, q.flatten(1)).view(BS, 16, 128), rotary(pos, k.flatten(1)).view(BS, 2, 128)
        keys = torch.cat((ck, k)).repeat_interleave(8, 1).transpose(0, 1)
        vals = torch.cat((cv, v)).repeat_interleave(8, 1).transpose(0, 1)
        attn = F.scaled_dot_product_attention(q.transpose(0, 1), keys, vals, attn_mask=mask)
        attn_out = attn.transpose(0, 1).reshape(BS, -1) @ W(p + 'self_attn.o_proj.weight').T
        attn_out = _grouped_conv(attn_out, attention_kernel, W(p + 'attention_conv.base_kernel')[1], BS, 128, 16, 2)
        hidden_states, residual = norm(attn_out, W(p + 'post_attention_layernorm.weight'), residual)
        coef = (hidden_states @ W(p + 'mlp_conv.kernel_projection.weight').T).reshape(BS, 2, 2, 128)
        hidden_states = _grouped_conv(hidden_states, coef[..., 0, :, :], W(p + 'mlp_conv.base_kernel')[0],
                                      BS, 128, 16, 2)
        gate_up = hidden_states @ torch.cat((W(p + 'mlp.gate_proj.weight'), W(p + 'mlp.up_proj.weight'))).T
        hidden_states = F.silu(gate_up[:, :6144]) * gate_up[:, 6144:]
        hidden_states = hidden_states @ W(p + 'mlp.down_proj.weight').T
        hidden_states = _grouped_conv(hidden_states, coef[..., 1, :, :], W(p + 'mlp_conv.base_kernel')[1],
                                      BS, 128, 16, 2)
    h, _ = norm(hidden_states, W('norm.weight'), residual)
    # _SelectorDraftSampler: rows 1..7, candidates from the target head, lattice, walk
    unary, cand = lm_head(h[1:]).topk(16, -1)
    scores = _score_edges(predecessor_table=W('candidate_selector.predecessor_codebook'),
                          successor_table=W('candidate_selector.successor_codebook'), candidate_ids=cand[None],
                          unary_logits=unary[None], hidden=(h[1:] @ W('candidate_selector.hidden_projection.weight').T)[None],
                          anchor_token_ids=torch.tensor([x0]), top_k=16)
    tokens, q_rows = sample_path(top_k=16, candidate_ids=cand[None], scores=scores, uniforms=uniforms[None],
                                 temperatures=torch.tensor([max(temperature, 1e-5)]),
                                 greedy_mask=torch.tensor([temperature <= 0]))
    return h, cand, scores[0], tokens[0], q_rows[0]


@pytest.fixture(scope='module')
def setup():
    torch.manual_seed(0)
    embed = ref.Checkpoint.from_dir(MODEL).raw(ref.LM + 'embed_tokens.weight')
    W64 = torch.randn(len(embed), 64) * 0.5
    lm_head = lambda h: h[:, :64] @ W64.T  # noqa: E731  (a cheap stand-in head; only top-16 + logits are used)
    df = dflash2.DFlash2(lm_head=lm_head, embed=embed, dtype=torch.float32)
    return df, embed, lm_head, ref.Checkpoint([os.path.join(dflash2.PATH, 'model.safetensors')])


@pytest.mark.parametrize('n', [37, 2100])
def test_round_matches_sglang(setup, n):
    df, embed, lm_head, w = setup
    g = torch.Generator().manual_seed(n)
    taps = torch.randn(n, 5 * H, generator=g) * 3
    x0 = 9707
    st = df.state()
    for a in range(0, n, 500):  # in chunks, as prefill would
        df.extend(st, taps[a:a + 500])
    h = df.backbone(st, x0)
    u = torch.rand(7, generator=g)
    rh, rc, rs, rt, rq = reference(w, embed, lm_head, taps, x0, u, 0.0)
    print('n', n, 'max |h - ref| / max |ref|', float((h - rh).abs().max() / rh.abs().max()))
    assert (h - rh).abs().max() < 2e-3 * rh.abs().max(), (h - rh).abs().max()
    cand, S = df.lattice(rh[1:], x0)  # the selector on the same rows (a near-tie in top-16 must not flip the test)
    assert torch.equal(cand, rc)
    assert (S - rs).abs().max() < 1e-3 * rs.abs().max()
    d = df.draft(st, x0)
    if torch.equal(df.lattice(h[1:], x0)[0], cand):  # (same candidates from our own rows: the walk must agree)
        assert d.ids == rt.tolist() and torch.equal(d.q, rq)
    # sampled: the walk's q rows along its path are SGLang's realized rows along the same path
    for T in (0.7, 1.0):
        d = df.draft(st, x0, temperature=T, gen=torch.Generator().manual_seed(1))
        cand, S = df.lattice(h[1:], x0)  # the rows this walk ran on
        path = [int((cand[j] == t).nonzero()) for j, t in enumerate(d.ids)]
        trans = (S / T).softmax(-1)
        want = torch.stack([(S[0, 0] / T).softmax(-1)] + [trans[j, path[j - 1]] for j in range(1, 7)])
        _, _, _, _, rq = reference(w, embed, lm_head, taps, x0, u, T)
        assert (d.q - want).abs().max() < 1e-5 and (want[0] - rq[0]).abs().max() < 1e-4


def test_extend_with_only_the_last_rows(setup):
    """A long prefill chunk hands only its last WIN rows' taps: same context as handing them all."""
    df = setup[0]
    taps = torch.randn(2100, 5 * H, generator=torch.Generator().manual_seed(3))
    a, b = df.state(10), df.state(10)
    df.extend(a, taps)
    df.extend(b, taps[-dflash2.WIN:], n=2100)
    assert a.n == b.n == 2110 and torch.equal(a.pos, b.pos) and torch.equal(a.k, b.k) and torch.equal(a.v, b.v)


def test_graph_body_equals_eager_draft(setup):
    """The CUDA-graph round's body (_gbody: static buffers, every input a tensor, all 7 rows) drafts what the eager
    draft() does, greedy and sampled with the target's noise (run here without the graph, on CPU); also with noise
    given as full Gumbel rows (host-sampled requests: 'host' body, a tensor or a callable noise(k))."""
    import spec
    from types import SimpleNamespace
    df = setup[0]
    g = torch.Generator().manual_seed(5)
    st = df.state()
    df.extend(st, torch.randn(300, 5 * H, generator=g) * 3)
    x0, seed, step0 = 9707, 1234, st.n + 1
    z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt)  # noqa: E731
    df.gb = SimpleNamespace(k=st.k.clone(), v=st.v.clone(), pos=st.pos.clone(), x0row=df.rows(torch.tensor([x0])),
                            p0=torch.tensor(st.n), x0=torch.tensor(x0), temp=torch.tensor(0.8), seed=torch.tensor(seed),
                            step=torch.tensor(step0), ids=z(7, dt=torch.long), q=z(7, 16), conf=z(7),
                            cand=z(7, 16, dt=torch.long), G=z(7, df.V))
    rows = torch.stack([spec.gumbel(seed, step0 + j, torch.arange(df.V)) for j in range(7)])  # the same noise, [7, V]
    df.gb.G.copy_(rows)
    for sampled, T in ((False, 0.0), (True, 0.8)):
        df._gbody(sampled)
        for k in (7, 3):
            d = df.draft(st, x0, k, T, noise=(seed, step0) if sampled else None)
            assert d.ids == df.gb.ids[:k].tolist() and torch.allclose(d.q.double(), df.gb.q[:k].double()), (sampled, k)
            assert torch.allclose(torch.tensor(d.conf, dtype=torch.float64), df.gb.conf[:k].double())
            if sampled:  # noise rows: the same drafts as the (seed, step) hash, eager and in the 'host' body
                for nz in (rows, lambda n: rows[:n]):
                    h = df.draft(st, x0, k, T, noise=nz)
                    assert h.ids == d.ids and torch.equal(h.q, d.q), k
    ids = df.gb.ids.clone()
    df._gbody('host')
    assert torch.equal(df.gb.ids, ids)
    # the graph's one host read: the same outputs packed as fp64 [ids | conf | cand | q] (pk)
    for sampled in (False, True):
        df._gbody(sampled)
        want = torch.cat((df.gb.ids.double(), df.gb.conf.double(), df.gb.cand.double().flatten(),
                          df.gb.q.double().flatten()))
        df.gb.pk = pk = torch.zeros(len(want), dtype=torch.float64)
        df._gbody(sampled)
        del df.gb.pk
        assert torch.equal(pk, want), sampled


def test_draft_batch_is_per_state_draft(setup):
    """draft_batch (the torch path: a loop of draft()) gives each state its own draft(), greedy and seeded; the lane
    helpers' torch paths (block conv, per-lane top-K limit / id map) equal the per-block calls."""
    df = setup[0]
    g = torch.Generator().manual_seed(11)
    sts = []
    for n in (40, 90, 300):
        st = df.state()
        df.extend(st, torch.randn(n, 5 * H, generator=g) * 3)
        sts.append(st)
    x0s, temps, noises = [9707, 31, 1234], [0.0, 0.8, 0.7], [None, (5, 41), (9, 91)]
    got = df.draft_batch(sts, x0s, temps, noises, k=5)
    for d, st, x0, t, nz in zip(got, sts, x0s, temps, noises):
        e = df.draft(st, x0, 5, t, noise=nz)
        assert d.ids == e.ids and torch.equal(d.q, e.q) and d.conf == e.conf
    assert [d.ids for d in df.draft_batch(sts[:1], x0s[:1], temps[:1], noises[:1])] == [df.draft(sts[0], x0s[0]).ids]
    y, delta, base = torch.randn(24, H, generator=g), torch.randn(24, 2, H // 16, generator=g), torch.randn(2, H)
    assert torch.equal(df._conv(y, delta, base), torch.cat([df._conv(y[i:i + 8], delta[i:i + 8], base)
                                                            for i in (0, 8, 16)]))
    lg, ids = torch.randn(21, 500, generator=g), torch.randint(0, 10 ** 5, (3, 500), generator=g)
    lim = torch.tensor([30, 100, 0])
    u, j = dflash2.top(lg, (400, lim), ids)
    for b in range(3):
        ub, jb = dflash2.top(lg[b * 7:(b + 1) * 7], (400, lim[b]), ids[b])
        assert torch.equal(u[b * 7:(b + 1) * 7], ub) and torch.equal(j[b * 7:(b + 1) * 7], jb)


def test_capture_all_takes_full_head_twins():
    """With the vocab-subset head on, capturing any drafter graph also captures its full-head twin (a wide request
    never pays a capture mid-decode); 'fold' and the host-noise key have none; nothing is captured twice."""
    df = object.__new__(dflash2.DFlash2)
    df.sub, df.graphs = object(), {}
    df._capture = lambda k: ('g', k)
    for k in ((False, 'sub'), True, ('b', 3, True, True), ('b', 2, False, False), 'fold', 'host'):
        df._capture_all(k)
    assert set(df.graphs) == {(False, 'sub'), False, True, (True, 'sub'), ('b', 3, True, True), ('b', 3, True, False),
                              ('b', 2, False, False), ('b', 2, False, True), 'fold', 'host'}
    df.sub, df.graphs = None, {}
    df._capture_all((False, 'sub'))
    assert set(df.graphs) == {(False, 'sub')}


def test_note_specials_are_not_foreign_text():
    """dflash2.note's wide rule counts tokens outside the subset head, but not chat specials (every chat prompt has
    ~7): two rare code tokens must not move a short-prompt request onto the full head."""
    import chat
    assert dflash2.SPECIAL == chat.FIRST_SPECIAL
    df = object.__new__(dflash2.DFlash2)
    df.sub = type('S', (), {'N': 98304})()
    st = dflash2.State.__new__(dflash2.State)
    st.extra, st.xset, st.nt, st.nx, st.wide = [], set(), 0, 0, False
    df.note(st, [chat.FIRST_SPECIAL + i % 4 for i in range(7)] + list(range(50)) + [100000, 100001])
    assert st.nx == 2 and not st.wide and len(st.extra) == 6  # (specials still get extra rows)
    df.note(st, [100000 + i for i in range(9)])
    assert st.wide
