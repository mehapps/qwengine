"""Fast CPU checks of ref.py pieces on tiny inputs (no checkpoint needed)."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ref  # noqa: E402

M64 = (1 << 64) - 1


def to_i64(x):
    x &= M64
    return x - (1 << 64) if x >> 63 else x


def test_ngram_rows_match_bigint_hash_and_reset_after_eos():
    eos = 7
    mult = torch.tensor([0x7FFF_FFFF_FFFF_FFF1, 1234567890123456789, -987654321987654321])
    sizes = torch.tensor([10_000_019 + 2 * i for i in range(16)])
    offsets = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), sizes[:-1]]), 0)
    ids = [5, 248000, 9, eos, 3, 4, 77, eos, eos, 12]
    got = ref.ngram_rows(torch.tensor(ids), mult, sizes, offsets, eos=eos)

    m = mult.tolist()
    for t, tok in enumerate(ids):
        seg = max([i + 1 for i in range(t) if ids[i] == eos], default=0)  # segment starts after the last EOS
        p1 = ids[t - 1] if t - 1 >= seg else eos
        p2 = ids[t - 2] if t - 2 >= seg else eos
        h2 = to_i64(tok * m[0]) ^ to_i64(p1 * m[1])
        h3 = h2 ^ to_i64(p2 * m[2])
        want = [h2 % s + o for s, o in zip(sizes[:8].tolist(), offsets[:8].tolist())]
        want += [h3 % s + o for s, o in zip(sizes[8:].tolist(), offsets[8:].tolist())]
        assert got[t].tolist() == want, t


def test_mrope_positions_text_and_image():
    P = ref.IMAGE_PAD
    assert torch.equal(ref.mrope_positions([1, 2, 3]), torch.arange(3).expand(3, 3))
    # 2 text, an image of 4 x 6 patches (2 x 3 merged = 6 pads), 1 text
    pos = ref.mrope_positions([1, 2] + [P] * 6 + [3], grids=[(1, 4, 6)])
    assert pos[:, :2].tolist() == [[0, 1]] * 3
    assert pos[0, 2:8].tolist() == [2] * 6
    assert pos[1, 2:8].tolist() == [2, 2, 2, 3, 3, 3]
    assert pos[2, 2:8].tolist() == [2, 3, 4, 2, 3, 4]
    assert pos[:, 8].tolist() == [5, 5, 5]  # resumes at start + max(2, 3)


def test_mrope_cos_sin_sections():
    pos = torch.tensor([[10], [20], [30]])
    cos, _ = ref.mrope_cos_sin(pos)
    inv = 1.0 / (10_000_000 ** (torch.arange(0, 64, 2, dtype=torch.float) / 64))
    for i in range(32):
        axis = 1 if (i % 3 == 1 and i < 33) else 2 if (i % 3 == 2 and i < 30) else 0
        want = torch.cos(pos[axis, 0].float() * inv[i])
        assert torch.allclose(cos[0, i], want) and torch.allclose(cos[0, i + 32], want), i


def chunked_gated_delta_rule(q, k, v, g, beta, chunk=4, state=None):
    """The chunked (WY / UT-transform) form of the gated delta rule, as in transformers'
    torch_chunk_gated_delta_rule (Apache-2.0) and flash-linear-attention's chunk kernels (MIT)."""
    q, k, v = (x.transpose(0, 1) for x in (q, k, v))  # [H, T, D]
    g, beta = g.T, beta.T
    H, T, _ = q.shape
    S = torch.zeros(H, k.shape[-1], v.shape[-1]) if state is None else state.clone()
    out = []
    for s in range(0, T, chunk):
        qc, kc, vc, gc, bc = q[:, s : s + chunk], k[:, s : s + chunk], v[:, s : s + chunk], g[:, s : s + chunk], beta[:, s : s + chunk]
        n = qc.shape[1]
        G = gc.cumsum(-1)
        decay = (G[:, :, None] - G[:, None, :]).masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf")).exp()
        kb, vb = kc * bc[..., None], vc * bc[..., None]
        A = torch.eye(n) + ((kb @ kc.transpose(-1, -2)) * decay).tril(-1)
        u = torch.linalg.solve_triangular(A, vb, upper=False)
        w = torch.linalg.solve_triangular(A, kb * G.exp()[..., None], upper=False)
        v_new = u - w @ S
        out.append((qc * G.exp()[..., None]) @ S + ((qc @ kc.transpose(-1, -2)) * decay) @ v_new)
        S = S * G[:, -1:].exp()[..., None] + (kc * (G[:, -1:] - G).exp()[..., None]).transpose(-1, -2) @ v_new
    return torch.cat(out, 1).transpose(0, 1), S


def delta_inputs(T=11, H=3, D=8, seed=0):
    torch.manual_seed(seed)
    q = ref.l2norm(torch.randn(T, H, D)) * D**-0.5
    k = ref.l2norm(torch.randn(T, H, D))
    v = torch.randn(T, H, D)
    g = -torch.rand(T, H)  # log decay <= 0
    beta = torch.rand(T, H)
    return q, k, v, g, beta


def test_delta_rule_recurrent_equals_chunked():
    q, k, v, g, beta = delta_inputs()
    S0 = torch.randn(3, 8, 8) * 0.1
    o1, s1 = ref.gated_delta_rule(q, k, v, g, beta, S0)
    o2, s2 = chunked_gated_delta_rule(q, k, v, g, beta, chunk=4, state=S0)
    torch.testing.assert_close(o1, o2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s1, s2, rtol=1e-5, atol=1e-5)


def test_delta_rule_state_carry_equals_whole():
    """A saved state resumes exactly where it left off (the basis of snapshots and verify-commit replay)."""
    q, k, v, g, beta = delta_inputs()
    o, s = ref.gated_delta_rule(q, k, v, g, beta)
    oa, sa = ref.gated_delta_rule(q[:6], k[:6], v[:6], g[:6], beta[:6])
    ob, sb = ref.gated_delta_rule(q[6:], k[6:], v[6:], g[6:], beta[6:], sa)
    torch.testing.assert_close(torch.cat([oa, ob]), o)
    torch.testing.assert_close(sb, s)


def test_causal_conv_is_causal_with_dilation():
    torch.manual_seed(0)
    x, w = torch.randn(20, 5), torch.randn(5, 1, 4)
    y = ref.causal_conv(x, w, dilation=3)
    x2 = x.clone()
    x2[12:] += 1.0
    torch.testing.assert_close(ref.causal_conv(x2, w, dilation=3)[:12], y[:12])
    t, c = 15, 2  # y[t] = silu(sum_j w[j] x[t - (3 - j) * 3])
    want = sum(w[c, 0, j] * x[t - (3 - j) * 3, c] for j in range(4))
    torch.testing.assert_close(y[t, c], torch.nn.functional.silu(want))


def tiny_indexer_weights(seed=0):
    torch.manual_seed(seed)
    i = "self_attn.indexer."
    return {
        i + "index_qk_proj.weight": torch.randn(640, 32),
        i + "q_layernorm.weight": torch.zeros(128),
        i + "k_layernorm.weight": torch.zeros(128),
    }


def test_indexer_full_budget_is_causal():
    T = 37
    W, x = tiny_indexer_weights(), torch.randn(T, 32)
    cos, sin = ref.mrope_cos_sin(torch.arange(T).expand(3, T))
    assert torch.equal(ref.indexer(W, x, cos, sin, budget=2048), torch.ones(T, T, dtype=torch.bool).tril())


def test_indexer_small_budget_keeps_tail_and_budget():
    T, budget = 61, 16
    W, x = tiny_indexer_weights(1), torch.randn(T, 32)
    cos, sin = ref.mrope_cos_sin(torch.arange(T).expand(3, T))
    vis = ref.indexer(W, x, cos, sin, budget=budget)
    assert not vis.triu(1).any()  # causal
    for t in range(T):
        tail = list(range(4 * ((t + 1) // 4), t + 1))
        assert vis[t, tail].all()
        assert vis[t].sum() == min(4 * ((t + 1) // 4), budget) + len(tail)
        groups = vis[t, : 4 * ((t + 1) // 4)].view(-1, 4)
        assert (groups.all(1) | ~groups.any(1)).all()  # whole groups only


def test_nvfp4_dequant_nibble_order():
    class Fake(ref.Checkpoint):
        def __init__(self, tensors):
            self.t = tensors

        def raw(self, name):
            return self.t[name]

    packed = torch.tensor([[0x2F, 0x70] + [0] * 6], dtype=torch.uint8)  # codes 15, 2, 0, 7, ...
    ck = Fake({
        "w.weight": packed,
        "w.weight_scale": torch.tensor([[2.0]]).to(torch.float8_e4m3fn),
        "w.weight_scale_2": torch.tensor(0.5),
    })
    got = ck.nvfp4("w")
    assert got.shape == (1, 16)
    assert got[0, :4].tolist() == [-6.0, 1.0, 0.0, 6.0]


def test_edit_on_output_equals_edited_weight():
    torch.manual_seed(0)
    W, x = torch.randn(64, 32, dtype=torch.float64), torch.randn(5, 32, dtype=torch.float64)
    B = torch.linalg.qr(torch.randn(64, 2, dtype=torch.float64))[0]
    weights = {"edit/w": {"B": B, "s": 1.5}}
    torch.testing.assert_close(ref.edited(weights, "w", x @ W.T), x @ (W - 1.5 * B @ B.T @ W).T)
    assert ref.edited(weights, "other", x) is x
