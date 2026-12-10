"""CPU, no checkpoint: model.py's layers over carried state == ref.py's whole-sequence math, on random weights.
QSA with a small budget (so the indexer really selects: top-k groups + tail, the path long contexts take) with K/V and
group keys stored exactly (the 4-bit / FP8 pool storage swapped for float tensors, so the comparison is about the
logic), fed in odd chunks and then through the decode step; DeltaNet and PLE (n-gram reset after EOS) in chunks;
mrope_positions == ref's; the 4-bit KV format's round trip.
Run: PATH=$PWD/.venv/bin:$PATH python tests/test_model_ops.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import model
import ref

torch.manual_seed(0)
CUTS = [13, 14, 40, 74]  # then decode steps to the end


def lin(*shape, scale=0.02):
    w = (torch.randn(*shape) * scale).bfloat16()
    return model.Lin(w, 'cpu', False), w.float()


def bare(budget=ref.HIDDEN):
    m = model.Model.__new__(model.Model)
    m.dev, m.pool, m.budget, m.K = torch.device('cpu'), None, budget, None  # torch path: these ops are the fallbacks
    return m


def chunks(T):
    a = 0
    for b in CUTS + list(range(CUTS[-1] + 1, T + 1)):
        yield a, b, b - a == 1 and a >= CUTS[-1]
        a = b


def test_qsa_selection_chunked_and_decode():
    torch.manual_seed(0)  # (own data: some seeds, e.g. 12 and 22, give near-tie top-k picks that differ chunked vs ref)
    T, budget = 80, 16
    W, R = {}, {}
    for n, shape in (('q_proj', (8192, 2048)), ('k_proj', (512, 2048)), ('v_proj', (512, 2048)),
                     ('o_proj', (2048, 4096)), ('indexer.index_qk_proj', (640, 2048))):
        W[f'self_attn.{n}.weight'], R[f'self_attn.{n}.weight'] = lin(*shape)
    for n, d in (('q_norm', 256), ('k_norm', 256), ('indexer.q_layernorm', 128), ('indexer.k_layernorm', 128)):
        W[f'self_attn.{n}.weight'] = R[f'self_attn.{n}.weight'] = torch.randn(d) * 0.1
    x = torch.randn(T, 2048)
    pos3 = model.mrope_positions(list(range(T)))
    cos, sin = ref.mrope_cos_sin(pos3)
    want = ref.qsa(R, x, cos, sin, budget)

    K, V, IK = torch.zeros(1024, 2, 256), torch.zeros(1024, 2, 256), torch.zeros(256, 128)
    saved = model.OPS['kv_write'], model.kv_read, model.ik_write, model.ik_read
    model.OPS['kv_write'] = lambda pool, t, layer, p, k, v: (K.index_copy_(0, p, k), V.index_copy_(0, p, v))
    model.kv_read = lambda pool, t, layer, pos: (K[pos], V[pos])
    model.ik_write = lambda pool, t, layer, g, key: IK.index_copy_(0, g, key)
    model.ik_read = lambda pool, t, layer, G: IK[:G]
    try:
        m, s, got = bare(budget), model.Seq('cpu', torch.zeros(4, dtype=torch.long)), []
        for a, b, dec in chunks(T):
            c, sn, p = cos[a:b], sin[a:b], torch.arange(a, b)
            if dec:
                s.irope.copy_(torch.where(p % 4 == 0, torch.stack([c[0], sn[0]]), s.irope))
            got.append(m.qsa(W, s, 3, x[a:b], c, sn, p, dec))
            if not dec:
                m._tail_rope(s, c, sn, b - a)
            s.pos = b
    finally:
        model.OPS['kv_write'], model.kv_read, model.ik_write, model.ik_read = saved
    got = torch.cat(got)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_deltanet_chunked_and_decode():
    T, a_ = 80, 'linear_attn.'
    W, R = {}, {}
    for n, shape in (('in_proj_qkv', (8192, 2048)), ('in_proj_z', (4096, 2048)), ('in_proj_a', (32, 2048)),
                     ('in_proj_b', (32, 2048)), ('out_proj', (2048, 4096))):
        W[a_ + n + '.weight'], R[a_ + n + '.weight'] = lin(*shape)
    for n, t in (('conv1d.weight', torch.randn(8192, 1, 4) * 0.3), ('A_log', torch.randn(32) * 0.5),
                 ('dt_bias', torch.randn(32) * 0.5), ('norm.weight', torch.randn(128) * 0.1)):
        W[a_ + n] = R[a_ + n] = t
    x = torch.randn(T, 2048)
    want = ref.deltanet(R, x)
    m, s = bare(), model.Seq('cpu', torch.zeros(4, dtype=torch.long))
    got = torch.cat([m.deltanet(W, s, 0, x[a:b]) for a, b, _ in chunks(T)])
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_ple_chunked_resets_after_eos():
    T = 80
    W, R = {}, {}
    for n, shape in (('ple.key_proj', (8192, 2048)), ('ple.value_proj', (2048, 2048))):
        W[n + '.weight'], R[n + '.weight'] = lin(*shape)
    for n in ('norm_key', 'norm_query', 'norm_conv'):
        W[f'ple.{n}.weight'] = R[f'ple.{n}.weight'] = torch.randn(8192) * 0.1
    W['ple.conv1d.weight'] = R['ple.conv1d.weight'] = torch.randn(8192, 1, 4) * 0.3
    mult = torch.tensor([0x7FFF_FFFF_FFFF_FFF1, 1234567890123456789, -987654321987654321])
    sizes = torch.tensor([1009 + 2 * i for i in range(16)])
    offs = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), sizes[:-1]]), 0)
    e = 'ple.ple_embedding.'
    R.update({e + 'layer_multipliers': mult, e + 'ngram_heads_vocab_sizes': sizes, e + 'ngram_heads_offsets': offs})
    table = torch.randn(int(sizes.sum()), 128)

    class Ck:
        ple_rows = staticmethod(lambda rows: table[rows])
    ids = torch.randint(0, 248000, (T,))
    ids[[5, 13, 14, 41]] = ref.EOS  # one right at a chunk boundary, two in a row
    x = torch.randn(T, 8192)
    want = ref.ple(R, Ck, x, ids)
    m, s, got = bare(), model.Seq('cpu', torch.zeros(4, dtype=torch.long)), []
    for a, b, _ in chunks(T):
        rows, s.ple = model.ngram_rows(ids[a:b].tolist(), s.ple, mult, sizes, offs)
        got.append(m.ple(W, s, x[a:b], table[rows].flatten(1)))
    torch.testing.assert_close(torch.cat(got), want, rtol=1e-4, atol=1e-5)


def test_mrope_positions_match_ref():
    P = ref.IMAGE_PAD
    ids = [1, 2] + [P] * 6 + [3, 4] + [P] * 12 + [5]
    grids = [(1, 4, 6), (1, 6, 8)]
    assert torch.equal(model.mrope_positions(ids, grids), ref.mrope_positions(ids, grids))
    assert torch.equal(model.mrope_positions(list(range(9))), ref.mrope_positions(list(range(9))))


def test_kv4_round_trip():
    x = torch.randn(5, 2, 256) * 3
    c, s = model.kv_quant(x)
    y = model.kv_dequant(c, s)
    g = x.unflatten(-1, (16, 16)).abs().amax(-1, keepdim=True)
    assert ((y - x).unflatten(-1, (16, 16)).abs() <= g / 7 * 0.5 * 1.07 + 1e-6).all()  # half a step (+ e4m3 scale)
    c, s = model.kv_quant(x, 8)  # 8-dim scales
    g = x.unflatten(-1, (32, 8)).abs().amax(-1, keepdim=True)
    assert ((model.kv_dequant(c, s) - x).unflatten(-1, (32, 8)).abs() <= g / 7 * 0.5 * 1.07 + 1e-6).all()


def test_fp8_kv_and_hadamard():
    x = torch.randn(5, 2, 256) * 3
    c, s = model.f8_quant(x)
    assert (s.log2() == s.log2().round()).all() and (c.float().abs().amax(-1) <= 448).all()  # power-of-two scale
    assert ((c.float() * s - x).abs() <= x.abs() / 16 + s * 2 ** -9).all()  # e4m3: 3 mantissa bits
    for n in (16, 256):
        h = model.hadamard(x, n)
        torch.testing.assert_close(model.hadamard(h, n), x, rtol=1e-5, atol=1e-5)  # its own inverse
        torch.testing.assert_close(h.norm(dim=-1), x.norm(dim=-1))  # orthogonal
        assert torch.allclose((h[..., :n] * h[..., :n]).sum(-1), (x[..., :n] ** 2).sum(-1), rtol=1e-4)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(name, 'OK')
    print('ALL OK')
