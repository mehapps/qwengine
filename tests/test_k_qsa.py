"""kernels/qsa.py vs ref.qsa / ref.indexer (Triton interpreter): 4-bit page writes, indexer keys across step
boundaries, top-512 selection, dense / sparse attention with splits."""
import math
from contextlib import contextmanager

import torch

from test_k_common import activations, checkpoint, noise, rel
from kernels import qsa
import kvpool
import model
import ref

LAYER = 7  # any of the 10 pool layers; not 0, so the layer stride is exercised


def layout():
    """kvpool.page_layout of the formats qsa.FMT selects (the tests swap FMT)."""
    f = qsa.FMT
    return kvpool.page_layout('fp8' if f['KF'] else 'int4', 'fp8' if f['VF'] else 'int4', f['GS'],
                              'bf16' if f['IKB'] else 'fp8')


def make_pool(pages=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    pool = {}
    for k, (rows, shape, dt) in layout().items():  # garbage everywhere (no NaN / inf)
        if dt == torch.float32:
            pool[k] = torch.rand(pages, rows, *shape, generator=g)
        elif dt == torch.bfloat16:
            pool[k] = torch.randn(pages, rows, *shape, generator=g).bfloat16()
        else:
            x = torch.randint(0, 255, (pages, rows, *shape), generator=g, dtype=torch.uint8)
            if dt != torch.uint8:
                x[(x & 127) == 127] = 0
            pool[k] = x.view(dt)
    return pool


def weights(gen):
    return {k: (torch.randn(d, generator=gen) * 0.1).bfloat16() for k, d in
            (('q_norm', 256), ('k_norm', 256), ('iq_norm', 128), ('ik_norm', 128))}


def rope_ids(T):
    return ref.mrope_cos_sin(ref.mrope_positions(list(range(T))))


def kv_deq(pool, tbl, P, layer=LAYER):
    """Dequantized K, V [P, 2, 256] of positions 0..P-1 from the pages (the format, restated in torch), un-rotated."""
    pos = torch.arange(P)
    rows = tbl[pos // 256] * 256 + pos % 256
    out = []
    for n, F, R in (('k', qsa.FMT['KF'], qsa.FMT['RK']), ('v', qsa.FMT['VF'], qsa.FMT['RV'])):
        s = pool[n + 's'].view(-1, 10, 2, pool[n + 's'].shape[-1])[rows][:, layer].float()
        if F:
            x = pool[n].view(-1, 10, 2, 256)[rows][:, layer].float() * s
        else:
            c = pool[n].view(-1, 10, 2, 128)[rows][:, layer].long()
            codes = torch.stack([((c & 15) ^ 8) - 8, ((c >> 4) ^ 8) - 8], -1).flatten(-2)
            x = codes * s.repeat_interleave(256 // s.shape[-1], -1)
        out.append(model.hadamard(x, R))
    return out


def quant4(x, gs=16):
    """The int4 format in torch: per gs dims, s = e4m3(amax / 7), code = clamp(round(x / s), -7, 7)."""
    g = x.unflatten(-1, (-1, gs))
    s = (g.abs().amax(-1, keepdim=True) / 7).to(torch.float8_e4m3fn).float()
    return (torch.where(s > 0, (g / s).round().clamp(-7, 7), 0.) * s).flatten(-2)


def group_keys(pool, tbl, n, layer=LAYER):
    g = torch.arange(n)
    rows = tbl[g // 64] * 64 + g % 64
    k = pool['ik'].view(-1, 10, 128)[rows][:, layer].float()
    return k if qsa.FMT['IKB'] else k * pool['iks'].view(-1, 10)[rows][:, layer, None]


class Seq:
    """Random raw projections for one sequence of T tokens."""

    def __init__(self, T, gen, scale=1.0):
        r = lambda *s: (torch.randn(*s, generator=gen) * scale).bfloat16()  # noqa: E731
        self.k, self.v, self.qg, self.iqk = r(T, 512), r(T, 512), r(T, 8192), r(T, 640)
        self.cos, self.sin = rope_ids(T)


def write_steps(pool, W, s, tbl, cuts, slot=1):
    """Write a sequence's rows in steps (P0 = each cut), committing the indexer tail between steps."""
    itail, irope = torch.zeros(3, 3, 128, dtype=torch.bfloat16), torch.zeros(3, 2, 64)
    slots = torch.tensor([slot], dtype=torch.int32)
    a = 0
    for z in cuts + [len(s.k)]:
        P0 = torch.tensor([a], dtype=torch.int32)
        sl = slice(a, z)
        if z - a == 1:  # a decode step: write() commits the tail itself, irope in place (as Model._k_core)
            qsa.write(s.k[sl], s.v[sl], s.iqk[sl, 512:], s.cos[sl], s.sin[sl], W, pool, LAYER, tbl[None], P0, itail,
                      irope, slots, irope)
        else:
            qsa.write(s.k[sl], s.v[sl], s.iqk[sl, 512:], s.cos[sl], s.sin[sl], W, pool, LAYER, tbl[None], P0, itail,
                      irope, slots)
            qsa.commit_tail(itail, irope, slots, s.iqk[None, sl, 512:], s.cos[None, sl], s.sin[None, sl], P0)
        a = z


def test_decode_tail_irope_in_place():
    """A decode step writes irope in place (one irope per slot, shared by the 10 QSA layers): it may change only at a
    group start (pos % 4 == 0). At pos % 4 == 3 the next QSA layer still reads it to finish the group."""
    gen = torch.Generator().manual_seed(1)
    W, s, tbl = weights(gen), Seq(8, gen), torch.tensor([5, 2, 9])
    pool, slots = make_pool(), torch.tensor([1], dtype=torch.int32)
    for p in range(8):
        itail, irope = torch.zeros(3, 3, 128, dtype=torch.bfloat16), torch.randn(3, 2, 64, generator=gen)
        before = irope.clone()
        qsa.write(s.k[p:p + 1], s.v[p:p + 1], s.iqk[p:p + 1, 512:], s.cos[p:p + 1], s.sin[p:p + 1], W, pool, LAYER,
                  tbl[None], torch.tensor([p], dtype=torch.int32), itail, irope, slots, irope)
        want = torch.stack([s.cos[p], s.sin[p]]) if p % 4 == 0 else before[1]
        assert torch.equal(irope[1], want) and torch.equal(irope[[0, 2]], before[[0, 2]]), p


def test_write_format_and_group_keys_across_steps():
    gen = torch.Generator().manual_seed(0)
    W, T = weights(gen), 75
    s = Seq(T, gen)
    tbl = torch.tensor([5, 2, 9])
    pool = make_pool()
    write_steps(pool, W, s, tbl, [3, 4, 9, 10, 11, 12, 13, 30, 31])  # tails of 0..3 rows carried between steps
    K, V = kv_deq(pool, tbl, T)
    kn = ref.apply_rope(ref.rms_norm(s.k.float().view(T, 2, 256), W['k_norm'].float()), s.cos, s.sin)
    print(f'K vs format rel {rel(K, quant4(kn)):.2e}, V {rel(V, quant4(s.v.float().view(T, 2, 256))):.2e}; '
          f'4-bit error: K {rel(K, kn):.3f}, V {rel(V, s.v.float().view(T, 2, 256)):.3f}')
    assert rel(K, quant4(kn)) < 1e-3 and torch.equal(V, quant4(s.v.float().view(T, 2, 256)))
    # indexer group keys == ref.indexer's (mean of 4 raw keys, norm, RoPE at the group start), to fp8 precision
    n = T // 4
    kg = ref.rms_norm(s.iqk[:4 * n, 512:].float().view(n, 4, 128).mean(1), W['ik_norm'].float())
    kg = ref.apply_rope(kg[:, None], s.cos[0:4 * n:4], s.sin[0:4 * n:4])[:, 0]
    got = group_keys(pool, tbl, n)
    print(f'indexer keys rel {rel(got, kg):.2e}')
    assert rel(got, kg) < 0.03
    one = make_pool()  # bit-identical to writing everything in one step
    write_steps(one, W, s, tbl, [])
    for k in layout():
        assert torch.equal(pool[k].view(torch.uint8)[tbl], one[k].view(torch.uint8)[tbl]), k


def ref_attention(qg, s, W, K, V, visible, rows):
    """ref.qsa's attention (queries from qg) on K/V [P, 2, 256] and visible [len(rows), P] -> gated o [rows, 4096]."""
    T = len(rows)
    q, gate = qg[rows].float().view(T, 16, 512).split(256, -1)
    q = ref.apply_rope(ref.rms_norm(q, W['q_norm'].float()), s.cos[rows], s.sin[rows])
    k, v = K.repeat_interleave(8, 1), V.repeat_interleave(8, 1)
    sc = torch.einsum('thd,shd->hts', q, k) * 256**-0.5
    p = sc.masked_fill(~visible, float('-inf')).softmax(-1)
    return torch.einsum('hts,shd->thd', p, v).reshape(T, 4096) * torch.sigmoid(gate.reshape(T, 4096))


def check(name, got, want, base):
    print(f'{name}: rel {rel(got, want):.2e} (1-ulp noise {base:.2e})')
    assert rel(got, want) < 2 * base


def test_dense_prefill_and_short_decode():
    gen = torch.Generator().manual_seed(1)
    W, T = weights(gen), 150
    s = Seq(T, gen)
    tbl = torch.tensor([3, 0])
    pool = make_pool()
    write_steps(pool, W, s, tbl, [100])
    K, V = kv_deq(pool, tbl, T)
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    want = ref_attention(s.qg, s, W, K, V, causal, torch.arange(T))
    base = noise(lambda qg: ref_attention(qg, s, W, K, V, causal, torch.arange(T)), s.qg)
    rows = slice(100, 150)
    P0 = torch.tensor([100], dtype=torch.int32)
    got = qsa.attention(s.qg[rows], s.cos[rows], s.sin[rows], W, pool, LAYER, tbl[None], P0, 50, dense=True)
    check('dense prefill chunk 100..150', got, want[rows], base)
    # the same queries as single-query (decode) rows: all groups + the tail, split 8 ways and unsplit
    for splits in (8, 1):
        got = qsa.attention(s.qg[rows], s.cos[rows], s.sin[rows], W, pool, LAYER, tbl[None], P0, 50, splits=splits)
        check(f'sparse path, <= 512 groups, splits={splits}', got, want[rows], base)
    trow = torch.tensor([1], dtype=torch.int32)  # the page table as row 1 of a bigger table (decode: rows by slot)
    assert torch.equal(got, qsa.attention(s.qg[rows], s.cos[rows], s.sin[rows], W, pool, LAYER,
                                          torch.stack([tbl.flip(0), tbl]), P0, 50, splits=1, trow=trow))


def test_long_context_selection_and_sparse_attention():
    gen = torch.Generator().manual_seed(2)
    W, T, n = weights(gen), 2200, 3
    s = Seq(T, gen)
    tbl = torch.tensor([7, 1, 4, 10, 2, 8, 12, 0, 3])
    pool = make_pool(pages=13)
    write_steps(pool, W, s, tbl, [2000, T - n])
    P0 = torch.tensor([T - n], dtype=torch.int32)
    rows = torch.arange(T - n, T)
    iq = s.iqk[rows, :512]
    sel = qsa.select(iq, s.cos[rows], s.sin[rows], W, pool, LAYER, tbl[None], P0, n)
    # the selection vs ref.indexer's rule on the stored (fp8) keys: top 512 finished groups by score
    kg = group_keys(pool, tbl, T // 4)
    q = ref.apply_rope(ref.rms_norm(iq.float().view(n, 4, 128), W['iq_norm'].float()), s.cos[rows], s.sin[rows])
    score = torch.relu(torch.einsum('thd,gd->thg', q.bfloat16().float(), kg)).sum(1) / math.sqrt(128)
    for i, t in enumerate(rows.tolist()):
        done = (t + 1) // 4
        sc = score[i, :done]
        got = sel[i][sel[i] >= 0]
        assert len(got) == 512 and torch.equal(got, got.sort().values) and int(got.max()) < done
        kth = sc.topk(512).values[-1]
        mine = torch.zeros(done, dtype=torch.bool)
        mine[got.long()] = True
        # every selected group scores >= every unselected one, up to the fp32 summation order (1e-5)
        assert sc[mine].min() >= sc[~mine].max() - 1e-5 * kth.abs()
        print(f'query {t}: {done} finished groups, 512th score {kth:.4f}, '
              f'{int((mine != (sc >= kth)).sum())} boundary differences vs fp32 torch')
    K, V = kv_deq(pool, tbl, T)
    vis = torch.zeros(n, T, dtype=torch.bool)
    for i, t in enumerate(rows.tolist()):
        g = sel[i][sel[i] >= 0].long()
        vis[i, (4 * g[:, None] + torch.arange(4)).flatten()] = True
        vis[i, 4 * ((t + 1) // 4):t + 1] = True  # the unfinished tail group
    want = ref_attention(s.qg, s, W, K, V, vis, rows)
    base = noise(lambda qg: ref_attention(qg, s, W, K, V, vis, rows), s.qg)
    for splits in (8, 1):
        got = qsa.attention(s.qg[rows], s.cos[rows], s.sin[rows], W, pool, LAYER, tbl[None], P0, n, sel=sel,
                            splits=splits)
        check(f'sparse attention, 2200 context, splits={splits}', got, want, base)


def test_batched_decode_selection():
    """select over a decode batch (B = 2, n = 1, a fixed scan bucket as the decode graphs use) == each sequence alone:
    every sequence's groups come from its own scores (the sort keys once all landed in sequence 0's rows)."""
    gen = torch.Generator().manual_seed(4)
    W, pool = weights(gen), make_pool(pages=34)
    tbl = torch.arange(1, 33).view(2, 16)
    P0 = torch.tensor([2300, 2700], dtype=torch.int32)
    iq, cos, sin = torch.randn(2, 512, generator=gen).bfloat16(), torch.rand(2, 64), torch.rand(2, 64)
    both = qsa.select(iq, cos, sin, W, pool, LAYER, tbl, P0, 1, ng=1024)
    for b in range(2):
        one = qsa.select(iq[b:b + 1], cos[b:b + 1], sin[b:b + 1], W, pool, LAYER, tbl[b:b + 1], P0[b:b + 1], 1, ng=1024)
        assert torch.equal(both[b:b + 1], one) and int(both[b].max()) < (int(P0[b]) + 1) // 4, b
    trow = torch.tensor([1, 0], dtype=torch.int32)  # rows of the page table by slot
    assert torch.equal(both, qsa.select(iq, cos, sin, W, pool, LAYER, tbl.flip(0), P0, 1, ng=1024, trow=trow))


def test_real_layer_4bit_error(tag='default'):
    """Layer 3 on captured activations: kernel (4-bit K/V) vs ref.qsa's attention in fp32 (informational: the 4-bit
    K/V error), and vs the same math on the dequantized pages (the kernel's own error)."""
    ck = checkpoint()
    x, cos, sin = activations()['qsa3']
    T = 300
    x, cos, sin = x[:T].bfloat16().float(), cos[:T], sin[:T]
    W3 = ref.load_layer(ck, 3)
    a = 'self_attn.'
    W = {'q_norm': W3[a + 'q_norm.weight'], 'k_norm': W3[a + 'k_norm.weight'],
         'iq_norm': W3[a + 'indexer.q_layernorm.weight'], 'ik_norm': W3[a + 'indexer.k_layernorm.weight']}
    s = Seq(1, torch.Generator())
    s.qg, s.k, s.v, s.iqk = ((x @ W3[a + n].T).bfloat16() for n in
                             ('q_proj.weight', 'k_proj.weight', 'v_proj.weight', 'indexer.index_qk_proj.weight'))
    s.cos, s.sin = cos, sin
    tbl = torch.tensor([4, 1])
    pool = make_pool()
    write_steps(pool, W, s, tbl, [])
    got = qsa.attention(s.qg, cos, sin, W, pool, LAYER, tbl[None], torch.tensor([0], dtype=torch.int32), T, dense=True)
    K, V = kv_deq(pool, tbl, T)
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    want = ref_attention(s.qg, s, W, K, V, causal, torch.arange(T))
    base = noise(lambda qg: ref_attention(qg, s, W, K, V, causal, torch.arange(T)), s.qg)
    check('real layer 3 vs dequantized-page math', got, want, base)
    kn = ref.apply_rope(ref.rms_norm(s.k.float().view(T, 2, 256), W['k_norm'].float()), cos, sin)
    exact = ref_attention(s.qg, s, W, kn, s.v.float().view(T, 2, 256), causal, torch.arange(T))
    bf = ref_attention(s.qg, s, W, kn.bfloat16().float(), s.v.float().view(T, 2, 256), causal, torch.arange(T))
    print(f'real layer 3 [{tag}], K/V attention output rel error vs unquantized K/V: {rel(got, exact):.4f} '
          f'(bf16 K alone: {rel(bf, exact):.2e})')
    assert rel(got, exact) < 0.1


@contextmanager
def fmt(**f):
    saved = dict(qsa.FMT)
    qsa.FMT.update(f)
    try:
        yield
    finally:
        qsa.FMT.clear()
        qsa.FMT.update(saved)


FORMATS = {'int4 rot16': dict(RK=16, RV=16), 'int4 rot256': dict(RK=256, RV=256), 'int4 gs8': dict(GS=8),
           'K fp8, V int4 rot256, bf16 indexer keys': dict(KF=1, RV=256, IKB=1), 'K/V fp8': dict(KF=1, VF=1)}


def test_formats():
    """The other page formats (kvpool QW_KV_* / QW_IK): pages written in the format (V bit-exact vs torch's model
    quantizers), dense / sparse attention == the math on the dequantized, un-rotated pages, and their real-layer
    error (informational: the default's is printed by test_real_layer_4bit_error)."""
    gen = torch.Generator().manual_seed(3)
    W, T = weights(gen), 150
    s = Seq(T, gen)
    tbl = torch.tensor([3, 0])
    rows, P0 = slice(100, 150), torch.tensor([100], dtype=torch.int32)
    for name, f in FORMATS.items():
        with fmt(**f):
            pool = make_pool()
            write_steps(pool, W, s, tbl, [100])
            K, V = kv_deq(pool, tbl, T)
            v = s.v.float().view(T, 2, 256)
            if qsa.FMT['VF']:
                c, sc = model.f8_quant(v)
                want_v = c.float() * sc
            else:
                want_v = model.hadamard(quant4(model.hadamard(v, qsa.FMT['RV']), qsa.FMT['GS']), qsa.FMT['RV'])
            assert rel(V, want_v) < 1e-6, (name, rel(V, want_v))
            kn = ref.apply_rope(ref.rms_norm(s.k.float().view(T, 2, 256), W['k_norm'].float()), s.cos, s.sin)
            print(f'{name}: K error {rel(K, kn):.4f}, V error {rel(V, v):.4f}')
            causal = torch.ones(T, T, dtype=torch.bool).tril()
            want = ref_attention(s.qg, s, W, K, V, causal, torch.arange(T))
            base = noise(lambda qg: ref_attention(qg, s, W, K, V, causal, torch.arange(T)), s.qg)
            got = qsa.attention(s.qg[rows], s.cos[rows], s.sin[rows], W, pool, LAYER, tbl[None], P0, 50, dense=True)
            check(f'  {name}: dense', got, want[rows], base)
            got = qsa.attention(s.qg[rows], s.cos[rows], s.sin[rows], W, pool, LAYER, tbl[None], P0, 50, splits=8)
            check(f'  {name}: sparse split 8', got, want[rows], base)
            test_real_layer_4bit_error(name)


def test_bf16_indexer_keys_selection():
    """bf16 indexer keys: the stored keys are bf16(key) and the selection is the top 512 by score on them."""
    with fmt(IKB=1):
        test_long_context_selection_and_sparse_attention()


def test_fused_select_matches_ref():
    """select's fused path (score histograms + _pick_kernel) == select_ref's int64 keys + torch.topk, bit for bit:
    random scores, heavy ties (zero scores, duplicated keys, both past the candidate list: the rescan path), rows
    with <= 512 finished groups, B = 2 by slot (trow), verify rows (n > 1)."""
    gen = torch.Generator().manual_seed(5)
    W, pool = weights(gen), make_pool(pages=65)
    tbl = torch.arange(1, 65).view(2, 32)  # 2,048 groups per sequence
    ik = pool['ik'].view(65, 64, 10, 128)

    def same(P0, n, ng, trow=None, t=tbl):
        P0 = torch.tensor(P0, dtype=torch.int32)
        iq = torch.randn(len(P0) * n, 512, generator=gen).bfloat16()
        cos, sin = torch.rand(len(P0) * n, 64, generator=gen), torch.rand(len(P0) * n, 64, generator=gen)
        got = qsa.select(iq, cos, sin, W, pool, LAYER, t, P0, n, ng=ng, trow=trow)
        want = qsa.select_ref(iq, cos, sin, W, pool, LAYER, t, P0, n, ng=ng, trow=trow)
        assert torch.equal(got, want), (P0, n, (got != want).sum())
        return got

    same([5000], 1, 2048)
    same([8191 - 4], 5, 2048)  # verify rows up to the last group of the bucket
    same([3000, 4100], 3, 2048, torch.tensor([1, 0], dtype=torch.int32), tbl.flip(0))
    s = same([1000, 2047, 2048], 1, 1024, None, torch.cat([tbl, tbl[:1]]))  # 250, 512 and 512 finished groups
    assert int((s[0] >= 0).sum()) == 250 and torch.equal(s[0, :250], torch.arange(250, dtype=torch.int32))
    for name, edit in (('zero scores', lambda: ik[1:65:2, :, LAYER].zero_()),  # (odd pages: half the groups)
                       ('duplicated keys', lambda: ik[2:65:3, :, LAYER].copy_(ik[1, 0, LAYER]))):
        saved = ik.clone()
        edit()
        if 'iks' in pool:  # equal keys need equal scales to tie
            pool['iks'].view(65, 64, 10)[2:65:3, :, LAYER] = 0.5
        same([7000], 1, 2048)
        same([7000, 3500], 4, 2048)
        ik.copy_(saved)


def test_fused_select_adversarial_scores():
    """Concentrated score distributions (one key everywhere, the score set by the fp8 scale iks): all equal, within
    0.5% or 1e-5, zero but a few, a few hundred distinct values; the threshold bin of the top 16 bits holds most
    groups, so the low-16-bit refinement and the tie order (lower group first, across blocks) decide. Buckets: 1,024
    groups (one launch does refine / count / compact), 4,096 (4 blocks), 16,384 (16 blocks: slice zeroing)."""
    gen = torch.Generator().manual_seed(6)
    W, pool = weights(gen), make_pool(pages=257)
    tbl = torch.arange(1, 257).view(1, 256)
    ik = pool['ik'].view(257, 64, 10, 128)
    ik[:, :, LAYER] = ik[1, 0, LAYER]
    iks = pool['iks'].view(257, 64, 10)
    u = torch.rand(257, 64, generator=gen)
    vals = torch.rand(300, generator=gen) + 0.25
    z = torch.zeros(257 * 64)
    z[torch.randperm(257 * 64, generator=gen)[:100]] = 0.5
    for name, s in (('equal', torch.full_like(u, 0.5)), ('0.5%', 0.5 * (1 + 0.005 * u)), ('1e-5', 0.5 * (1 + 1e-5 * u)),
                    ('zero but 100', z.view(257, 64)),
                    ('300 values', vals[torch.randint(0, 300, (257, 64), generator=gen)])):
        iks[:, :, LAYER] = s
        for P0, n, ng in (([16380], 1, 4096), ([16000], 3, 4096), ([9000], 1, 4096), ([4000], 2, 1024),
                          ([65530], 1, 16384)):
            if ng == 16384 and name not in ('equal', '0.5%'):
                continue
            P0 = torch.tensor(P0, dtype=torch.int32)
            iq = torch.randn(n, 512, generator=gen).bfloat16()
            cos, sin = torch.rand(n, 64, generator=gen), torch.rand(n, 64, generator=gen)
            got = qsa.select(iq, cos, sin, W, pool, LAYER, tbl, P0, n, ng=ng)
            want = qsa.select_ref(iq, cos, sin, W, pool, LAYER, tbl, P0, n, ng=ng)
            assert torch.equal(got, want), (name, P0, n, (got != want).sum())
            for t in qsa._scratch(torch.device('cpu'), 1)[:4]:  # the histograms are left zeroed
                assert not t.any(), (name, ng)


def test_select_mixed_lengths_shared_bucket():
    """A verify batch scans the bucket of its longest sequence: rows with fewer finished groups than the bucket (fewer
    blocks than the grid, below and past the 16-block slice-zeroing switch) == select_ref and == the sequence alone
    with its own bucket; the histograms are left zeroed."""
    gen = torch.Generator().manual_seed(8)
    W, pool = weights(gen), make_pool(pages=257)
    tbl = torch.stack([torch.arange(1, 257), torch.arange(256, 0, -1), torch.arange(1, 257)])
    for P0, n, ng in (([65530 - 4, 3000, 9000], 4, 16384), ([16000, 1000], 5, 4096)):
        B = len(P0)
        P0 = torch.tensor(P0, dtype=torch.int32)
        iq = torch.randn(B * n, 512, generator=gen).bfloat16()
        cos, sin = torch.rand(B * n, 64, generator=gen), torch.rand(B * n, 64, generator=gen)
        got = qsa.select(iq, cos, sin, W, pool, LAYER, tbl[:B], P0, n, ng=ng)
        assert torch.equal(got, qsa.select_ref(iq, cos, sin, W, pool, LAYER, tbl[:B], P0, n, ng=ng)), (P0, n)
        for t in qsa._scratch(torch.device('cpu'), 1)[:4]:
            assert not t.any()
        for b in range(B):
            own = max(1024, 1 << ((int(P0[b]) + n) // 4 - 1).bit_length())
            r = slice(b * n, b * n + n)
            assert torch.equal(got[r], qsa.select(iq[r], cos[r], sin[r], W, pool, LAYER, tbl[b:b + 1], P0[b:b + 1], n,
                                                  ng=own)), (b, own)


def test_prefill_select_matches_ref():
    """select_prefill (sampled bound, candidate pass, radix select) == select_ref bit for bit: random scores, rows with
    <= 512 finished groups, a small candidate cap (overflow retries), several waves, ties (zero scores, equal keys)."""
    gen = torch.Generator().manual_seed(7)
    W, pool = weights(gen), make_pool(pages=65)
    tbl = torch.arange(1, 65)[None]  # 4,096 groups
    ik = pool['ik'].view(65, 64, 10, 128)
    cap, wave = qsa.PCAP, qsa.WAVE_BYTES

    def same(P0, n, pcap=cap, wb=wave):
        qsa.PCAP, qsa.WAVE_BYTES = pcap, wb
        try:
            P0t = torch.tensor([P0], dtype=torch.int32)
            ng = (P0 + n) // 4
            iq = torch.randn(n, 512, generator=gen).bfloat16()
            cos, sin = torch.rand(n, 64, generator=gen), torch.rand(n, 64, generator=gen)
            got = qsa.select(iq, cos, sin, W, pool, LAYER, tbl, P0t, n, ng=ng)
            want = qsa.select_ref(iq, cos, sin, W, pool, LAYER, tbl, P0t, n, ng=ng)
            assert torch.equal(got, want), (P0, n, pcap, (got != want).any(1).sum())
        finally:
            qsa.PCAP, qsa.WAVE_BYTES = cap, wave

    same(1900, 300)                                  # rows with 475..549 finished groups, no sample
    same(16000, 40, pcap=1024)                       # sample (stride 2) + bound, overflow retries
    same(16000, 40, pcap=600)                        # several retries
    same(9000, 70, pcap=1024, wb=16 * (8 * 1024 + 4 * 2250))  # waves of 16 rows
    for name, edit in (('zero scores', lambda: ik[1:65:2, :, LAYER].zero_()),
                       ('duplicated keys', lambda: ik[2:65:3, :, LAYER].copy_(ik[1, 0, LAYER]))):
        saved = ik.clone()
        edit()
        if 'iks' in pool:
            pool['iks'].view(65, 64, 10)[2:65:3, :, LAYER] = 0.5
        same(16000, 24, pcap=1024)
        same(7000, 24)
        ik.copy_(saved)
