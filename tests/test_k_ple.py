"""kernels/ple.py vs ref.ngram_rows / ref.ple (Triton interpreter), including state carried across chunks."""
import torch

from test_k_common import MODEL, activations, checkpoint, noise, rel
from kernels import ple
import ref

EOS = ple.EOS


def consts(gen):
    mult = torch.tensor([0x7FFF_FFFF_FFFF_FFF1, 1234567890123456789, -987654321987654321])
    sizes = torch.randint(1_000_000, 1_300_000, (16,), generator=gen)
    offsets = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), sizes[:-1]]), 0)
    return mult, sizes, offsets


def run_chunks(ids, cuts, fn):
    """fn(chunk [1, n], state...) over the chunks of ids, the state committed between them."""
    out, a = [], 0
    for z in cuts + [len(ids)]:
        out.append(fn(ids[a:z][None]))
        a = z
    return torch.cat(out, 1)[0]


def test_ngram_rows_match_ref_across_chunks_and_eos():
    gen = torch.Generator().manual_seed(0)
    mult, sizes, offsets = consts(gen)
    ids = torch.randint(0, 248320, (40,), generator=gen)
    ids[[3, 9, 10, 17, 18, 19, 30]] = EOS  # single, double, triple EOS, and one at a chunk edge (cut at 18)
    want = ref.ngram_rows(ids, mult, sizes, offsets)
    state, slots = torch.full((3, 2), 7), torch.tensor([2], dtype=torch.int32)
    state[2] = EOS

    def step(chunk):
        rows = ple.ngram(chunk, state, slots, mult, sizes, offsets)
        ple.commit_ids(state, slots, chunk)
        return rows

    for cuts in ([], [1], [18, 19, 31], list(range(1, 40))):
        state[2] = EOS
        assert torch.equal(run_chunks(ids, cuts, step), want), cuts
    # batched, with a partial commit (a speculative verify that accepted 3 of 5)
    state[:] = EOS
    sl = torch.tensor([0, 1], dtype=torch.int32)
    two = torch.stack([ids[:5], ids[20:25]])
    ple.commit_ids(state, sl, two, torch.tensor([3, 5]))
    nxt = torch.stack([ids[3:8], ids[25:30]])
    rows = ple.ngram(nxt, state, sl, mult, sizes, offsets)
    assert torch.equal(rows[0], want[3:8])
    assert torch.equal(rows[1], ref.ngram_rows(ids[20:30], mult, sizes, offsets)[5:10])


class FakeTable:
    def __init__(self, gen, n=5_000_000):
        self.n, self.scale, self.seed = n, 0.37, int(torch.randint(0, 1 << 30, (1,), generator=gen))

    def gather(self, rows):  # deterministic pseudo-random e4m3 bytes per row (no NaN codes)
        import numpy as np
        g = (rows[:, None].astype(np.int64) * 2654435761 + np.arange(128)[None] * 40503 + self.seed) % 251
        return (g % 120 + (g & 128)).astype(np.uint8)

    def ple_rows(self, rows):  # the ref.Checkpoint interface
        b = torch.from_numpy(self.gather(rows.flatten().numpy()))
        return (b.view(torch.float8_e4m3fn).float() * self.scale).view(*rows.shape, 128)


def kernel_ple(W, table, x, ids, cuts, consts3):
    """The kernel path for one sequence, chunked at cuts; projections in fp32 torch, rounded to bf16 as fp8.gemm
    outputs them (the GEMM itself is tested in test_k_moe_fp8)."""
    mult, sizes, offsets = consts3
    st = torch.full((1, 2), EOS)
    hist = torch.zeros(1, 9, 8192, dtype=torch.bfloat16)
    slots = torch.zeros(1, dtype=torch.int32)
    out, a = [], 0
    for z in cuts + [len(ids)]:
        chunk, xc = ids[a:z][None], x[a:z].clone()
        rows = ple.ngram(chunk, st, slots, mult, sizes, offsets)
        emb = ple.fetch(table, rows).float() * table.scale
        kv = (emb @ torch.cat([W['ple.key_proj.weight'], W['ple.value_proj.weight']]).T).bfloat16()
        kp, v = kv[:, :8192], kv[:, 8192:]  # (column views of one key | value GEMM, as model.py passes them)
        # every other chunk arrives with a pending hyper-connection write-back (y, inj) that gate settles in place
        y, inj = torch.randn(len(xc), 2048), torch.rand(len(xc), 4) + .5
        prev = (y, inj) if len(out) % 2 else None
        if prev is not None:
            xc -= (y[:, None, :] * inj[:, :, None]).flatten(1)
        gated, normed = ple.gate(kp, v, xc, W['ple.norm_key.weight'], W['ple.norm_query.weight'],
                                 W['ple.norm_conv.weight'], prev=prev)
        ple.conv(xc, gated, normed, W['ple.conv1d.weight'], hist, slots)
        ple.commit_ids(st, slots, chunk)
        ple.commit_hist(hist, slots, normed[None])
        out.append(xc)
        a = z
    return torch.cat(out) - x


def check(name, W, table, x, ids, consts3, cuts_list):
    e = 'ple.ple_embedding.'
    W = dict(W, **{e + 'layer_multipliers': consts3[0], e + 'ngram_heads_vocab_sizes': consts3[1],
                   e + 'ngram_heads_offsets': consts3[2]})
    want = ref.ple(W, table, x, ids)
    base = noise(lambda x: ref.ple(W, table, x, ids), x)
    for cuts in cuts_list:
        got = kernel_ple(W, table, x, ids, cuts, consts3)
        print(f'{name} cuts={cuts}: rel {rel(got, want):.2e} (1-ulp noise {base:.2e})')
        assert rel(got, want) < 2 * base


def test_ple_random_weights_chunked():
    gen = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    W = {'ple.key_proj.weight': r(8192, 2048) * 0.02, 'ple.value_proj.weight': r(2048, 2048) * 0.02,
         'ple.norm_key.weight': r(8192) * 0.1, 'ple.norm_query.weight': r(8192) * 0.1,
         'ple.norm_conv.weight': r(8192) * 0.1, 'ple.conv1d.weight': r(8192, 1, 4) * 0.5}
    W = {k: v.bfloat16().float() for k, v in W.items()}
    T = 14
    ids = torch.randint(0, 248320, (T,), generator=gen)
    ids[5] = EOS
    check('ple random', W, FakeTable(gen), r(T, 8192), ids, consts(gen), [[], [6], [1, 2, 11]])


def test_ple_real():
    ck = checkpoint()
    x, ids = activations()['ple']
    x, ids = x[:12], ids[:12]
    W = ref.load_layer(ck, 1)
    table = ple.Table(MODEL)
    table.ple_rows = ck.ple_rows  # ref.ple reads rows through ckpt.ple_rows; the kernel path uses table.gather
    e = 'ple.ple_embedding.'
    check('ple real', W, table, x, ids, (W[e + 'layer_multipliers'], W[e + 'ngram_heads_vocab_sizes'],
                                         W[e + 'ngram_heads_offsets']), [[], [5]])


def test_table_gather_paths():
    """Both gather paths (hinted small, threaded big) and prefetch return the table's bytes."""
    import numpy as np
    table = ple.Table(MODEL)
    gen = np.random.default_rng(0)
    for n in (16, 5000):
        rows = gen.integers(0, table.per_shard * len(table.shards), n)
        rows[1] = rows[0]  # duplicates
        want = np.stack([table.shards[r // table.per_shard][r % table.per_shard] for r in rows.tolist()])
        table.prefetch(rows)
        assert (table.gather(rows) == want).all()


def test_table_small_gather_edges():
    """The small gather (one fancy index over every shard) returns each row's bytes: the first and last row of the
    first, a middle and the last shard, duplicates, hinted or not; an empty gather is [0, 128]."""
    import numpy as np
    table = ple.Table(MODEL)
    S, P = len(table.shards), table.per_shard
    rows = np.array([0, P - 1, P, (S // 2) * P + 5, S * P - 1, S * P - 1, 0], np.int64)
    want = np.stack([table.shards[r // P][r % P] for r in rows.tolist()])
    for hint in (1, 0):
        table.hint = hint
        got = table.gather(rows)
        assert got.shape == (len(rows), 128) and got.dtype == np.uint8 and (got == want).all()
    assert table.gather(np.zeros(0, np.int64)).shape == (0, 128)


def test_host_ngram_rows_match_ref():
    """model.ngram_rows / ngram_rows_multi (the decode host's numpy hash; torch or numpy constants) == ref.ngram_rows,
    continuing a context across calls, through EOS runs, int64 wrap-around multipliers."""
    import numpy as np
    import model
    gen = torch.Generator().manual_seed(3)
    mult, sizes, offsets = consts(gen)
    ids = torch.randint(0, 248320, (60,), generator=gen)
    ids[[0, 4, 11, 12, 30, 31, 32, 59]] = EOS
    want = ref.ngram_rows(ids, mult, sizes, offsets)
    L = ids.tolist()
    for c in ((mult, sizes, offsets), [t.numpy() for t in (mult, sizes, offsets)]):
        prev, got = (EOS, EOS), []
        for a, z in ((0, 1), (1, 13), (13, 13), (13, 40), (40, 60)):
            r, prev = model.ngram_rows(L[a:z], prev, *c)
            got.append(r)
        assert torch.equal(torch.cat(got), want)
        rows, after = model.ngram_rows_multi([L[:7], L[7:30], L[30:]], [(EOS, EOS)] + [
            model.ngram_rows(L[:z], (EOS, EOS), *c)[1] for z in (7, 30)], *c)
        assert np.array_equal(rows, want.numpy())
        assert after[2][-1] == model.ngram_rows(L, (EOS, EOS), *c)[1]


def test_table_warm_maps_and_stops_hints():
    """warm() (on 2 shards here) caches + maps the rows and turns the small gathers' hints off; unhinted gathers return
    the same bytes; a slow small gather turns hints back on for HINTS gathers."""
    import threading
    import time
    import numpy as np
    table = ple.Table(MODEL)
    assert table.hint > 0
    table.fd, table.base, table.mm, table.shards = table.fd[:2], table.base[:2], table.mm[:2], table.shards[:2]
    table.warm()
    next(t for t in threading.enumerate() if t.name == 'ple-warm').join()
    assert table.hint == 0
    rows = np.random.default_rng(1).integers(0, 2 * table.per_shard, 16)
    want = np.stack([table.shards[r // table.per_shard][r % table.per_shard] for r in rows.tolist()])
    assert (table.gather(rows) == want).all() and table.hint == 0
    clock, t = time.perf_counter, iter([0.0, 1.0])
    time.perf_counter = lambda: next(t)  # this gather "takes" 1 s
    try:
        assert (table.gather(rows) == want).all()
    finally:
        time.perf_counter = clock
    assert table.hint == table.HINTS
    assert (table.gather(rows) == want).all() and table.hint == table.HINTS - 1
