"""Does the drafter round capture as a CUDA graph? Small enough to run next to a live server (< 600 MB of VRAM, capped
in-process): the DFlash2 backbone (FP8, 0.27 GB), its selector codebooks as overlapping row windows of a CB-row cut
(drafts are meaningless, the arithmetic is the real one), the target's embedding rows from the checkpoint (host), and
small random lm_head stand-ins. Steps:
  1. each piece of the round (_backbone, lattice, gumbel noise, _walk) captured on its own, eager inputs prepared
     outside: reports the first piece that breaks capture and the error;
  2. the real _capture() for greedy and sampled;
  3. graph replay == eager draft (ids, conf, q), greedy and sampled, k = 7 and 3; plus wall time per round;
  4. two states taking turns on the graph's ring; 5. the vocab-subset head;
  6. draft_batch (2-4 sequences per graph round) == each sequence's own draft(), with the prod-default subset head
     (QW_DRAFT_VOCAB) at L = 2..4 and wide (full head) lanes, every (L, sampled, subset) graph captured with its
     full-head twin; and its wall time per round; 7. the round's prologue kernel == the torch prologue, bit for bit.
NOTE: < 600 MB counts the CUDA context (~500 MB) too: this test needs ~1 GB of process VRAM, so run it in a window.
Exit 1 on any failure.
Run: QW_MODEL=<NVFP4 dir> QW_DFLASH2=<drafter dir> PATH=$PWD/.venv/bin:$PATH python tests/gpu_draft_capture.py"""
import os
import sys
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # (less slack under the VRAM cap)
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dflash2  # noqa: E402
import ref  # noqa: E402
import spec  # noqa: E402

DEV = torch.device('cuda')
CAP, CB = 590 * 2**20, 4096  # VRAM cap (prod leaves ~1.7 GB free); codebook rows kept


def fail(msg):
    print('FAILED: ' + msg, flush=True)
    sys.exit(1)


def capture(fn):
    """Capture fn() alone (after one warm-up launch on a side stream) -> None or the error."""
    try:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode='thread_local'):
            fn()
        g.replay()
        torch.cuda.synchronize()
        return None
    except Exception as e:
        torch.cuda.synchronize()
        return f'{type(e).__name__}: {e}'[:400]


def taps(n, gen):
    return (torch.randn(n, 5 * dflash2.H, generator=gen) * 3).bfloat16().to(DEV)  # (extend casts to bf16 anyway)


def main():
    torch.cuda.set_per_process_memory_fraction(CAP / torch.cuda.get_device_properties(0).total_memory)
    embed = ref.Checkpoint.from_dir(os.environ['QW_MODEL']).raw(ref.LM + 'embed_tokens.weight')  # host, mmapped
    V = len(embed)
    W = (torch.randn(V, 32, generator=torch.Generator().manual_seed(0)) * 0.5).to(DEV)
    head = lambda h: h[:, :32].float() @ W.T  # noqa: E731  (stand-in lm_head: only top-16 + logits are used)
    raw = ref.Checkpoint.raw
    ref.Checkpoint.raw = lambda self, n: raw(self, n)[:CB] if n.endswith('codebook') else raw(self, n)
    try:
        df = dflash2.DFlash2(head, embed, device=DEV)
    finally:
        ref.Checkpoint.raw = raw
    for n in ('predecessor', 'successor'):  # V rows: windows of the cut, shifted by s (distinct rows, any id)
        c = df.w[f'candidate_selector.{n}_codebook']
        s = (len(c) - 1) * dflash2.R // (V - 1)
        df.w[f'candidate_selector.{n}_codebook'] = c.as_strided((V, dflash2.R), (s, 1))
    if not df.graph:
        fail('DFlash2.graph is off (QW_DRAFT_GRAPH=0?)')
    st = df.state()
    df.extend(st, taps(300, torch.Generator().manual_seed(1)))
    x0, seed, step0 = 9707, 1234, st.n + 1
    print(f'drafter loaded; VRAM allocated {torch.cuda.memory_allocated() / 2**20:.0f} MiB', flush=True)

    # 1. pieces, one at a time
    b = df.gb
    b.k.copy_(st.k), b.v.copy_(st.v), b.pos.copy_(st.pos), b.x0row.copy_(df.rows(torch.tensor([x0])))
    b.p0.fill_(st.n), b.x0.fill_(x0), b.temp.fill_(0.8), b.seed.fill_(seed), b.step.fill_(step0)
    h = df._backbone(b.k, b.v, b.pos, b.p0, b.x0row)[1:]
    cand, S = df.lattice(h, b.x0)
    G = spec.gumbel(b.seed, b.step + torch.arange(7, device=DEV)[:, None], cand)
    pieces = [('_backbone', lambda: df._backbone(b.k, b.v, b.pos, b.p0, b.x0row)),
              ('lattice', lambda: df.lattice(h, b.x0)),
              ('gumbel', lambda: spec.gumbel(b.seed, b.step + torch.arange(7, device=DEV)[:, None], cand)),
              ('_walk greedy', lambda: df._walk(cand, S, 7, 0.0, None, None)),
              ('_walk sampled', lambda: df._walk(cand, S, 7, b.temp, G, None))]
    bad = []
    for name, fn in pieces:
        err = capture(fn)
        print(f'1 capture {name}: {"ok" if err is None else err}', flush=True)
        if err:
            bad.append(name)
    if bad:
        fail(f'pieces that break capture: {bad}')

    # 2. the real graphs
    for sampled in (False, True):
        df.graphs[sampled] = df._capture(sampled)
        if df.graphs[sampled] is None:
            fail(f'_capture(sampled={sampled}) failed (see the message above)')
        print(f'2 _capture(sampled={sampled}): ok', flush=True)

    # 3. graph == eager
    for sampled, T in ((False, 0.0), (True, 0.8)):
        noise = (seed, step0) if sampled else None
        for k in (7, 3):
            g = df.draft(st, x0, k, T, noise=noise)  # graph path
            e = df._eager_from_graph_inputs(st, x0, k, T, noise if sampled else (seed, step0))
            # the graph always computes 7 rows, eager k: GEMM shapes differ, so q / conf agree to rounding only (exactness
            # needs ids drawn from the q returned with them, which the graph guarantees by construction)
            same = g.ids == e[0] and torch.allclose(g.q.double(), e[2].double(), atol=1e-3, rtol=1e-2) and \
                torch.allclose(torch.tensor(g.conf, dtype=torch.float64), torch.tensor(e[3], dtype=torch.float64),
                               atol=1e-3, rtol=1e-2)
            print(f'3 sampled={sampled} k={k}: graph == eager {same} (ids {g.ids})', flush=True)
            if not same:
                fail(f'graph and eager drafts differ: graph {g.ids} {g.conf}, eager {e[0]} {e[3]}')
        for name, fn in (('graph', lambda: df.draft(st, x0, 7, T, noise=noise)),
                         ('eager', lambda: df._eager_from_graph_inputs(st, x0, 7, T, (seed, step0)))):
            fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
            print(f'3 sampled={sampled} {name}: {1e3 * (time.perf_counter() - t0) / 20:.2f} ms per round', flush=True)
    # 4. two requests taking turns: the graph's static ring moves between them (_own) and waiting rows are folded
    # in-graph; each one's drafts and ring equal those of a copy kept by eager extends (graph off)
    gen = torch.Generator().manual_seed(7)
    sts = [df.state(), df.state()]
    refs = [df.state(), df.state()]
    for s, r, n in zip(sts, refs, (400, 900)):
        t = taps(n, gen)
        df.extend(s, t)
        df.graph = False
        df.extend(r, t)
        df.graph = True
    # (j, rows): two extends of 5 + m rows before the draft, so the holder's waiting rows overflow into the fold graph
    for i, (j, m) in enumerate(((0, 3), (0, 5), (1, 8), (1, 2), (0, 20), (1, 4), (1, 6))):
        for t in (taps(5, gen), taps(m, gen)):
            df.extend(sts[j], t)
            df.graph = False
            df.extend(refs[j], t)
            df.graph = True
        g = df.draft(sts[j], x0, 7)
        df.graph = False
        e = df.draft(refs[j], x0, 7)
        df.graph = True
        print(f'4 turn {i} state {j} (+5 +{m} rows): ids {g.ids} {"==" if g.ids == e.ids else "!="} eager', flush=True)
        if g.ids != e.ids or not torch.equal(g.cand, e.cand):
            fail(f'turn {i}: drafts differ from the eager copy: {g.ids} vs {e.ids}')
    df._own(df.state())  # parks the last holder's ring back into its own tensors
    for s, r in zip(sts, refs):
        if not (torch.equal(s.pos, r.pos) and torch.allclose(s.k.float(), r.k.float(), atol=2e-2, rtol=2e-2)
                and torch.allclose(s.v.float(), r.v.float(), atol=2e-2, rtol=2e-2) and s.n == r.n and s.dn == 0):
            fail('a parked ring differs from its eager copy')
    print('4 rings parked == eager copies', flush=True)
    del sts, refs, s, r, st

    # 5. the vocab-subset head (QW_DRAFT_VOCAB): its top-16 equals the full head's restricted to ids < N plus the
    # request's extra tokens; graph drafts stay inside that set. Stand-in FP8 head: overlapping row windows of a
    # 16 MB buffer (distinct rows, no 0.5 GB table)
    from kernels import fp8
    buf = (torch.randn(len(embed) * 64 + 2048, generator=gen) * 100).to(torch.float8_e4m3fn).to(DEV)
    q8 = buf.as_strided((len(embed), dflash2.H), (64, 1))
    s8 = torch.rand(len(embed), generator=gen).to(DEV) * 1e-3
    dflash2.VOCAB = 65536
    df._sub_init(q8, s8)
    df.graphs.clear()
    st = df.state(ids=[200000, 5, 150001, 200000])
    df.extend(st, taps(300, gen))
    keep = torch.zeros(len(embed), dtype=torch.bool, device=DEV)
    keep[:65536] = True
    keep[[200000, 150001, 177777]] = True
    for x in (177777, 9707):
        d = df.draft(st, x, 7)
        if not all(bool(keep[t]) for t in d.ids):
            fail(f'a draft outside the vocab subset: {d.ids}')
    h = torch.randn(7, dflash2.H, generator=gen).to(DEV)
    u, ids = df._sub_top(h, torch.tensor(len(st.extra), device=DEV))
    full = fp8.gemm(h.bfloat16(), q8, s8, out=torch.empty(7, len(embed), device=DEV)).masked_fill(~keep, float('-inf'))
    fu, fi = full.topk(16, -1)
    if not (torch.equal(ids, fi) and torch.allclose(u, fu, rtol=1e-5, atol=1e-5)):
        fail('the subset head top-16 differs from the full head restricted to the subset')
    wide = df.state(ids=list(range(200000, 200020)))  # text mostly outside ids < N: the full head's graph
    df.extend(wide, taps(50, gen))
    df.draft(wide, 9707, 7)
    if not (wide.wide and False in df.graphs and (False, 'sub') in df.graphs):
        fail(f'a wide-vocabulary request did not take the full head (wide={wide.wide}, graphs {list(df.graphs)})')
    print(f'5 vocab subset: extras {st.extra}, top-16 == full head restricted, drafts inside; wide text -> full head',
          flush=True)
    del st, wide, full, keep

    # 6. draft_batch (2-4 sequences in one graph round): each lane's drafts equal that sequence's own draft() (twin
    # states fed the same taps), greedy, sampled and mixed, subset and full head; the rings too; graph == eager body.
    # As in prod (spec.Runner): bf16 GEMMs and the head through fp8.gemm, so 17-32 rows take 32-row tiles (_tile)
    df.mm = lambda x, w: fp8.gemm(x, w)
    df.head8 = (q8, s8)
    df.lm_head = lambda h: fp8.gemm(h.bfloat16(), q8, s8, out=torch.empty(len(h), len(embed), device=DEV))
    del W, head
    torch.cuda.empty_cache()
    dflash2.VOCAB = int(os.environ.get('QW_DRAFT_VOCAB', '98304'))  # prod's subset head (section 5 used 65536)
    df._sub_init(q8, s8)
    df.graphs.clear()
    ctx = (100, 700, 2600, 40)  # (2600: past the 2,048-row window)
    sts, tws = [], []
    for i, n in enumerate(ctx):
        for lst in (sts, tws):
            s = df.state(ids=[200000 + i, 7, 150001])
            df.extend(s, taps(n, torch.Generator().manual_seed(n)))
            lst.append(s)
    agree = total = 0
    # subset head at L = 2..4, then state 3 turns wide (its text left the subset: a round with it takes the full head),
    # rounds with and without it, lane moves
    rounds = [(L, mode, list(range(L))) for _ in range(2) for L in (2, 3, 4) for mode in ('greedy', 'sampled', 'mixed')]
    rounds += [(2, 'greedy', [3, 0]), (4, 'sampled', [1, 2, 3, 0]), (3, 'mixed', [3, 2, 0]), (2, 'greedy', [2, 0]),
               (3, 'sampled', [2, 0, 1]), (4, 'greedy', [3, 2, 1, 0])]
    for L, mode, pick in rounds:
        r = len(pick)
        if pick == [3, 0]:  # (and from here on)
            sts[3].wide = tws[3].wide = True
        torch.cuda.empty_cache()  # (the cap counts reserved bytes)
        for i in pick:  # 1-6 new rows waiting in each state, as after a verify
            t = taps(1 + (i + L + r + agree) % 6, gen)
            df.extend(sts[i], t)
            df.extend(tws[i], t)
        x0s = [9707 + 13 * i + L for i in pick]
        temps = [0.0 if mode == 'greedy' or (mode == 'mixed' and j % 2) else 0.8 for j in range(L)]
        noises = [(1234 + i, sts[i].n + 1) if t > 0 else None for i, t in zip(pick, temps)]
        got = df.draft_batch([sts[i] for i in pick], x0s, temps, noises)
        key = ('b', L, mode != 'greedy', not any(sts[i].wide for i in pick))
        if df.graphs.get(key) is None or df.graphs.get(key[:3] + (not key[3],)) is None:
            fail(f'draft_batch graph {key} or its full-head twin did not capture')
        df.graphs[key], g0 = None, df.graphs[key]  # the same round through the eager body (nothing new waiting)
        eag = df.draft_batch([sts[i] for i in pick], x0s, temps, noises)
        df.graphs[key] = g0
        if [d.ids for d in got] != [d.ids for d in eag]:
            fail(f'{key}: graph draft_batch {[d.ids for d in got]} != eager body {[d.ids for d in eag]}')
        for j, i in enumerate(pick):
            w0, tws[i].wide = tws[i].wide, not key[3]  # (a wide lane puts the whole round on the full head)
            e = df.draft(tws[i], x0s[j], 7, temps[j], noise=noises[j])
            tws[i].wide = w0
            agree += sum(a == b for a, b in zip(got[j].ids, e.ids))
            total += 7
            if got[j].ids != e.ids:
                print(f'6 L={L} {mode} {pick} lane state {i}: {got[j].ids} != draft() {e.ids} (conf '
                      f'{[round(c, 4) for c in got[j].conf]} vs {[round(c, 4) for c in e.conf]})', flush=True)
            if not (torch.equal(sts[i].pos, tws[i].pos) and torch.equal(sts[i].k, tws[i].k)
                    and torch.equal(sts[i].v, tws[i].v)):
                fail(f'L={L} {mode}: state {i} ring differs from its twin drafted by draft()')
    print(f'6 draft_batch: {agree}/{total} draft ids == each sequence\'s own draft(); rings == twins; graph == eager; '
          f'graphs {sorted(str(k) for k in df.graphs if isinstance(k, tuple) and k[0] == "b")}', flush=True)
    if agree != total:
        fail('draft_batch drafts differ from draft()')
    for L in (1, 2, 3, 4):
        x0s, temps, noises = [9707] * L, [0.0] * L, [None] * L
        df.draft_batch(sts[:L], x0s, temps, noises)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            for s in sts[:L]:
                df.extend(s, torch.randn(5, 5 * dflash2.H, device=DEV, dtype=torch.bfloat16))
            df.draft_batch(sts[:L], x0s, temps, noises)
        torch.cuda.synchronize()
        print(f'6 L={L}: {1e3 * (time.perf_counter() - t0) / 20:.2f} ms per round (5 waiting rows each, stand-in '
              f'head)', flush=True)
    # 7. the graph round's prologue (_pro: block input rows, RoPE tables of the block and of the fold's rows, one
    # launch) == what _backbone / _fold build in torch, bit for bit, at positions up to past 1M
    p0 = torch.tensor([0, 1000, 2**20 - 8, 2**20 + 12345], device=DEV)
    d0 = torch.tensor([3, 777, 2**19 + 1, 2**21 - 5], device=DEV)
    x0row = torch.randn(4, dflash2.H, generator=gen).to(DEV)
    (X, (c, s)), (fc, fs) = df._pro(p0, d0, x0row)
    rc, rs = dflash2.cos_sin((p0[:, None] + torch.arange(8, device=DEV)).reshape(-1), DEV)
    fc_, fs_ = dflash2.cos_sin((d0[:, None] + torch.arange(8, device=DEV)).reshape(-1), DEV)
    rX = torch.cat((x0row[:, None], df.mask_row.expand(4, 7, dflash2.H)), 1).reshape(32, dflash2.H)
    if not all(torch.equal(a.reshape(32, -1), b.reshape(32, -1)) for a, b in ((c, rc), (s, rs), (fc, fc_), (fs, fs_),
                                                                              (X, rX))):
        fail('the prologue kernel differs from the torch prologue')
    print('7 prologue (_pro) == torch cos_sin / block input, bit for bit', flush=True)
    print(f'peak VRAM allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, reserved '
          f'{torch.cuda.max_memory_reserved() / 2**20:.0f} MiB (cap {CAP / 2**20:.0f})')
    print('DRAFT CAPTURE PASSED')


if __name__ == '__main__':
    main()
