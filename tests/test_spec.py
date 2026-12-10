"""spec.py on toy targets (no weights): sampled acceptance preserves the target distribution exactly (with and without
the confidence gate's cut), greedy acceptance equals plain greedy, prompt lookup, the off switch."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import spec  # noqa: E402

V, K, N = 5, 3, 3   # vocab, drafts per round, tokens compared


def chain(seed, sharp):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(V, V, generator=g) * sharp, -1)   # row = previous token


def exact_joint(P, x0):
    """P(first N tokens after x0) under the Markov target, flattened [V ** N]."""
    j = P[x0]
    for _ in range(N - 1):
        j = (j.reshape(-1, V)[..., None] * P[None]).reshape(-1)   # [prefix, last token, next token]
    return j


def spec_sample(P, Q, x0, gen, gate=None):
    """Speculative sampling of N tokens: drafts d_j ~ Q[d_{j-1}] (each row's law depends on the drafts before it),
    target rows P[token before]. gate: verify only the first m drafts, m chosen by Gate.pick from the rows' maxima."""
    out, last = [], x0
    while len(out) < N:
        d, q, prev = [], [], last
        for _ in range(K):
            d.append(int(torch.multinomial(Q[prev], 1, generator=gen)))
            q.append(Q[prev])
            prev = d[-1]
        if gate is not None:
            m = gate.pick([float(r.max()) for r in q], K)
            d, q = d[:m], q[:m]
        p = torch.stack([P[t] for t in [last] + d])
        out += spec.accept(p, d, torch.stack(q) if q else None, gen)
        last = out[-1]
    return out[:N]


def check_exact(gate=None, n=30000):
    P, Q = chain(0, 1.5), chain(1, 2.0)     # a drafter that disagrees with the target a fair amount
    gen = torch.Generator().manual_seed(2)
    counts = torch.zeros(V ** N)
    for _ in range(n):
        o = spec_sample(P, Q, 0, gen, gate)
        counts[(o[0] * V + o[1]) * V + o[2]] += 1
    want = exact_joint(P, 0) * n
    keep = want > 5
    chi2 = float(((counts[keep] - want[keep]) ** 2 / want[keep]).sum())
    dof = int(keep.sum()) - 1
    # chi-square with dof degrees of freedom: mean dof, sd sqrt(2 dof); 5 sd is far beyond chance
    assert chi2 < dof + 5 * (2 * dof) ** 0.5, (chi2, dof)
    tv = 0.5 * float((counts / n - want / n).abs().sum())
    assert tv < 0.03, tv


def test_sampled_acceptance_is_exact():
    check_exact()


def test_sampled_acceptance_with_gate_cut_is_exact():
    g = spec.Gate()
    g.a = [0.0, 0.0, 0.0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]  # sharp prior so the cut varies with the rows
    check_exact(gate=g)


def test_point_mass_drafts_are_exact():
    P = chain(3, 1.0)
    gen = torch.Generator().manual_seed(4)
    n, counts = 20000, torch.zeros(V)
    for _ in range(n):
        out = spec.accept(P[[0, 2]], [2], None, gen)   # a copied draft "2" after token 0
        counts[out[0]] += 1
    assert 0.5 * float((counts / n - P[0]).abs().sum()) < 0.02


def test_greedy_accept_equals_plain_greedy():
    g = torch.Generator().manual_seed(5)
    for _ in range(50):
        lg = torch.randn(K + 1, 50, generator=g)
        top = lg.argmax(-1).tolist()
        d = [top[i] if torch.rand((), generator=g) < 0.7 else (top[i] + 1) % 50 for i in range(K)]
        out = spec.accept_greedy(lg, d)
        n = next((i for i in range(K) if d[i] != top[i]), K)
        assert out == d[:n] + [top[n]]


def test_probs_matches_sampler_rules():
    lg = torch.tensor([[3.0, 2.0, 1.0, 0.0, -1.0]])
    p = spec.probs(lg, 1.0, top_p=0.8, top_k=4)
    assert p[0, 4] == 0 and p[0, 3] == 0   # top-k 4 drops the last; top-p 0.8 drops what lies beyond 80%
    assert abs(float(p.sum()) - 1) < 1e-6


def test_lookup_copies_and_follows():
    lk = spec.Lookup([1, 2, 3, 4, 5, 9, 1, 2, 3])
    j, n = lk.match()
    assert n == 3 and lk.span(j, 4) == [4, 5, 9, 1]
    lk.extend([4, 5])
    j, n = lk.match()
    assert lk.span(j, 2) == [9, 1] and n == 5
    assert lk.span(j, 3, stop=(1,)) == [9, 1]


def test_spec_off_switch_and_copy_only():
    ids = list(range(100, 140)) * 2
    sp = spec.Spec(None, ids[:-1], enabled=False)
    assert sp.propose(ids[-1]) == ([], None)
    sp = spec.Spec(None, ids[:-1])
    d, q = sp.propose(ids[-1])
    assert q is None and d and d == list(range(100, 100 + len(d)))
    assert sp.propose(5, left=1) == ([], None)   # nothing may follow the anchor


def test_plain_taps_buffered_in_order():
    """commit_plain buffers its rows on the device; the drafter sees every row, in order, before it drafts or before a
    verify's rows are appended (one batched extend instead of one per plain step)."""
    from types import SimpleNamespace
    seen = []

    class DF:
        def state(self, start=0, ids=()):
            return SimpleNamespace(n=start)

        def extend(self, st, taps, n=None):
            seen.append(taps.reshape(len(taps), -1)[:, 0].tolist())
            st.n += len(taps) if n is None else n

        def draft(self, st, x0, k, temperature, gen, noise):
            seen.append(('draft', st.n))
            return SimpleNamespace(ids=[7] * k, conf=[0.99] * k, cand=None, q=None)

    sp = spec.Spec(DF(), [1, 2, 3], want_q=False)
    for v in (10, 11, 12):
        sp.commit_plain(torch.full((1, 5, 4), float(v)))
    assert seen == [] and sp.npend == 3            # nothing ran yet
    sp.gate.gain = 2.0                             # drafter on
    sp.propose(5)
    assert seen[0] == [10.0, 11.0, 12.0] and seen[1] == ('draft', 3)
    sp.commit_plain(torch.full((1, 5, 4), 13.0))
    sp.commit(torch.full((2, 5, 4), 20.0), [7], [7, 9])
    assert seen[2] == [13.0] and seen[3] == [20.0, 20.0] and sp.npend == 0


def _costs(ver, drf, fit):
    old = dict(spec.VER), spec.DRF[0], spec.FIT[0]
    spec.VER.clear()
    spec.VER.update(ver)
    spec.DRF[0], spec.FIT[0] = drf, fit
    return old


def test_gate_drafts_wide_when_plain_steps_are_cheap():
    """2026-12-05 canary after the glue fusion: plain steps 2x faster, so in plain-step units the drafter round
    learned 0.80 and verifies 1.38 x STEP. The old pick() tried width 1 first, which carries the whole drafter round
    for one draft, found it under 1 token per plain step and stopped: drafter drafts were never verified (2 copy rounds
    in 317 steps). Confident drafts must get a wide round; hopeless ones none."""
    old = _costs({}, 0.80, 1.38)
    try:
        g = spec.Gate()
        conf = [0.97, 0.96, 0.96, 0.95, 0.92, 0.9, 0.85]
        m = g.pick(conf, 7)
        assert m >= 4 and g.rate(conf, m, m) > 1.0, m
        assert g.pick([0.3] * 7, 7) == 0
        assert g.pick(conf, 2) <= 2
    finally:
        _costs(*old)


def test_unmeasured_width_cost_from_nearest_measured():
    old = _costs({1: 1.9}, 0.5, 1.4)
    try:
        assert abs(spec.cost('copy', 7) - spec.STEP[7] * 1.4) < 1e-9  # (1.9 + STEP's step, capped at the shape)
        assert abs(spec.cost('draft', 1) - (spec.STEP[1] * 1.4 + 0.5)) < 1e-9  # a dear sample never prices above it
        spec.VER[1] = 1.2  # a measured width cheaper than the shape keeps its own cost, and so do guesses from it
        assert abs(spec.cost('draft', 1) - 1.7) < 1e-9
        assert abs(spec.cost('copy', 3) - (1.2 + spec.STEP[3] - spec.STEP[1])) < 1e-9
        spec.VER.clear()
        assert abs(spec.cost('copy', 3) - spec.STEP[3] * 1.4) < 1e-9
    finally:
        _costs(*old)


def _df(ids, conf=0.99):
    from types import SimpleNamespace

    class DF:
        V, calls = 10 ** 6, 0

        def state(self, start=0, ids=()):
            return SimpleNamespace(n=start)

        def extend(self, st, taps, n=None):
            st.n += len(taps) if n is None else n

        def draft(self, st, x0, k, temperature, gen, noise):
            DF.calls += 1
            return SimpleNamespace(ids=list(ids)[:k], conf=[conf] * k, cand=None, q=None)
    return DF()


def test_strong_copy_skips_the_drafter():
    """A long verbatim match (an edit repeating file text) copies without paying a drafter round."""
    ids = list(range(100, 160)) * 2
    df = _df([1] * 7)
    sp = spec.Spec(df, ids[:-1], want_q=False)
    sp.copy.c = [0.95] * 5
    d, _ = sp.propose(ids[-1])
    assert df.calls == 0 and sp.last[0] == 'copy' and d[:3] == [100, 101, 102]
    sp.copy.c = list(spec.Copy.PRIOR)   # weak copy statistics: the drafter runs again
    sp.gate.gain = 2.0
    sp.propose(5)
    assert df.calls == 1


def test_drafts_on_the_copy_get_its_continuation():
    """Drafter drafts equal to the copy's start: the round also verifies the copy's next tokens (up to its width)."""
    ids = list(range(100, 140)) * 2
    df = _df(list(range(100, 107)))
    sp = spec.Spec(df, ids[:-1], want_q=False)
    sp.copy.c = [0.93] * 5   # best copy width ~12
    sp.gate.a = [0.999] * 9  # drafts all but certain: the drafter's round beats the copy alone
    sp.gate.gain = 6.0       # (drafter on even though the copy is strong)
    d, _ = sp.propose(ids[-1])
    assert df.calls == 1 and sp.last[0] == 'draft' and sp.last[2] == 7
    assert len(d) > 7 and d == list(range(100, 100 + len(d)))
    assert len(sp.propose(5, left=4)[0]) <= 3   # never past `left`


def _tok(g, conf, w, m):
    tok = reach = 1.0
    for j in range(w):
        reach *= g.a[g.bin(conf[min(j, m)])]
        tok += reach
    return tok


def _pick_ref(g, conf, cap):
    """Gate.pick spelled out (expected tokens - lam x cost per width per step): the fast pick must return the same m,
    bit for bit."""
    n, lam = min(cap, len(conf)), max(g.gain, 1.0)
    m, here = 0, 1.0 - lam * g.cost('draft', 0)
    while m < n and max(_tok(g, conf, w, m) - lam * g.cost('draft', w) for w in range(m + 1, n + 1)) > here:
        m += 1
        here = _tok(g, conf, m, m) - lam * g.cost('draft', m)
    return m


def _best_ref(c, b, mcap):
    tok = reach = 1.0
    best = (0, 1.0)
    for m in range(1, mcap + 1):
        reach *= c.c[b]
        tok += reach
        if tok / c.cost('copy', m) > best[1] / c.cost('copy', best[0]):
            best = (m, tok)
    return best


def test_pick_and_best_equal_the_reference():
    import random
    rnd = random.Random(0)
    old = _costs({}, 0.5, 1.0)
    try:
        for _ in range(20000):
            spec.VER.clear()
            spec.VER.update({n: rnd.uniform(0.5, 1.5) * spec.STEP[n] for n in range(1, 16) if rnd.random() < 0.6})
            spec.DRF[0], spec.FIT[0] = rnd.uniform(0.2, 0.8), rnd.uniform(0.5, 1.5)
            g = spec.Gate()
            g.a = [rnd.random() for _ in g.a]
            g.gain = rnd.uniform(0.3, 4.0)
            conf = [rnd.random() ** rnd.uniform(0.1, 2) for _ in range(7)]
            cap = rnd.randint(0, 7)
            m = g.pick(conf, cap)
            assert m == _pick_ref(g, conf, cap)
            assert g.here == g.rate(conf, m, m)
            c = spec.Copy()
            c.c = [rnd.random() for _ in c.c]
            b, mcap = rnd.randrange(5), rnd.randint(0, 15)
            assert c.best(b, mcap) == _best_ref(c, b, mcap)
    finally:
        _costs(*old)


def test_unmeasured_width_between_measured_ones_is_interpolated():
    """Width 7 between a measured 6 (drafter rounds) and 15 (copies): priced along STEP between them."""
    old = _costs({6: 2.0, 15: 3.5}, 0.5, 2.0)  # (FIT 2: all of these under the shape cap)
    try:
        S = spec.STEP
        want = 2.0 + 1.5 * (S[7] - S[6]) / (S[15] - S[6])
        assert abs(spec.cost('copy', 7) - want) < 1e-12
        assert spec.cost('copy', 6) == 2.0 and spec.cost('copy', 15) == 3.5
        assert abs(spec.cost('copy', 3) - (2.0 + S[3] - S[6])) < 1e-12   # one side measured: as before
        spec.VER[15] = 1.0                                                 # (never below a plain step)
        assert spec.cost('copy', 14) >= 1.0
    finally:
        _costs(*old)


class _Ev:
    """A CUDA event stand-in on a fake clock (seconds)."""
    clock = [0.0]

    def record(self):
        self.t = _Ev.clock[0]

    def query(self):
        return True

    def synchronize(self):
        pass

    def elapsed_time(self, end):
        return (end.t - self.t) * 1e3


def test_runner_times_verify_rounds_with_events_without_a_sync():
    """Kernel path: a verify round records events instead of syncing (the sync is a stub that must not run) and is fitted
    (with its own width) after the next round's host sync; plain steps are timed by events too (drafter rounds, which
    end synced, by the host clock)."""
    from types import SimpleNamespace as NS
    fits = []
    run = object.__new__(spec.Runner)
    run.ev, run.n, run.t_plain, run.df = [_Ev() for _ in range(6)], {}, None, None
    run.sync = lambda: (_ for _ in ()).throw(AssertionError('synced'))
    run._caps = lambda eng: 0
    run._fit = lambda kind, n, t: fits.append((kind, n, round(t, 9)))
    plan = iter([[5, 6], [7], [], [8, 9, 10]])  # drafts per step ([]: a plain step)

    def verify(slot, toks, sp, bits, commit=False):
        _Ev.clock[0] += 0.004       # the verify's GPU time (its sync)
        return None, toks[1:] + [1], None

    def commit(*a, **k):
        _Ev.clock[0] += 0.001       # host work after the commit launch, then its record

    def step_k(reqs):
        _Ev.clock[0] += 0.003

    def propose(x0, **k):
        _Ev.clock[0] += 0.002       # drafter round (ends synced)
        r.sp.last = ('draft', None, 0)
        return next(plan), None
    dec = NS(verify=verify, commit=commit, taps=torch.zeros(1, 1))
    eng = NS(dec=dec, sampler=lambda r: None, accept=lambda r, out, infos: r.out.extend(out), _step_k=step_k)
    sp = NS(propose=propose, last=None, flushed=0, commit=lambda *a: None, commit_plain=lambda t: None,
            look=NS(extend=lambda ids: None))
    r = NS(sp=sp, seed=0, seq=NS(pos=0), temperature=0, out=[1], max_tokens=100, on_host=False, cons=None, lp=None,
           pen=None, slot=0, stats={})
    for _ in range(4):
        run.step(eng, [r])
    # (drafter rounds end synced: timed on the host clock, not the fake event clock)
    assert [f[:2] for f in fits] == [('draft', 0), ('draft', 0), ('verify', 2), ('draft', 0), ('verify', 1),
                                     ('plain', 0), ('draft', 0)], fits
    assert [f[2] for f in fits if f[0] != 'draft'] == [0.005, 0.005, 0.003], fits
    assert run.pend == (2, 3)       # the last verify waits for a later sync


def _propose_ref(self, x0, left=None, gen=None, noise=None):
    """Spec.propose before the prep / take split (2026-12-10 dev tree, minus the dead batch cut)."""
    self.last = None
    self.look.extend([x0])
    cap = spec.COPY_K if left is None else min(spec.COPY_K, left - 1)
    if not self.enabled or cap <= 0:
        return [], None
    j, n = self.look.match()
    copy = (0, 1.0)
    if j is not None:
        b = self.copy.bucket(n)
        copy = self.copy.best(b, min(cap, len(self.look.span(j, cap))))
    self.flushed = 0
    strong = copy[0] and copy[1] / self.cost('copy', copy[0]) >= max(self.gate.gain, 1.0)
    if self.st is not None and (self.fixed or (not strong and self.gate.want())):
        self.flushed = self._flush()
        d = self.df.draft(self.st, x0, min(self.fixed or 7, cap), self.temperature, gen, noise)
        m = len(d.ids) if self.fixed else self.gate.pick(d.conf, min(7, cap))
        self.last = ('draft', d, m)
        drf = self.cost('draft', 0) - self.cost('copy', 0)
        if m and (self.fixed or self.gate.here >= copy[1] / (self.cost('copy', copy[0]) + drf)):
            q = None
            if self.temperature > 0 and self.want_q:
                q = torch.zeros(m, self.df.V).scatter_(1, d.cand[:m], d.q[:m])
            elif not self.fixed and copy[0] > m and self.look.span(j, m) == d.ids[:m]:
                return (d.ids[:m] + self.look.span(j + m, copy[0] - m, self.stop))[:cap], None
            return d.ids[:m], q
        self.last = ('draft', d, 0)
    if copy[0]:
        ids = self.look.span(j, copy[0], self.stop)
        self.last = ('copy', self.copy.bucket(n), len(ids))
        return ids, None
    return [], None


def test_prep_take_equals_old_propose():
    """propose = prep + drafter round + take: same drafts, same gate / copy decisions, same flushes, over random
    texts, controller states and budgets (B = 1 behaviour unchanged by the split)."""
    import copy as cp
    import random
    from types import SimpleNamespace as NS
    rnd = random.Random(1)

    class DF:
        V = 64

        def __init__(self):
            self.log = []

        def state(self, start=0, ids=()):
            return NS(n=start)

        def extend(self, st, taps, n=None):
            self.log.append(('extend', len(taps)))

        def draft(self, st, x0, k, temperature, gen, noise):
            g = random.Random(hash((x0, k, len(self.log))))
            self.log.append(('draft', x0, k))
            return NS(ids=[g.randrange(8) for _ in range(k)], conf=[g.random() for _ in range(k)], cand=None, q=None)
    for _ in range(300):
        text = [rnd.randrange(6) for _ in range(rnd.randint(2, 60))]
        a = spec.Spec(DF(), text, want_q=False, enabled=rnd.random() < 0.9, stop=(5,) if rnd.random() < 0.3 else ())
        a.gate.gain = rnd.uniform(0.5, 3.0)
        a.gate.a = [rnd.random() for _ in a.gate.a]
        a.copy.c = [rnd.random() for _ in a.copy.c]
        for _ in range(rnd.randint(0, 3)):
            a.commit_plain(torch.zeros(1, 2))
        b = cp.deepcopy(a)
        for _ in range(8):
            x0, left = rnd.randrange(6), rnd.choice([None, 1, 2, 3, 9, 40])
            ra, rb = _propose_ref(a, x0, left), b.propose(x0, left)
            assert ra == rb and a.flushed == b.flushed and a.gate.idle == b.gate.idle and a.df.log == b.df.log
            assert (a.last is None) == (b.last is None) and (a.last is None or (a.last[0], a.last[2]) ==
                                                              (b.last[0], b.last[2]))
            kept = rnd.randint(0, len(ra[0]))
            out = list(ra[0][:kept]) + [7]
            for s_ in (a, b):
                s_.commit(torch.zeros(len(ra[0]) + 1, 2), ra[0], out)


def test_settle_never_emits_pads():
    """A batched row set: anchor + m real drafts + pads (the last real token repeated). settle() on the real drafts
    only: the output is plain decoding's (the first m + 1 samples decide it), whatever the pad rows sampled, even when
    a pad equals its row's sample."""
    import random
    rnd = random.Random(3)
    for _ in range(20000):
        n = rnd.randint(2, 8)
        m = rnd.randint(0, n - 1)
        d = [rnd.randrange(3) for _ in range(m)]
        sampled = [rnd.randrange(3) for _ in range(n)]
        pads = [([0] + d)[-1]] * (n - 1 - m)
        if rnd.random() < 0.5:
            sampled[m + 1:] = pads   # pads "accepted" by their rows: must still not be emitted
        out = spec.settle(d, sampled[:m + 1])
        k = next((i for i in range(m) if d[i] != sampled[i]), m)
        assert out == d[:k] + [sampled[k]] and len(out) <= m + 1


# ---- batched rounds (Runner._multi) on a fake target: every request's output == its plain decoding ----

def _tgt(h):
    return (h[-1] * 7 + h[-2] * 3 + len(h) % 3) % 23 + 1  # deterministic, repetitive (copies match)


class _Dec:
    """A fake Decoder: per-slot fed history; verify_multi samples each row from the history + the row's tokens,
    exactly as plain steps would; commit_multi feeds a_b tokens."""

    def __init__(self, test):
        self.hist, self.graphs, self.taps, self.lps, self.test = {}, {}, torch.zeros(16, 1), None, test
        self.items = []

    def verify_multi(self, items, n):
        import model
        B = len(items)
        assert n in model.BSPEC_WIDTHS[B] and len({k for k, *_ in items}) == B
        self.items.append((items, n))
        self.test(items, n)
        sampled = []
        for k, toks, sp, bits in items:
            assert len(toks) == n and (bits is None or len(bits) == n)
            sampled += [_tgt(self.hist[k] + toks[:i + 1]) for i in range(n)]
        self.last = items
        return None, sampled, torch.zeros(B * n, 1)

    def commit_multi(self, a, count):
        for (k, toks, _, _), ab in zip(self.last, a):
            assert 1 <= ab <= len(toks)
            self.hist[k] += toks[:ab]

    def verify(self, k, toks, sp, bits=None, commit=False):  # a lone request (B = 1 path)
        return None, [_tgt(self.hist[k] + toks[:i + 1]) for i in range(len(toks))], torch.zeros(len(toks), 1)

    def commit(self, k, toks, a, count=False):
        self.hist[k] += toks[:a]


def _bench(nreq, spec_off=(), max_tokens=None, test=lambda items, n: None, seed=0, eos=None, gain=2.0):
    from types import SimpleNamespace as NS
    import model
    import random
    rnd = random.Random(seed)
    if not hasattr(model, 'BSPEC_WIDTHS'):   # (model.py's constant, owner M; same values)
        model.BSPEC_WIDTHS = {2: (4, 5, 6, 7, 8), 3: (3, 4, 5), 4: (2, 3, 4)}
    dec = _Dec(test)
    fails = []

    class DF:
        graphs = {}

        def state(self, start=0, ids=()):
            return NS(n=start, r=None)

        def extend(self, st, taps, n=None):
            pass

        def draft_batch(self, sts, x0s, temps, noises):
            outs = []
            for st, x0 in zip(sts, x0s):
                h = list(dec.hist[st.r.slot]) + [x0]
                ids = []
                for j in range(7):
                    t = _tgt(h)
                    if rnd.random() < 0.2:
                        t = t % 23 + 1        # a wrong draft
                    ids.append(t)
                    h.append(t)
                outs.append(NS(ids=ids, conf=[0.95] * 7))
            return outs

        def draft(self, st, x0, k, temperature, gen, noise):
            d = self.draft_batch([st], [x0], [temperature], [noise])[0]
            d.ids, d.conf = d.ids[:k], d.conf[:k]
            return d

        def launch(self, st, x0, k, temperature, noise):  # (dflash2's: the round queued, read by finish())
            self.n_launch = getattr(self, 'n_launch', 0) + 1
            return NS(d=self.draft(st, x0, k, temperature, None, noise), done=False)

        def finish(self, h):
            assert not h.done
            h.done = True
            self.n_finish = getattr(self, 'n_finish', 0) + 1
            return h.d

    def accept(r, toks, infos=None):
        for t in toks:
            if r.done:
                break
            r.out.append(t)
            if len(r.out) >= r.max_tokens or t == eos:
                r.done = True

    def step_k(reqs):
        for i, r in enumerate(reqs):
            dec.hist[r.slot].append(r.out[-1])
            accept(r, [_tgt(dec.hist[r.slot])])

    eng = NS(dec=dec, sampler=lambda r: (0.0,), accept=accept, _step_k=step_k, lp_info=lambda r, lps, i: None,
             _fail_one=lambda r, e: (fails.append((r.slot, e)), setattr(r, 'done', True)))
    run = object.__new__(spec.Runner)
    run.df, run.ev, run.t_plain, run.host, run.pend, run.vi, run.sync = DF(), None, None, {}, None, 0, lambda: None
    run.n = dict(rounds=0, drafted=0, kept=0, plain=0, tokens=0, drafts=0, copies=0, brounds=0, bseqs=0, bride=0,
                 bplain=0, bdrafts=0)
    run.TP, run.DB, run.VB, run.bgain, run.bidle, run.bprobe, run.bxp, run.warm = {}, {}, {}, 1.5, 0, 16, 0, set()
    reqs, refs = [], []
    for b in range(nreq):
        ids = [rnd.randrange(1, 24) for _ in range(rnd.randint(3, 40))]
        mt = max_tokens[b] if max_tokens else rnd.randint(10, 90)
        ref, h = [], list(ids)
        while True:   # plain decoding
            t = _tgt(h)
            ref.append(t)
            h.append(t)
            if len(ref) >= mt or t == eos:
                break
        slot = [3, 0, 2, 1][b]
        dec.hist[slot] = list(ids)
        r = NS(ids=ids, out=[ref[0]], max_tokens=mt, done=len(ref) == 1, slot=slot, seq=NS(pos=len(ids)),
               temperature=0.0, seed=0, cons=None, lp=None, pen=None, stats={}, on_host=False, sp=None,
               stop_ids=())
        if b not in spec_off:
            r.sp = spec.Spec(run.df, ids, want_q=False)
            r.sp.st.r = r
            r.sp.gate.gain = gain
        reqs.append(r)
        refs.append(ref)
    return run, eng, reqs, refs, fails


def _drive(run, eng, reqs):
    for _ in range(1000):
        live = [r for r in reqs if not r.done]
        if not live:
            return
        for r in live:
            r.seq.pos = len(eng.dec.hist[r.slot])
        run.step(eng, live)
    raise AssertionError('no progress')


def test_batched_rounds_equal_plain_decoding():
    """2..4 requests (slots out of order, distinct budgets, one spec: false riding along): every output equals plain
    decoding token for token; rounds are batched (drafter lanes, copies, ride-along rows); every width obeys
    n <= each request's remaining budget and B * n <= 16."""
    tot = dict(brounds=0, bride=0, bdrafts=0, copies=0)
    for seed in range(12):
        for B in (2, 3, 4):
            seen = []

            def test(items, n):
                seen.append(n)
                assert len(items) * n <= 16

            run, eng, reqs, refs, fails = _bench(B, spec_off=(1,) if seed % 2 else (), test=test, seed=seed,
                                                 eos=5 if seed % 3 == 0 else None, gain=0.5 if seed % 4 > 1 else 2.0)
            spec.FIT[0] = 0.5 if seed % 4 == 1 else 1.0   # (measured B = 1 fits 0.42-0.59; 1.0: the probe's case)
            _drive(run, eng, reqs)
            assert not fails
            for r, ref in zip(reqs, refs):
                assert r.out == ref, (seed, B, r.slot)
            assert run.n['bseqs'] >= 2 * run.n['brounds'], run.n
            for k in tot:
                tot[k] += run.n[k]
        spec.FIT[0] = 1.0
    assert tot['brounds'] > 100 and tot['bride'] > 0 and tot['bdrafts'] > 0 and tot['copies'] > 0, tot


def test_early_drafter_round_before_accept():
    """B = 1: the next round's prep + drafter round start before accept() (Runner._early) and the next lone step takes
    them; a request joining (the step is batched) or the lone request ending drops it (anchor and gate tick undone,
    round waited out). Every output stays plain decoding's; each launched round is finished exactly once."""
    taken, drops = 0, []
    for seed in range(8):
        run, eng, reqs, refs, fails = _bench(3, seed=seed, eos=5 if seed % 2 else None)
        join = {0: 0, 1: 6 + seed, 2: 15 + 2 * seed}  # step index each request starts decoding at
        drop = run._drop

        def checked(e, drops=drops):  # _drop restores what _early's prep() changed
            sp, L, idle = e[0].sp, e[0].sp.look.L - 1, e[3]
            drop(e)
            assert sp.look.L == L and sp.gate.idle == idle and sp.look.last is None
            drops.append(1)
        run._drop = checked
        for i in range(1000):
            live = [r for b, r in enumerate(reqs) if not r.done and i >= join[b]]
            if not live and all(r.done for r in reqs):
                break
            if not live:
                continue
            for r in live:
                r.seq.pos = len(eng.dec.hist[r.slot])
            run.step(eng, live)
        assert not fails
        for r, ref in zip(reqs, refs):
            assert r.out == ref, (seed, r.slot)
        df = run.df
        pend = int(run.early is not None and run.early[5] is not None)
        assert df.n_launch == df.n_finish + pend, (df.n_launch, df.n_finish, pend)
        taken += df.n_launch
    assert taken > 50 + len(drops) and len(drops) >= 8, (taken, len(drops))


def test_early_round_pending_when_request_finishes():
    """A request ending where _early can't see it (stop string, tool-call end, cancel: Engine.finish sets r.sp = None)
    with its next round launched: the next step (any request) waits the round out and doesn't touch the gone Spec."""
    for seed in range(4):
        run, eng, reqs, refs, fails = _bench(2, seed=seed)
        a, b = reqs
        for i in range(200):
            a.seq.pos = len(eng.dec.hist[a.slot])
            run.step(eng, [a])
            if a.done or run.early is not None and run.early[5] is not None:
                break
        assert not a.done and run.early is not None, seed
        a.done, a.sp = True, None
        while not b.done:
            b.seq.pos = len(eng.dec.hist[b.slot])
            run.step(eng, [b])
        assert not fails and b.out == refs[1], seed
        df = run.df
        assert df.n_launch == df.n_finish + int(run.early is not None and run.early[5] is not None)


def test_batched_lanes_ignore_the_lone_gate():
    """A request whose lone gain is under 1 still gets a drafter lane in batched rounds (the batch's bgain is their
    off switch), and batched rounds leave its lone gain alone: the batch's forced widths (B = 2: n >= 4, so m >= 3
    on low-confidence drafts) used to push it under 1 and drop it to ride-along rows for up to 128 rounds."""
    rows = lanes = 0
    for seed in range(6):
        run, eng, reqs, refs, fails = _bench(2, max_tokens=[60, 60], seed=seed, gain=0.5)
        multi = run._multi

        def counted(eng_, reqs_, looked, multi=multi):
            nonlocal rows, lanes
            ok = multi(eng_, reqs_, looked)
            if ok:
                rows += len(reqs_)
                lanes += sum(r.sp._d is not None for r in reqs_)
                assert all(r.sp.gate.gain == 0.5 for r in reqs_), [r.sp.gate.gain for r in reqs_]
            return ok
        run._multi = counted
        _drive(run, eng, reqs)
        assert not fails and [r.out for r in reqs] == refs
    assert rows > 50 and lanes > 0.8 * rows, (rows, lanes)


def test_batched_lanes_off_when_verify_never_wins():
    """Drafter lanes whose drafts never beat a plain step (every bin's acceptance 0) with bgain > 1 and every batched
    verify measured (no bxp exploration): no verify ever teaches bgain, so after 16 such rounds in a row each one
    does, and the lanes drop to probes."""
    import model
    run, eng, reqs, refs, fails = _bench(2, max_tokens=[300, 300], seed=1)
    run.VB = {(2, n): run._ms('verify', (2, n)) for n in model.BSPEC_WIDTHS[2]}
    for r in reqs:
        r.sp.gate.a = [0.0] * len(r.sp.gate.a)
        r.sp.gate.update = lambda *a, **k: None  # (the bins stay at 0)
        r.sp.copy.c = [0.0] * len(r.sp.copy.c)
    _drive(run, eng, reqs)
    assert not fails and [r.out for r in reqs] == refs
    assert run.n['brounds'] == 0 and run.bgain < 1.0 and run.n['bdrafts'] < 0.25 * run.n['bplain'], (run.n, run.bgain)


def test_lane_off_when_its_drafts_never_keep():
    """A request whose batched lanes keep nothing (a junk peer next to code) drops to lane probes and its lone gate goes
    off too; one whose lanes keep drafts keeps its lane every round and its lone gain."""
    junk, good, conf = spec.Gate(), spec.Gate(), [0.9] * 7
    for _ in range(40):
        junk.update(conf, 5, 0, gain=False)
        good.update(conf, 5, 2, gain=False)
    assert junk.gain <= 1.0 and good.gain == 1.5 and good.lane > 1.0
    assert sum(junk.want_lane() for _ in range(256)) <= 4 and all(good.want_lane() for _ in range(256))
    assert sum(junk.want() for _ in range(256)) <= 16


def test_batched_width_never_exceeds_budget():
    def test(items, n):
        assert all(n <= r.max_tokens - len(r.out) for r in reqs_[0] if r.slot in {k for k, *_ in items})
    reqs_ = []
    run, eng, reqs, refs, fails = _bench(3, max_tokens=[7, 12, 40], test=test, seed=5)
    reqs_.append(reqs)
    _drive(run, eng, reqs)
    assert [r.out for r in reqs] == refs and not fails


def test_batched_grammar_rows_and_failure_isolation():
    """Grammar rows: walk per request, its shared bitmask buffer copied per row, pads unmasked; a request whose walk
    raises fails alone (its row rides along) and the others' outputs stay plain decoding's."""
    import engine
    import grammar
    buf = torch.zeros(17, 4, dtype=torch.int32)
    bad = object()

    def walk(c, draft):
        if c is bad:
            raise ValueError('mask')
        buf.fill_(len(draft))
        return len(draft), [None] * (len(draft) + 1), buf

    def test(items, n):
        for k, toks, sp, bits in items:
            if k == good_slot[0] and bits is not None:
                real = [b for b in bits if b is not None]
                assert all(b.data_ptr() != buf.data_ptr() and b.data_ptr() not in
                           range(buf.data_ptr(), buf.data_ptr() + buf.numel() * 4) for b in real)
                assert bits[len(real):] == [None] * (n - len(real))
    good_slot = [None]
    w0, rb0 = grammar.walk, engine.row_bits
    grammar.walk, engine.row_bits = walk, lambda c, s=None: torch.ones(4, dtype=torch.int32)
    try:
        run, eng, reqs, refs, fails = _bench(3, max_tokens=[60, 60, 60], test=test, seed=7)
        reqs[0].cons, reqs[1].cons, good_slot[0] = object(), bad, reqs[0].slot
        _drive(run, eng, reqs)
    finally:
        grammar.walk, engine.row_bits = w0, rb0
    assert len(fails) == 1 and fails[0][0] == reqs[1].slot
    assert reqs[0].out == refs[0] and reqs[2].out == refs[2]
    assert reqs[1].out == refs[1][:len(reqs[1].out)]   # (what it emitted before failing is plain decoding's)


def test_batched_kill_switch_and_gauges():
    run, eng, reqs, refs, fails = _bench(2, seed=9)
    run.bspec = False
    _drive(run, eng, reqs)
    assert run.n['brounds'] == 0 and [r.out for r in reqs] == refs
    g = run.gauges()
    assert g['last_spec_b2_plain_ms'] == spec.TP0[2] and 'last_spec_b4x4_verify_ms' in g and len(g) == 6 + 11


def test_plain_step_unit_tracks_verify_only_rows():
    """Code rows take no plain steps: a unit learned elsewhere (canary 2: 4.46 ms while code plain steps are 3.27) must
    not stay the price of a plain step. Stale (a request's start, or STALE verifies since the last plain step),
    verifies move it toward t / STEP[n] and rescale the learned costs so their ms stay put (VER learned in the old
    unit, e.g. a copy's 15, keeps its ms); next to plain steps the shape is learned as before; one wild sample is
    clamped to 2x."""
    from types import SimpleNamespace as NS
    old = _costs({15: 1.5}, 0.15, 0.45)   # learned against 4.46 ms
    try:
        run = object.__new__(spec.Runner)
        run.t_plain = 4.46e-3
        ms15, msd = 1.5 * 4.46, 0.15 * 4.46
        run.new(NS(spec_on=False), 0)   # (no Spec: nothing else changes)
        assert run.age == spec.STALE
        for _ in range(60):
            for n in (5, 6, 7):
                run._fit('verify', n, 3.27e-3 * spec.STEP[n])
        assert abs(run.t_plain - 3.27e-3) < 0.03e-3, run.t_plain
        assert abs(spec.VER[15] * 1e3 * run.t_plain - ms15) < 1e-9 and abs(spec.DRF[0] * 1e3 * run.t_plain - msd) < 1e-9
        assert all(abs(spec.VER[n] / spec.STEP[n] - 1) < 0.02 for n in (5, 6, 7)), spec.VER
        run._fit('plain', 0, 3.27e-3)
        assert run.age == 0
        for _ in range(100):
            run._fit('verify', 6, 3.27e-3 * 1.3 * spec.STEP[6])
            run._fit('plain', 0, 3.27e-3)
        assert abs(spec.VER[6] - 1.3 * spec.STEP[6]) < 1e-3 and run.age == 0
        v7 = spec.cost('copy', 7)
        run._fit('verify', 7, 3.27e-3 * 50)            # a cold round: clamped to 2x its current cost
        assert spec.VER[7] <= 2 * v7 + 1e-9
        run.t_plain = None                              # nothing measured yet: the first verify sets the unit
        run._fit('draft', 0, 1e-3)
        run._fit('verify', 4, 3.0e-3 * spec.STEP[4])
        assert abs(run.t_plain - 3.0e-3) < 1e-12
    finally:
        _costs(*old)


def test_gate_verifies_seven_when_rows_are_cheap():
    """Measured costs (a row ~0.07 plain steps, drafter round 0.2): confident drafts with the code row's teacher-forced
    survival (0.915 .. 0.332, i.e. ~0.82 per row late) take all 7; hopeless ones none."""
    old = _costs({}, spec.DRAFT, 1.0)
    try:
        g = spec.Gate()
        g.a = [0.05, 0.1, 0.45, 0.5, 0.6, 0.7, 0.8, 0.85, 0.92]
        assert g.pick([0.97, 0.96, 0.95, 0.93, 0.9, 0.88, 0.85], 7) == 7
        assert g.pick([0.97, 0.96, 0.95, 0.93, 0.9, 0.88, 0.85], 6) == 6
        assert g.pick([0.1] * 7, 7) == 0
        assert all(b - a > 0 for a, b in zip(spec.STEP, spec.STEP[1:])) and len(spec.STEP) == 16
    finally:
        _costs(*old)


def test_batched_costs_skip_first_round_and_clamp_outliers():
    """Canary 2: a key's first clean round (graph's first replay) learned 2 x 8 rows at 56.6 ms vs ~6.5 and kept the
    width off. The first round per key is skipped; later outliers move the EMA by at most 10% of 2x."""
    import model
    if not hasattr(model, 'BSPEC_WIDTHS'):
        model.BSPEC_WIDTHS = {2: (4, 5, 6, 7, 8), 3: (3, 4, 5), 4: (2, 3, 4)}
    run, *_ = _bench(2, seed=1)
    run.t_plain = 3.2e-3
    for v in (56.6, 6.5, 6.5, 60.0):
        run._bema('verify', (2, 8), v)
    assert 6.4 < run.VB[(2, 8)] < 8.0, run.VB
    for v in (40.0, 4.0):
        run._bema('plain', 2, v)
    assert run.TP == {2: 4.0}
    run._bema('draft', 2, 0.8)
    assert run.DB == {}
