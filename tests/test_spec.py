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
    assert sp.propose(5, batch=spec.MAX_BATCH) == ([], None)


def test_plain_taps_buffered_in_order():
    """commit_plain buffers its rows on the device; the drafter sees every row, in order, before it drafts or before a
    verify's rows are appended (one batched extend instead of one per plain step)."""
    from types import SimpleNamespace
    seen = []

    class DF:
        def state(self, start=0):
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
        assert abs(spec.cost('copy', 7) - (1.9 + spec.STEP[7] - spec.STEP[1])) < 1e-9
        assert abs(spec.cost('draft', 1) - 2.4) < 1e-9
        spec.VER.clear()
        assert abs(spec.cost('copy', 3) - spec.STEP[3] * 1.4) < 1e-9
    finally:
        _costs(*old)


def _df(ids, conf=0.99):
    from types import SimpleNamespace

    class DF:
        V, calls = 10 ** 6, 0

        def state(self, start=0):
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
    sp.gate.gain = 50.0      # (drafter on even though the copy is strong)
    d, _ = sp.propose(ids[-1])
    assert df.calls == 1 and sp.last[0] == 'draft' and sp.last[2] == 7
    assert len(d) > 7 and d == list(range(100, 100 + len(d)))
    assert len(sp.propose(5, left=4)[0]) <= 3   # never past `left`
