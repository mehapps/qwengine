"""Speculative decoding policy and exact acceptance (ARCHITECTURE §8): DFlash2 drafts, prompt-lookup copies, a
confidence gate, adaptive width and the per-request off switch. Pure host / torch code: the engine's decode loop calls
one Spec per request. Adapted from inkgine's spec.py (Lookup, Copy, Width, Gate, accept; same authors, Apache-2.0);
the Gate's feature follows SGLang's online acceptance estimator (the max of the row a draft is drawn from, never the
drawn token's own probability).

A verify step feeds k + 1 rows at positions P .. P + k: the anchor x0 (the last emitted token, not yet run through the
target) and the drafts d_1..d_k. Target row i predicts position P + i + 1, so row i checks d_{i+1} and the row after
the last kept draft gives the bonus token. One round:

    sp = Spec(df, prompt_ids, temperature, top_p, top_k, enabled=req.spec)    # df: dflash2.DFlash2 or None
    sp.prefill(prompt_taps)                       # [T, 5 x 2048] (any chunks, in order)
    d, q = sp.propose(x0, left=max_tokens - n)       # [] -> plain decode step (batched: prep / offer / chose)
    rows = target.verify([x0] + d)               # logits [k+1, V] (after the request's logit processors) + taps
    out = sp.accept(rows, d, q, gen)             # emitted ids: kept drafts + 1 (greedy: argmax; else exact sampling)
    sp.commit(taps, d, out)                      # drafter context += anchor + kept rows; controllers learn
    target.commit(len(out) - 1 + 1 rows)          # DeltaNet / conv / PLE replay of x0 + kept drafts (§5)

Exactness: a draft verified at row j was drawn from q_j given d_1..d_{j-1} (drafter walk, or a point mass for a copy),
and every choice of how many drafts to verify depends only on the drafts before the cut (Gate.pick is a stopping
rule), so accept() emits tokens distributed exactly as plain sampling from the target rows.
"""
import json
import math
import os
import time

import numpy as np
import torch

import grammar

BMAX = 4        # batched speculation: 2..BMAX requests decoding together share one verify launch (Runner._multi)
BPOS = 1 << 16  # speed guard: a batched verify past this position (long-context indexer scans) is unmeasured: plain
# Batched rounds' cost priors in ms (Runner._ms): TP0[B] a plain step of B requests (canary, spec off: 465 / 642 / 774
# tok/s aggregate), DB0[L] a drafter round of L lanes over a lone one (step-0 microbench slopes)
TP0 = {2: 4.30, 3: 4.67, 4: 5.17}
DB0 = {1: 0.0, 2: 0.20, 3: 0.38, 4: 0.54}
# Relative cost of a verify step with k drafts (k + 1 rows, commit included) vs a plain step, plus a drafter round
# (DRAFT) when the drafter ran. Measured 2026-12-10 on the B = 1 code row (real routes; ~90% of the growth is routed
# MoE, ~0.07 plain steps per row): 1.10 .. 1.56 for 1..7 drafts, ~2.08 at 15 (8..14 linear between); the batched
# gauges agree (2 x 4 rows 5.13 ms, 4 x 4 6.85 ms at a 3.2 ms plain step). The drafter round: ~0.6 ms of ~3.2.
STEP = (1.0, 1.10, 1.20, 1.26, 1.35, 1.42, 1.49, 1.56, 1.625, 1.69, 1.755, 1.82, 1.885, 1.95, 2.015, 2.08)
DRAFT = 0.2
STALE = 32      # Runner: verify rounds since the last plain step after which verifies keep the plain-step unit current
COPY_K = 15     # a copied span may verify up to 15 drafts (the drafter's block holds 7)
# Measured on the live GPU by Runner (wall time / a plain step's): VER[n] = verify + commit of n drafts, DRF = a
# drafter round, FIT = measured / STEP over every verify (scales widths when none is measured yet). Policies read
# cost().
VER, DRF, FIT = {}, [DRAFT], [1.0]


def cost(kind, n):
    """Relative cost of a round verifying n drafts ('copy': no drafter; 'draft': plus a drafter round). A width not
    measured yet: between two measured widths, interpolated along STEP's shape (copy rounds measure wide ones: width 7
    sits between a drafter round's 6 and a copy's 15, and the nearest-only guess priced it a whole STEP increment above
    6, so the gate never tried it); past the last measured one, that one plus STEP's difference (a round's excess over
    STEP is mostly fixed: host work, commit, the drafter's context update), so a guess never inflates with the width."""
    if n == 0:
        v = 1.0
    elif n in VER:
        v = VER[n]
    elif VER:
        lo = hi = None
        for k in VER:
            if k < n and (lo is None or k > lo):
                lo = k
            elif k > n and (hi is None or k < hi):
                hi = k
        if lo is not None and hi is not None:
            v = VER[lo] + (VER[hi] - VER[lo]) * (STEP[n] - STEP[lo]) / (STEP[hi] - STEP[lo])
        else:
            m = hi if lo is None else lo
            v = VER[m] + STEP[n] - STEP[m]
        v = max(v, 1.0)
    else:
        v = STEP[n] * FIT[0]
    if n:  # never above the shape at the level every verify keeps current (FIT): a width priced dear by a slow sample is
        # never chosen again, so never re-measured (canary 5: widths 1-6 at ~2x for the process lifetime, B = 1 code -7%)
        v = min(v, STEP[n] * FIT[0])
    return v + (DRF[0] if kind == 'draft' else 0.0)


class Lookup:
    """Prompt lookup over prompt + generated ids (+ `pre`, an OpenAI `prediction`, searched first but not part of the
    sequence). match(): the longest suffix (<= n tokens) that occurred earlier with a follower, most recent occurrence
    -> (j, len); the copied continuation starts at j. A search is one vectorized compare; while the text keeps copying,
    the match just moves along."""

    def __init__(self, ids=(), n=32, pre=()):
        self.n, self.a, self.L, self.last = n, np.zeros(max(1024, 2 * (len(ids) + len(pre))), np.int64), 0, None
        self.extend(pre)
        self.base = self.L
        self.extend(ids)

    def extend(self, ids):
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if self.L + len(ids) > len(self.a):
            self.a = np.concatenate((self.a[:self.L], np.zeros(max(len(self.a), len(ids)), np.int64)))
        self.a[self.L:self.L + len(ids)] = ids
        self.L += len(ids)

    def find(self, tail):
        """Longest suffix of tail found earlier with a follower, most recent -> (follower index, length) or (None, 0)."""
        a, L = self.a, self.L
        if L < 2 or not len(tail):
            return None, 0
        c, n = np.flatnonzero(a[:L - 1] == tail[-1]) + 1, 1
        while n < len(tail) and len(c):
            c2 = c[c > n]
            c2 = c2[a[c2 - n - 1] == tail[-n - 1]]
            if not len(c2):
                break
            c, n = c2, n + 1
        return (int(c[-1]), n) if len(c) else (None, 0)

    def match(self):
        if self.last is not None:
            L0, j, n = self.last
            dl = self.L - L0
            if dl == 0:
                return j, n
            if j is not None and j + dl < (self.base if j < self.base else self.L) and \
                    np.array_equal(self.a[j:j + dl], self.a[L0:self.L]):
                self.last = (self.L, j + dl, min(n + dl, self.n))
                return self.last[1:]
        self.last = (self.L, *self.find(self.a[max(0, self.L - self.n):self.L]))
        return self.last[1:]

    def span(self, j, k, stop=()):
        """Up to k ids from j (never past the end, nor out of pre); ends at the first stop id."""
        d = self.a[j:min(j + k, self.base if j < self.base else self.L)].tolist()
        for i, t in enumerate(d):
            if t in stop:
                return d[:i + 1]
        return d


class Copy:
    """Acceptance of copied drafts: c[b] = EMA of P(next copied token kept | the ones before kept) per bucket b of
    the match length (1, 2-3, 4-7, 8-15, 16+). shortcut: prior guesses (inkgine's); they adapt per request."""
    EDGES, PRIOR = (2, 4, 8, 16), (0.05, 0.2, 0.45, 0.7, 0.85)

    def __init__(self, ema=0.1, cost=cost):
        self.c, self.ema, self.cost = list(self.PRIOR), ema, cost

    def bucket(self, n):
        return sum(n >= e for e in self.EDGES)

    def best(self, b, mcap):
        """-> (m, expected tokens) for the m in 0..mcap copied drafts with the most expected tokens per unit cost."""
        tok = reach = 1.0
        best, bv, c = (0, 1.0), 1.0 / self.cost('copy', 0), self.c[b]
        for m in range(1, mcap + 1):
            reach *= c
            tok += reach
            v = tok / self.cost('copy', m)
            if v > bv:
                best, bv = (m, tok), v
        return best

    def update(self, b, drafted, kept):
        for i in range(min(drafted, kept + 1)):
            self.c[b] += self.ema * ((i < kept) - self.c[b])


class Gate:
    """How many of the drafter's 7 drafts to verify, from its confidences conf_j = max softmax of the row d_j was
    drawn from (T = 1): a[b] = EMA of P(draft kept | drafts before it kept, conf in bin b). pick() is a stopping rule:
    widening from m verified drafts looks only at conf[0..m] (conf[m] depends on d_1..d_m, never on d_{m+1}), so the
    cut cannot select on the drafted tokens and sampling stays exact. It maximises expected tokens per unit cost of the
    round over every width 1..7: the drafter round is shared by all widths, so wide rounds amortise it (a width-only-1
    policy pays a whole drafter round per draft). PRIOR: spec_eval.py's greedy acceptance per bin.
    on: EMA of the expected tokens per unit cost of drafting rounds vs a plain step; below it the drafter is skipped
    except for a probe every `probe` rounds (so a prose -> code change turns it back on)."""
    EDGES = (0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
    # spec_eval.py gate (edited target, code / prose / tool greedy texts, 460 rows): 0 .09 .50 .53 .56 .62 .61 .79 .94
    PRIOR = (0.05, 0.1, 0.45, 0.5, 0.55, 0.6, 0.65, 0.8, 0.94)

    def __init__(self, ema=0.05, probe=16, cost=cost):
        self.ema, self.probe, self.a, self.cost = ema, probe, list(self.PRIOR), cost
        self.gain, self.idle = 1.5, 0
        self.lane, self.lidle, self.lprobe = 1.0, 0, 16  # batched rounds: EMA of drafts kept per verified lane, probe

    def bin(self, c):
        return sum(c >= e for e in self.EDGES)

    def rate(self, conf, w, m):
        """Expected tokens per unit cost verifying w drafts, knowing conf[0..m] (later rows use conf[m]'s bin)."""
        tok = reach = 1.0
        for j in range(w):
            reach *= self.a[self.bin(conf[min(j, m)])]
            tok += reach
        return tok / self.cost('draft', w)

    def pick(self, conf, cap):
        """Take one more draft while some wider round beats stopping now (stopping at 0: a plain step after the drafter
        round, which is already paid). A round is worth E[tokens] - lam x cost with lam = max(gain, 1), the tokens per
        unit cost rounds have been yielding: a row is verified when it adds more tokens than that time earns on
        average (renewal-reward; the round's ratio tok / cost stopped widening ~1 row early: on recorded code rows
        [sim] 757 -> 763 tok/s, 7 drafts in 35-45% of rounds). The bins and costs are taken once per call (~15 us on
        the host, every drafter round). self.here = rate(conf, m, m)."""
        n = min(cap, len(conf))
        lam = max(self.gain, 1.0)
        c = [self.cost('draft', w) for w in range(n + 1)]
        a = [self.a[self.bin(x)] for x in conf[:n]]
        m, here, tok0, r0, tm = 0, 1.0 - lam * c[0], 1.0, 1.0, 1.0  # tok0, r0: tok, reach after rows 0..m; tm: m's tok
        while m < n:
            tok, reach, am = tok0, r0, a[m]
            for w in range(m + 1, n + 1):  # rows m.. use conf[m]'s bin
                reach *= am
                tok += reach
                if w == m + 1:
                    tok0, r0 = tok, reach
                if tok - lam * c[w] > here:
                    break
            else:
                break
            m += 1
            here, tm = tok0 - lam * c[m], tok0
        self.here = tm / c[m]
        return m

    def want(self):
        """Run the drafter this round? (False: a plain step, or a copy)."""
        self.idle += 1
        if self.gain > 1.0 or self.idle >= self.probe:
            self.idle = 0
            return True
        return False

    LANE = 0.1  # kept drafts per verified lane under which a lane is dropped

    def want_lane(self):
        """Run this request's drafter lane in a batched round? (The batch's bgain is the batch-wide switch; a request
        whose drafts the target never keeps, e.g. random ids, must not ride a lane every round on a code peer's
        gain [DET sim, code + junk peer at B = 2: -1.6% without this, -0.2% with].)"""
        self.lidle += 1
        if self.lane >= self.LANE or self.lidle >= self.lprobe:
            self.lidle = 0
            return True
        return False

    def update(self, conf, m, kept, gain=True):
        """gain=False (a batched round: the batch chose m, and its own bgain is its off switch): the bins and the lane
        EMA learn, the lone-round economics (gain, probe) don't."""
        for i in range(min(m, kept + 1)):
            b = self.bin(conf[i])
            self.a[b] += self.ema * ((i < kept) - self.a[b])
        if not gain:
            self.lane += 0.1 * (kept - self.lane)
            self.lprobe = 16 if self.lane >= self.LANE else min(2 * self.lprobe, 128)
            if self.lane < self.LANE:  # lanes that keep nothing say the same of going alone (the lone gain's off)
                self.gain = min(self.gain, 1.0)
            return
        # (0.1: with true costs, prose rounds average ~1.4 tokens per unit but swing under 1; a 0.2 EMA dipped below and
        # the backoff kept the drafter off for ~1/3 of prose rounds [sim: 386 -> 429 tok/s, code unchanged])
        self.gain += 0.1 * ((1.0 + kept) / (self.cost('draft', m)) * STEP[0] - self.gain)
        # a failed probe backs off (16, 32, .. 128 steps), so text that never drafts well pays almost nothing
        self.probe = 16 if self.gain > 1.0 else min(2 * self.probe, 128)


def accept_greedy(logits, draft):
    """logits [k+1, V], draft [k] -> emitted ids: the longest draft prefix equal to the row argmaxes, then the next
    row's argmax. Identical to plain greedy given the same rows."""
    top = logits[:len(draft) + 1].argmax(-1).tolist()
    n = 0
    while n < len(draft) and top[n] == draft[n]:
        n += 1
    return list(draft[:n]) + [top[n]]


def probs(logits, temperature=1.0, top_p=1.0, top_k=0):
    """Target distribution per row [R, V] with model.sample's rules: temperature, top-k, then top-p (drop tokens whose
    exclusive cumulative probability exceeds p), renormalized. temperature > 0."""
    x = logits.float() / temperature
    if top_k and 0 < top_k < x.shape[-1]:
        kth = x.topk(top_k, -1)
        x = torch.full_like(x, float('-inf')).scatter_(-1, kth.indices, kth.values)
    p = torch.softmax(x, -1)
    if top_p and top_p < 1.0:
        s, i = p.sort(-1, descending=True)
        p = p.scatter(-1, i, s.masked_fill(s.cumsum(-1) - s > top_p, 0))
        p = p / p.sum(-1, keepdim=True)
    return p


def accept(p, draft, q=None, gen=None):
    """Exact speculative sampling. p [k+1, V] target probs; draft [k]; q [k, V] the drafts' laws (None: point masses,
    i.e. copies). Draft i is kept with prob min(1, p(d)/q(d)); at the first rejection the token is drawn from
    norm(max(p - q, 0)) and the round ends; all kept: a bonus from row k. -> emitted ids (1..k+1)."""
    out = []
    for i, d in enumerate(draft):
        pi = p[i]
        qd = 1.0 if q is None else float(q[i, d])
        if qd > 0 and float(torch.rand((), generator=gen)) * qd < float(pi[d]):
            out.append(int(d))
            continue
        if q is None:
            r = pi.clone()
            r[d] = 0
        else:
            r = (pi - q[i]).clamp_(min=0)
        if float(r.sum()) <= 0:  # p == q: the residual is empty, reachable only by rounding
            r = pi
        return out + [int(torch.multinomial(r, 1, generator=gen))]
    return out + [int(torch.multinomial(p[len(draft)], 1, generator=gen))]


def settle(draft, sampled):
    """Coupled acceptance (the engine's rule): sampled [k+1] = the target's own token for each verify row, drawn as
    plain decoding would (same logits, same per-position noise). Keep drafts while they equal those samples, then the
    first differing sample. The output is plain decoding's, token for token, whatever the drafts (greedy: argmax
    rows; seeded sampling stays reproducible with speculation on or off); drafts drawn with the same noise
    (dflash2.draft(noise=)) agree whenever drafter and target do. -> emitted ids."""
    n = 0
    while n < len(draft) and draft[n] == sampled[n]:
        n += 1
    return list(draft[:n]) + [int(sampled[n])]


M32 = 0xFFFFFFFF


def _fmix(h):
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & M32
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & M32
    return h ^ (h >> 16)


def gumbel(seed, step, ids):
    """The Gumbel noise kernels/sample.py adds for token ids at (seed, step), in torch (int64 holding uint32 math):
    the device sampler's draw is argmax(y + gumbel) over its kept tokens, so a draft drawn with this noise is that
    sample whenever the distributions agree. ids: int64 tensor -> fp32 tensor."""
    key = _fmix(((step & M32) * 0x9E3779B1 + _fmix(seed & M32)) & M32)
    h = _fmix((ids.long() * 0x85EBCA77 + key) & M32)
    u = ((h >> 9).float() + 0.5) * 1.1920928955078125e-07  # 23 bits, u < 1 (see kernels/sample.py)
    return -torch.log(-torch.log(u))


class Spec:
    """One request's speculation: the integration surface for the engine's decode loop (module doc).
    df: a dflash2.DFlash2 shared by all requests (None: copies only). enabled=False (the request's `spec: false`)
    makes propose() always return [] (prep() False, offer() nothing). pre: an OpenAI `prediction` (copied first). fixed=k: always k drafter drafts
    (no gate, no copy; offline measurements). cost: the round cost model (default cost(); Runner gives host-sampled
    requests their own)."""

    def __init__(self, df, prompt_ids, temperature=0.0, top_p=1.0, top_k=0, enabled=True, pre=(), stop=(), fixed=None,
                 start=0, want_q=True, cost=cost):
        """start: the first prompt position whose taps prefill() will see (a restored prefix has none). want_q=False:
        the engine settles drafts against its own samples (settle()), so propose() builds no q."""
        self.df, self.enabled, self.stop, self.fixed, self.want_q = df, enabled, tuple(stop), fixed, want_q
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.look = Lookup(prompt_ids, pre=pre)
        self.copy, self.gate, self.cost = Copy(cost=cost), Gate(cost=cost), cost
        self.st = df.state(start, prompt_ids) if df is not None and enabled else None  # (prompt ids: subset head)
        self.last = None  # (source, detail) of the last proposal, for commit()
        self._plan, self._d = None, None  # prep()'s (cap, copy match j, its length, Copy.best), offer()'s drafter round
        self.pend, self.npend = None, 0  # plain-step taps not yet in the drafter context (commit_plain)
        self.flushed = 0  # rows propose() last appended from that buffer (Runner leaves such rounds out of DRF)
        self.trace = None  # a text file: one JSON line per step (QW_SPEC_TRACE, Runner)
        self.batched = False  # this round is a batched one (prep): _learn leaves the lone gain alone

    def prefill(self, taps, n=None):
        """taps of the next prompt rows (n rows; taps may hold only the last ones: dflash2.extend)."""
        if self.st is not None:
            self.df.extend(self.st, taps, n)

    def propose(self, x0, left=None, gen=None, noise=None):
        """Drafts after the anchor x0 -> (ids, q): q [k, V] fp32 for drafter drafts when sampling, else None.
        left: tokens the request may still emit (a verify emits up to k + 1). noise: dflash2.draft's (the target
        sampler's own noise). [] -> a plain step. = prep, the drafter round when it wants one, take."""
        d = self.df.draft(self.st, x0, min(self.fixed or 7, self._plan[0]), self.temperature, gen, noise) \
            if self.prep(x0, left) else None
        return self.take(d)

    def prep(self, x0, left=None, batched=False):
        """A round's start: the anchor joins the copy source, the copy match and its best width, the drafter go / no-go
        (its buffered plain taps flushed when it goes). -> True: wants a drafter round (draft(), or a lane of
        dflash2.draft_batch), then take(d) (alone) or offer(d) (batched). batched: the gate's go is the batch's
        (Runner._multi bgain) unless its own lanes keep nothing (Gate.want_lane): a lane costs the batch ~0.2 ms and its
        width is the batch's, so a lone gain that the batch's forced widths pushed under 1 must not drop the request to
        ride-along rows for up to 128 rounds."""
        self.last, self._plan, self._d, self.batched = None, None, None, batched
        self.look.extend([x0])  # the anchor is part of the text the copy matches against
        cap = COPY_K if left is None else min(COPY_K, left - 1)
        if not self.enabled or cap <= 0:
            return False
        j, n = self.look.match()
        copy = (0, 1.0)  # (copied drafts, expected tokens)
        if j is not None:
            b = self.copy.bucket(n)
            copy = self.copy.best(b, min(cap, len(self.look.span(j, cap))))
        self.flushed = 0
        self._plan = (cap, j, n, copy)
        # a copy expected to beat what drafter rounds have been yielding (tokens per plain step) skips the drafter
        strong = copy[0] and copy[1] / self.cost('copy', copy[0]) >= max(self.gate.gain, 1.0)
        want = self.gate.want_lane if batched else self.gate.want  # (called only here: it counts idle rounds)
        if self.st is not None and (self.fixed or (not strong and want())):
            self.flushed = self._flush()
            return True
        return False

    def take(self, d):
        """A lone request's drafts from prep's plan and the drafter round d (None: none ran) -> (ids, q) as propose."""
        if self._plan is None:
            return [], None
        cap, j, n, copy = self._plan
        if d is not None:
            m = len(d.ids) if self.fixed else self.gate.pick(d.conf, min(7, cap))
            self.last = ('draft', d, m)
            # (the drafter round is paid either way: a copy instead would cost it too)
            drf = self.cost('draft', 0) - self.cost('copy', 0)
            if m and (self.fixed or self.gate.here >= copy[1] / (self.cost('copy', copy[0]) + drf)):  # here: rate(m, m)
                q = None
                if self.temperature > 0 and self.want_q:
                    q = torch.zeros(m, self.df.V).scatter_(1, d.cand[:m], d.q[:m])
                elif not self.fixed and copy[0] > m and self.look.span(j, m) == d.ids[:m]:
                    # the drafts are the copy's start: verify the copy's continuation after them too (settle()d
                    # rounds keep plain decoding's output whatever the drafts; the gate learns from its m only)
                    return (d.ids[:m] + self.look.span(j + m, copy[0] - m, self.stop))[:cap], None
                return d.ids[:m], q
            self.last = ('draft', d, 0)
        if copy[0]:
            ids = self.look.span(j, copy[0], self.stop)
            self.last = ('copy', self.copy.bucket(n), len(ids))
            return ids, None
        return [], None

    def offer(self, d):
        """A batched round's candidates (Runner._multi picks one width for the batch): -> (ids, ex), ids <= cap drafts
        (the drafter's, plus the copy's continuation when they are its start; without a drafter round the copy span),
        ex[w] = expected emitted tokens when the first w are verified (ex[0] = 1; drafter rows Gate.a of their
        confidence bin, copied rows Copy.c, as Gate.rate / Copy.best). The batch's width is no stopping rule on these
        drafts, but settle()d rounds emit plain decoding's tokens whatever was verified."""
        self._d = d
        if self._plan is None:
            return [], [1.0]
        cap, j, n, copy = self._plan
        ids, ex, reach = [], [1.0], 1.0
        if d is not None:
            ids = list(d.ids[:cap])
            for c in d.conf[:len(ids)]:
                reach *= self.gate.a[self.gate.bin(c)]
                ex.append(ex[-1] + reach)
            k = len(ids)
            if not (copy[0] > k and self.look.span(j, k) == ids):
                return ids, ex
            more = self.look.span(j + k, copy[0] - k, self.stop)[:cap - k]
        elif copy[0]:
            more = self.look.span(j, copy[0], self.stop)
        else:
            return ids, ex
        c = self.copy.c[self.copy.bucket(n)]
        for _ in more:
            reach *= c
            ex.append(ex[-1] + reach)
        return ids + more, ex

    def chose(self, m):
        """The batch verifies m of offer()'s drafts (0: none, a plain row): what commit() learns from."""
        d, plan = self._d, self._plan
        if not m or plan is None:
            self.last = None
        elif d is not None:
            self.last = ('draft', d, min(m, len(d.ids)))  # (the gate learns from its own rows only, as take())
        else:
            self.last = ('copy', self.copy.bucket(plan[2]), m)

    def accept(self, logits, draft, q=None, gen=None):
        """logits [k+1, V] of the verify rows (after the request's logit processors) -> emitted ids."""
        if self.temperature <= 0:
            return accept_greedy(logits, draft)
        return accept(probs(logits, self.temperature, self.top_p, self.top_k), draft, q, gen)

    def commit(self, taps, draft, out):
        """After a verify: taps [k+1, 5 x 2048] of its rows (anchor first), the draft, the emitted ids."""
        kept = len(out) - 1
        if self.st is not None:
            self._flush()
            self.df.extend(self.st, taps[:kept + 1])
        self.look.extend(out[:-1])  # the bonus is the next anchor: propose() adds it
        self._learn(kept)

    def _learn(self, kept):
        if self.trace is not None:
            L = self.last
            rec = dict(src=None) if L is None else dict(src='copy', b=L[1], n=L[2]) if L[0] == 'copy' else \
                dict(src='draft', m=L[2], conf=[round(c, 3) for c in L[1].conf])
            self.trace.write(json.dumps(dict(rec, kept=kept, gain=round(self.gate.gain, 3))) + '\n')
        if self.last is None:
            return
        if self.last[0] == 'copy':
            self.copy.update(self.last[1], self.last[2], kept)
        else:
            d, m = self.last[1], self.last[2]
            self.gate.update(d.conf, m, kept, gain=not self.batched)

    PEND = 256  # plain-step taps buffered per request before one batched extend

    def commit_plain(self, taps):
        """A plain step (no drafts): its one row joins the drafter context. Buffered on the device and appended in one
        extend() when the drafter next runs (or the buffer fills), so a plain step adds one row copy, not the
        drafter's ~50-launch context update."""
        if self.st is not None:
            row = taps.reshape(-1)
            if self.pend is None:
                self.pend = torch.empty(self.PEND, len(row), dtype=row.dtype, device=row.device)
            self.pend[self.npend].copy_(row)
            self.npend += 1
            if self.npend == self.PEND:
                self._flush()
        self._learn(0)

    def _flush(self):
        """-> rows appended."""
        n = self.npend
        if n:
            self.df.extend(self.st, self.pend[:n])
            self.npend = 0
        return n


class Runner:
    """The engine's decode step with speculation (Engine.spec; ARCHITECTURE §8). A request decoding alone gets drafts
    (DFlash2 or a prompt / `prediction` copy), one verify forward over anchor + drafts, settle() against the target's
    own sample of each row (the output equals plain decoding token for token, greedy or seeded), then the accepted rows
    are committed. Each row is sampled by the sampler plain decoding uses, in the state it would have there: the device
    sampler (Decoder.verify: penalty counts + the drafts before the row, logit_bias, min_p, the min_tokens ban while
    the row is short of it, logprobs, and the grammar bitmask of the row's state, from the grammar walked along the
    drafts: grammar.walk, drafts cut at the first token it refuses), or on the torch path Engine.take_rows. Batches of
    2..BMAX on the kernel path share one verify (_multi): uniform n rows per request, B * n <= 16 (model.BSPEC_WIDTHS);
    a request without drafts (spec: false, nothing offered, failed) rides along as a plain row; else the plain step,
    whose rows still extend the drafters' context. QW_BSPEC=0: batches always step plainly."""

    def __init__(self, eng):
        import dflash2
        import model
        m = eng.model
        head = (lambda h: m._g(h.to(torch.bfloat16), m.lm_head)) if m.K is not None else \
            (lambda h: model.OPS['dense'](h.float(), m.lm_head))
        h8 = (m.lm_head.q, m.lm_head.s) if m.K is not None and m.lm_head.q is not None else None  # QW_DRAFT_VOCAB
        self.df = dflash2.DFlash2(head, m.embed_w, device=m.dev, head8=h8)
        if m.K is not None:  # the drafter's 8-row bf16 GEMMs at weight bandwidth (torch's picks ran at ~1/3)
            self.df.mm = lambda x, w: m.K.fp8.gemm(x, w)
        # /metrics: qwengine_spec_*_total (drafts: drafter rounds, verified or not; copies: copy-only verifies)
        self.n = dict(rounds=0, drafted=0, kept=0, plain=0, tokens=0, drafts=0, copies=0,
                      brounds=0, bseqs=0, bride=0, bplain=0, bdrafts=0)
        # batched rounds (_multi), learned wall ms (EMA, capture rounds left out): TP[B] plain step, DB[L] drafter round
        # of L lanes, VB[(B, n)] verify_multi + commit_multi; bgain / bidle / bprobe: the batch's drafter go (as Gate)
        self.TP, self.DB, self.VB = {}, {}, {}
        self.warm = set()  # (table, key) with a clean round seen: the first one is not learned (_bema)
        self.bgain, self.bidle, self.bprobe = 1.5, 0, 16
        self.bxp = 0  # plain picks while B has no verify measured: every 16th runs the best width (else a pessimistic
        # prior would keep batched rounds off, and unmeasured, for the process lifetime)
        tr = os.environ.get('QW_SPEC_TRACE')  # debugging: per-step gate decisions of every request, appended
        self.trace = open(tr, 'a', buffering=1) if tr else None
        self.t_plain = None  # EMA wall time of a lone plain step (kernel path): the unit of cost()
        # requests with host work per row (r.on_host: grammar masks) per kind (grammar?, logprobs?, sampled?): EMA wall
        # times of their own plain step, drafter round and per-row host work of a verify (_hcost; kept out of cost())
        self.host = {}
        self.sync = torch.cuda.synchronize if m.dev.type == 'cuda' else (lambda: None)
        if m.dev.type == 'cuda':
            self.ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]

    # Kernel-path wall times come from CUDA events, so a verify round needs no host sync of its own: its commit (and the
    # drafter's context copy) runs on while the host settles, emits and starts the next round. ev[0:2]: a drafter round
    # or plain step (which end synced); ev[2:4] / ev[4:6]: verify rounds, alternating, read once a later sync has
    # passed them (pend). Each start event is recorded with the GPU idle or busy with an earlier round's tail, so a
    # span is the round's wall time from its start (host prep included) to its last kernel, the host timer's units.
    ev, pend, vi = None, None, 0
    bnone = 0  # _multi: drafter rounds in a row whose width was 0
    age = STALE  # verify rounds since the last lone plain step (_fit); a new request starts stale
    early = None  # _early's next round: (r, len(r.out), temperature, gate idle, prep's go, launch handle, host s, caps)
    bspec = os.environ.get('QW_BSPEC', '1') != '0'

    def _t1(self):
        """Seconds since ev[0] was recorded (the caller has synced)."""
        self.ev[1].record()
        self.ev[1].synchronize()
        return self.ev[0].elapsed_time(self.ev[1]) / 1e3

    def _drain(self):
        """Fit the pending verify round (call after a host sync: its events have passed)."""
        if self.pend is not None and self.ev[self.pend[0] + 1].query():
            i, n = self.pend
            self.pend = None
            t = self.ev[i].elapsed_time(self.ev[i + 1]) / 1e3
            if isinstance(n, tuple):  # a batched round: (B, n)
                self._bema('verify', n, 1e3 * t)
            else:
                self._fit('verify', n, t)

    def _caps(self, eng):
        """CUDA graphs captured so far (target steps / verifies / commits, drafter rounds)."""
        return len(eng.dec.graphs) + len(self.df.graphs)

    def _fit(self, kind, n, t):
        """Learn cost() from wall times (kernel path only): t of a plain step, a drafter round or a verify of n. The
        caller leaves out steps that captured a graph (a new indexer bucket mid-request: ~100x a step), since one such
        sample would set VER[n] for the process lifetime and the gate would never try width n again.
        The unit t_plain comes from lone plain steps, but code rows take almost none, so after STALE verifies without one
        (and from a request's start) each verify also moves it toward t / STEP[n] (the measured shape), with the learned
        costs rescaled so their ms stay put: else a plain step from another context (canary 2: 4.46-5.03 ms vs 3.2 on
        code) stays the price of a plain step. A verify sample is clamped to 0.5-2x its current cost."""
        a = 0.1
        if kind == 'plain':
            self.t_plain = t if self.t_plain is None else self.t_plain + a * (t - self.t_plain)
            self.age = 0
            return
        if kind == 'verify' and (self.t_plain is None or self.age >= STALE):
            u = t / STEP[n]
            if self.t_plain is not None:
                u = self.t_plain + a * (u - self.t_plain)
                s = self.t_plain / u
                for k in VER:
                    VER[k] *= s
                DRF[0] *= s
                FIT[0] *= s
            self.t_plain = u
        if self.t_plain is None:
            return
        x = t / self.t_plain
        if kind == 'draft':
            DRF[0] += a * (x - DRF[0])
        else:
            self.age += 1
            c = cost('copy', n)
            x = min(max(x, 0.5 * c), 2.0 * c)
            VER[n] = x if n not in VER else VER[n] + a * (x - VER[n])
            FIT[0] += a * (x / STEP[n] - FIT[0])

    def _hkind(self, r):
        k = (r.cons is not None, r.lp is not None, bool(r.temperature and r.temperature > 0))
        return self.host.setdefault(k, dict(plain=None, draft=None, row=None))

    def _hcost(self, h, kind, n):
        """cost() for a host-sampled request, in units of its own plain step: a verify of n is the device verify
        (cost('copy', n) plain steps) + the measured host work per row x (n + 1); a drafter round its measured
        time. Until both plain steps are measured: cost()."""
        tp, hp = self.t_plain, h['plain']
        if tp is None or hp is None:
            return cost(kind, n)
        v = hp if n == 0 else cost('copy', n) * tp + (n + 1) * (max(hp - tp, 0.0) if h['row'] is None else h['row'])
        if kind == 'draft':
            v += DRF[0] * tp if h['draft'] is None else h['draft']
        return v / hp

    def _hfit(self, r, kind, t, n=0):
        h, a = self._hkind(r), 0.1
        if kind == 'verify':  # per-row host work: the round's excess over the device verify
            if self.t_plain is None:
                return
            t = max(t - cost('copy', n) * self.t_plain, 0.0) / (n + 1)
            kind = 'row'
        h[kind] = t if h[kind] is None else h[kind] + a * (t - h[kind])

    def new(self, r, P):
        """r's Spec (drafter context from prompt position P on), or None when r can't speculate."""
        if not r.spec_on:
            return None
        self.age = STALE  # (its context may not be the last plain step's: _fit)
        c = cost
        if r.on_host:
            h = self._hkind(r)
            c = lambda kind, n: self._hcost(h, kind, n)  # noqa: E731
        sp = Spec(self.df, r.ids, float(r.temperature or 0), 1.0 if r.top_p is None else float(r.top_p),
                  int(r.top_k or 0), pre=r.pred, start=P, want_q=False, cost=c)
        sp.trace = getattr(self, 'trace', None)
        return sp

    def step(self, eng, reqs):
        looked = set()
        e, self.early = self.early, None
        if e is not None and not (len(reqs) == 1 and reqs[0] is e[0] and len(e[0].out) == e[1]
                                  and e[0].temperature == e[2]):
            self._drop(e)
            e = None
        if len(reqs) == 1 and reqs[0].sp is not None:
            r = reqs[0]
            seed, pos = r.seed & 0x7FFFFFFFFFFFFFFF, r.seq.pos  # the device sampler's noise at each draft position
            noise = (seed, pos + 1) if r.temperature and r.temperature > 0 else None  # draft row j: gumbel at pos+1+j
            if noise and eng.dec is None:  # torch path rows draw with engine.pos_noise: Exp(1) E, Gumbel rows -log E
                import engine
                n0, V = len(r.ids) + len(r.out), len(eng.model.lm_head)
                noise = lambda k: -torch.stack([engine.pos_noise(r.seed, n0 + i, V, eng.dev)  # noqa: E731
                                                for i in range(k)]).log()
            ev = eng.dec is not None and self.ev is not None and not r.on_host  # (else: the host timer)
            c0, t0 = self._caps(eng) if eng.dec is not None else 0, time.perf_counter()
            if ev:
                self.ev[0].record()
            if e is None:
                d, _ = r.sp.propose(r.out[-1], left=r.max_tokens - len(r.out), noise=noise)
            else:  # prep() ran in _early: its drafter round's drafts (timed as launch host time + the wait here)
                sp, (go, h, tl, c0), t0 = r.sp, e[4:], t0 - e[6]
                d, _ = sp.take(None if not go else self.df.finish(h) if h is not None else
                               self.df.draft(sp.st, r.out[-1], min(sp.fixed or 7, sp._plan[0]), sp.temperature,
                                             None, noise))
            src = r.sp.last[0] if r.sp.last is not None else None
            self._count(r, drafts=int(src == 'draft'), copies=int(src == 'copy'))
            # (draft() ends synced; a round that also appended many buffered plain rows isn't a drafter round's cost)
            if eng.dec is not None and r.sp.last is not None and r.sp.last[0] == 'draft' and r.sp.flushed <= 8 \
                    and self._caps(eng) == c0:
                t = time.perf_counter() - t0  # (draft() ended synced: no event round trip, ~15 us GPU-idle)
                self._hfit(r, 'draft', t) if r.on_host else self._fit('draft', 0, t)
            g, t0 = None, time.perf_counter()
            if d and r.cons is not None:
                try:
                    n, rows, bits = grammar.walk(r.cons, d)
                except Exception as e:  # (as a mask failure in _take: only this request fails)
                    return eng._fail_one(r, e)
                d, g = d[:n], (rows[:n + 1], bits)
            if d:
                return self._verify(eng, r, d, g, t0)
            looked.add(id(r))
        elif self.bspec and 2 <= len(reqs) <= BMAX and eng.dec is not None and any(r.sp is not None for r in reqs):
            if self._multi(eng, reqs, looked):
                return
        B = len(reqs)
        ev = eng.dec is not None and self.ev is not None and B <= BMAX and not any(r.on_host for r in reqs)
        c0, t0 = self._caps(eng) if eng.dec is not None else 0, time.perf_counter()
        if ev:
            self.ev[0].record()
        self._plain(eng, reqs, looked)
        if eng.dec is not None and self.ev is not None:
            self._drain()
        if eng.dec is not None and len(reqs) == 1 and self._caps(eng) == c0:  # (the step ends with its host sync)
            if reqs[0].on_host:
                self._hfit(reqs[0], 'plain', time.perf_counter() - t0)
            else:
                self._fit('plain', 0, self._t1() if ev else time.perf_counter() - t0)
        elif ev and B > 1 and self._caps(eng) == c0:
            self._bema('plain', B, 1e3 * self._t1())

    def _bema(self, kind, key, v, a=0.1):
        """Learn a batched cost (ms): a key's first clean round is skipped (a graph's first replay, cold buffers: canary
        2 learned 2 x 8 rows at 56.6 ms vs ~6.5), the rest clamped to 0.5-2x the cost in use (_ms) before the EMA."""
        if (kind, key) not in self.warm:
            self.warm.add((kind, key))
            return
        c = self._ms(kind, key)
        v = min(max(v, 0.5 * c), 2.0 * c)
        tab = dict(plain=self.TP, draft=self.DB, verify=self.VB)[kind]
        tab[key] = v if key not in tab else tab[key] + a * (v - tab[key])

    def _ms(self, kind, key):
        """Batched round costs in ms: learned, else priors (TP0, DB0 [m]; a verify as B * n rows of the lone verify
        curve plus the commit's per-sequence slope [e]). kind 'plain': B; 'draft': L lanes (0: no round); 'verify': (B, n)."""
        tab = dict(plain=self.TP, draft=self.DB, verify=self.VB)[kind]
        if key in tab:
            return tab[key]
        tp = 1e3 * self.t_plain if self.t_plain else 3.3  # (a lone plain step, canary 2026-12-10, when none measured)
        if kind == 'plain':
            return TP0[key]
        if kind == 'draft':
            return DRF[0] * tp + DB0[key] if key else 0.0
        B, n = key
        return tp * FIT[0] * STEP[B * n - 1] + 0.12 * (B - 1)

    def gauges(self):
        """/metrics: the batched cost tables in use (learned or prior), ms."""
        import model
        g = {}
        for B, ns in model.BSPEC_WIDTHS.items():
            g[f'last_spec_b{B}_plain_ms'] = self._ms('plain', B)
            g[f'last_spec_b{B}_draft_ms'] = self._ms('draft', B)
            g.update({f'last_spec_b{B}x{n}_verify_ms': self._ms('verify', (B, n)) for n in ns})
        return g

    def _multi(self, eng, reqs, looked):
        """One batched round over 2..BMAX requests (kernel path): prep every Spec, one drafter round over the lanes
        that go, a joint width n, one verify_multi over B x n rows, settle() each request on its own real drafts (pads
        and ride-along rows are never read past their first row), one commit_multi. Requests with nothing to verify
        ride along with m = 0: their row 0 is exactly a plain step. -> False: the step runs plainly instead (looked:
        the requests whose anchor prep() already added). A request's grammar / settle / accept failure fails only it."""
        import engine
        import model
        B, W = len(reqs), model.BSPEC_WIDTHS[len(reqs)]
        left = [r.max_tokens - len(r.out) for r in reqs]
        p0 = max(r.seq.pos for r in reqs)
        ns = [n for n in W if n <= min(left) and p0 + n <= BPOS]
        if not ns:
            self.n['bplain'] += 1
            return False
        timed = self.ev is not None and not any(r.on_host for r in reqs)  # (as _verify: grammar rows' host work)
        c0 = self._caps(eng)
        want = []
        for r in reqs:
            want.append(r.sp is not None and r.sp.prep(r.out[-1], r.max_tokens - len(r.out), batched=True))
            if r.sp is not None:
                looked.add(id(r))
        lanes = [b for b in range(B) if want[b]]
        if lanes:  # the batch's drafter go: its gain EMA, else a probe every bprobe rounds (as Gate.want)
            self.bidle += 1
            if self.bgain > 1.0 or self.bidle >= self.bprobe:
                self.bidle = 0
            else:
                lanes = []
        ds = [None] * B
        if lanes:
            sel = [reqs[b] for b in lanes]
            T = [float(r.temperature or 0) for r in sel]
            noise = [(r.seed & 0x7FFFFFFFFFFFFFFF, r.seq.pos + 1) if t > 0 else None for r, t in zip(sel, T)]
            if timed:
                self.ev[0].record()
            got = self.df.draft_batch([r.sp.st for r in sel], [r.out[-1] for r in sel], T, noise)
            if timed and self._caps(eng) == c0 and max(r.sp.flushed for r in sel) <= 8:  # (draft_batch ends synced)
                self._bema('draft', len(lanes), 1e3 * self._t1())
            for b, d in zip(lanes, got):
                ds[b] = d
            self.n['bdrafts'] += 1
        offers = [r.sp.offer(d) if r.sp is not None else ([], [1.0]) for r, d in zip(reqs, ds)]
        L = len(lanes)
        drf = self._ms('draft', L)
        best, bv, top = None, B / (drf + self._ms('plain', B)) * 1.03, (0.0, None)  # (the drafter round is paid anyway)
        for n in ns:
            v = sum(ex[min(n - 1, len(ids))] for ids, ex in offers) / (drf + self._ms('verify', (B, n)))
            top = max(top, (v, n))
            if v > bv:
                best, bv = n, v
        if best is None and top[0] > B / (drf + self._ms('plain', B)) / 2 and not any(k[0] == B for k in self.VB):
            self.bxp += 1
            if self.bxp >= 16:
                best, self.bxp = top[1], 0
        if best is None:
            # drafter rounds that never verify teach bgain nothing: after 16 in a row, each one learns its plain step
            self.bnone += L > 0
            if L and self.bnone >= 16:
                self._bgain(B / (drf + self._ms('plain', B)) / (B / self._ms('plain', B)))
            for r in reqs:
                if r.sp is not None:
                    r.sp.chose(0)
                    self._count(r, drafts=int(r.sp._d is not None))
            self.n['bplain'] += 1
            return False
        n = best
        assert n <= min(left) and B * n <= model.VMAX, (n, left)
        items, ms = [], []
        if timed:
            i = 2 + 2 * self.vi
            self.ev[i].record()
        for r, (ids, _) in zip(reqs, offers):
            m, bits = min(n - 1, len(ids)), None
            if r.cons is not None and not r.done:
                try:
                    if m:
                        m, rows, wb = grammar.walk(r.cons, ids[:m])
                        # (walk's bitmask buffer is shared: the next request's walk overwrites it, so rows are copied)
                        bits = [None if st == grammar.DEAD else wb[j].clone() if st is None else
                                engine.row_bits(r.cons, st) for j, st in enumerate(rows[:m + 1])]
                    else:
                        bits = [engine.row_bits(r.cons)]
                except Exception as e:
                    eng._fail_one(r, e)
                    m, bits = 0, None
                if bits is not None:
                    bits = None if all(x is None for x in bits) else bits + [None] * (n - len(bits))
            if r.sp is not None:
                r.sp.chose(m)
                self._count(r, drafts=int(r.sp._d is not None), copies=int(r.sp._d is None and m > 0))
            toks = [r.out[-1]] + list(ids[:m])
            items.append((r.slot, toks + [toks[-1]] * (n - 1 - m), eng.sampler(r), bits))  # pads: never emitted
            ms.append(m)
        _, sampled, taps = eng.dec.verify_multi(items, n)
        if timed:
            self._drain()
        outs, infos = [], []
        for b, (r, (ids, _), m) in enumerate(zip(reqs, offers, ms)):
            out, inf = [int(sampled[b * n])], None
            try:
                out = settle(ids[:m], sampled[b * n:b * n + m + 1])
                if r.lp is not None:
                    inf = [eng.lp_info(r, eng.dec.lps, b * n + j) for j in range(len(out))]
            except Exception as e:
                eng._fail_one(r, e)
            outs.append(out)
            infos.append(inf)
        # (device penalties count the fed tokens: the committed rows join the slot's counts)
        eng.dec.commit_multi([len(o) for o in outs], [r.pen is not None for r in reqs])
        tok = 0
        for b, (r, (ids, _), m, out) in enumerate(zip(reqs, offers, ms, outs)):
            try:
                if r.sp is not None:
                    if m:
                        r.sp.commit(taps[b * n:b * n + n], ids[:m], out)
                        self._count(r, rounds=1, drafted=m, kept=len(out) - 1, tokens=len(out))
                    else:
                        r.sp.commit_plain(taps[b * n:b * n + 1])
                        self._count(r, plain=1)
                tok += len(out)
                eng.accept(r, out, infos[b])
            except Exception as e:
                eng._fail_one(r, e)
        self.n['brounds'] += 1
        self.n['bseqs'] += B
        self.n['bride'] += sum(m == 0 for m in ms)
        clean = self._caps(eng) == c0
        if timed:  # (no sync: _drain fits it after a later one)
            self.ev[i + 1].record()
            self.pend, self.vi = ((i, (B, n)) if clean else None), self.vi ^ 1
        if L:  # tokens per ms of drafting rounds vs plain steps (modelled costs: the round's own is not synced yet)
            self.bnone = 0
            self._bgain(tok / (drf + self._ms('verify', (B, n))) / (B / self._ms('plain', B)))
        return True

    def _bgain(self, x):
        self.bgain += 0.2 * (x - self.bgain)
        self.bprobe = 16 if self.bgain > 1.0 else min(2 * self.bprobe, 128)

    def _verify(self, eng, r, d, g=None, tw=None):
        """g: grammar.walk's (rows, bits) for r's constraint; tw: when the walk started (host rounds' cost)."""
        toks, infos, rows = [r.out[-1]] + d, None, g or (None, None)
        if eng.dec is not None:
            c0, t0 = self._caps(eng), time.perf_counter()
            ev = self.ev is not None and not r.on_host
            if ev:
                i = 2 + 2 * self.vi
                self.ev[i].record()
            bits = None
            if r.cons is not None:  # each row's mask in its walked state (DEAD: unmasked, never emitted)
                import engine
                try:
                    bits = [None if st == grammar.DEAD else rows[1][j] if st is None else engine.row_bits(r.cons, st)
                            for j, st in enumerate(rows[0])]
                except Exception as e:
                    return eng._fail_one(r, e)
            # (commit=True: the commit runs behind the verify on the device while the host settles)
            _, sampled, taps = eng.dec.verify(r.slot, toks, eng.sampler(r), bits, commit=True)
            if self.ev is not None:
                self._drain()
            if r.lp is not None:
                infos = [eng.lp_info(r, eng.dec.lps, i) for i in range(len(toks))]
            out = settle(d, sampled)
            # (device penalties count the fed tokens: the committed rows join the slot's counts)
            eng.dec.commit(r.slot, toks, len(out), count=r.pen is not None)
            r.sp.commit(taps, d, out)
            clean = self._caps(eng) == c0
            if ev:  # (no sync: _drain fits it after a later one)
                self.ev[i + 1].record()
                self.pend, self.vi = (i, len(d)) if clean else None, self.vi ^ 1
            elif clean:  # (host-sampled rounds: their own cost model, the shared one stays the device's)
                self.sync()  # (so commit's GPU time is in the host timer)
                if r.on_host:
                    self._hfit(r, 'verify', time.perf_counter() - (tw or t0), len(d))
                else:
                    self._fit('verify', len(d), time.perf_counter() - t0)
            if not r.on_host:
                self._early(eng, r, out)
        else:
            out, infos, taps = self._verify_torch(eng, r, toks, d, rows)
            r.sp.commit(taps, d, out)
        self._count(r, rounds=1, drafted=len(d), kept=len(out) - 1, tokens=len(out))
        eng.accept(r, out, infos)

    def _early(self, eng, r, out):
        """B = 1 (kernel path, no host-sampled rows): the next round's prep() and drafter round (df.launch: queued behind
        this round's commit, no host read), started before accept() (detokenize, stream, stop checks) and the scheduler
        loop, which then overlap the drafter instead of idling the GPU. step() takes it when r steps alone next with
        the same out / temperature, else _drop()s it. Its inputs (anchor, left, the committed position's noise) are
        those step()'s own prep / draft would see; only drafts differ if it is dropped, and settle() emits plain
        decoding's tokens whatever the drafts."""
        import chat
        launch = getattr(self.df, 'launch', None)
        n = len(r.out) + len(out)  # (accept() emits all of out unless a stop ends r: then no round)
        if launch is None or n >= r.max_tokens or any(t in chat.EOS or t in r.stop_ids for t in out):
            return
        t0, c0, sp, x0 = time.perf_counter(), self._caps(eng), r.sp, out[-1]
        idle, h = sp.gate.idle, None
        go = sp.prep(x0, r.max_tokens - n)
        if go:
            noise = (r.seed & 0x7FFFFFFFFFFFFFFF, r.seq.pos + 1) if r.temperature and r.temperature > 0 else None
            h = launch(sp.st, x0, min(sp.fixed or 7, sp._plan[0]), sp.temperature, noise)
        self.early = (r, n, r.temperature, idle, go, h, time.perf_counter() - t0, c0)

    def _drop(self, e):
        """An _early round the next step doesn't take (another request joined or r ended): wait out its drafter round
        (the staging is the next round's) and undo prep()'s anchor and gate tick, so _multi / _plain redo them."""
        h, sp = e[5], e[0].sp
        if h is not None:
            self.df.finish(h)
        if sp is None:  # (r ended on a stop string / tool-call end / cancel: Engine.finish dropped its Spec)
            return
        sp.look.L -= 1
        sp.look.last = None
        sp.gate.idle = e[3]

    @staticmethod
    def _verify_torch(eng, r, toks, d, rows):
        """Torch path (CPU tests; every row is sampled on the host there, as _take samples plain steps): snapshot,
        verify forward, Engine.take_rows, restore, then re-run the accepted rows."""
        import model
        m, s, n = eng.model, r.seq, len(toks)
        snap, at = eng._state(s), (s.pos, s.rpos, s.ple)
        pos3 = torch.arange(s.rpos, s.rpos + n).expand(3, n)
        lg, taps = m.forward(s, toks, pos3, logits='all', taps=True)
        sampled, infos = eng.take_rows(r, lg, d, *rows)
        out = settle(d, sampled)
        for k in model.Seq.TENSORS:
            getattr(s, k).copy_(snap[k])
        s.pos, s.rpos, s.ple = at
        m.forward(s, toks[:len(out)], pos3[:, :len(out)])
        return out, infos, taps

    def _plain(self, eng, reqs, looked):
        import model
        for r in reqs:  # the anchor joins the copy source (propose() adds it when it ran)
            if r.sp is not None and id(r) not in looked:
                r.sp.look.extend([r.out[-1]])
        if eng.dec is not None:
            eng._step_k(reqs)
            taps = [eng.dec.taps[i:i + 1] for i in range(len(reqs))]
        else:
            tds = [{} for _ in reqs]
            eng._take(reqs, torch.cat([eng._step(r, td) for r, td in zip(reqs, tds)]))
            taps = [model.stack_taps(td, 1, eng.dev) for td in tds]
        for r, t in zip(reqs, taps):
            if r.sp is not None:
                r.sp.commit_plain(t)
                self._count(r, plain=1)

    def _count(self, r, **kw):
        tm = r.stats.setdefault('tm', {})
        for k, v in kw.items():
            self.n[k] = self.n.get(k, 0) + v
            tm['spec_' + k] = tm.get('spec_' + k, 0) + v
