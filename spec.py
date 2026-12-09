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
    d, q = sp.propose(x0, left=max_tokens - n, batch=B)       # [] -> plain decode step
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

MAX_BATCH = 3   # no speculation at >= 3 concurrent decodes (inkgine measured break-even there)
# Relative cost of a verify step with k drafts (k + 1 rows) vs a plain step, plus a drafter round (DRAFT) when the
# drafter ran. shortcut: byte estimates, window C measures them: an 8-row verify reads ~2.5-3x a plain step (§8, the
# expert union); a drafter round reads its 0.49 GB of dense weights plus the target's FP8 lm_head (0.51 GB) for its 7
# rows, ~1 GB vs a plain step's ~3.1 GB.
STEP = (1.0, 1.35, 1.65, 1.9, 2.1, 2.3, 2.5, 2.75, 2.95, 3.15, 3.35, 3.55, 3.75, 3.95, 4.15, 4.35)
DRAFT = 0.6     # GPU canary 2026-12-04: rounds cost ~3.9 plain steps for ~4.9 tokens, above the byte estimates
COPY_K = 15     # a copied span may verify up to 15 drafts (the drafter's block holds 7)
# Measured on the live GPU by Runner (wall time / a plain step's): VER[n] = verify + commit of n drafts, DRF = a
# drafter round, FIT = measured / STEP over every verify (scales widths when none is measured yet). Policies read
# cost().
VER, DRF, FIT = {}, [DRAFT], [1.0]


def cost(kind, n):
    """Relative cost of a round verifying n drafts ('copy': no drafter; 'draft': plus a drafter round). A width not
    measured yet: the nearest measured one plus STEP's difference (a round's excess over STEP is mostly fixed: host
    work, commit, the drafter's context update), so a guess never inflates with the width and the gate tries it."""
    if n == 0:
        v = 1.0
    elif n in VER:
        v = VER[n]
    elif VER:
        m = min(VER, key=lambda k: (abs(k - n), k))
        v = max(VER[m] + STEP[n] - STEP[m], 1.0)
    else:
        v = STEP[n] * FIT[0]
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
        best = (0, 1.0)
        for m in range(1, mcap + 1):
            reach *= self.c[b]
            tok += reach
            if tok / self.cost('copy', m) > best[1] / self.cost('copy', best[0]):
                best = (m, tok)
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
        round, which is already paid)."""
        n = min(cap, len(conf))
        m, here = 0, 1.0 / self.cost('draft', 0)
        while m < n and max(self.rate(conf, w, m) for w in range(m + 1, n + 1)) > here:
            m += 1
            here = self.rate(conf, m, m)
        return m

    def want(self):
        """Run the drafter this round? (False: a plain step, or a copy)."""
        self.idle += 1
        if self.gain > 1.0 or self.idle >= self.probe:
            self.idle = 0
            return True
        return False

    def update(self, conf, m, kept):
        for i in range(min(m, kept + 1)):
            b = self.bin(conf[i])
            self.a[b] += self.ema * ((i < kept) - self.a[b])
        self.gain += 0.2 * ((1.0 + kept) / (self.cost('draft', m)) * STEP[0] - self.gain)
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
    makes propose() always return []. pre: an OpenAI `prediction` (copied first). fixed=k: always k drafter drafts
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
        self.st = df.state(start) if df is not None and enabled else None
        self.last = None  # (source, detail) of the last proposal, for commit()
        self.pend, self.npend = None, 0  # plain-step taps not yet in the drafter context (commit_plain)
        self.flushed = 0  # rows propose() last appended from that buffer (Runner leaves such rounds out of DRF)
        self.trace = None  # a text file: one JSON line per step (QW_SPEC_TRACE, Runner)

    def prefill(self, taps, n=None):
        """taps of the next prompt rows (n rows; taps may hold only the last ones: dflash2.extend)."""
        if self.st is not None:
            self.df.extend(self.st, taps, n)

    def propose(self, x0, left=None, batch=1, gen=None, noise=None):
        """Drafts after the anchor x0 -> (ids, q): q [k, V] fp32 for drafter drafts when sampling, else None.
        left: tokens the request may still emit (a verify emits up to k + 1). noise: dflash2.draft's (the target
        sampler's own noise). [] -> a plain step."""
        self.last = None
        self.look.extend([x0])  # the anchor is part of the text the copy matches against
        cap = COPY_K if left is None else min(COPY_K, left - 1)
        if not self.enabled or batch >= MAX_BATCH or cap <= 0:
            return [], None
        j, n = self.look.match()
        copy = (0, 1.0)  # (copied drafts, expected tokens)
        if j is not None:
            b = self.copy.bucket(n)
            copy = self.copy.best(b, min(cap, len(self.look.span(j, cap))))
        self.flushed = 0
        # a copy expected to beat what drafter rounds have been yielding (tokens per plain step) skips the drafter
        strong = copy[0] and copy[1] / self.cost('copy', copy[0]) >= max(self.gate.gain, 1.0)
        if self.st is not None and (self.fixed or (not strong and self.gate.want())):
            self.flushed = self._flush()
            d = self.df.draft(self.st, x0, min(self.fixed or 7, cap), self.temperature, gen, noise)
            m = len(d.ids) if self.fixed else self.gate.pick(d.conf, min(7, cap))
            self.last = ('draft', d, m)
            # (the drafter round is paid either way: a copy instead would cost it too)
            drf = self.cost('draft', 0) - self.cost('copy', 0)
            if m and (self.fixed or self.gate.rate(d.conf, m, m) >= copy[1] / (self.cost('copy', copy[0]) + drf)):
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
            self.gate.update(d.conf, m, kept)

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
    2+ run the plain step, whose rows still extend the drafters' context."""

    def __init__(self, eng):
        import dflash2
        import model
        m = eng.model
        head = (lambda h: m._g(h.to(torch.bfloat16), m.lm_head)) if m.K is not None else \
            (lambda h: model.OPS['dense'](h.float(), m.lm_head))
        self.df = dflash2.DFlash2(head, m.embed_w, device=m.dev)
        if m.K is not None:  # the drafter's 8-row bf16 GEMMs at weight bandwidth (torch's picks ran at ~1/3)
            self.df.mm = lambda x, w: m.K.fp8.gemm(x, w)
        # /metrics: qwengine_spec_*_total (drafts: drafter rounds, verified or not; copies: copy-only verifies)
        self.n = dict(rounds=0, drafted=0, kept=0, plain=0, tokens=0, drafts=0, copies=0)
        tr = os.environ.get('QW_SPEC_TRACE')  # debugging: per-step gate decisions of every request, appended
        self.trace = open(tr, 'a', buffering=1) if tr else None
        self.t_plain = None  # EMA wall time of a lone plain step (kernel path): the unit of cost()
        # requests with host work per row (r.on_host: grammar masks) per kind (grammar?, logprobs?, sampled?): EMA wall
        # times of their own plain step, drafter round and per-row host work of a verify (_hcost; kept out of cost())
        self.host = {}
        self.sync = torch.cuda.synchronize if m.dev.type == 'cuda' else (lambda: None)

    def _caps(self, eng):
        """CUDA graphs captured so far (target steps / verifies / commits, drafter rounds)."""
        return len(eng.dec.graphs) + len(self.df.graphs)

    def _fit(self, kind, n, t):
        """Learn cost() from wall times (kernel path only): t of a plain step, a drafter round or a verify of n. The
        caller leaves out steps that captured a graph (a new indexer bucket mid-request: ~100x a step), since one such
        sample would set VER[n] for the process lifetime and the gate would never try width n again."""
        a = 0.1
        if kind == 'plain':
            self.t_plain = t if self.t_plain is None else self.t_plain + a * (t - self.t_plain)
            return
        if self.t_plain is None:
            return
        x = t / self.t_plain
        if kind == 'draft':
            DRF[0] += a * (x - DRF[0])
        else:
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
        if len(reqs) == 1 and reqs[0].sp is not None:
            r = reqs[0]
            seed, pos = r.seed & 0x7FFFFFFFFFFFFFFF, r.seq.pos  # the device sampler's noise at each draft position
            noise = (seed, pos + 1) if r.temperature and r.temperature > 0 else None  # draft row j: gumbel at pos+1+j
            if noise and eng.dec is None:  # torch path rows draw with engine.pos_noise: Exp(1) E, Gumbel rows -log E
                import engine
                n0, V = len(r.ids) + len(r.out), len(eng.model.lm_head)
                noise = lambda k: -torch.stack([engine.pos_noise(r.seed, n0 + i, V, eng.dev)  # noqa: E731
                                                for i in range(k)]).log()
            c0, t0 = self._caps(eng) if eng.dec is not None else 0, time.perf_counter()
            d, _ = r.sp.propose(r.out[-1], left=r.max_tokens - len(r.out), batch=1, noise=noise)
            src = r.sp.last[0] if r.sp.last is not None else None
            self._count(r, drafts=int(src == 'draft'), copies=int(src == 'copy'))
            # (draft() ends synced; a round that also appended many buffered plain rows isn't a drafter round's cost)
            if eng.dec is not None and r.sp.last is not None and r.sp.last[0] == 'draft' and r.sp.flushed <= 8 \
                    and self._caps(eng) == c0:
                t = time.perf_counter() - t0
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
        c0, t0 = self._caps(eng) if eng.dec is not None else 0, time.perf_counter()
        self._plain(eng, reqs, looked)
        if eng.dec is not None and len(reqs) == 1 and self._caps(eng) == c0:  # (the step ends with its host sync)
            if reqs[0].on_host:
                self._hfit(reqs[0], 'plain', time.perf_counter() - t0)
            else:
                self._fit('plain', 0, time.perf_counter() - t0)

    def _verify(self, eng, r, d, g=None, tw=None):
        """g: grammar.walk's (rows, bits) for r's constraint; tw: when the walk started (host rounds' cost)."""
        toks, infos, rows = [r.out[-1]] + d, None, g or (None, None)
        if eng.dec is not None:
            c0, t0 = self._caps(eng), time.perf_counter()
            bits = None
            if r.cons is not None:  # each row's mask in its walked state (DEAD: unmasked, never emitted)
                import engine
                try:
                    bits = [None if st == grammar.DEAD else rows[1][j] if st is None else engine.row_bits(r.cons, st)
                            for j, st in enumerate(rows[0])]
                except Exception as e:
                    return eng._fail_one(r, e)
            _, sampled, taps = eng.dec.verify(r.slot, toks, eng.sampler(r), bits)
            if r.lp is not None:
                infos = [eng.lp_info(r, eng.dec.lps, i) for i in range(len(toks))]
            out = settle(d, sampled)
            # (device penalties count the fed tokens: the committed rows join the slot's counts)
            eng.dec.commit(r.slot, toks, len(out), count=r.pen is not None)
            r.sp.commit(taps, d, out)
            self.sync()  # (one sync per round, so commit's GPU time is measured with it)
            if self._caps(eng) == c0:  # (host-sampled rounds: their own cost model, the shared one stays the device's)
                if r.on_host:
                    self._hfit(r, 'verify', time.perf_counter() - (tw or t0), len(d))
                else:
                    self._fit('verify', len(d), time.perf_counter() - t0)
        else:
            out, infos, taps = self._verify_torch(eng, r, toks, d, rows)
            r.sp.commit(taps, d, out)
        self._count(r, rounds=1, drafted=len(d), kept=len(out) - 1, tokens=len(out))
        eng.accept(r, out, infos)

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
