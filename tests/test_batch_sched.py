"""CPU, no model: server.Scheduler (continuous batching) against a fake step engine. Priority admission order, decode
fairness, time share (+ VIP-aware), chunk size drop while decodes run, VIP waits for a slot (decodes never preempted),
head-of-line blocking, cancellation, NoRoom (waits while others run, gives up alone), solo mode, short-first, no page
leak. FakeEngine is also used by test_sched.py / test_chat.py / test_api.py (HTTP level). Adapted from inkgine.
Run: PATH=$PWD/.venv/bin:$PATH python tests/test_batch_sched.py"""
import os
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import server
from engine import NoRoom, OutOfMemory


class FakeReq:
    def __init__(self, spec, stats, emit, prio, cancel):
        name, chunks, toks, *pg = spec.split(':')
        self.name, self.chunks, self.toks, self.need = name, int(chunks), int(toks), int(pg[0]) if pg else 1
        self.stats, self.emit, self.prio, self.cancel = stats, emit or (lambda *a: None), prio, cancel or threading.Event()
        self.a, self.out, self.slot, self.held, self.done, self.solo = 0, [], None, 0, False, False


class FakeEngine:
    """Prompt 'name:chunks:tokens[:pages]'. A prefill chunk takes chunk_s, a decode step step_s whatever the batch
    size. Names: never (always NoRoom), full* (NoRoom the first time), oom (OutOfMemory in prefill), solo* (solo)."""
    tok, parked, ooms = None, [], 0
    parked_bytes = staticmethod(lambda: 123)

    def __init__(self, slots=4, pages=100, chunk_s=0.05, step_s=0.05, chunk=4096):
        self.slots, self.total, self.free, self.chunk_s, self.step_s, self.chunk = slots, pages, pages, chunk_s, step_s, chunk
        self.log, self.steps, self.kw, self.lock = [], [], [], threading.Lock()
        eng = self

        class pool:  # what /metrics and the NoRoom give-up log read
            nodes = {}
            free_pages = staticmethod(lambda: eng.free)
        self.pool = pool

    def L(self, *e):
        with self.lock:
            self.log.append(e + (time.time(),))

    def has(self, *e):
        return any(x[:len(e)] == e for x in self.log)

    def request(self, messages, stats=None, emit=None, prio=0, cancel=None, **kw):
        self.kw.append(kw)
        return FakeReq(messages[-1]['content'], {} if stats is None else stats, emit, prio, cancel)

    def uncached(self, r):  # (scheduler short-first: prefill tokens left, chunk = eng.chunk tokens)
        return (r.chunks - r.a) * self.chunk

    def can_start(self, r):
        return True  # (start decides; the real engine pre-checks pages)

    def start(self, r):
        self.L('start', r.name)
        if r.name == 'never':
            raise NoRoom('never')
        if r.name.startswith('full') and not self.has('noroom', r.name):
            self.L('noroom', r.name); raise NoRoom(r.name)
        if r.need > self.free:
            self.L('noroom', r.name); raise NoRoom(f'{r.need} pages')
        self.free -= r.need
        r.held, r.solo = r.need, r.name.startswith('solo')

    def prefill_chunk(self, r, n):
        if r.name == 'oom':
            raise OutOfMemory('out of GPU memory (test)')
        if r.a < r.chunks:
            t0 = time.time()
            time.sleep(self.chunk_s)
            r.a += 1
            self.L('chunk', r.name, n, t0)
        if r.a < r.chunks:
            return False
        if not r.out:
            r.stats.update(prompt_tokens=r.chunks, prefill_s=self.chunk_s * r.chunks)
        return True

    def to_decode(self, r, slot):
        r.slot, r.solo = slot, False  # (engine: solo ends with the prefill)
        if not r.out:
            self._tok(r)

    def decode_step(self, reqs):
        assert len({r.slot for r in reqs}) == len(reqs) and all(0 <= r.slot < self.slots for r in reqs), 'slot clash'
        t0 = time.time()
        time.sleep(self.step_s)
        self.steps.append([r.name for r in reqs])
        self.L('step', len(reqs), t0)
        for r in reqs:
            self._tok(r)

    def _tok(self, r):
        r.out.append(len(r.out))
        r.emit('delta', ('content', f'{r.name}{len(r.out) - 1} '))
        if len(r.out) >= r.toks:
            r.done = True
            r.stats.update(completion_tokens=len(r.out), decode_s=self.step_s * len(r.out), finish_reason='stop')

    def preempt_prefill(self, r, park=True):
        self.L('preempted', r.name)  # progress kept (parked): resumes at r.a
        self.finish(r)

    def finish(self, r):
        self.free += r.held
        r.held, r.slot = 0, None


def run(eng, specs, sched=None):
    """specs: [(delay, 'name:chunks:toks[:pages]', prio)] submitted directly to a Scheduler. -> {name: result}"""
    sched = sched or server.Scheduler(eng)
    res = {}

    def one(delay, spec, prio):
        time.sleep(delay)
        name, ev, out = spec.split(':')[0], threading.Event(), []

        def emit(kind, val):
            out.append(val[1] if kind == 'delta' else None)
            if kind != 'delta':
                res[name] = dict(kind=kind, msg=val, text=''.join(x for x in out if x), t=time.time())
                ev.set()
        req = eng.request([{'content': spec}], emit=emit, prio=prio)
        res[name + ':req'] = req
        sched.submit(req)
        ev.wait(60)
    th = [threading.Thread(target=one, args=s) for s in specs]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res


def order(res):
    return sorted((k for k in res if ':' not in k), key=lambda k: res[k]['t'])


def full_text(name, n):
    return ''.join(f'{name}{i} ' for i in range(n))


if __name__ == '__main__':
    # 1. admission order: priority desc, FIFO within a level (a prio-10 blocker no one can preempt holds the 1 slot)
    eng = FakeEngine(slots=1)
    res = run(eng, [(0, 'blocker:1:40', 10), (0.1, 'a:1:1', 0), (0.4, 'b:1:1', 5), (0.7, 'c:1:1', 0), (1.0, 'd:1:1', 5)])
    assert order(res) == ['blocker', 'b', 'd', 'a', 'c'], order(res)
    print('1 admission order (priority, then FIFO):', order(res))

    # 2. fairness: 3 concurrent decodes each get a row every step, finish together; prefills FIFO
    eng = FakeEngine(slots=4, step_s=0.02)
    res = run(eng, [(0, 'x:1:20', 0), (0.01, 'y:1:20', 0), (0.02, 'z:1:20', 0)])
    assert [e[1] for e in eng.log if e[0] == 'start'] == ['x', 'y', 'z']
    assert ['x', 'y', 'z'] in [sorted(s) for s in eng.steps] and max(len(s) for s in eng.steps) == 3
    for n in 'xyz':
        idx = [i for i, s in enumerate(eng.steps) if n in s]
        assert idx == list(range(idx[0], idx[-1] + 1)), (n, idx)  # never skipped once decoding
        assert res[n]['text'] == full_text(n, 20)
    spread = max(res[n]['t'] for n in 'xyz') - min(res[n]['t'] for n in 'xyz')
    assert spread < 0.5, spread
    print(f'2 fairness: 3 rows per step, finish spread {spread:.2f}s')

    # 3. time share while a long prefill and decodes both run, + chunk size drop (QW_MIX_CHUNK) while decodes run
    def share(dec_prio, pf_prio, want):
        eng = FakeEngine(slots=4, chunk_s=0.03, step_s=0.01)
        res = run(eng, [(0, 'dec:1:500', dec_prio), (0.2, 'long:30:1', pf_prio)])
        ch = [e for e in eng.log if e[0] == 'chunk' and e[1] == 'long']  # (chunk, name, n, t0, t_end)
        a, b = ch[0][3], ch[-1][4]  # window: first to last chunk of the long prefill
        tp = sum(e[4] - e[3] for e in ch)
        td = sum(min(e[3], b) - max(e[2], a) for e in eng.log if e[0] == 'step' and e[3] > a and e[2] < b)
        got = td / (td + tp)
        assert abs(got - want) <= 0.1, (dec_prio, pf_prio, got, want)
        assert {e[2] for e in ch} == {2048} and res['dec']['text'] == full_text('dec', 500)
        assert res['long']['t'] < res['dec']['t']
        return got
    s1, s2, s3 = share(0, 0, 0.5), share(10, 0, 0.8), share(0, 10, 0.3)
    eng = FakeEngine(slots=4)
    run(eng, [(0, 'alone:2:1', 0)])
    assert [e[2] for e in eng.log if e[0] == 'chunk'] == [4096, 4096]
    print(f'3 time share decode {s1:.2f} (want 0.5), VIP decode {s2:.2f} (0.8), VIP prefill {s3:.2f} (0.3); '
          f'chunk 2048 with decodes, 4096 alone')

    # 4. VIP with all slots decoding: no decode is paused (every running stream keeps a row every step); VIP jumps
    #    the queue and takes the first free slot ahead of an earlier same-priority waiter
    eng = FakeEngine(slots=3, step_s=0.02)
    res = run(eng, [(0, 'l1:1:30', 0), (0.01, 'l2:1:30', 0), (0.02, 'l3:1:30', 0), (0.3, 'same:1:3', 0),
                    (0.4, 'vip:2:3', 10)])
    assert not eng.has('parked') and not eng.has('preempted'), eng.log
    assert [e[1] for e in eng.log if e[0] == 'start'] == ['l1', 'l2', 'l3', 'vip', 'same'], eng.log
    for n in ('l1', 'l2', 'l3'):
        assert res[n]['text'] == full_text(n, 30), res[n]['text']
        idx = [i for i, s in enumerate(eng.steps) if n in s]
        assert idx == list(range(idx[0], idx[-1] + 1)), (n, 'paused')
    print('4 VIP waited for a slot (no decode paused), then went ahead of the queue:', order(res))

    # 5. head-of-line: a big head blocked on pages; a later small request (same or lower priority) waits behind it
    eng = FakeEngine(slots=4, pages=100, step_s=0.02)
    res = run(eng, [(0, 'r1:1:30:60', 0), (0.1, 'big:1:2:50', 0), (0.15, 'small:1:2:5', 0), (0.2, 'lower:1:2:5', -1)])
    starts = [e[1] for e in eng.log if e[0] == 'start']
    first_ok = [e[1] for e in eng.log if e[0] == 'chunk']
    assert eng.has('noroom', 'big') and first_ok.index('big') < first_ok.index('small') < first_ok.index('lower'), \
        (starts, first_ok)
    assert res['r1']['t'] < res['big']['t']
    print('5 head-of-line: blocked big head not passed by small ones:', first_ok)

    # 6. cancel: a decoding request (slot + pages freed, no park, others go on) and a queued one (never started)
    eng = FakeEngine(slots=1, step_s=0.02)
    sched = server.Scheduler(eng)
    reqs = [eng.request([{'content': s}]) for s in ('c1:1:500:10', 'c2:1:500:10', 'c3:1:2:10')]
    for r in reqs:
        sched.submit(r)
    time.sleep(0.3)
    reqs[1].cancel.set()  # queued
    reqs[0].cancel.set()  # decoding
    t0 = time.time()
    while not reqs[2].done and time.time() - t0 < 5:
        time.sleep(0.02)
    assert reqs[2].done and not reqs[0].done and not eng.has('start', 'c2') and not eng.has('parked')
    time.sleep(0.1)
    assert eng.free == eng.total and sched.running() == 0 and sched.depth() == 0, (eng.free, sched.running())
    print('6 cancel: decoding + queued requests dropped, pages back')

    # 7. NoRoom: waits (beyond QW_NOROOM_S) while something runs, gives up when alone; OOM -> 'oom'
    server.NOROOM_S = 0.5
    eng = FakeEngine(slots=4, pages=100, step_s=0.02)
    res = run(eng, [(0, 'r1:1:60:80', 0), (0.1, 'wait:1:2:50', 0), (0.2, 'never:1:1', -1), (0.2, 'oom:1:1', 0)])
    assert res['wait']['kind'] == 'done' and res['wait']['t'] > res['r1']['t'], res['wait']
    assert res['never']['kind'] == 'error' and 'KV cache full' in res['never']['msg'], res['never']
    assert res['oom']['kind'] == 'oom', res['oom']
    assert eng.free == eng.total
    server.NOROOM_S = 30
    print('7 NoRoom: waited while r1 ran, gave up alone; OOM -> oom')

    # 8. solo: a long cold prompt's prefill runs alone (nothing starts before its last chunk); solo ends there, so the
    #    others are admitted while it decodes (S1: solo no longer blocks admission for the whole reply)
    eng = FakeEngine(slots=4, step_s=0.02)
    res = run(eng, [(0, 'solo1:3:10', 0), (0.05, 'small1:1:2', 0), (0.06, 'small2:1:2', 0)])
    t_last = max(e[-1] for e in eng.log if e[:2] == ('chunk', 'solo1'))
    assert all(e[-1] > t_last for e in eng.log if e[0] == 'start' and e[1] != 'solo1'), eng.log
    assert any('solo1' in s and len(s) > 1 for s in eng.steps), eng.steps
    assert res['solo1']['t'] > max(res['small1']['t'], res['small2']['t'])
    print('8 solo prefill ran alone; the others decoded alongside its reply')

    body = server.metrics().body.decode()
    assert '# TYPE qwengine_warmup_seconds gauge\nqwengine_warmup_seconds 0.0' in body and 'lite' not in body, body
    print('9 /metrics: qwengine_ prefix, warm-up gauge, no lite gauges')

    # 10. short-first (QW_SHORT_FIRST): a short warm turn (uncached suffix <= QW_SHORT_MAX) preempts a same-priority
    #     long cold prefill (parked, resumes where it was); the long one gets >= 1 chunk between such preemptions;
    #     never across priorities, never for a suffix over SHORT_MAX, off with the flag; small suffixes get full
    #     chunks while decodes run
    sp0 = server.M['short_preemptions']
    eng = FakeEngine(slots=4, chunk_s=0.03, step_s=0.01)
    res = run(eng, [(0, 'cold:30:2', 0), (0.2, 'warm:2:3', 0)])
    ch = [e for e in eng.log if e[0] == 'chunk']
    assert res['warm']['t'] < res['cold']['t'] and eng.has('preempted', 'cold'), order(res)
    assert [e[1] for e in ch].index('warm') < max(i for i, e in enumerate(ch) if e[1] == 'cold')
    assert sum(e[1] == 'cold' for e in ch) == 30 and res['cold']['text'] == full_text('cold', 2)
    assert server.M['short_preemptions'] == sp0 + 1, server.M['short_preemptions']
    eng = FakeEngine(slots=4, chunk_s=0.03, step_s=0.01)
    res = run(eng, [(0, 'cold:20:1', 0), (0.15, 'w1:1:1', 0), (0.15, 'w2:1:1', 0), (0.15, 'w3:1:1', 0)])
    ev = [e[1] if e[0] == 'chunk' else 'P' for e in eng.log if e[:2] in (('chunk', 'cold'), ('preempted', 'cold'))]
    assert ev.count('P') == 3 and 'P' not in ''.join(x[0] for x in ev).replace('cP', ''), ev  # a cold chunk before each P
    assert all(res[n]['t'] < res['cold']['t'] for n in ('w1', 'w2', 'w3'))
    for specs in ([(0, 'cold:20:1', 5), (0.15, 'warm:1:1', 0)],   # lower priority: waits
                  [(0, 'cold:20:1', 0), (0.15, 'vip:1:1', 10)],   # higher priority: queued first, never pauses it
                  [(0, 'cold:20:1', 0), (0.15, 'mid:5:1', 0)]):   # 5 chunks = 20480 > SHORT_MAX: FIFO
        eng = FakeEngine(slots=4, chunk_s=0.02, step_s=0.01)
        res = run(eng, specs)
        assert not eng.has('preempted') and order(res)[0] == 'cold', (specs, order(res))
    server.SHORT_FIRST = False
    eng = FakeEngine(slots=4, chunk_s=0.02, step_s=0.01)
    res = run(eng, [(0, 'cold:20:1', 0), (0.15, 'warm:1:1', 0)])
    assert not eng.has('preempted') and order(res) == ['cold', 'warm'], order(res)
    server.SHORT_FIRST = True
    eng = FakeEngine(slots=4, chunk_s=0.03, step_s=0.01)
    run(eng, [(0, 'dec:1:300', 0), (0.2, 'warm:1:1', 0), (0.4, 'long:4:1', 0)])
    assert [e[2] for e in eng.log if e[:2] == ('chunk', 'warm')] == [4096], eng.log
    assert {e[2] for e in eng.log if e[:2] == ('chunk', 'long')} == {2048}
    print('10 short-first: warm turn preempted a long cold prefill (which resumed and finished), >= 1 chunk between '
          'preemptions, not across priorities / over SHORT_MAX / with the flag off; small suffix gets full chunks')

    # 11. a slow decode step (a graph captured mid-serving) is counted and logged with the keys it captured
    import contextlib, io
    eng = FakeEngine(slots=4, step_s=0.01)
    eng.dec, eng.spec = SimpleNamespace(graphs={(1, 512): 0}), SimpleNamespace(df=SimpleNamespace(graphs={}))
    step, n0, server.SLOW_S = eng.decode_step, server.M['slow_steps'], 0.1

    def slow(reqs):
        if len(eng.steps) == 2:
            time.sleep(0.15)
            eng.spec.df.graphs[('b', 2, False, False)] = 0
        step(reqs)
    eng.decode_step, buf = slow, io.StringIO()
    with contextlib.redirect_stdout(buf):
        run(eng, [(0, 'p:1:6', 0), (0, 'q:1:6', 0)])
    server.SLOW_S = 0.25
    assert server.M['slow_steps'] == n0 + 1 and "drafter [('b', 2, False, False)]" in buf.getvalue() \
        and 'decoder []' in buf.getvalue(), buf.getvalue()
    print('11 slow decode step logged with the graphs it captured')
    print('ALL OK')
