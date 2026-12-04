"""CPU, real weights, a 4-layer model (torch path): server.Scheduler over the real Engine with several sequences in one
paged pool. Greedy outputs are compared with each request run alone (same chunk boundaries: the scheduler's chunk is
the engine's QW_CHUNK here, with or without decodes running).
1. Batch: 3 requests at once decode together (steps with 3 rows), prefill chunks interleaved with decode steps, each
   output == alone.
2. NoRoom: the pool is cut to room for about 2 of them: the others wait in line (requeued, never failed), all finish
   with the same outputs, every page comes back.
3. Short-first preemption: a short request arrives while a long same-priority prompt prefills: the long one is parked
   between chunks, the short one runs, the long one resumes at its position (no position prefilled twice); both ==
   alone.
(Priority order / VIP never pausing running work / time share: the fake-engine suites test_sched.py and
test_batch_sched.py.)
Run: QW_MODEL=... QWEN_EDIT=... PATH=$PWD/.venv/bin:$PATH python tests/test_engine_sched.py   (~5 min, ~4 GB RAM)"""
import os
import sys
import threading
import time

os.environ.setdefault('QW_CHUNK', '96')
os.environ.setdefault('QW_MIX_CHUNK', '96')
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import engine  # noqa: E402
import server  # noqa: E402
from kvpool import PAGE  # noqa: E402

torch.set_num_threads(int(os.environ.get('QW_THREADS', 4)))
N = 4
LOG = []  # ('chunk', request, position) / ('step', rows)


def text(i, n):
    words = open(os.path.join(ROOT, 'LICENSE')).read().split()
    return ' '.join(words[i:i + n])


def msgs(i, n):
    return [{'role': 'user', 'content': f'Request {i}. Read: {text(37 * i, n)}'}]


def alone(eng, m, n=N):
    _, r = eng.generate(m, max_tokens=n, temperature=0, effort='off')
    return r.out


def run(sched, eng, specs, n=N):
    """specs: [(delay, messages)] submitted from threads -> [Request] once all are done (each checked ok)."""
    reqs, evs = [None] * len(specs), [threading.Event() for _ in specs]

    def one(i, delay, m):
        time.sleep(delay)
        res = {}

        def emit(kind, v):
            if kind != 'delta':
                res['kind'] = kind
                evs[i].set()
        reqs[i] = r = eng.request(m, max_tokens=n, temperature=0, effort='off', emit=emit)
        r.res = res
        sched.submit(r)
    for i, (d, m) in enumerate(specs):
        threading.Thread(target=one, args=(i, d, m)).start()
    for e in evs:
        assert e.wait(900), 'timeout'
    assert all(r.res['kind'] == 'done' for r in reqs), [r.res for r in reqs]
    return reqs


def main():
    eng = engine.Engine('cpu', max_ctx=16384, cache_dir=None, layers=4)
    eng.park_auto = 0  # every run prefills from 0 (alone and batched take the same path)
    chunk, step = eng.prefill_chunk, eng.decode_step
    eng.prefill_chunk = lambda r, n=None: (LOG.append(('chunk', r, r.a)), chunk(r, n))[1]
    eng.decode_step = lambda reqs: (LOG.append(('step', len(reqs))), step(reqs))[1]
    sched = server.Scheduler(eng)
    pages0 = eng.pool.free_pages()

    # 1. batch == alone
    ms = [msgs(i, 40 + 30 * i) for i in range(3)]  # 1-2 chunks each, 16 tokens: the decodes overlap
    want = [alone(eng, m, 16) for m in ms]
    LOG.clear()
    reqs = run(sched, eng, [(0.05 * i, m) for i, m in enumerate(ms)], 16)
    rows = [e[1] for e in LOG if e[0] == 'step']
    kinds = ''.join('c' if e[0] == 'chunk' else 's' for e in LOG)
    assert [r.out for r in reqs] == want, ([r.out for r in reqs], want)
    assert max(rows) == 3 and 'scs' in kinds, (rows, kinds)
    print(f'1 batch of 3 == each alone {want}; decode rows per step {rows}; chunks between steps: {kinds}', flush=True)

    # 2. NoRoom: room for ~2 of the 3; the third waits, nothing fails, pages all back
    hog = eng.pool.new_table()
    room = sum(-(-r.need // PAGE) for r in reqs) - 1  # (the biggest fits alone)
    assert eng.pool.reserve(hog, (eng.pool.free_pages() - room) * PAGE)
    noroom = []
    can = eng.can_start
    eng.can_start = lambda r: (noroom.append(r) if not can(r) else None, can(r))[1]
    reqs = run(sched, eng, [(0.0, m) for m in ms], 16)
    eng.can_start = can
    assert [r.out for r in reqs] == want and noroom, len(noroom)
    eng.pool.release(hog)
    time.sleep(0.2)
    assert eng.pool.free_pages() == pages0, (eng.pool.free_pages(), pages0)
    print(f'2 NoRoom: pool cut to {room} pages, {len(noroom)} admission attempts waited; same outputs, all pages back',
          flush=True)

    # 3. short-first: the long prefill is parked and resumes where it was
    long_m, short_m = msgs(5, 700), msgs(6, 20)
    want_l, want_s = alone(eng, long_m), alone(eng, short_m)
    p0 = server.M['preemptions']
    LOG.clear()
    r_l, r_s = run(sched, eng, [(0, long_m), (2.0, short_m)])
    assert server.M['preemptions'] == p0 + 1 and r_l.out == want_l and r_s.out == want_s, (r_l.out, want_l, r_s.out)
    lp = [e[2] for e in LOG if e[0] == 'chunk' and e[1] is r_l]
    assert lp == list(range(0, len(r_l.ids), 96)), lp  # resumed at its position: every chunk once, in order
    print(f'3 short-first: long prompt ({len(r_l.ids)} tokens) parked at a chunk boundary, short one served, long one '
          f'resumed (no chunk redone); both == alone', flush=True)
    assert eng.pool.free_pages() == pages0
    print('ALL OK')


if __name__ == '__main__':
    main()
