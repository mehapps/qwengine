"""GPU window B (ARCHITECTURE §13 row B): phase 3 on the 5090, in order, stopping at the first failure with a clear
message (exit 1). It restores nothing: the caller stops prod before and brings it back after.
  1. priority while busy (HTTP): a 60k cold prompt prefills (priority 0), a 20k request waits (priority 0, over
     QW_SHORT_MAX: no short-first), then a short VIP (priority 10) arrives. Pass: the 60k prefill is never paused or
     restarted (no preemption, every chunk once), the VIP finishes before the 20k waiter, all 200.
  2. prefix restore at ~60k and ~255k (engine steps, an agent-style chat: turn 1 cold, turn 2 = turn 1 + reply + ~2k
     new tokens): turn 2 restored from the GPU park, then (parked states pushed to disk, every tree page evicted to
     disk) turn 3 restored from disk. Each warm turn is compared with a cold run of the same prompt over the same chunk
     boundaries: same 16 greedy tokens (fail otherwise). Reports cold prefill s vs warm TTFT (GPU / disk; §9: +2k on
     130k <= 0.4 s, disk at 512k <= 1.5 s) and fails if a restore is not faster than the cold prefill. (The disk reads
     come from the OS page cache when the files are that fresh: the cold-SSD case is gate D's colddisk.)
  3. 4 concurrent requests (HTTP, 256 tokens each, thinking off): aggregate tok/s (§9 target >= 550), one with
     json_schema (valid JSON), one with a stop string (finish 'stop', text cut before it), greedy rows vs the same
     request alone (reported: kernels may round differently per batch size).
  4. the queue gate: a ~178k prompt, then 6 x ~20k queued at once (all distinct), 0 errors, min free VRAM >= 1 GiB;
     reports the wall time and per-request TTFT.
Estimated duration (at the §9 targets: prefill 8k tok/s, decode >= 230 tok/s): load + warm-up ~3 min, step 1 ~0.5,
step 2 ~3.5 (60k: 2 cold + 2 warm turns; 255k: the same, ~70 s of cold prefill), step 3 ~0.5, step 4 ~1: ~9 min; at
half the target speeds ~15 min. Well under the 60 min budget.
Env: QW_MODEL, QWEN_EDIT (as prod), QW_CACHE_DIR (its weights-id memo is reused; the window's own cache is a fresh
subdirectory, deleted at the end: a cache left by an earlier window, made by older kernels, would turn step 2's cold
turn into a restore, as on 12-04 15:01).
Steps: QW_B_STEPS=1,2,3,4 (default). QW_B_RESTORE: step 2's lengths (default 61440,261120).
Run: PATH=$PWD/.venv/bin:$PATH python tests/gpu_window_b.py"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import chat  # noqa: E402
import engine  # noqa: E402
from gpu_window_a import FreeWatch, filler  # noqa: E402

STEPS = {int(x) for x in os.environ.get('QW_B_STEPS', '1,2,3,4').split(',')}
GiB = 1 << 30
CUTS = []  # (pos, n) of the Model.forward calls of the current run (step 2)


def fail(msg):
    print(f'\nWINDOW B FAILED: {msg}', flush=True)
    sys.exit(1)


def text(tok, n, seed):
    return tok.decode(filler(tok, n, seed))


def post_all(client, bodies, delays=None):
    """POST /v1/chat/completions bodies from threads (delays: seconds before each) -> [(status, json, t_done)]."""
    out = [None] * len(bodies)

    def one(i):
        time.sleep((delays or [0] * len(bodies))[i])
        r = client.post('/v1/chat/completions', json=bodies[i])
        out[i] = (r.status_code, r.json() if r.headers.get('content-type', '').startswith('application/json') else
                  r.text, time.time())
    th = [threading.Thread(target=one, args=(i,)) for i in range(len(bodies))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for i, (st, body, _) in enumerate(out):
        if st != 200:
            fail(f'request {i}: HTTP {st}: {str(body)[:300]}')
    return out


def step1(eng, client):
    import server
    tok, chunks = eng.tok, []
    pc = eng.prefill_chunk
    eng.prefill_chunk = lambda r, n=None: (chunks.append((id(r), r.a)), pc(r, n))[1]
    p0 = server.M['preemptions']
    body = lambda n, s, **k: dict(messages=[{'role': 'user', 'content': text(tok, n, s) + '\nSummarize in one line.'}],  # noqa
                                  max_tokens=8, temperature=0, reasoning_effort='none', **k)
    try:
        res = post_all(client, [body(61440, 100), body(20480, 101), body(200, 102, priority=10)], [0, 1.0, 2.0])
    finally:
        eng.prefill_chunk = pc
    first = chunks[0][0]
    pos = [a for r, a in chunks if r == first]
    order = sorted(range(3), key=lambda i: res[i][2])
    if server.M['preemptions'] != p0 or pos != sorted(set(pos)):
        fail(f'priority: the running prefill was paused or redone (preemptions +{server.M["preemptions"] - p0}, '
             f'chunk starts {pos[:8]}...)')
    if order.index(2) > order.index(1):
        fail(f'priority: the VIP finished after the earlier normal waiter (finish order {order})')
    print(f'1 priority while busy: 60k prefill ran {len(pos)} chunks unpaused; VIP done '
          f'{res[1][2] - res[2][2]:.1f} s before the 20k waiter', flush=True)


def run(eng, msgs, n=16):
    """Engine steps, greedy -> (tokens, cached tokens, TTFT s, chunk cuts). Prints the TTFT split (synced): start
    (restore + pages), each prefill chunk, to_decode, plus parked states pushed out and free VRAM before."""
    CUTS.clear()
    r = eng.request(msgs, max_tokens=n, temperature=0, effort='off')
    torch.cuda.synchronize()
    free, parked = eng.mem_free(), len(eng.parked)
    t0 = time.time()
    eng.start(r)
    torch.cuda.synchronize()
    ts = [time.time()]
    while not eng.prefill_chunk(r):
        torch.cuda.synchronize()
        ts.append(time.time())
    torch.cuda.synchronize()
    ts.append(time.time())
    eng.to_decode(r, 0)
    ttft = time.time() - t0
    ch = [b - a for a, b in zip(ts, ts[1:])]
    print(f'  split: start {ts[0] - t0:.3f} s, {len(ch)} chunks {" ".join(f"{c:.3f}" for c in ch[:6])}'
          f'{" ..." if len(ch) > 6 else ""}, to_decode {time.time() - ts[-1]:.3f} s; free {free / GiB:.2f} GiB, '
          f'parked {parked} -> {len(eng.parked)}', flush=True)
    while not r.done:
        eng.decode_step([r])
    eng.finish(r)
    return r.out, r.stats['cached_tokens'], ttft, list(CUTS)


def reference(eng, msgs, cuts, n=16):
    """Cold run of msgs over the chunk cuts (no restore, no park) -> greedy tokens."""
    r = eng.request(msgs, max_tokens=n, temperature=0, effort='off')
    tbl = eng.pool.new_table()
    if not eng.pool.reserve(tbl, r.need):
        eng.free_vram()
        eng.pool._evict(len(eng.pool.evict))
        assert eng.pool.reserve(tbl, r.need), 'no pages for the reference run'
    r.tbl, r.seq = tbl, eng._seq(tbl.t)
    if [a for a, _ in cuts] != [sum(k for _, k in cuts[:i]) for i in range(len(cuts))] or \
            sum(k for _, k in cuts) != len(r.ids):
        fail(f'reference: the chunk cuts do not cover the prompt from 0 ({cuts[:2]}..., {len(r.ids)} tokens)')
    for a, k in cuts:
        r.logits = eng.model.forward(r.seq, r.ids[a:a + k], r.pos3[:, a:a + k])
    eng.to_decode(r, 0)
    while not r.done:
        eng.decode_step([r])
    eng.finish(r)
    return r.out


def reply(tok, out):
    return tok.decode([t for t in out if t not in chat.EOS])


def step2(eng):
    tok = eng.tok
    fwd = eng.model.forward
    eng.model.forward = lambda s, ids, *a, **k: (CUTS.append((s.pos, len(ids))), fwd(s, ids, *a, **k))[1]
    try:
        for L in (int(x) for x in os.environ.get('QW_B_RESTORE', '61440,261120').split(',')):
            seed = L % 997
            t1 = [{'role': 'user', 'content': text(tok, L - 2048, seed) + '\nWhat is the most common word above?'},
                  {'role': 'assistant', 'content': 'Probably "river".'},
                  {'role': 'user', 'content': text(tok, 1024, seed + 1) + '\nAnd here?'}]
            o1, c1, cold, k1 = run(eng, t1)
            if c1:
                fail(f'restore {L}: turn 1 was not cold ({c1} tokens restored): a stale cache?')
            t2 = t1 + [{'role': 'assistant', 'content': reply(tok, o1)},
                       {'role': 'user', 'content': text(tok, 2048, seed + 2) + '\nCount the sentences above.'}]
            o2, c2, warm, k2 = run(eng, t2)
            if c2 == 0:
                fail(f'restore {L}: turn 2 was not restored from the GPU park')
            eng.free_vram()                               # parked states -> disk
            eng.pool._evict(len(eng.pool.evict))          # every tree page -> disk
            eng.pool.flush()
            t3 = t2 + [{'role': 'assistant', 'content': reply(tok, o2)},
                       {'role': 'user', 'content': text(tok, 2048, seed + 3) + '\nOne word: done?'}]
            o3, c3, disk, k3 = run(eng, t3)
            if c3 <= c2:
                fail(f'restore {L}: turn 3 restored {c3} tokens from disk (turn 2 restored {c2})')
            for name, msgs, cuts, got in (('GPU', t2, k1 + k2, o2), ('disk', t3, k1 + k2 + k3, o3)):
                want = reference(eng, msgs, cuts)
                if want != got:
                    fail(f'restore {L} from {name}: greedy tokens differ from the cold run over the same chunks: '
                         f'{got} vs {want}')
            print(f'2 restore {len(eng.request(t1, max_tokens=0).ids)} tokens: cold prefill {cold:.2f} s; turn 2 '
                  f'(+{sum(n for _, n in k2)} tokens) from the GPU park TTFT {warm:.3f} s; turn 3 from disk '
                  f'({c3} tokens restored) TTFT {disk:.3f} s; both == cold over the same chunks', flush=True)
            if not max(warm, disk) < cold:
                fail(f'restore {L}: a restore ({warm:.2f} / {disk:.2f} s) was not faster than the cold prefill '
                     f'({cold:.2f} s)')
    finally:
        eng.model.forward = fwd


def step3(eng, client):
    tok = eng.tok
    schema = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'population': {'type': 'integer'}},
              'required': ['city', 'population'], 'additionalProperties': False}
    base = dict(max_tokens=256, temperature=0, reasoning_effort='none')
    bodies = [dict(base, messages=[{'role': 'user', 'content': 'Write a long story about a lighthouse keeper.'}]),
              dict(base, messages=[{'role': 'user', 'content': 'Give a city and its population as JSON.'}],
                   response_format={'type': 'json_schema', 'json_schema': {'name': 'c', 'schema': schema}}),
              dict(base, messages=[{'role': 'user', 'content': 'Count from 1 to 100, separated by spaces.'}],
                   stop=[' 17']),
              dict(base, messages=[{'role': 'user', 'content': text(tok, 3000, 7) + '\nContinue this text.'}])]
    alone = [post_all(client, [b])[0][1]['choices'][0]['message']['content'] for b in bodies]
    t0 = time.time()
    res = post_all(client, bodies)
    dt = time.time() - t0
    n = sum(r[1]['usage']['completion_tokens'] for r in res)
    texts = [r[1]['choices'][0]['message']['content'] for r in res]
    try:
        obj = json.loads(texts[1])
        assert isinstance(obj['population'], int)
    except Exception as e:
        fail(f'4 concurrent: json_schema reply invalid ({e}): {texts[1][:300]!r}')
    if res[2][1]['choices'][0]['finish_reason'] != 'stop' or ' 17' in texts[2]:
        fail(f'4 concurrent: stop string not applied: {texts[2][-80:]!r}')
    same = sum(a == b for a, b in zip(alone, texts))
    print(f'3 4 concurrent: {n} tokens in {dt:.1f} s = {n / dt:.0f} tok/s aggregate (target >= 550); json ok {obj}, '
          f'stop ok; greedy == alone for {same}/4', flush=True)


def step4(eng, client):
    tok, watch = eng.tok, FreeWatch()
    body = lambda n, s: dict(messages=[{'role': 'user', 'content': text(tok, n, s) + '\nOne-line summary.'}],  # noqa
                             max_tokens=64, temperature=0, reasoning_effort='none', timings=True)
    t0 = time.time()
    res = post_all(client, [body(178000, 200)] + [body(20000, 201 + i) for i in range(6)], [0] + [1.0] * 6)
    watch.stop = True
    ttft = [r[1].get('timings', [{}])[0].get('ttft_s', float('nan')) for r in res]
    if watch.min < GiB:
        fail(f'queue: free VRAM went down to {watch.min / GiB:.2f} GiB (< 1 GiB)')
    print(f'4 queue: 178k + 6 x 20k, 0 errors in {time.time() - t0:.0f} s; TTFT {", ".join(f"{t:.1f}" for t in ttft)} '
          f's; min free VRAM {watch.min / GiB:.2f} GiB', flush=True)


def main():
    t0 = time.time()
    import kvpool
    base = os.environ.get('QW_CACHE_DIR', kvpool.CACHE_DIR)
    wid = kvpool.weights_id(engine.MODEL_DIR, base)  # (memoized in base; creates it)
    cache = tempfile.mkdtemp(prefix='window-b-', dir=base)
    try:
        _main(t0, engine.Engine('cuda', cache_dir=cache, wid=wid))
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def _main(t0, eng):
    print(f'engine up in {time.time() - t0:.0f} s, max_ctx {eng.max_ctx}, slots {eng.slots}, cache {eng.pool.dir}, '
          f'free VRAM {torch.cuda.mem_get_info()[0] / GiB:.2f} GiB', flush=True)
    print(f'warm-up {eng.warmup():.0f} s', flush=True)
    import server
    from fastapi.testclient import TestClient
    server.eng, server.sched = eng, server.Scheduler(eng)
    client = TestClient(server.app)
    for i, fn in ((1, lambda: step1(eng, client)), (2, lambda: step2(eng)), (3, lambda: step3(eng, client)),
                  (4, lambda: step4(eng, client))):
        if i in STEPS:
            try:
                fn()
            except SystemExit:
                raise
            except Exception as e:
                import traceback
                traceback.print_exc()
                fail(f'step {i} raised {type(e).__name__}: {e}')
    print(f'parked {len(eng.parked)} ({eng.parked_bytes() / GiB:.2f} GiB), ooms {eng.ooms}, peak allocated '
          f'{torch.cuda.max_memory_allocated() / GiB:.2f} GiB')
    print(f'WINDOW B PASSED in {(time.time() - t0) / 60:.0f} min')


if __name__ == '__main__':
    main()
