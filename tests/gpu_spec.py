"""Speculative decoding against a running qwengine server (HTTP; real users may share it, so the load stays small: one
request at a time except step 3). Stops at the first failure (exit 1).
1. Per prompt (code, prose, a tool call): greedy with `spec: false`, then with speculation on: identical output
   (content, reasoning, tool calls, completion tokens); decode tok/s of both and the acceptance from `timings`.
2. Seeded sampling (T 0.8): spec off == on.
   Prose (mostly plain steps once the gate turns the drafter off) must stay within 3% of spec off.
3. Two requests at once: both complete, and both show plain steps (speculation only runs for a request decoding
   alone); with QW_MAX_BATCH=1 they run one after the other, which is reported as such.
4. /metrics: the spec counters and VRAM.
Concurrent traffic from other clients makes steps plain too, so tok/s is noisy; exactness doesn't depend on it.
Run: QW_URL=http://127.0.0.1:30000 python tests/gpu_spec.py   (~3-5 min)"""
import json
import os
import sys
import threading
import time
import urllib.request

URL = os.environ.get('QW_URL', 'http://127.0.0.1:30000').rstrip('/')
MODEL = os.environ.get('QW_SERVED', 'qwen4-35b-a3b')
TOOLS = [{'type': 'function', 'function': {
    'name': 'edit_file', 'description': 'Replace text in a file.',
    'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'old': {'type': 'string'},
                                                    'new': {'type': 'string'}}, 'required': ['path', 'old', 'new']}}}]
CODE = '''def parse(s):
    out = []
    for line in s.splitlines():
        k, v = line.split('=', 1)
        out.append((k.strip(), v.strip()))
    return out
'''
PROMPTS = {
    'code': dict(messages=[{'role': 'user', 'content': 'Write a Python function that merges overlapping intervals, '
                                                      'with a docstring and three doctests.'}],
                 reasoning_effort='none', max_tokens=320),
    'prose': dict(messages=[{'role': 'user', 'content': 'Write a short paragraph about why the sea is salty.'}],
                  reasoning_effort='none', max_tokens=200),
    'tool': dict(messages=[{'role': 'user', 'content': f'In util.py, rename parse to parse_pairs:\n```\n{CODE}```'}],
                 tools=TOOLS, reasoning_effort='low', max_tokens=400),
}


def fail(msg):
    print('FAILED: ' + msg, flush=True)
    sys.exit(1)


def post(body):
    req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(dict(model=MODEL, timings=True, **body))
                                 .encode(), {'Content-Type': 'application/json'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.load(r)
    except Exception as e:
        fail(f'request failed: {e}')
    out['wall'] = time.time() - t0
    return out


def view(out):
    msg, u = out['choices'][0]['message'], out['usage']
    calls = [(c['function']['name'], c['function']['arguments']) for c in msg.get('tool_calls') or []]
    return msg.get('content'), msg.get('reasoning_content'), calls, u['completion_tokens']


def speed(out):
    t = (out.get('timings') or [{}])[0]
    n = out['usage']['completion_tokens']
    tps = n / t['decode_s'] if t.get('decode_s') else float('nan')
    steps = t.get('spec_rounds', 0) + t.get('spec_plain', 0)
    return tps, t, n / steps if steps else float('nan')


def metrics():
    with urllib.request.urlopen(URL + '/metrics', timeout=30) as r:
        return {ln.split()[0]: float(ln.split()[1]) for ln in r.read().decode().splitlines()
                if ln and not ln.startswith('#')}


def main():
    m0, rounds = metrics(), 0
    print(f'server {URL}: running {m0.get("qwengine_running", 0):.0f}, queue {m0.get("qwengine_queue_depth", 0):.0f}')
    if 'qwengine_spec_rounds_total' not in m0:
        fail('the server has no speculative decoder (QW_SPEC=0 or no drafter weights)')
    for name, body in PROMPTS.items():
        off, on = post(dict(body, temperature=0, spec=False)), post(dict(body, temperature=0))
        if view(off) != view(on):
            fail(f'{name}: greedy output differs with speculation:\n off {view(off)}\n on  {view(on)}')
        (t0, _, _), (t1, tm, per) = speed(off), speed(on)
        rounds += tm.get('spec_rounds', 0)
        kept = tm.get('spec_kept', 0) / max(tm.get('spec_drafted', 0), 1)
        print(f'1 {name}: identical ({view(on)[3]} tokens); decode {t0:.0f} -> {t1:.0f} tok/s ({t1 / t0:.2f}x); '
              f'{per:.2f} tokens/step; verify rounds {tm.get("spec_rounds", 0)}, plain steps {tm.get("spec_plain", 0)}, '
              f'drafts kept {kept:.0%}', flush=True)
        if name == 'prose' and t1 < 0.97 * t0:  # mostly plain steps: speculation must cost them (almost) nothing
            fail(f'prose with speculation on decodes at {t1:.0f} tok/s, more than 3% under spec off ({t0:.0f})')
    if not rounds:
        fail('no verify round ran in step 1 (busy server: every step batched?)')
    body = dict(PROMPTS['prose'], temperature=0.8, top_p=0.95, seed=1234)
    off, on = post(dict(body, spec=False)), post(body)
    if view(off) != view(on):
        fail(f'seeded sampling differs with speculation:\n off {view(off)}\n on  {view(on)}')
    print(f'2 seeded sampling (T 0.8): identical ({view(on)[3]} tokens), {speed(on)[2]:.2f} tokens/step', flush=True)

    res = [None, None]

    def go(i):
        res[i] = post(dict(PROMPTS['code'], temperature=0, max_tokens=256))
    th = [threading.Thread(target=go, args=(i,)) for i in range(2)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    tms = [speed(r)[1] for r in res]
    detail = ', '.join(f'{t.get("spec_plain", 0)} plain / {t.get("spec_rounds", 0)} verify' for t in tms)
    if all(t.get('spec_rounds', 0) and t.get('spec_plain', 0) <= 1 for t in tms):
        # with QW_MAX_BATCH=1 the server runs them one after the other, so each speculates alone
        print(f'3 two at once: both done, decoded one after the other (QW_MAX_BATCH=1?): {detail}', flush=True)
    elif any(t.get('spec_plain', 0) == 0 for t in tms):
        fail(f'2 concurrent requests but a request never ran a plain step: {detail}')
    else:
        print(f'3 two at once: both done, batched steps ran plain: {detail}', flush=True)

    m1 = metrics()
    d = {k[len('qwengine_spec_'):-len('_total')]: m1[k] - m0.get(k, 0) for k in m1 if k.startswith('qwengine_spec_')}
    print(f'4 /metrics spec counters during this run (all clients): {d}; '
          f'VRAM allocated {m1.get("qwengine_vram_allocated_bytes", 0) / 2 ** 30:.2f} GiB; learned costs: plain step '
          f'{m1.get("qwengine_last_spec_plain_ms", 0):.2f} ms, drafter {m1.get("qwengine_last_spec_cost_draft", 0):.2f}, '
          f'verify fit {m1.get("qwengine_last_spec_cost_fit", 0):.2f} (in plain steps)', flush=True)
    print('GPU SPEC PASSED')


if __name__ == '__main__':
    main()
