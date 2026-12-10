"""Speculative decoding against a running qwengine server (HTTP; real users may share it, so the load stays small: one
request at a time except step 3). Stops at the first failure (exit 1).
1. Per prompt (code, prose, a tool call): greedy with `spec: false`, then with speculation on: identical output
   (content, reasoning, tool calls, completion tokens); decode tok/s of both and the acceptance from `timings`.
2. Seeded sampling (T 0.8): spec off == on.
   Prose (mostly plain steps once the gate turns the drafter off) must stay within 3% of spec off.
3. 2, 3 and 4 requests at once (batched speculation, partners rotating over a mix: code, a `spec: false` request
   riding along, json_schema, seeded + presence + logprobs, min_tokens): each output == the same group run at once
   with `spec: false` (plain batched steps), and batched verify rounds ran at every B (/metrics brounds). A difference
   from the request run alone is reported, not failed (concurrent vs alone wording is not speculation's).
4. Requests sampled on the host or with sampler state (speculating since the per-row state work): json_schema greedy +
   seeded T 0.8, a forced tool call, presence_penalty 1.5 + seeded sampling, logprobs (top 3): spec off == on
   (logprob entries included), with tok/s and acceptance; none more than 3% slower than spec off, and at least one of
   them must run verify rounds.
5. /metrics: the spec counters and VRAM.
Concurrent traffic from other clients makes steps plain too, so tok/s is noisy; exactness doesn't depend on it.
Run: QW_URL=http://127.0.0.1:30000 python tests/gpu_spec.py   (~5-8 min)"""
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
SCHEMA = {'type': 'object', 'properties': {
    'name': {'type': 'string'}, 'language': {'type': 'string'}, 'year': {'type': 'integer'},
    'features': {'type': 'array', 'items': {'type': 'string'}}}, 'required': ['name', 'language', 'year', 'features'],
    'additionalProperties': False}
JSON = dict(messages=[{'role': 'user', 'content': 'Describe the Rust programming language as JSON: name, language '
                                                  'family, first release year, and eight key features.'}],
            reasoning_effort='none', max_tokens=300,
            response_format={'type': 'json_schema', 'json_schema': {'name': 'lang', 'schema': SCHEMA, 'strict': True}})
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
    ch, u = out['choices'][0], out['usage']
    msg = ch['message']
    calls = [(c['function']['name'], c['function']['arguments']) for c in msg.get('tool_calls') or []]
    return msg.get('content'), msg.get('reasoning_content'), calls, u['completion_tokens'], ch.get('logprobs')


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


MIX = [('code', dict(PROMPTS['code'], temperature=0, max_tokens=256)),
       ('nospec', dict(PROMPTS['prose'], temperature=0, spec=False)),  # rides along (m = 0) beside speculating ones
       ('json', dict(JSON, temperature=0)),
       ('seeded+pen+lp', dict(PROMPTS['tool'], temperature=0.7, top_p=0.95, seed=11, presence_penalty=1.0,
                              logprobs=True, top_logprobs=3, reasoning_effort='none', max_tokens=256)),
       ('min_tokens', dict(PROMPTS['code'], temperature=0, max_tokens=200, min_tokens=150,
                           messages=[{'role': 'user', 'content': 'Write a Python function that reverses a linked list.'}]))]


def together(bodies):
    res = [None] * len(bodies)
    th = [threading.Thread(target=lambda i=i, b=b: res.__setitem__(i, post(b))) for i, b in enumerate(bodies)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res


def step3():
    alone = {name: view(post(dict(body, spec=False))) for name, body in MIX}  # (also parks every prompt)
    for B in (2, 3, 4):
        b0 = metrics().get('qwengine_spec_brounds_total', 0)
        for off in range(len(MIX)):  # rotate partners so every request meets several
            grp = [MIX[(off + i) % len(MIX)] for i in range(B)]
            ref = together([dict(b, spec=False) for _, b in grp])
            res = together([b for _, b in grp])
            for (name, _), r, o in zip(grp, ref, res):
                if view(o) != view(r):
                    fail(f'{B} at once: {name} differs from the same group with spec off:\n off {view(r)[:4]}\n '
                         f'on  {view(o)[:4]}')
                if view(o) != alone[name]:
                    print(f'  note: {B} at once: {name} differs from itself alone (spec off both)', flush=True)
            tms = [speed(o)[1] for o in res]
            print(f'3 B={B} {[n for n, _ in grp]}: identical; verify rounds {[t.get("spec_rounds", 0) for t in tms]}, '
                  f'plain {[t.get("spec_plain", 0) for t in tms]}', flush=True)
        br = metrics().get('qwengine_spec_brounds_total', 0) - b0
        if not br:
            fail(f'no batched verify round ran with {B} requests at once (QW_BSPEC=0? or they never overlapped)')
        print(f'3 B={B}: {br:.0f} batched rounds (all clients)', flush=True)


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

    step3()

    host = {'json_schema greedy': dict(JSON, temperature=0),
            'json_schema seeded T0.8': dict(JSON, temperature=0.8, top_p=0.95, seed=7),
            'forced tool call': dict(PROMPTS['tool'], temperature=0, reasoning_effort='none',
                                     tool_choice={'type': 'function', 'function': {'name': 'edit_file'}}),
            'presence 1.5 seeded T0.7': dict(PROMPTS['code'], temperature=0.7, top_p=0.95, seed=3,
                                             presence_penalty=1.5),
            'logprobs (top 3)': dict(PROMPTS['code'], temperature=0, max_tokens=200, logprobs=True, top_logprobs=3)}
    rounds = 0
    for name, body in host.items():
        off, on = post(dict(body, spec=False)), post(body)
        if view(off) != view(on):
            fail(f'{name}: output differs with speculation:\n off {view(off)[:4]}\n on  {view(on)[:4]}')
        if name.startswith('json'):
            json.loads(view(on)[0])
        if name.startswith('forced') and not view(on)[2]:
            fail(f'forced tool call: no call: {view(on)[:3]}')
        if name.startswith('logprobs') and not (view(on)[4] or {}).get('content'):
            fail('logprobs: no logprob entries')
        (t0, _, _), (t1, tm, per) = speed(off), speed(on)
        rounds += tm.get('spec_rounds', 0)
        kept = tm.get('spec_kept', 0) / max(tm.get('spec_drafted', 0), 1)
        print(f'4 {name}: identical ({view(on)[3]} tokens); decode {t0:.0f} -> {t1:.0f} tok/s ({t1 / t0:.2f}x); '
              f'{per:.2f} tokens/step; verify rounds {tm.get("spec_rounds", 0)}, plain steps {tm.get("spec_plain", 0)}, '
              f'drafts kept {kept:.0%}', flush=True)
        if t1 < 0.97 * t0:  # the host cost model must stop rounds that lose (as prose's gate does)
            fail(f'{name} with speculation on decodes at {t1:.0f} tok/s, more than 3% under spec off ({t0:.0f})')
    if not rounds:
        fail('no verify round ran in step 4: the host-sampled requests still never speculate')

    m1 = metrics()
    d = {k[len('qwengine_spec_'):-len('_total')]: m1[k] - m0.get(k, 0) for k in m1 if k.startswith('qwengine_spec_')}
    print(f'5 /metrics spec counters during this run (all clients): {d}; '
          f'VRAM allocated {m1.get("qwengine_vram_allocated_bytes", 0) / 2 ** 30:.2f} GiB; learned costs: plain step '
          f'{m1.get("qwengine_last_spec_plain_ms", 0):.2f} ms, drafter {m1.get("qwengine_last_spec_cost_draft", 0):.2f}, '
          f'verify fit {m1.get("qwengine_last_spec_cost_fit", 0):.2f} (in plain steps)', flush=True)
    print('GPU SPEC PASSED')


if __name__ == '__main__':
    main()
