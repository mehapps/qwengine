"""Decode speed over HTTP against a running qwengine server (stdlib only; ~1 min, one ~134k cold prefill): short,
after a long prompt, batch of 2/3/4, and gpu_window_b step 3. decode tok/s = (completion_tokens - 1) / timings.decode_s."""
import json, os, random, threading, time, urllib.request

URL = os.environ.get('QW_URL', 'http://127.0.0.1:30000').rstrip('/')
WORDS = ('river stone apple window copper lantern meadow signal orbit harbor velvet engine maple puzzle thunder '
         'garden silver rocket canyon pencil marble falcon ladder candle forest planet violin desert tunnel').split()


def post(body):
    body = dict(body, timings=True, temperature=0, reasoning_effort='none')
    req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def rate(r):
    n, t = r['usage']['completion_tokens'], r['timings'][0]
    return n, (n - 1) / t['decode_s'], t


def story(i):
    return [{'role': 'user', 'content': f'[{random.random()}] Write a long, detailed story #{i} about a lighthouse keeper.'}]


def concurrent(bodies):
    out = [None] * len(bodies)
    ths = [threading.Thread(target=lambda k=k, b=b: out.__setitem__(k, post(b))) for k, b in enumerate(bodies)]
    t0 = time.time()
    [t.start() for t in ths]
    [t.join() for t in ths]
    return out, time.time() - t0


# 1 request, short context, spec off (baseline for this run)
for _ in range(2):
    n, tps, t = rate(post(dict(messages=story(0), max_tokens=512, min_tokens=512, spec=False)))
    print(f'1 req short, spec off: {n} tok, {tps:.1f} tok/s, step_max {t.get("step_max_s")}', flush=True)

# 1 request after a ~128k prompt (cold: random nonce + random words), spec off
rnd = random.Random(int(time.time()))
long = ' '.join(rnd.choice(WORDS) for _ in range(int(os.environ.get('QW_LONG_WORDS', 125000))))
r = post(dict(messages=[{'role': 'user', 'content': f'[{time.time()}] {long}\n\nWrite a long story using these words.'}],
              max_tokens=512, min_tokens=512, spec=False))
n, tps, t = rate(r)
print(f'1 req after {r["usage"]["prompt_tokens"]} prompt tokens: {n} tok, {tps:.1f} tok/s, ttft {t.get("ttft_s")} '
      f'src {t.get("src")}', flush=True)

# batch of 2 / 3 / 4: aggregate decode = sum of per-request rates (same-length requests overlap fully)
for b in (2, 3, 4):
    res, dt = concurrent([dict(messages=story(i), max_tokens=512, min_tokens=512) for i in range(b)])
    rates = [rate(x)[1] for x in res]
    tot = sum(x['usage']['completion_tokens'] for x in res)
    print(f'batch {b}: aggregate {sum(rates):.1f} tok/s (per req {", ".join(f"{x:.0f}" for x in rates)}); '
          f'wall {tot} tok / {dt:.1f} s = {tot / dt:.0f} tok/s', flush=True)

# 4 concurrent, gpu_window_b step 3 shape: 256 tokens each, wall-clock incl. prefill
schema = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'population': {'type': 'integer'}},
          'required': ['city', 'population'], 'additionalProperties': False}
bodies = [dict(messages=story(9), max_tokens=256),
          dict(messages=[{'role': 'user', 'content': 'Give a city and its population as JSON.'}], max_tokens=256,
               response_format={'type': 'json_schema', 'json_schema': {'name': 'c', 'schema': schema}}),
          dict(messages=[{'role': 'user', 'content': 'Count from 1 to 100, separated by spaces.'}], max_tokens=256,
               stop=[' 17']),
          dict(messages=[{'role': 'user', 'content': ' '.join(rnd.choice(WORDS) for _ in range(2300)) +
                          '\nContinue this text.'}], max_tokens=256)]
res, dt = concurrent(bodies)
tot = sum(x['usage']['completion_tokens'] for x in res)
print(f'4 concurrent (window_b shape): {tot} tok in {dt:.1f} s = {tot / dt:.0f} tok/s incl. prefill', flush=True)
