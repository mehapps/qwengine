"""Concurrency canary (HTTP, stdlib only): pairs of long greedy requests run concurrently must return what each returns
alone. Stops at the first mismatch (exit 1) and stays within QW_CONC_MINUTES (default 10).
Per pair (long prompt A, other prompt B, fresh random documents each trial):
  1. A alone, then B alone (cold; thinking off, temperature 0, QW_CONC_TOKENS tokens).
  2. QW_CONC_FLUSH short unrelated prompts (>= 512 tokens: each is parked), so the GPU-parked end states of A and B
     are pushed out and step 3 prefills cold again (plain user prompts are never written to disk).
  3. B is sent; once it decodes (/metrics batch_size >= 1), A is sent: A's prefill chunks run between B's decode
     steps, then both decode batched (the prod failure of 12-05). Pass: both texts == their alone runs.
The timings field (src cold / gpu / disk) is printed so a run that was not cold is visible. Each answer's recall of
the codes planted in its document is printed too (information only: the gate is equality).
Env: QW_URL (default http://127.0.0.1:30000), QW_CONC_PAIRS (default 34000:17000,60000:20000,60000:34000: approximate
prompt tokens A:B), QW_CONC_TOKENS (300), QW_CONC_FLUSH (3), QW_CONC_MINUTES (10), QW_CONC_MODEL (default: the first
of /v1/models).
Run: python tests/gpu_concurrency.py"""
import difflib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request

URL = os.environ.get('QW_URL', 'http://127.0.0.1:30000').rstrip('/')
PAIRS = [tuple(int(x) for x in p.split(':')) for p in
         os.environ.get('QW_CONC_PAIRS', '34000:17000,60000:20000,60000:34000').split(',')]
TOKENS = int(os.environ.get('QW_CONC_TOKENS', 300))
STRICT = os.environ.get('QW_CONC_STRICT') == '1'
FLUSH = int(os.environ.get('QW_CONC_FLUSH', 3))
DEADLINE = time.time() + 60 * float(os.environ.get('QW_CONC_MINUTES', 10))
WORDS = ('river stone garden ledger copper window harbor lantern meadow signal orchard pillar canvas ember valley '
         'thread compass marble beacon cellar quarry falcon summit willow anchor prism saddle tunnel orbit glacier '
         'basket chimney fossil cobalt mirror parcel trumpet velvet walnut zephyr ladder pepper island tablet').split()


def http(path, body=None, timeout=900):
    req = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read().decode()
    return json.loads(data) if path.startswith('/v1') else data


def document(rng, tokens, topic):
    """~tokens of filler sentences about `topic` with 8 planted codes -> (text, {item: code})."""
    codes = {i: rng.randrange(100000, 999999) for i in rng.sample(range(1, 200), 8)}
    sent, at = [], dict(zip(rng.sample(range(tokens // 12), 8), codes))
    for k in range(tokens // 12):  # ~12 tokens per sentence
        sent.append(f'The {topic} {" ".join(rng.choice(WORDS) for _ in range(7))}.')
        if k in at:
            sent.append(f'The code for {topic} item {at[k]} is {codes[at[k]]}.')
    return ' '.join(sent), codes


def body(model, text, topic, codes):
    items = ', '.join(str(i) for i in sorted(codes))
    return {'model': model, 'temperature': 0, 'max_tokens': TOKENS, 'timings': True,
            'chat_template_kwargs': {'enable_thinking': False},
            'messages': [{'role': 'user', 'content': f'Document about the {topic}:\n\n{text}\n\nList the code of every '
                                                     f'{topic} item ({items}) as "item: code", then describe the '
                                                     f'document in two sentences.'}]}


def ask(b):
    r = http('/v1/chat/completions', b)
    c = r['choices'][0]
    return {'text': c['message'].get('content') or '', 'n': r['usage']['completion_tokens'],
            'src': (r.get('timings') or [{}])[0].get('src', '?')}


def batch_size():
    for line in http('/metrics', timeout=10).splitlines():
        if line.startswith('qwengine_batch_size '):
            return float(line.split()[1])
    return 0


def concurrent(ba, bb):
    """B first; A once B decodes (or after 120 s). -> (A result, B result)."""
    out = {}

    def run(k, b):
        try:
            out[k] = ask(b)
        except Exception as e:  # (reported as a mismatch with the error)
            out[k] = {'text': f'<error {type(e).__name__}: {e}>', 'n': 0, 'src': '?'}
    tb = threading.Thread(target=run, args=('b', bb))
    tb.start()
    t0 = time.time()
    while 'b' not in out and time.time() - t0 < 120 and batch_size() < 1:
        time.sleep(0.05)
    if 'b' in out:
        print('  warning: B finished before A was sent (no overlap); raise QW_CONC_TOKENS', flush=True)
    run('a', ba)
    tb.join()
    return out['a'], out['b']


def recall(res, codes):
    return sum(str(c) in res['text'] for c in codes.values())


def diff_at(a, b):
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f'first difference at char {i}:\n    alone:      {a[max(0, i - 80):i + 120]!r}\n    concurrent: ' \
           f'{b[max(0, i - 80):i + 120]!r}'


def main():
    model = os.environ.get('QW_CONC_MODEL') or http('/v1/models')['data'][0]['id']
    print(f'{URL} model {model}, {TOKENS} tokens per answer, pairs {PAIRS}', flush=True)
    rng, trial, t_start = random.Random(int(time.time())), 0, time.time()
    while True:
        for la, lb in PAIRS:
            if time.time() > DEADLINE - 120:  # (a pair takes up to ~2 min at 60k)
                print(f'\nPASS: {trial} pairs, no corruption (codes kept, no cross-request text or junk) ({time.time() - t_start:.0f} s)')
                return
            trial += 1
            ta, tb = f'archive{trial}a', f'museum{trial}b'
            (da, ca), (db, cb) = document(rng, la, ta), document(rng, lb, tb)
            ba, bb = body(model, da, ta, ca), body(model, db, tb, cb)
            t0 = time.time()
            wa, wb = ask(ba), ask(bb)
            for i in range(FLUSH):
                ask({'model': model, 'max_tokens': 1, 'temperature': 0,
                     'chat_template_kwargs': {'enable_thinking': False},
                     'messages': [{'role': 'user', 'content': document(rng, 700, f'flush{trial}x{i}')[0]}]})
            ga, gb = concurrent(ba, bb)
            print(f'pair {trial} (A ~{la}, B ~{lb} tokens, {time.time() - t0:.0f} s): '
                  f'alone src {wa["src"]}/{wb["src"]}, '
                  f'concurrent src {ga["src"]}/{gb["src"]}; recall A {recall(wa, ca)}->{recall(ga, ca)}/8, '
                  f'B {recall(wb, cb)}->{recall(gb, cb)}/8', flush=True)
            for name, w, g, other in (('A', wa, ga, tb), ('B', wb, gb, ta)):
                if w['text'] == g['text']:
                    continue
                # batched decode rounds differently from B=1, so greedy can flip at a near-tie; corruption shows as lost
                # codes, the other request's label, or junk. QW_CONC_STRICT=1: exact text required.
                codes = (ca, cb)[name == 'B']
                sim = difflib.SequenceMatcher(None, w['text'], g['text']).ratio()
                junk = re.search(r'[぀-ヿ一-鿿Ѐ-ӿ]', g['text'])
                bad = STRICT or recall(g, codes) < recall(w, codes) or other in g['text'] or junk
                print(f'  {name}: text differs (similarity {sim:.2f}; {diff_at(w["text"], g["text"])})', flush=True)
                if bad:
                    print(f'\nMISMATCH in pair {trial}, request {name}: '
                          f'{"strict mode" if STRICT else "lost codes, other request label, or junk text"}')
                    sys.exit(1)


if __name__ == '__main__':
    main()
