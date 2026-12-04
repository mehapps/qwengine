"""GPU window A (ARCHITECTURE §13 row A): the engine on the 5090, in order, stopping at the first failure with a
clear message (exit 1). It restores nothing: the caller stops prod before and brings it back after.
  1. oracle compare: teacher-forced logits on the oracle prompts vs ref.py's (the CPU-cached data/ref_<p>_<edit|stock>.pt,
     made by tests/test_model.py / test_model_kv.py), against the ±1-bf16-ulp self-noise baseline (§10 level 3:
     mean KL <= 0.01 + baseline, max KL <= 0.25 + baseline, top-1 >= 0.95 or >= baseline - 0.03).
     QW_A_KL_REPORT=1: print the numbers and go on (the CPU measurements already exceed the gate; see the report).
  2. 16.7 MP image (4096 x 4096) + json_schema through the HTTP API: valid JSON matching the schema, TTFT.
  3. speed: prefill tok/s at 8k / 130k / 1M, decode tok/s short (after ~100 tokens) and long (after 130k).
  4. 1M needle: 8 prompts of ~1M tokens, the needle at 8 depths, 8/8 answered, min free VRAM >= 1 GiB throughout.
  5. tool calls, Qwen's own template: 8 tool prompts with tool_choice auto, thinking off vs on; reports the call rate
     (fails only if a mode makes no call at all).
  6. VRAM report (allocated / reserved / peak / free).
  7. GSM8K: the first QW_A_GSM8K_N (100) test questions, greedy, thinking off: accuracy (data/gsm8k/test.jsonl, the
     MIT-licensed openai/grade-school-math test split = HF openai/gsm8k test; fetched by `--fetch`).
  8. long range: one code-haystack prompt per length in QW_A_LONG (128k, 512k, 1M; capped at the context): 4 vault keys
     at depths 5-75% and a function to copy at 40%, all far more than 2k tokens back; reports keys found, copy
     similarity, prefill / decode speed and the min free VRAM.
Env: QW_MODEL, QWEN_EDIT (as prod), QW_CACHE_DIR (a scratch dir is fine). Steps: QW_A_STEPS=1,2,3,4,5 (default; 7, 8
on request). QW_A_PREFILL: step 3's prefill lengths (default 8192,131072,1048576).
Run: PATH=$PWD/.venv/bin:$PATH python tests/gpu_window_a.py

--matrix: compare K/V / dense formats by task quality in one window. Each config in CONFIGS (or QW_A_CONFIGS=a,b) runs
in its own process (the formats are read at import) with steps 1 (KL vs self-noise, incl. 'license', report only),
7, 8, 3 (decode short; prefill 8k / 128k, decode after 128k) and 5 (report only), then a summary table. A crash or OOM
(non-zero exit) stops the matrix; quality is reported, never gated. Estimated ~13 min per config at the §9 targets
(load ~1.5, KL ~1, GSM8K ~4, long range ~4.5 at 8k tok/s prefill, tools ~1.5, speed ~0.5): ~80 min for 6 configs;
at half the target prefill speed the long-range step doubles (~105 min): drop the 1M length (QW_A_LONG) or a config
then. Run it after prod is stopped; steps 2 and 4 (image gate, 1M 8/8) run once without --matrix.
    PATH=$PWD/.venv/bin:$PATH python tests/gpu_window_a.py --matrix"""
import base64
import difflib
import io
import json
import os
import random
import re
import subprocess
import sys
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import engine  # noqa: E402
import ref  # noqa: E402
from test_model import GATE_MAX, GATE_MEAN, GATE_TOP1, kl_top1  # noqa: E402

STEPS = {int(x) for x in os.environ.get('QW_A_STEPS', '1,2,3,4,5').split(',')}
CHILD = os.environ.get('QW_A_CHILD') == '1'  # one config of --matrix: quality is reported, never fails
GiB = 1 << 30
GSM8K = os.path.join(ROOT, 'data', 'gsm8k', 'test.jsonl')
GSM8K_URL = 'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl'
# --matrix configs: env of each (formats: kvpool QW_KV_K / QW_KV_V / QW_KV_GS / QW_KV_ROT / QW_IK, model QW_FP8) and
# the context that fits next to the weights (ARCHITECTURE §4 budget: 31.8 GiB - weights - 1 GiB prefill scratch -
# 0.6 GiB CUDA context - 1 GiB margin - state, over the format's bytes per token; see kvpool.KV_BYTES)
CONFIGS = {  # (riskiest for memory last: an OOM stops the matrix)
    'default': {},                                                          # 6,090 B/token
    'rot256': {'QW_KV_ROT': '256'},                                         # 6,090
    'rot256-gs8-ikbf16': {'QW_KV_ROT': '256', 'QW_KV_GS': '8', 'QW_IK': 'bf16'},  # 7,040
    'bf16dense-rot256-ikbf16': {'QW_FP8': '0', 'QW_KV_ROT': '256', 'QW_IK': 'bf16'},  # 6,400, +2.1 GB weights
    'kfp8-vrot256-ikbf16': {'QW_KV_K': 'fp8', 'QW_KV_ROT': '256', 'QW_IK': 'bf16'},  # 8,720 (31.7 of 31.8 GiB at 1M)
    'fp8kv': {'QW_KV_K': 'fp8', 'QW_KV_V': 'fp8', 'QW_MAX_CTX': '860160'},  # 10,730: the §3.2 fallback, ~840k max
}
RESULTS = {}  # this process's numbers for the --matrix summary (printed as one 'RESULT {json}' line)


def fail(msg):
    print(f'\nWINDOW A FAILED: {msg}', flush=True)
    sys.exit(1)


class FreeWatch:
    """Polls torch.cuda.mem_get_info every 50 ms; .min = the lowest free VRAM seen."""

    def __init__(self):
        self.min, self.stop = torch.cuda.mem_get_info()[0], False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stop:
            self.min = min(self.min, torch.cuda.mem_get_info()[0])
            time.sleep(0.05)


def prefill_logits(eng, ids, grids=(), pixels=None, nudge=False, skip=0):
    """Teacher-forced logits of every position of a short prompt through the engine's model (one chunk; skip: the
    first `skip` tokens go first as a chunk without logits, and only the rest's logits come back)."""
    m = eng.model
    tbl = eng.pool.new_table()
    assert eng.pool.reserve(tbl, len(ids))
    s = eng._seq(tbl.t)
    pos3 = ref.mrope_positions(ids, grids)
    img = None
    if pixels is not None:
        f = m.vision(pixels, grids[0])
        img = (f, (torch.tensor(ids) == ref.IMAGE_PAD).nonzero().flatten().to(eng.dev))
    prep = m.prep
    if nudge:
        def m_prep(*a, **k):
            x, *rest = prep(*a, **k)
            ulp = (x.abs().clamp_min(1e-30).log2().floor() - 7).exp2()
            sign = torch.randint(0, 2, x.shape, generator=torch.Generator().manual_seed(0)).to(x.device) * 2 - 1
            return (x + sign * ulp, *rest)
        m.prep = m_prep
    try:
        with torch.no_grad():
            if skip:  # (text only)
                m.forward(s, ids[:skip], pos3[:, :skip])
            return m.forward(s, ids[skip:], pos3[:, skip:], img, logits='all').float().cpu()
    finally:
        m.__dict__.pop('prep', None)
        eng.pool.release(tbl)


def step1(eng):
    from test_model_kv import FROM, license_prompt
    tag = 'edit' if ref.load_edit() else 'stock'
    report = os.environ.get('QW_A_KL_REPORT') == '1' or CHILD
    prompts = torch.load(os.path.join(ROOT, 'data', 'prompts.pt'), weights_only=False) + [license_prompt()]
    for p in prompts:
        lic = p['name'] == 'license'  # (its ref logits are positions >= FROM only: made by test_model_kv.py)
        path = os.path.join(ROOT, 'data', f'ref_license{FROM}_{tag}.pt' if lic else f'ref_{p["name"]}_{tag}.pt')
        if not os.path.exists(path):
            print(f'1 {p["name"]}: no cached ref logits ({path}), skipped', flush=True)
            continue
        ids = p['ids'].tolist()
        want = torch.load(path)['logits']
        got = prefill_logits(eng, ids, p['grids'], p['pixels'], skip=FROM if lic else 0)
        nud = prefill_logits(eng, ids, p['grids'], p['pixels'], nudge=True, skip=FROM if lic else 0)
        kl, t1 = kl_top1(want, got)
        kn, tn = kl_top1(got, nud)
        RESULTS[f'KL {p["name"]}'] = f'{kl.mean():.3f} ({kn.mean():.3f})'
        ok = kl.mean() <= GATE_MEAN + kn.mean() and kl.max() <= GATE_MAX + kn.max() and \
            (t1.mean() >= GATE_TOP1 or t1.mean() >= tn.mean() - 0.03)
        print(f'1 {p["name"]}: {len(ids)} tokens: vs ref.py mean KL {kl.mean():.3e}, max {kl.max():.3e}, top-1 '
              f'{t1.mean():.4f} | self-noise mean KL {kn.mean():.3e}, max {kn.max():.3e}, top-1 {tn.mean():.4f} | '
              f'{"ok" if ok else "OVER THE GATE"}', flush=True)
        if not ok and not report:
            fail(f'oracle compare on {p["name"]} over the §10 gate (QW_A_KL_REPORT=1 to only report)')


def big_image():
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (4096, 4096), (250, 250, 245))
    d = ImageDraw.Draw(im)
    d.rectangle([300, 300, 1500, 1300], fill=(200, 30, 30))
    d.ellipse([2400, 400, 3700, 1700], fill=(30, 90, 200))
    d.polygon([(800, 3800), (2000, 2200), (3200, 3800)], fill=(40, 160, 60))
    for i in range(0, 4096, 64):  # fine detail everywhere, so the big image is not trivially compressible
        d.line([(i, 0), (i, 40)], fill=(0, 0, 0), width=3)
    b = io.BytesIO()
    im.save(b, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def step2(eng, client):
    schema = {'type': 'object', 'properties': {
        'shapes': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'shape': {'type': 'string', 'enum': ['rectangle', 'circle', 'triangle', 'other']},
            'color': {'type': 'string'}}, 'required': ['shape', 'color'], 'additionalProperties': False}},
        'count': {'type': 'integer'}}, 'required': ['shapes', 'count'], 'additionalProperties': False}
    t0 = time.time()
    r = client.post('/v1/chat/completions', json={
        'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': big_image()}},
                                                  {'type': 'text', 'text': 'List the colored shapes in this image.'}]}],
        'response_format': {'type': 'json_schema', 'json_schema': {'name': 'shapes', 'schema': schema}},
        'max_tokens': 400, 'temperature': 0, 'timings': True, 'reasoning_effort': 'none'})
    dt = time.time() - t0
    if r.status_code != 200:
        fail(f'16.7 MP image + json_schema: HTTP {r.status_code}: {r.text[:500]}')
    body = r.json()
    text = body['choices'][0]['message']['content']
    try:
        obj = json.loads(text)
        assert isinstance(obj['count'], int) and all(set(s) == {'shape', 'color'} for s in obj['shapes'])
    except Exception as e:
        fail(f'16.7 MP image + json_schema: reply is not schema JSON ({e}): {text[:500]!r}')
    tm = body.get('timings', [{}])[0]
    print(f'2 16.7 MP image + json_schema: {body["usage"]["prompt_tokens"]} prompt tokens, TTFT '
          f'{tm.get("ttft_s", float("nan")):.2f} s, total {dt:.1f} s: {obj}', flush=True)


def filler(tok, n, seed=0):
    """~n tokens of varied plain sentences (ids)."""
    rnd = random.Random(seed)
    words = ('river stone garden window lantern copper meadow harbor violet thunder pebble orchard compass ember '
             'saddle quartz willow beacon canyon falcon marble tundra cobalt prairie').split()
    out = []
    while len(out) < n:
        out += tok.encode(' '.join(rnd.choice(words) for _ in range(12)).capitalize() + '. ')
    return out[:n]


def timed_generate(eng, ids, max_tokens):
    """Raw prompt ids -> (prefill s, decode tok/s, output ids)."""
    r = eng.request(None, max_tokens=max_tokens, prompt_ids=ids, temperature=0)
    eng.start(r)
    torch.cuda.synchronize()
    t0 = time.time()
    while not eng.prefill_chunk(r):
        pass
    torch.cuda.synchronize()
    t1 = time.time()
    eng.to_decode(r, 0)
    t2 = time.time()
    while not r.done:
        eng.decode_step([r])
    torch.cuda.synchronize()
    n = len(r.out) - 1
    eng.finish(r)
    return t1 - t0, n / max(time.time() - t2, 1e-9), r.out


def step3(eng):
    tok = eng.tok
    _, short_tps, _ = timed_generate(eng, filler(tok, 100), 257)
    _, short_tps, _ = timed_generate(eng, filler(tok, 100, 1), 257)  # (second run: graphs captured)
    print(f'3 decode short (after 100 tokens): {short_tps:.1f} tok/s (target >= 230)', flush=True)
    RESULTS['decode short tok/s'] = f'{short_tps:.0f}'
    for n in (int(x) for x in os.environ.get('QW_A_PREFILL', '8192,131072,1048576').split(',')):
        n = min(n, eng.max_ctx - 300)
        pf, tps, _ = timed_generate(eng, filler(tok, n, 2), 257 if n == 131072 else 2)
        RESULTS[f'prefill {n // 1024}k tok/s'] = f'{n / pf:.0f}'
        if n == 131072:
            RESULTS['decode at 128k tok/s'] = f'{tps:.0f}'
        print(f'3 prefill {n} tokens: {pf:.1f} s = {n / pf:.0f} tok/s' +
              (f'; decode after it: {tps:.1f} tok/s (target >= 190 at 1M)' if n == 131072 else ''), flush=True)


def step4(eng):
    tok, watch, ok = eng.tok, FreeWatch(), 0
    n = eng.max_ctx - 2048
    for i in range(8):
        code = f'{random.Random(i).randrange(10 ** 6):06d}'
        depth = (i + 0.5) / 8
        needle = tok.encode(f' The secret code for the vault is {code}. Remember it. ')
        body = filler(tok, n, 10 + i)
        at = int(len(body) * depth)
        text = tok.decode(body[:at] + needle + body[at:])
        msgs = [{'role': 'user', 'content': text + '\n\nWhat is the secret code for the vault? Reply with the code only.'}]
        t0 = time.time()
        deltas, r = eng.generate(msgs, effort='off', max_tokens=16, temperature=0)
        reply = ''.join(d[1] for d in deltas if d[0] == 'content')
        hit = code in reply
        ok += hit
        print(f'4 needle {i + 1}/8 at depth {depth:.2f}, {len(r.ids)} tokens: {reply!r} {"ok" if hit else "MISSED"} '
              f'({time.time() - t0:.0f} s, min free so far {watch.min / GiB:.2f} GiB)', flush=True)
        if watch.min < GiB:
            fail(f'1M needle: free VRAM went down to {watch.min / GiB:.2f} GiB (< 1 GiB)')
    watch.stop = True
    if ok < 8:
        fail(f'1M needle: {ok}/8')
    print(f'4 1M needle 8/8, min free VRAM {watch.min / GiB:.2f} GiB', flush=True)


TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Current weather for a city.',
          'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}},
         {'type': 'function', 'function': {'name': 'search_web', 'description': 'Search the web.',
          'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query']}}},
         {'type': 'function', 'function': {'name': 'run_python', 'description': 'Run Python code and return stdout.',
          'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}}, 'required': ['code']}}}]
TOOL_PROMPTS = ['What is the weather in Lisbon right now?', 'Search the web for the latest Rust release notes.',
                'Compute the 30th Fibonacci number with Python.', 'Is it raining in Tokyo?',
                'Find recent news about the James Webb telescope.', 'Use Python to sort [5, 3, 9, 1] and print it.',
                'How warm is it in Cairo today?', 'Look up who won the 2022 World Cup.']


def step5(client):
    for effort in ('none', 'high'):
        calls = 0
        for q in TOOL_PROMPTS:
            r = client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': q}], 'tools': TOOLS,
                                                         'reasoning_effort': effort, 'max_tokens': 1024,
                                                         'temperature': 0})
            if r.status_code != 200:
                fail(f'tool prompt {q!r} ({effort}): HTTP {r.status_code}: {r.text[:300]}')
            calls += bool(r.json()['choices'][0]['message'].get('tool_calls'))
        print(f'5 tool calls with thinking {"off" if effort == "none" else "on (high)"}: {calls}/8', flush=True)
        RESULTS[f'tools think {"off" if effort == "none" else "on"}'] = f'{calls}/8'
        if not calls and not CHILD:
            fail(f'no tool call at all with reasoning_effort {effort}')


def run_chat(eng, msgs, max_tokens):
    """One greedy chat request, thinking off -> (reply text, prompt tokens, prefill s, decode tok/s)."""
    out = []
    r = eng.request(msgs, effort='off', max_tokens=max_tokens, temperature=0, emit=lambda kind, v: out.append(v))
    eng.start(r)
    try:
        t0 = time.time()
        while not eng.prefill_chunk(r):
            pass
        torch.cuda.synchronize()
        pf, t1 = time.time() - t0, time.time()
        eng.to_decode(r, 0)
        while not r.done:
            eng.decode_step([r])
        torch.cuda.synchronize()
        if r.err is not None:
            raise r.err
    finally:
        eng.finish(r)
    return ''.join(d[1] for d in out if d[0] == 'content'), len(r.ids), pf, len(r.out) / max(time.time() - t1, 1e-9)


def fetch_gsm8k():
    import urllib.request
    os.makedirs(os.path.dirname(GSM8K), exist_ok=True)
    urllib.request.urlretrieve(GSM8K_URL, GSM8K + '.tmp')
    os.replace(GSM8K + '.tmp', GSM8K)


def last_number(text):
    """The answer of a GSM8K reply: the number after the last '####', else the last number in the text."""
    m = re.findall(r'-?\d[\d,]*\.?\d*', text.split('####')[-1] if '####' in text else text)
    return m[-1].replace(',', '').rstrip('.') if m else None


def same_number(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def step7(eng):
    n = int(os.environ.get('QW_A_GSM8K_N', 100))
    with open(GSM8K) as f:
        qs = [json.loads(line) for line in f][:n]
    ok, t0 = 0, time.time()
    for i, q in enumerate(qs):
        reply = run_chat(eng, [{'role': 'user', 'content': q['question'] + '\nSolve it step by step, then give the '
                                'final answer on the last line as "#### <number>".'}], 512)[0]
        ok += same_number(last_number(reply), q['answer'].split('####')[-1].strip().replace(',', ''))
        if (i + 1) % 25 == 0:
            print(f'7 GSM8K {ok}/{i + 1} ({time.time() - t0:.0f} s)', flush=True)
    print(f'7 GSM8K (first {n} test questions, greedy, thinking off): {ok}/{n} = {ok / n:.1%} '
          f'({time.time() - t0:.0f} s)', flush=True)
    RESULTS['GSM8K'] = f'{ok}/{n}'


def haystack(tok, n, seed):
    """A code-haystack chat of ~n tokens: plain helper functions, 4 vault keys at depths 5-75% and one function to
    copy at 40%. -> (messages, {key: value}, the function's source)."""
    def fn(i):
        r = random.Random(seed * 1000003 + i)
        return (f'def helper_{i}(x, y):\n    """Combine x and y (step {i})."""\n    z = x * {r.randrange(2, 99)} + y - '
                f'{r.randrange(1, 999)}\n    return z % {r.randrange(7, 9973)}\n\n')
    count, have = 1000, len(tok.encode(''.join(fn(i) for i in range(1000))))
    for _ in range(8):  # rescale until it lands in [n - 900, n - 600] (tokens per function grow with i)
        count = int(count * (n - 750) / have)
        blocks = [fn(i) for i in range(count)]
        have = len(tok.encode(''.join(blocks)))
        if n - 900 <= have <= n - 600:
            break
    rnd = random.Random(seed)
    keys = {f'VAULT_KEY_{c}': ''.join(rnd.choice('0123456789abcdef') for _ in range(10)) for c in 'ABCD'}
    for (k, v), d in zip(keys.items(), (0.05, 0.25, 0.5, 0.75)):
        blocks.insert(int(count * d), f'{k} = "{v}"\n\n')
    a, b, c = (rnd.randrange(3, 97) for _ in range(3))
    src = (f'def checksum_{seed}(data):\n    acc = {a}\n    for i, ch in enumerate(data):\n'
           f'        acc = (acc * {b} + ord(ch) ^ i) % {c * 1009}\n    return acc\n')
    blocks.insert(int(count * 0.4), src + '\n')
    q = ('\n\nAnswer from the code above: first the value of each of VAULT_KEY_A, VAULT_KEY_B, VAULT_KEY_C and '
         f'VAULT_KEY_D, one "NAME = value" line each; then copy the function checksum_{seed} exactly, in a ```python '
         'block.')
    return [{'role': 'user', 'content': '```python\n' + ''.join(blocks) + '```' + q}], keys, src


def step8(eng):
    tok = eng.tok
    for n in (int(x) for x in os.environ.get('QW_A_LONG', '131072,524288,1048576').split(',')):
        n = min(n, eng.max_ctx - 400)
        msgs, keys, src = haystack(tok, n, n)
        watch = FreeWatch()
        reply, T, pf, tps = run_chat(eng, msgs, 300)
        watch.stop = True
        found = sum(v in reply for v in keys.values())
        code = reply.split('```python')[-1].split('```')[0].strip() if '```python' in reply else ''
        sim = difflib.SequenceMatcher(None, code, src.strip()).ratio()
        print(f'8 long range {T} tokens: keys {found}/4, copy similarity {sim:.2f}, prefill {pf:.0f} s = '
              f'{T / pf:.0f} tok/s, decode {tps:.0f} tok/s, min free VRAM {watch.min / GiB:.2f} GiB; reply '
              f'{reply[:300]!r}', flush=True)
        RESULTS[f'long {n // 1024}k keys / copy'] = f'{found}/4 / {sim:.2f}'
        RESULTS[f'prefill {n // 1024}k tok/s'] = f'{T / pf:.0f}'
        RESULTS[f'min free {n // 1024}k GiB'] = f'{watch.min / GiB:.2f}'


def matrix():
    """Each config in its own process (steps 1, 7, 8, 3, 5), stopping at the first that crashes."""
    names = os.environ.get('QW_A_CONFIGS', ','.join(CONFIGS)).split(',')
    if not os.path.exists(GSM8K):
        fetch_gsm8k()
    t0, rows = time.time(), {}
    for name in names:
        env = dict(os.environ, QW_A_CHILD='1', QW_A_STEPS='1,7,8,3,5', QW_A_PREFILL='8192,131072', **CONFIGS[name])
        print(f'\n=== config {name}: {CONFIGS[name] or "defaults"} ({(time.time() - t0) / 60:.0f} min in)', flush=True)
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__)], env=env, stdout=subprocess.PIPE, text=True)
        for line in p.stdout:
            print(line, end='', flush=True)
            if line.startswith('RESULT '):
                rows[name] = json.loads(line[7:])
        if p.wait():
            fail(f'config {name} exited with {p.returncode} (crash or OOM; quality is never gated)')
    cols = list(dict.fromkeys(k for r in rows.values() for k in r))
    print(f'\nMATRIX SUMMARY ({(time.time() - t0) / 60:.0f} min; KL: mean vs ref.py (self-noise))')
    print('| config | ' + ' | '.join(cols) + ' |\n|' + '---|' * (len(cols) + 1))
    for name, r in rows.items():
        print(f'| {name} | ' + ' | '.join(r.get(c, '') for c in cols) + ' |')


def main():
    if '--fetch' in sys.argv:
        return fetch_gsm8k()
    if '--matrix' in sys.argv:
        return matrix()
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    eng = engine.Engine('cuda')
    print(f'engine up in {time.time() - t0:.0f} s, max_ctx {eng.max_ctx}, kernels: {eng.model.kernels or "none"}, '
          f'free VRAM {torch.cuda.mem_get_info()[0] / GiB:.2f} GiB', flush=True)
    print(f'warm-up {eng.warmup():.0f} s (as the server does at startup)', flush=True)
    import server
    from fastapi.testclient import TestClient
    server.eng, server.sched = eng, server.Scheduler(eng)
    client = TestClient(server.app)
    import kvpool
    RESULTS['bytes/token'] = f'{kvpool.KV_BYTES:.0f}'
    RESULTS['max ctx'] = str(eng.max_ctx)
    for i, fn in ((1, lambda: step1(eng)), (2, lambda: step2(eng, client)), (7, lambda: step7(eng)),
                  (8, lambda: step8(eng)), (3, lambda: step3(eng)), (4, lambda: step4(eng)), (5, lambda: step5(client))):
        if i in STEPS:
            try:
                fn()
            except SystemExit:
                raise
            except Exception as e:
                import traceback
                traceback.print_exc()
                fail(f'step {i} raised {type(e).__name__}: {e}')
    free, total = torch.cuda.mem_get_info()
    print(f'6 VRAM: allocated {torch.cuda.memory_allocated() / GiB:.2f} GiB, reserved '
          f'{torch.cuda.memory_reserved() / GiB:.2f} GiB, peak allocated {torch.cuda.max_memory_allocated() / GiB:.2f} '
          f'GiB, free {free / GiB:.2f} of {total / GiB:.2f} GiB', flush=True)
    RESULTS['peak alloc GiB'] = f'{torch.cuda.max_memory_allocated() / GiB:.2f}'
    if CHILD:
        print('RESULT ' + json.dumps(RESULTS), flush=True)
    print(f'WINDOW A PASSED in {(time.time() - t0) / 60:.0f} min')


if __name__ == '__main__':
    main()
