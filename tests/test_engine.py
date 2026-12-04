"""CPU, real weights: the Engine end to end (torch fallbacks), against ref.py and through the HTTP API.
1. Text (the oracle 'chat' prompt without its reply) and the oracle image prompt (sent as a PNG data: URL): the
   engine's first-token logits vs ref.py's row at that position (ref logits of the oracle prompt when our ids are its
   prefix, cached by tests/test_model.py in data/ref_<prompt>_<edit|stock>.pt; else ref.py on our ids).
2. Greedy: 20 tokens from the text prompt == ref.py greedy (ref.py teacher-forced over prompt + output picks every
   output token as its argmax; one ref forward instead of 20).
3. Chunked: the same prompt in 7-token chunks gives the same greedy tokens, first-token KL at the noise level.
4. The engine-side API checks inkgine's test_api ran (re-derived for Qwen4, through server.Scheduler + the real Engine):
   logprobs (chosen token == top-1 under greedy, entries' bytes == text, top_logprobs sorted), n > 1 (choice i ==
   seed + i, reproducible), stop (text cut before the stop string, finish 'stop'), max_tokens (finish 'length'),
   stop_token_ids, json_schema (the reply parses and fits the schema).
Run: QW_MODEL=... QWEN_EDIT=... PATH=$PWD/.venv/bin:$PATH python tests/test_engine.py"""
import base64
import hashlib
import io
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import engine  # noqa: E402
import ref  # noqa: E402
from oracle.prompts import chats, test_image  # noqa: E402
from test_model import kl_top1, ref_logits  # noqa: E402

torch.set_num_threads(int(os.environ.get('QW_THREADS', 6)))
EDIT = ref.load_edit()
TAG = 'edit' if EDIT else 'stock'


def png_url(im):
    b = io.BytesIO()
    im.save(b, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def oracle_messages(name):
    with open(os.path.join(ROOT, 'LICENSE')) as f:
        n, kw, tools, msgs = next(c for c in chats(f.read()) if c[0] == name)
    msgs = [dict(m) for m in msgs[:-1]]  # without the reply: the engine renders the generation prompt
    for m in msgs:
        if isinstance(m['content'], list):
            m['content'] = [{'type': 'image_url', 'image_url': {'url': png_url(test_image())}} if p['type'] == 'image'
                            else p for p in m['content']]
    return msgs, kw['reasoning_effort'], tools


def first_logits(eng, msgs, effort, tools=None):
    r = eng.request(msgs, max_tokens=1, effort=effort, tools=tools, temperature=0)
    eng.start(r)
    t0 = time.time()
    while not eng.prefill_chunk(r):
        pass
    dt = time.time() - t0
    lg = r.logits[-1].clone()
    eng.finish(r)
    return r.ids, lg, dt


def main():
    ck = ref.Checkpoint.from_dir(engine.MODEL_DIR)
    prompts = {p['name']: p for p in torch.load(os.path.join(ROOT, 'data', 'prompts.pt'), weights_only=False)}
    t0 = time.time()
    eng = engine.Engine('cpu', max_ctx=8192, cache_dir=None)
    eng.park_auto = 0  # every run prefills (the prefix cache: test_engine_cache.py)
    print(f'engine up in {time.time() - t0:.0f} s; kernels: {eng.model.kernels or "none (torch fallbacks)"}', flush=True)

    # 1. first-token logits vs ref.py, text and image
    for name in ('chat', 'image'):
        msgs, effort, tools = oracle_messages(name)
        ids, lg, dt = first_logits(eng, msgs, effort, tools)
        P = prompts[name]
        same = ids == P['ids'][:len(ids)].tolist()
        if not same:  # the reply's turn renders differently from the generation prompt: ref.py on our ids
            P = dict(P, name=f'{name}_genprompt', ids=torch.tensor(ids))
        want = ref_logits(ck, P, EDIT, TAG)['logits'][len(ids) - 1]
        kl, t1 = kl_top1(want[None], lg[None])
        print(f'1 {name}: {len(ids)} prompt tokens (ids {"==" if same else "!="} oracle prompt prefix), prefill {dt:.0f} s; first token vs ref.py: KL '
              f'{kl.item():.2e}, top-1 {"same" if t1.item() else "DIFFERENT"} '
              f'({eng.tok.decode([int(lg.argmax())])!r})', flush=True)
        assert kl.item() < 0.05 and t1.item() == 1, name

    # 2. greedy 20 tokens == ref.py greedy
    msgs, effort, _ = oracle_messages('chat')
    t0 = time.time()
    _, r = eng.generate(msgs, effort=effort, max_tokens=20, temperature=0)
    dt = time.time() - t0
    out, ids = r.out, r.ids
    seq = ids + out[:-1]
    path = os.path.join(ROOT, 'data', f'ref_greedy_{hashlib.blake2b(str(seq).encode(), digest_size=6).hexdigest()}_{TAG}.pt')
    if not os.path.exists(path):
        with torch.no_grad():
            h = ref.forward(ck, [ref.Seq(seq)], edit=EDIT)[0][len(ids) - 1:]
            torch.save(ref.lm_head(ck, h).argmax(-1), path)
    want = torch.load(path).tolist()
    print(f'2 greedy {len(out)} tokens in {dt:.0f} s ({r.stats["completion_tokens"] / r.stats["decode_s"]:.2f} tok/s '
          f'decode): {eng.tok.decode(out)!r}; ref.py argmax agrees at {sum(a == b for a, b in zip(out, want))}/{len(out)}',
          flush=True)
    assert out == want, (out, want)

    # 3. chunked prefill (7-token chunks): same greedy tokens, first-token logits at the noise level
    _, lg_whole, _ = first_logits(eng, msgs, effort)
    eng.chunk = 7
    _, lg_chunk, _ = first_logits(eng, msgs, effort)
    _, r7 = eng.generate(msgs, effort=effort, max_tokens=20, temperature=0)
    eng.chunk = engine.CHUNK
    kl, _ = kl_top1(lg_whole[None], lg_chunk[None])
    print(f'3 chunked (7-token chunks) vs whole: first-token KL {kl.item():.2e}, max |dlogit| '
          f'{(lg_whole - lg_chunk).abs().max():.2e}, greedy 20 {"identical" if r7.out == out else "DIFFERENT"}', flush=True)
    assert r7.out == out and kl.item() < 1e-3

    # 4. API through the scheduler and the real engine
    from fastapi.testclient import TestClient
    import server
    server.eng, server.sched = eng, server.Scheduler(eng)
    c = TestClient(server.app)
    base = dict(messages=[{'role': 'user', 'content': 'Count from 1 to 20, separated by spaces.'}], reasoning_effort='none',
                temperature=0, max_tokens=12)
    post = lambda **kw: c.post('/v1/chat/completions', json=dict(base, **kw)).json()  # noqa: E731
    full = post()
    text = full['choices'][0]['message']['content']
    assert full['choices'][0]['finish_reason'] == 'length' and full['usage']['completion_tokens'] == 12, full
    print(f'4a greedy reply {text!r}, finish length at max_tokens 12', flush=True)

    r = post(logprobs=True, top_logprobs=3)
    ents = r['choices'][0]['logprobs']['content']
    assert r['choices'][0]['message']['content'] == text and ''.join(e['token'] for e in ents) == text, (ents, text)
    for e in ents:
        assert bytes(e['bytes']).decode('utf-8', 'replace') == e['token']
        tops = [t['logprob'] for t in e['top_logprobs']]
        assert len(tops) == 3 and tops == sorted(tops, reverse=True) and abs(e['logprob'] - tops[0]) < 1e-5, e
        assert e['top_logprobs'][0]['token'] == e['token'] and sum(2.718281828 ** t for t in tops) <= 1 + 1e-5
    print(f'4b logprobs: {len(ents)} entries, chosen == top-1 under greedy, bytes == text', flush=True)

    r = post(stop=[' 5'])
    cut = r['choices'][0]['message']['content']
    assert r['choices'][0]['finish_reason'] == 'stop' and cut == text[:text.index(' 5')], (cut, text)
    ids5 = eng.tok.encode(' 5')
    r2 = post(stop_token_ids=ids5[:1]) if len(ids5) == 1 else None
    if r2 is not None:
        assert r2['choices'][0]['finish_reason'] == 'stop' and r2['choices'][0]['message']['content'] == cut, r2
    print(f'4c stop " 5" -> {cut!r} (finish stop){"; stop_token_ids the same" if r2 else ""}', flush=True)

    samp = dict(temperature=1.0, max_tokens=6, messages=[{'role': 'user', 'content': 'Name a random fruit.'}])
    a = post(n=2, seed=7, **samp)['choices']
    b = post(n=1, seed=8, **samp)['choices']
    a2 = post(n=2, seed=7, **samp)['choices']
    ta = [ch['message']['content'] for ch in a]
    assert ta == [ch['message']['content'] for ch in a2] and ta[1] == b[0]['message']['content'], (ta, b, a2)
    print(f'4d n=2 seed 7 -> {ta}; reproducible, choice 1 == seed 8', flush=True)

    schema = {'type': 'object', 'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}},
              'required': ['name', 'age'], 'additionalProperties': False}
    r = post(max_tokens=64, messages=[{'role': 'user', 'content': 'Make up a person. Reply in JSON.'}],
             response_format={'type': 'json_schema', 'json_schema': {'name': 'p', 'schema': schema}})
    obj = json.loads(r['choices'][0]['message']['content'])
    assert set(obj) == {'name', 'age'} and isinstance(obj['name'], str) and isinstance(obj['age'], int), obj
    assert r['choices'][0]['finish_reason'] == 'stop', r
    print(f'4e json_schema -> {obj}', flush=True)
    print('ALL OK')


if __name__ == '__main__':
    main()
