"""CPU, tokenizer only (no weights): speculation for host-sampled and penalized requests gives exactly plain decoding's
output, token for token and delta for delta (logprob entries included), greedy and seeded. A fake target (logits from a
hash of the last tokens, nudged so JSON / calls finish and text repeats) drives the real Engine._take / take_rows /
accept, grammar.walk and spec.Runner.step; drafts are `prediction` copies: the plain output (all accepted, so every
row's state must be right) and a corrupted one (rejections, grammar rollback). Covers json_schema, json_object, forced
tool calls (thinking on: think -> start -> call states), presence / frequency / repetition penalties, logit_bias,
min_p, min_tokens and logprobs.
Run: PATH=$PWD/.venv/bin:$PATH python tests/test_spec_host.py"""
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import chat  # noqa: E402
import engine  # noqa: E402
import grammar  # noqa: E402
import model  # noqa: E402
import spec  # noqa: E402

V = grammar.VOCAB
eng = object.__new__(engine.Engine)
eng.tok, eng.dec, eng.dev = chat.Tok(engine.MODEL_DIR), None, torch.device('cpu')
eng.model = SimpleNamespace(lm_head=range(V))
run = object.__new__(spec.Runner)
run.df, run.t_plain, run.sync, run.host = None, None, lambda: None, {}
run.n = dict(rounds=0, drafted=0, kept=0, plain=0, tokens=0)
eng.spec = run
enc = eng.tok.encode
FAV = [enc(s)[0] for s in ('"', '}', ']', '",', '7')]
CLOSE = enc('\n</parameter>\n</function>\n')
SCHEMA = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'n': {'type': 'integer'},
                                           'tags': {'type': 'array', 'items': {'enum': ['a', 'b']}}},
          'required': ['city', 'n'], 'additionalProperties': False}
TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'parameters': {
    'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}, 'required': ['city']}}}]


EOS = [9]  # the end's pull after 20 tokens (the min_tokens case: it wins right away)


def target(hist, n_prompt):
    """Logits after hist: random per last 3 tokens; JSON / call closers favored; tokens seen lately favored (so the
    penalties change the samples); </think> once 12 tokens are out (thinking requests)."""
    g = torch.Generator().manual_seed(hash(tuple(hist[-3:])) % (1 << 31))
    x = torch.randn(V, generator=g) * 3
    x[FAV] += 12 if hist[-1] != FAV[-1] else -30  # (no endless digits)
    x[hist[-8:]] += 6
    out = hist[n_prompt:]
    for k in range(1, len(CLOSE)):
        if out[-k:] == CLOSE[:k]:
            x[CLOSE[k]] += 40
    if len(out) > 40:  # an open call value ends soon
        x[CLOSE[0]] += 10
    if len(out) == 12:
        x[chat.THINK_C] += 60
    x[chat.EOS[0]] += EOS[0] if len(out) > 20 else -100
    return x


def verify_fake(eng_, r, toks, d, rows):  # Runner._verify_torch with the fake target instead of the model
    lg = torch.stack([target(r.ids + r.out + d[:j], len(r.ids)) for j in range(len(toks))])
    sampled, infos = eng_.take_rows(r, lg, d, *rows)
    return spec.settle(d, sampled), infos, None


spec.Runner._verify_torch = staticmethod(verify_fake)
eng._step = lambda r, td=None: target(r.ids + r.out, len(r.ids))[None]
model.stack_taps = lambda *a: None


def gen(kw, pred=None, on=True):
    ev = []
    ids = enc('Give me the answer: ') + [chat.THINK_O] * kw.pop('think_prompt', 0)
    r = engine.Request(ids, [], None, emit=lambda k, v: ev.append((k, v)), tok=eng.tok, prediction=pred, spec=on,
                       **kw)
    r.sp, r.seq = run.new(r, len(ids)), SimpleNamespace(pos=len(ids))  # (pos: the drafter noise only)
    eng._take([r], target(ids, len(ids))[None])   # to_decode's first token
    while not r.done:
        eng.decode_step([r])
    assert r.err is None, r.err
    return r, ev


def check(name, kw):
    before = dict(run.n)
    plain, pev = gen(dict(kw), on=False)
    assert plain.stats.get('tm', {}).get('spec_rounds', 0) == 0
    bad = [t if i % 6 != 5 else t + 1 for i, t in enumerate(plain.out)]
    tms = []
    for pname, pred in (('right', plain.out), ('bad', bad)):
        fast, fev = gen(dict(kw), pred)
        assert fast.out == plain.out, f'{name} {pname}: {fast.out[:40]} != {plain.out[:40]}'
        assert fev == pev, f'{name} {pname}: deltas differ'
        tm = fast.stats['tm']
        assert tm.get('spec_rounds', 0) > 0, (name, pname, tm)
        tms.append({k[5:]: v for k, v in tm.items()})
    assert tms[0].get('kept', 0) >= len(plain.out) // 3, (name, tms[0])  # right drafts: most rows verified
    print(f'{name}: {len(plain.out)} tokens equal; spec right {tms[0]}, bad {tms[1]}', flush=True)
    return plain


JS = grammar.compile_format(eng.tok, {'type': 'json_schema', 'json_schema': {'schema': SCHEMA}})
JO = grammar.compile_format(eng.tok, {'type': 'json_object'})
GREEDY, SEEDED = dict(temperature=0), dict(temperature=0.8, top_p=0.95, seed=11)
for sname, smp in (('greedy', GREEDY), ('seeded', SEEDED)):
    p = check(f'json_schema {sname}', dict(smp, response_format=JS, max_tokens=120))
    assert p.out[-1] == chat.IM_END and p.cons.done, eng.tok.decode(p.out)
    check(f'json_object + logprobs {sname}', dict(smp, response_format=JO, max_tokens=120, logprobs=3))
    tools = grammar.compile_tools(eng.tok, TOOLS, 'required', think=True, parallel=False)
    p = check(f'forced tool call, thinking {sname}', dict(smp, tool_force=tools, tools=TOOLS, think=True,
                                                          think_prompt=1, max_tokens=160))
    assert p.parser.tool_calls and chat.THINK_C in p.out, eng.tok.decode(p.out)
    check(f'presence 1.5 {sname}', dict(smp, presence_penalty=1.5, max_tokens=60))
    check(f'frequency 0.7 + repetition 1.3 {sname}', dict(smp, frequency_penalty=0.7, repetition_penalty=1.3,
                                                          max_tokens=60))
    check(f'logit_bias {sname}', dict(smp, logit_bias={FAV[0]: -100, enc(' the')[0]: 8}, max_tokens=60))
    EOS[0] = 40
    p = check(f'min_tokens 33 {sname}', dict(smp, min_tokens=33, max_tokens=60))
    EOS[0] = 9
    assert len(p.out) == 34, len(p.out)
    check(f'logprobs 5 {sname}', dict(smp, logprobs=5, max_tokens=60))
    check(f'json_schema + presence 1.5 + logprobs {sname}', dict(smp, response_format=JS, presence_penalty=1.5,
                                                                 logprobs=2, max_tokens=120))
check('min_p 0.1 seeded', dict(SEEDED, min_p=0.1, max_tokens=60))

# grammar.walk restores the matcher exactly after walking into and out of a call (incl. a refused token)
NAMED = {'type': 'function', 'function': {'name': 'get_weather'}}
c = grammar.ToolCall(grammar.compile_tools(eng.tok, TOOLS, NAMED, False))
call = [chat.TOOL_O] + enc('\n<function=get_weather>\n<parameter=city>\nParis') + CLOSE + [chat.TOOL_C]
n, rows, _ = grammar.walk(c, call + [5])
assert n == len(call) and rows[-1] == grammar.DEAD and c.state == 'start' and c.m is None, (n, rows[-1], c.state)
c.accept(chat.TOOL_O)
c.accept(call[1])
c.m.fill_next_token_bitmask(c.bits)
m0, before = c.m, c.bits.clone()
n, rows, _ = grammar.walk(c, call[2:6] + [chat.IM_END] + call[6:])
assert n == 4 and rows == [None] * 5 and c.m is m0 and c.state == 'json', (n, rows)
c.m.fill_next_token_bitmask(c.bits)
assert torch.equal(c.bits, before)
assert all(c.accept(t, check=True) for t in call[2:]) and c.done
j = grammar.Json(JS, True)
body = enc('{"city": "Rome", "n": 7}') + [chat.IM_END]
j.accept(body[0])
j.m.fill_next_token_bitmask(j.bits)
before = j.bits.clone()
n, rows, _ = grammar.walk(j, body[1:] + [5])  # through the stop token, then rolled back across it
assert n == len(body) - 1 and rows[-1] == grammar.DEAD and not j.done, (n, rows[-1])
j.m.fill_next_token_bitmask(j.bits)
assert torch.equal(j.bits, before) and all(j.accept(t, check=True) for t in body[1:]) and j.done
print('walk: cut at the refused token, DEAD after the end, matcher rolled back (also across termination)')
# host-sampled requests' own cost model (Runner._hcost / _hfit): no host overhead -> exactly cost(); expensive host
# rounds -> the gate and the copy policy stop speculating (never slower than plain); the shared cost() untouched
spec.VER.clear()
spec.VER.update({n: spec.STEP[n] for n in range(1, 8)})
r = engine.Request(enc('x'), [], None, tok=eng.tok, response_format=JS, temperature=0.8, seed=1, max_tokens=50)
run.t_plain, run.host = 4.0, {}
cheap = run.new(r, 1).cost
assert all(cheap(k, n) == spec.cost(k, n) for k in ('copy', 'draft') for n in range(8))  # nothing measured yet
run._hfit(r, 'plain', 4.0)
run._hfit(r, 'draft', spec.DRF[0] * 4.0)
run._hfit(r, 'verify', spec.cost('copy', 4) * 4.0, 4)
assert all(abs(cheap(k, n) - spec.cost(k, n)) < 1e-9 for k in ('copy', 'draft') for n in range(8))
shared = {n: spec.cost('copy', n) for n in range(8)}
for _ in range(60):  # seeded JSON on the canary: eager drafter + per-row host work
    run._hfit(r, 'plain', 4.6)
    run._hfit(r, 'draft', 9.0)
    run._hfit(r, 'verify', spec.cost('copy', 4) * 4.0 + 5 * 1.5, 4)
sp = run.new(r, 1)
assert sp.cost('copy', 4) > 1.5 * spec.cost('copy', 4) and sp.cost('draft', 0) > 2.5, sp.cost('draft', 0)
assert shared == {n: spec.cost('copy', n) for n in range(8)}, 'host rounds changed the shared cost model'
assert sp.copy.best(2, 15)[0] == 0 < spec.Copy().best(2, 15)[0]  # 2-3 token matches: worth it only for plain rows
for _ in range(10):  # rounds that keep 1 of 3 drafts: the gate's gain falls under a plain step's, the drafter stops
    sp.gate.update([0.9] * 3, 3, 1)
assert sp.gate.gain < 1 and not any(sp.gate.want() for _ in range(10))
print('host cost model: equals cost() with no host overhead; expensive rounds stop speculation; cost() untouched')
print('ALL OK')
