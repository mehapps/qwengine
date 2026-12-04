"""CPU, tokenizer only: random logits + grammar masks -> always valid output. response_format JSON (thinking off / on),
tool_choice auto (lazy: free text untouched, a <tool_call> is held to the declared tools' schemas), forced calls
(required / named, thinking on / off, parallel or not, reasoning budget), custom-tool regex, and chat.Parser on Qwen4's
XML calls. Adapted from inkgine's test_grammar + test_api 4.
Run: PATH=$PWD/.venv/bin:$PATH python tests/test_grammar.py"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import chat
import grammar
from engine import MODEL_DIR

tok = chat.Tok(MODEL_DIR)
enc = tok.encode
V = grammar.VOCAB
SCHEMA = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'population_millions': {'type': 'number'},
                                           'tags': {'type': 'array', 'items': {'enum': ['a', 'b']}}},
          'required': ['city', 'population_millions'], 'additionalProperties': False}


def sample(lg, g):
    return int(torch.softmax(lg, -1).multinomial(1, generator=g))


def call_ids(name, args):
    """A call's tokens exactly as the encoder renders them (<tool_call> "\\n", the body, </tool_call>)."""
    segs = chat._Encoder(tok)._tool_call_segments({'name': name, 'arguments': args}, trainable=False)
    return [t for s in segs for t in tok.encode(s.text, s.allow_special)]


def run(rf, in_text, seed, bias=None, max_steps=400):
    g = torch.Generator().manual_seed(seed)
    c = grammar.Json(grammar.compile_format(tok, rf), in_text)
    p = chat.Parser(tok, think=not in_text)
    out, ids = [], []
    for _ in range(max_steps):
        lg = torch.randn(V, generator=g) * 3
        if bias:
            bias(lg, ids)
        c.mask(lg)
        t = sample(lg, g)
        c.accept(t)
        ids.append(t)
        out += [d[1] for d in p.feed(t) if d[0] == 'content']
        if c.done:
            return ''.join(out), ids
    raise AssertionError(f'grammar did not finish in {max_steps} steps: {"".join(out)[:200]!r}')


def favor_close(lg, ids):  # random logits rarely close strings/arrays; nudge so outputs stay short
    for s in ('"', '}', ']', '",', '1', '.'):
        lg[enc(s)[0]] += 15  # (vs ~248k random logits of scale 3)


for seed in range(20):
    s, ids = run({'type': 'json_schema', 'json_schema': {'name': 'c', 'schema': SCHEMA, 'strict': True}}, True, seed,
                 favor_close)
    d = json.loads(s)
    assert set(d) <= {'city', 'population_millions', 'tags'} and isinstance(d['city'], str), d
    assert isinstance(d['population_millions'], (int, float)) and not isinstance(d['population_millions'], bool), d
    assert all(x in ('a', 'b') for x in d.get('tags', [])), d
    assert ids[-1] == chat.IM_END and all(i < chat.FIRST_SPECIAL for i in ids[:-1]), ids
print(f'json_schema, thinking off: 20/20 valid; e.g. {s[:100]!r}')
for seed in range(5):
    s, _ = run({'type': 'json_object'}, True, seed, favor_close)
    assert isinstance(json.loads(s), dict)
print('json_object: 5/5 valid dict; e.g.', repr(s[:80]))


def think_then(lg, ids):  # thinking on: the model "wants" to stop or call right away, then reasons, then ends it
    favor_close(lg, ids)
    lg[[*chat.EOS, chat.TOOL_O]] += 100  # (must be overridden while reasoning)
    if len(ids) == 30:
        lg[chat.THINK_C] += 1000


s, ids = run({'type': 'json_schema', 'json_schema': {'schema': SCHEMA}}, False, 7, think_then)
i = ids.index(chat.THINK_C)
assert i == 30 and not set(ids[:i]) & {*chat.EOS, chat.TOOL_O} and ids[-1] == chat.IM_END, ids
json.loads(s)
print(f'thinking on: reasoning {i} tokens free (no EOS, no call), then </think> + JSON: {s[:80]!r}')

# tool_choice auto: lazy grammar.ToolCall --------------------------------------------------------------------------
BASH = {'type': 'function', 'function': {'name': 'Bash', 'parameters': {
    'type': 'object', 'properties': {'command': {'type': 'string'}, 'description': {'type': 'string'},
                                     'timeout': {'type': 'number'}}, 'required': ['command'], 'additionalProperties': False}}}
READ = {'type': 'function', 'function': {'name': 'Read', 'parameters': {
    'type': 'object', 'properties': {'file_path': {'type': 'string'}}, 'required': ['file_path']}}}
AUTO = [BASH, READ]


def allowed(c, t):
    row = torch.zeros(V)
    c.mask(row)
    return bool(torch.isfinite(row[t]))


def feed(c, ids, p=None):
    for t in ids:
        assert allowed(c, t), (tok.decode([t]), c.state)
        c.accept(t)
        if p is not None:
            p.feed(t)


assert grammar.compile_tools(tok, AUTO, 'none', True) is None and grammar.compile_tools(tok, None, 'auto', True) is None
c = grammar.ToolCall(grammar.compile_tools(tok, AUTO, 'auto', True))
assert c.state == 'free' and not c.done
g = torch.Generator().manual_seed(0)
for t in enc('Let me look.') + [chat.THINK_C] + enc('Sure: done.'):  # free text / reasoning: untouched
    lg = torch.randn(V, generator=g)
    assert torch.equal(c.mask(lg.clone()), lg) and allowed(c, chat.IM_END) and allowed(c, chat.TOOL_O)
    c.accept(t)
# a call: only declared names, only their parameters (the inkgine live failure, in XML: an out-of-schema key), only
# </function> then </tool_call> at the end
c.accept(chat.TOOL_O)
assert c.state == 'json'
feed(c, enc('\n<function='))
assert not allowed(c, enc('Grep')[0]) and allowed(c, enc('B')[0]) and not allowed(c, chat.IM_END)
feed(c, enc('Bash>\n<parameter=command>\nls -la\n</parameter>\n'))
assert c.m.accept_string('<parameter=timeout_ms>') is False  # (additionalProperties false)
assert c.m.accept_string('<parameter=timeout>\n30') and c.m.accept_string('\n</parameter>\n')
assert not allowed(c, chat.TOOL_C)
feed(c, enc('</function>\n'))
assert [t for t in range(V) if allowed(c, t)] == [chat.TOOL_C]
c.accept(chat.TOOL_C)
assert c.state == 'free' and not c.done
c = grammar.ToolCall(grammar.compile_tools(tok, AUTO, 'auto', True))
feed(c, [chat.TOOL_O] + enc('\n<function=Read>\n<parameter=file_path>\n'))
assert not c.m.accept_string('/a\n</parameter>\n<parameter=command>')  # (another tool's parameter)


CLOSE = enc('\n</parameter>\n</function>\n')


def closer(lg, ids):  # a value closes now and then: after a prefix of CLOSE, its next token gets a big boost
    k = next(k for k in range(len(CLOSE) - 1, -1, -1) if k == 0 or ids[-k:] == CLOSE[:k])
    lg[CLOSE[k]] += 40 if k else 12


def auto_run(parallel, seed, max_steps=800):  # random logits that "want" calls: always valid ones
    c = grammar.ToolCall(grammar.compile_tools(tok, AUTO, 'auto', True, parallel))
    p, ids, g = chat.Parser(tok, tools=AUTO), [], torch.Generator().manual_seed(seed)
    for _ in range(max_steps):
        lg = torch.randn(V, generator=g) * 3
        favor_close(lg, ids)
        closer(lg, ids)
        lg[chat.TOOL_O] += 30 if c.state == 'free' and len(p.tool_calls) < 3 and len(ids) > 5 else -30
        lg[chat.IM_END] += 30 if len(p.tool_calls) >= 3 else -30
        c.mask(lg)
        t = sample(lg, g)
        c.accept(t)
        ids.append(t)
        p.feed(t)
        if c.done or t == chat.IM_END:
            return c, p, ids
    raise AssertionError('no end')


for seed in range(6):
    par = seed % 2 == 0
    c, p, ids = auto_run(par, seed)
    assert len(p.tool_calls) == (3 if par else 1) and c.done == (not par), (p.tool_calls, c.state)
    for call in p.tool_calls:
        a = json.loads(call['arguments'])
        assert call['name'] in ('Bash', 'Read') and isinstance(a, dict), call
        if call['name'] == 'Bash':
            assert set(a) <= {'command', 'description', 'timeout'} and all(
                isinstance(v, str) if k != 'timeout' else isinstance(v, (int, float)) for k, v in a.items()), call
        else:
            assert set(a) <= {'file_path'} and all(isinstance(v, str) for v in a.values()), call
print(f'tool_choice auto: free text untouched, calls held to the declared names / parameters, 6/6 random runs valid '
      f'(parallel: 3 calls; off: done after 1), e.g. {str(p.tool_calls[0])[:100]}')

# forced tool_choice (inkgine test_api 4): required / named, thinking on / off, parallel or not ---------------------
TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'parameters': {
    'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}, 'required': ['city'],
    'additionalProperties': False}}},
    {'type': 'function', 'function': {'name': 'get_time', 'parameters': {}}}]


def tool_run(choice, think, parallel, seed, think_max=None):
    c = grammar.ToolCall(grammar.compile_tools(tok, TOOLS, choice, think, parallel), think_max=think_max)
    p, ids, g = chat.Parser(tok, think=think, tools=TOOLS), [], torch.Generator().manual_seed(seed)
    for _ in range(400):
        lg = torch.randn(V, generator=g) * 3
        favor_close(lg, ids)
        closer(lg, ids)
        lg[[*chat.EOS]] += 20  # the model "wants" to answer in text and stop: must be overridden
        lg[chat.THINK_C] += 100 if len(ids) == 20 else 0
        c.mask(lg)
        t = sample(lg, g)
        c.accept(t)
        ids.append(t)
        p.feed(t)
        if c.done or c.state == 'free':
            return c, p, ids
    raise AssertionError('no call in 400 tokens')


for seed in range(12):
    choice = 'required' if seed % 2 else {'type': 'function', 'function': {'name': 'get_weather'}}
    think, par = seed % 3 == 0, seed % 4 < 2
    c, p, ids = tool_run(choice, think, par, seed)
    named = isinstance(choice, dict)  # (a named function: one call, whatever parallel_tool_calls says)
    assert len(p.tool_calls) == 1 and c.done == (not par or named), (p.tool_calls, c.state)
    call, args = p.tool_calls[0], json.loads(p.tool_calls[0]['arguments'])
    assert call['name'] in ('get_weather', 'get_time') and (seed % 2 or call['name'] == 'get_weather'), call
    if call['name'] == 'get_weather':
        assert set(args) <= {'city', 'days'} and isinstance(args.get('city', ''), str) and \
            isinstance(args.get('days', 0), int), args
    assert not set(ids) & set(chat.EOS) and (chat.THINK_C in ids) == think, (seed, think, tok.decode(ids)[:300])
    i = ids.index(chat.TOOL_O)  # no answer text: reasoning (thinking on), then the call right away
    assert (ids[i - 1] == chat.THINK_C) if think else i == 0, ids[:i + 2]
# reasoning budget (inkgine window g2 11-23: a model that wanted a text answer reasoned until max_tokens)
c, p, ids = tool_run('required', True, False, 99, think_max=7)
assert ids.index(chat.THINK_C) == 7 and len(p.tool_calls) == 1, ids[:10]
for bad in ('bogus', {'type': 'function', 'function': {'name': 'nope'}}):
    try:
        grammar.compile_tools(tok, TOOLS, bad, True)
        raise AssertionError(bad)
    except ValueError:
        pass
assert grammar.compile_tools(tok, TOOLS, 'auto', True).lazy and grammar.compile_tools(tok, [], 'auto', True) is None
# a named tool_choice ends the reply after its call, even with parallel calls on; required: more calls may follow
call = call_ids('Read', {'file_path': '/a'})
n = grammar.ToolCall(grammar.compile_tools(tok, AUTO, {'type': 'function', 'function': {'name': 'Read'}}, False, True))
feed(n, call)
r = grammar.ToolCall(grammar.compile_tools(tok, AUTO, 'required', False, True))
feed(r, call)
assert n.done and not r.done and r.state == 'free'
print('forced tool_choice: 12/12 valid calls (required / named, thinking on/off, parallel on/off), reasoning budget, '
      'named = one call, required = parallel calls go on')

# custom tool with a regex format: the pattern holds the call's raw input (server.chat_tools declares it)
CT = {'type': 'function', 'function': {'name': 'patch', 'parameters': {'type': 'object', 'required': ['input'], 'properties': {
    'input': {'type': 'string', 'pattern': '^[a-z]+-[0-9]{2}$'}}}}}
f = grammar.compile_tools(tok, [CT], 'required', think=False)


def call_ok(inp):
    m = grammar.xgr.GrammarMatcher(f.grammar, override_stop_tokens=[chat.TOOL_C])
    return m.accept_string(tok.decode(call_ids('patch', {'input': inp})[1:-1])) and m.accept_token(chat.TOOL_C)


assert call_ok('ab-12') and not call_ok('AB-1x') and not call_ok('ab-123')
print('custom tool regex enforced')

# chat.Parser on XML calls ------------------------------------------------------------------------------------------


def parse(ids, tools=AUTO, think=False):
    p, out = chat.Parser(tok, think=think, tools=tools), []
    for t in ids:
        out += p.feed(t)
    return p, out


ARGS = [{'command': 'ls -la\nwc -l *', 'timeout': 30}, {'command': '{"a": 1}', 'description': 'say "hi" </x> 🚀 é'},
        {}, {'command': ' spaces ', 'timeout': 1.5}]
for args in ARGS:
    ids = enc('Running it.') + call_ids('Bash', args) + [chat.IM_END]
    p, out = parse(ids)
    kinds = [d[0] for d in out]
    i = kinds.index('call_start')
    assert set(kinds[:i]) == {'content'} and ''.join(d[1] for d in out[:i]) == 'Running it.' and kinds[-1] == 'call_end'
    streamed = ''.join(d[1] for d in out if d[0] == 'call_args')
    assert streamed == p.tool_calls[0]['arguments'] and json.loads(streamed) == args, (args, out)
    assert len([k for k in kinds if k == 'call_args']) == len(args) + 1  # (one piece per parameter, then '}')
# schema types: a string parameter stays a string; untyped values are JSON when they parse
p, _ = parse(call_ids('Read', {'file_path': '123'}) + call_ids('Other', {'n': 7, 'o': {'a': [1]}, 's': 'x'}))
assert [json.loads(c['arguments']) for c in p.tool_calls] == [{'file_path': '123'}, {'n': 7, 'o': {'a': [1]}, 's': 'x'}]
# reasoning, then parallel calls with text between; deltas add up
ids = enc('Need both.') + [chat.THINK_C] + call_ids('Read', {'file_path': '/a'}) + enc(' and ') + \
    call_ids('Read', {'file_path': '/b'}) + [chat.IM_END]
p, out = parse(ids, think=True)
assert ''.join(d[1] for d in out if d[0] == 'reasoning') == 'Need both.' and \
    ''.join(d[1] for d in out if d[0] == 'content') == ' and ' and len(p.tool_calls) == 2
# never an empty call: no function line / no name -> the raw text as content; cut short: before the name -> text,
# after it -> the call with what streamed
for body in ('oops not a call', '\n<function=>\n</function>\n', '<function=Read>\n</function>\n'):
    p, out = parse([chat.TOOL_O] + enc(body) + [chat.TOOL_C])
    assert not p.tool_calls and out == [('content', '<tool_call>' + body + '</tool_call>')], (body, out)
full = call_ids('Bash', {'command': 'ls', 'timeout': 5})
p, out = parse(full[:4] + [chat.IM_END])
assert not p.tool_calls and [d[0] for d in out] == ['content'], out
k = max(k for k in range(len(full)) if tok.decode(full[:k]).count('</parameter>') == 1)  # (inside the 2nd value)
p, out = parse(full[:k] + [chat.IM_END])
assert len(p.tool_calls) == 1 and json.loads(p.tool_calls[0]['arguments']) == {'command': 'ls'}, (p.tool_calls, out)
# incremental parsing == whole: random token splits don't matter (multi-byte chars inside a parameter)
ids = call_ids('Bash', {'command': '日本語 🚀🔥 ü\n' * 3})
p, out = parse(ids)
assert json.loads(p.tool_calls[0]['arguments']) == {'command': '日本語 🚀🔥 ü\n' * 3}
print('chat.Parser: XML calls stream per parameter (pieces add up to arguments), schema types, parallel calls, '
      'malformed -> text, cut short -> streamed call')

try:
    grammar.compile_format(tok, {'type': 'xml'}); raise SystemExit('no error for bad type')
except ValueError as e:
    print('bad type ->', e)
print('ALL OK')
