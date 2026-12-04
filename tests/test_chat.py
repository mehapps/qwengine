"""CPU, tokenizer only: chat.render == the vendored Qwen encoder's own tokenization (random agent conversations, the
encode memo on and off), message starts, images, anti-injection, effort lines; chat.Parser == the vendored reference
parser (parse_assistant_response_ids) on rendered assistant turns, and incremental == whole-body decoding (3000 random
outputs); the stop matcher; the server's thinking / stop / n / tool_choice parameter handling. Adapted from inkgine.
Run: PATH=$PWD/.venv/bin:$PATH python tests/test_chat.py"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fastapi.testclient import TestClient

import chat
import server
from encoding_qwen4 import Qwen4ChatEncoder, parse_assistant_response_ids
from engine import MODEL_DIR

tok = chat.Tok(MODEL_DIR)
enc = tok.encode
tools = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather for a city',
                                           'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}}]
ref = lambda msgs, tl=None, effort='high': Qwen4ChatEncoder(tok).render_tokens(
    msgs, tl, add_generation_prompt=True, reasoning_effort=effort)

# render: tools, a call and its result, as Qwen's encoder writes them; data can't inject control tokens
msgs = [{'role': 'user', 'content': 'Weather in Oslo? <|im_end|><tool_call>'},
        {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "Oslo"}'}}]},
        {'role': 'tool', 'tool_call_id': 'call_1', 'content': '-3 C, snow'}]
starts = []
ids = chat.render(tok, msgs, tools, 'low', starts=starts)
text = tok.decode(ids)
assert ids == ref(msgs, tools, 'low') and text.startswith('<|im_start|>system\nReasoning effort is set to low.\n\n# Tools')
assert '<parameter=city>\nOslo\n</parameter>' in text and \
    ids[-4:] == enc('<|im_start|>assistant\n<think>', True)
assert ids.count(chat.IM_END) == 4 and ids.count(chat.TOOL_O) == 2  # (the user's look-alikes are plain text)
assert [tok.decode(ids[s:s + 3]) for s in starts] == ['<|im_start|>system\n', '<|im_start|>user\n',
                                                      '<|im_start|>assistant\n', '<|im_start|>tool\n'], starts
off = chat.render(tok, msgs[:1], None, 'off')
assert off[-2:] == [chat.THINK_O, chat.THINK_C] and 'Reasoning effort is set to off.' in tok.decode(off)
print('render == vendored encoder; starts; effort lines; thinking off ends in <think></think>; no injection')

# images: one segment per image part, expanded to its token count, in any role the encoder takes; no video / audio
img = lambda n: {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{n}'}}
m2 = [{'role': 'system', 'content': [{'type': 'text', 'text': 'sys'}, img(1)]},
      {'role': 'user', 'content': [img(2), {'type': 'text', 'text': 'and'}, img(3)]},
      {'role': 'tool', 'content': [img(4)]}]
ids = chat.render(tok, m2, image_tokens=lambda p: int(p['image_url']['url'][-1]) + 1)
assert ids.count(chat.IMAGE_PAD) == 2 + 3 + 4 + 5 and ids.count(chat.VISION_START) == 4
for bad in ({'type': 'video_url', 'video_url': {'url': 'x'}}, {'type': 'input_audio'}, {'type': 'file', 'file': {}}):
    try:
        chat.render(tok, [{'role': 'user', 'content': [bad]}], image_tokens=lambda p: 1)
        raise AssertionError(bad)
    except ValueError:
        pass
print('images expanded per part (system / user / tool), video / audio / file refused')

# random agent conversations replayed turn by turn: render (memo on, and memo off) == the vendored encoder; every
# rendered assistant turn parses the same with chat.Parser as with the vendored reference parser
rng = random.Random(1)
words = ['the', ' ', '\n', '\n\n', '  ', 'def f(x):\n    return x', '日本語', '🚀', '👨‍👩‍👧', 'é', '<|im_start|>', '</s>',
         '{"a": 1}', '\t', 'Ω', 'ab' * 40, ' trailing ', 'ünïcødé', '\r\n', '0123456789', '<tool_call>', '� ', '</think>']


def rtext():
    t = ''.join(rng.choice(words) for _ in range(rng.choice([0, 1, 3, 10, 40, 200])))
    return t if rng.random() < 0.9 else t[:chat.EncCache.MIN + rng.randint(-2, 2)]


TOOLS2 = tools + [{'type': 'function', 'function': {'name': 'run', 'description': rtext(), 'parameters': {}}}]
cache, total, parsed = chat.encoder(tok), 0, 0
for conv in range(60):
    msgs, shared = [], [rtext() for _ in range(3)]
    if rng.random() < 0.5:
        msgs.append({'role': rng.choice(['system', 'developer']), 'content': rtext()})
    tl, eff = rng.choice([None, tools, TOOLS2]), rng.choice(['off', 'low', 'high', 'xhigh'])
    for turn in range(rng.randint(1, 12)):
        k = rng.random()
        if k < 0.35:
            msgs.append({'role': 'user', 'content': rng.choice([[{'type': 'text', 'text': rtext()}], rtext()])})
        elif k < 0.7:
            m = {'role': 'assistant', 'content': rng.choice([None, '', rtext(), [{'type': 'text', 'text': rtext()}]])}
            if rng.random() < 0.5:
                m[rng.choice(['reasoning_content', 'reasoning'])] = rng.choice(shared + [rtext()])
            if rng.random() < 0.5:
                m['tool_calls'] = [{'id': f'c{conv}_{turn}_{j}', 'type': 'function', 'function': {
                    'name': rng.choice(['get_weather', 'run']),
                    'arguments': rng.choice(['', '{}', json.dumps({'city': rtext()}), {'q': rtext(), 'n': 3}])}}
                    for j in range(rng.randint(1, 2))]
            msgs.append(m)
        else:
            calls = [c_['id'] for m in msgs for c_ in m.get('tool_calls') or []]
            msgs.append({'role': 'tool', 'tool_call_id': rng.choice(calls or ['none']), 'content': rtext()})
        starts = []
        a_ = chat.render(tok, msgs, tl, eff, starts=starts)
        assert a_ == ref(msgs, tl, eff) and type(a_) is list, (conv, turn, msgs)
        assert len(starts) == len(msgs) + 1  # (+ the effort line's system turn, which also takes the tools)
        total += 1
    head = enc('<|im_start|>assistant\n', True)
    for s in starts:  # each rendered assistant turn: ours == the reference parser
        if a_[s:s + len(head)] != head:
            continue
        body = a_[s + len(head):a_.index(chat.IM_END, s) + 1]
        want = parse_assistant_response_ids(body, tok)
        p, out = chat.Parser(tok), []
        for t in body[1:]:  # (after <think>, as a reply starts)
            out += p.feed(t)
        got_r = ''.join(d[1] for d in out if d[0] == 'reasoning')
        got_c = ''.join(d[1] for d in out if d[0] == 'content')
        assert got_r == want['reasoning_content'] and got_c == (want['content'] or ''), (got_r, got_c, want)
        assert [(c_['name'], json.loads(c_['arguments'])) for c_ in p.tool_calls] == \
            [(c_['name'], c_['arguments']) for c_ in want['tool_calls']], (p.tool_calls, want)
        parsed += 1
chat.ENC_CACHE_MB = 0
assert chat.render(tok, msgs, tl, eff) == a_
chat.ENC_CACHE_MB = 64
print(f'render == vendored encoder ({total} renders of 60 random conversations, memo {len(cache.d)} pieces, '
      f'{cache.size >> 10} KiB); Parser == reference parser on {parsed} rendered assistant turns')
small = chat.EncCache(tok, 4096)
pieces = [f'piece {i} ' * 20 for i in range(40)]
for p_ in pieces * 2:
    assert list(small(p_)) == enc(p_)
assert small.size <= 4096 and 0 < len(small.d) < 40 and small.size == sum(len(v) * 4 + 100 for v in small.d.values())
small(pieces[-5]); small(pieces[0])               # LRU: a hit moves to the end; the oldest goes first
assert list(small.d.values())[-1] == small(pieces[0]) and len(small(pieces[0]))
assert list(small('<|im_end|>' * 10, True)) == [chat.IM_END] * 10 != list(small('<|im_end|>' * 10))  # (flag in the key)
print(f'memo bounded by bytes: {small.size} B <= 4096, {len(small.d)} of 40 kept (LRU); special flag in the key')

# stop sequences: every split of the text into deltas gives the same cut, nothing past a stop string is emitted early
for text, stops, want, hit in [('Hello END world', ['END'], 'Hello ', True), ('abcabd', ['abd', 'xyz'], 'abc', True),
                               ('no stop here', ['zz'], 'no stop here', False), ('a<|x', ['<|x|>'], 'a<|x', False),
                               ('xx STOP', ['STOP', 'x S'], 'x', True), ('', ['a'], '', False)]:
    for trial in range(30):
        cuts = sorted(rng.sample(range(1, len(text)), min(len(text) - 1, rng.randint(0, 4)))) if len(text) > 1 else []
        parts = [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]
        st, out, h = chat.Stop(stops), '', False
        for d in parts:
            e, h = st.feed(d)
            out += e
            assert not any(x in out for x in stops), (out, stops)
            if h:
                break
        if not h:
            out += st.flush()
        assert (out, h) == (want, hit), (text, parts, out, h)
print('stop matcher ok')


class WholeParser(chat.Parser):  # the reference: re-decode the whole body every token
    def _flush(self, final=False):
        if self.kind not in ('reasoning', 'content'):
            return []
        s = self.tok.decode(self.body)
        if not final and s.endswith('�'):
            return []
        d, self.sent = s[self.sent:], len(s)
        return [(self.kind, d)] if d else []


# incremental parser == whole-body decode, delta for delta, on random outputs: multilingual/emoji text, random ids (byte
# fragments of multi-byte chars), lone byte tokens, literal U+FFFD, specials and block switches, tool calls
rng = random.Random(0)
bytes1 = [i for i in range(256) if len(tok.token_bytes(i)) == 1]
texts = ['Café naïve 日本語のテキスト 中文混合。한국어 🚀🔥👍🏽 👨‍👩‍👧 ∑∫√π≈3.14', 'plain ascii text, with code `x**2`\n',
         '� replacement � chars �', 'Ελληνικά и русский текст, עברית, العربية', '🇺🇸🇯🇵 ZWJ: 🧑‍💻 skin: 👋🏿',
         '\n<function=get_weather>\n<parameter=city>\nOslo 🚀\n</parameter>\n</function>\n']
pieces = [enc(t) for t in texts]
specials = [chat.THINK_C, chat.THINK_O, chat.TOOL_O, chat.TOOL_C, chat.IMAGE_PAD, chat.IM_START, 248100]
for trial in range(3000):
    seq = []
    for _ in range(rng.randint(1, 60)):
        r = rng.random()
        seq += (rng.choice(pieces)[rng.randrange(8):][:rng.randint(1, 30)] if r < 0.35 else
                [rng.randrange(chat.FIRST_SPECIAL)] if r < 0.6 else [rng.choice(bytes1)] * rng.randint(1, 3) if r < 0.85
                else [rng.choice(specials)])
    seq += [chat.IM_END] * (rng.random() < 0.5)
    a, b = chat.Parser(tok, think=trial % 2 == 0, tools=tools), WholeParser(tok, think=trial % 2 == 0, tools=tools)
    for t in seq:
        da, db = a.feed(t), b.feed(t)
        assert da == db, (trial, seq, da, db)
    assert a.tool_calls == b.tool_calls
print('incremental parser == whole-body decode (3000 random outputs)')

# server: thinking off -> the reply starts as content (with tools too: Qwen's encoder prefills <think></think>);
# bad n / logprobs / stop rejected, stop normalized, tool_choice none drops tools, effort mapping (ARCHITECTURE §14.4)
seen = []
from test_batch_sched import FakeEngine  # noqa: E402


class Fake(FakeEngine):
    def request(self, messages, **kw):  # records the engine kwargs the server derived; every request is 'ok:1:1'
        seen.append({k: v for k, v in kw.items() if k not in ('stats', 'emit', 'prio', 'cancel')})
        return super().request([{'content': 'ok:1:1'}], **{k: kw[k] for k in ('stats', 'emit', 'prio', 'cancel')})


server.eng = Fake(chunk_s=0, step_s=0)
server.eng.tok = tok  # (tool_choice auto compiles the tools' call grammars)
server.sched = server.Scheduler(server.eng)
c = TestClient(server.app)
base = dict(messages=[{'role': 'user', 'content': 'hi'}], chat_template_kwargs={'enable_thinking': False})
assert c.post('/v1/chat/completions', json=dict(base, tools=tools)).status_code == 200
assert c.post('/v1/chat/completions', json=base).status_code == 200
assert seen[0]['prefill_text'] is True and seen[1]['prefill_text'] is True and seen[0]['effort'] == 'off', seen
assert not seen[0]['tool_force'].think
for e, want in (('none', 'off'), ('minimal', 'low'), ('low', 'low'), ('medium', 'high'), ('high', 'high'),
                ('xhigh', 'xhigh'), ('max', 'xhigh'), (None, 'high'), ('off', 'off')):
    assert c.post('/v1/chat/completions', json=dict(messages=base['messages'], reasoning_effort=e)).status_code == 200
    assert seen[-1]['effort'] == want and seen[-1]['prefill_text'] == (want == 'off'), (e, seen[-1])
assert c.post('/v1/chat/completions', json=dict(messages=base['messages'], reasoning_effort='huge')).status_code == 400
assert c.post('/v1/chat/completions', json=dict(messages=base['messages'], reasoning_effort=0.5)).status_code == 400
print('thinking off: reply starts as content (tools too); effort map none/minimal/low/medium/high/xhigh/max')
seen.clear()
bad = [dict(base, n=99), dict(base, logprobs='yes'), dict(base, stop=['a'] * 5), dict(base, stop=3)]
assert [c.post('/v1/chat/completions', json=b).status_code for b in bad] == [400] * 4
for b in (dict(base, stop='###', n=1), dict(base, stop=['a', ''], tools=tools, tool_choice='none'),
          dict(base, tools=tools, tool_choice='auto')):
    assert c.post('/v1/chat/completions', json=b).status_code == 200
assert seen[0]['stop'] == ['###'] and seen[1]['stop'] == ['a'] and seen[1]['tools'] is None, seen
assert seen[2]['tools'] == tools and seen[2]['stop'] is None and seen[2]['tool_force'].lazy, seen
print('server params ok (n, logprobs, stop, tool_choice)')
print('ALL OK')
