"""Prompt rendering and output parsing for Qwen4, on token ids.

The chat format is Qwen's own encoder (encoding_qwen4.py, vendored unchanged): it turns messages + tools into segments,
each tokenized on its own, with special tokens recognized only in the protocol's scaffolding (never in user data).
Tokenization is tiktoken over the checkpoint's tiktoken.model (no remote-code tokenizer class at runtime).

Model output after the generation prompt `<|im_start|>assistant\n<think>` (thinking off: `...<think></think>`):
reasoning text, `</think>`, the answer text, then any number of tool calls, then `<|im_end|>`. A tool call is
`<tool_call>` (one token) + "\n<function=NAME>\n" + per argument "<parameter=KEY>\nVALUE\n</parameter>\n" +
"</function>\n" + `</tool_call>` (one token): encoding_qwen4.py `_tool_call_segments` and `_TOOLCALL_RE` /
`_PARAMETER_RE`. Values are raw text for string parameters, else JSON (qwen4_detector.py `_decode_value`).
"""
import hashlib
import json
import os
import re
import threading
from array import array
from collections import OrderedDict

import tiktoken
from tiktoken.load import load_tiktoken_bpe

from encoding_qwen4 import EncodeSegment, Qwen4ChatEncoder

VOCAB = 248320  # 248,044 BPE tokens + 276 special / reserved ids (lm_head rows)
FIRST_SPECIAL = 248044
ENDOFTEXT, IM_START, IM_END = 248044, 248045, 248046
VISION_START, VISION_END, IMAGE_PAD = 248053, 248054, 248056
TOOL_O, TOOL_C, THINK_O, THINK_C = 248058, 248059, 248068, 248069
EOS = (IM_END, ENDOFTEXT)  # generation_config.json eos_token_id
NAMES = {'<|endoftext|>': ENDOFTEXT, '<|im_start|>': IM_START, '<|im_end|>': IM_END, '<|vision_start|>': VISION_START,
         '<|vision_end|>': VISION_END, '<|image_pad|>': IMAGE_PAD, '<tool_call>': TOOL_O, '</tool_call>': TOOL_C,
         '<think>': THINK_O, '</think>': THINK_C}
# API reasoning_effort -> the encoder's effort (ARCHITECTURE §14.4); the encoder writes it as a system line
EFFORT = {'none': 'off', 'off': 'off', 'minimal': 'low', 'low': 'low', 'medium': 'high', 'high': 'high',
          'xhigh': 'xhigh', 'max': 'xhigh'}
DEFAULT_EFFORT = 'high'


class Tok:
    """tiktoken BPE for Qwen4, built as the HF repo's tokenization_qwen4.py builds it (Apache-2.0, the Qwen team):
    tiktoken.model ranks, its pre-tokenizer regex, special ids from 248,044 named by tokenizer_config.json."""
    PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
           r"|\s*[\r\n]+|\s+(?!\S)|\s+")

    def __init__(self, model_dir):
        ranks = load_tiktoken_bpe(os.path.join(model_dir, 'tiktoken.model'))
        with open(os.path.join(model_dir, 'tokenizer_config.json')) as f:
            named = {int(k): v['content'] for k, v in json.load(f)['added_tokens_decoder'].items()}
        n = len(ranks)
        special = {named.get(i, f'<|reserved_token_{i}|>'): i for i in range(n, VOCAB)}
        self.bpe = tiktoken.Encoding(name='qwen4', pat_str=self.PAT, mergeable_ranks=ranks, special_tokens=special)
        if n != FIRST_SPECIAL or self.bpe.n_vocab != VOCAB or any(special.get(k) != v for k, v in NAMES.items()):
            raise ValueError(f'unexpected Qwen4 vocabulary in {model_dir}')

    def encode(self, s, special=False):
        """special=False: special-token text stays plain bytes (user data can't inject control tokens)."""
        return self.bpe.encode(s, allowed_special='all') if special else self.bpe.encode(s, disallowed_special=())

    def tokenize_segment(self, text, *, allow_special=False):  # encoding_qwen4.TokenizerProtocol
        return self.encode(text, allow_special)

    def decode(self, ids):
        """Bytes -> text with U+FFFD for incomplete / invalid UTF-8 (so a cut multi-byte char ends in U+FFFD)."""
        return self.bpe.decode(list(ids))

    def token_bytes(self, t):
        return self.bpe.decode_single_token_bytes(t)


ENC_CACHE_MB = int(os.environ.get('QW_TOK_CACHE_MB', 64))  # render's encode memo (0 = off)


class EncCache:
    """tok.encode memo for render: blake2b(text, special) -> int32 ids, LRU bounded by bytes. Exact: the encoder
    tokenizes every segment on its own, so a segment's ids depend on its text and flag alone. An agent turn re-sends
    the whole history: only the new parts get tokenized."""
    MIN = 64  # shorter pieces: encoding is cheaper than the bookkeeping

    def __init__(self, tok, cap):
        self.tok, self.cap, self.size, self.d, self.lock = tok, cap, 0, OrderedDict(), threading.Lock()

    def __call__(self, s, special=False):
        if len(s) < self.MIN:
            return self.tok.encode(s, special)
        k = hashlib.blake2b(s.encode('utf-8', 'surrogatepass') + bytes([special]), digest_size=16).digest()
        with self.lock:
            v = self.d.get(k)
            if v is not None:
                self.d.move_to_end(k)
                return v
        v = array('i', self.tok.encode(s, special))
        n = len(v) * 4 + 100  # (+ key and dict entry)
        if n <= self.cap:
            with self.lock:
                if k not in self.d:
                    self.d[k], self.size = v, self.size + n
                    while self.size > self.cap:
                        self.size -= len(self.d.popitem(last=False)[1]) * 4 + 100
        return v


_ENC = {}  # id(tok) -> (tok, EncCache) (the tok reference keeps the id from being reused)


def encoder(tok):
    if not ENC_CACHE_MB:
        return tok.encode
    e = _ENC.get(id(tok))
    if e is None:
        e = _ENC[id(tok)] = (tok, EncCache(tok, ENC_CACHE_MB << 20))
    return e[1]


class _Encoder(Qwen4ChatEncoder):
    """The vendored encoder, except that an image part becomes one segment carrying its part, which render expands to
    the image's token count; video / audio parts are refused (text and images only)."""

    def _render_content(self, segs, content, tag, *, trainable):
        if not isinstance(content, list):
            return super()._render_content(segs, content, tag, trainable=trainable)
        for part in content:
            t = part.get('type') if isinstance(part, dict) else None
            if t in ('image', 'image_url'):
                s = EncodeSegment('<|vision_start|><|image_pad|><|vision_end|>', True, False, f'{tag}/image')
                s.part = part
                segs.append(s)
            elif t in ('video', 'video_url', 'audio', 'audio_url', 'input_audio'):
                raise ValueError(f'unsupported content part type {t!r}')
            else:
                super()._render_content(segs, [part], tag, trainable=trainable)


def render(tok, messages, tools=None, effort=DEFAULT_EFFORT, image_tokens=None, starts=None):
    """-> list of ids, ending in the generation prompt. effort: off / low / high / xhigh. image_tokens(part) -> number
    of LM tokens of an image part. starts: a list that gets each message's start position (its <|im_start|>; includes
    the system turns the encoder adds for effort and tools). ValueError on a message the encoder can't take."""
    enc, ids = encoder(tok), []
    for s in _Encoder(tok).encode(messages, tools, add_generation_prompt=True, reasoning_effort=effort):
        part = getattr(s, 'part', None)
        if part is not None:
            if image_tokens is None:
                raise ValueError('images are not supported here')
            ids += [VISION_START] + [IMAGE_PAD] * image_tokens(part) + [VISION_END]
            continue
        if starts is not None and s.tag.endswith('/role') and s.text.startswith('<|im_start|>'):
            starts.append(len(ids))
        ids.extend(enc(s.text, s.allow_special))
    return ids


# tool-call body (encoding_qwen4.py _TOOLCALL_RE / _PARAMETER_RE; the body is the text between the <tool_call> and
# </tool_call> tokens). Parameters also parse without the newlines around the value, which the qwen_xml grammar
# (grammar.py) allows too.
CALL_RE = re.compile(r'\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n', re.S)
FUNC_RE = re.compile(r'\r?\n<function=(.*?)>\r?\n', re.S)
PARAM_RE = re.compile(r'\s*<parameter=(?P<key>.*?)>\r?\n?(?P<value>.*?)\r?\n?</parameter>', re.S)


def _schema_type(schema):
    """Small JSON-Schema type inference (qwen4_detector.py, Apache-2.0, the Qwen team)."""
    if not isinstance(schema, dict):
        return None
    direct = schema.get('type')
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(x).lower() for x in direct if x != 'null'), 'null')
    for k in ('anyOf', 'oneOf'):
        if isinstance(schema.get(k), list):
            return next((x for x in map(_schema_type, schema[k]) if x and x != 'null'), None)
    if 'properties' in schema:
        return 'object'
    if 'items' in schema:
        return 'array'
    if isinstance(schema.get('enum'), list):
        vals = [x for x in schema['enum'] if x is not None]
        if not vals:
            return 'null'
        for kind, ok in (('string', lambda x: isinstance(x, str)), ('boolean', lambda x: isinstance(x, bool)),
                         ('integer', lambda x: isinstance(x, int) and not isinstance(x, bool)),
                         ('number', lambda x: isinstance(x, (int, float)) and not isinstance(x, bool))):
            if all(map(ok, vals)):
                return kind
    return None


def decode_value(raw, schema=None):
    """A parameter's raw text -> its value: raw for string parameters, else JSON when it parses as the schema's type
    (qwen4_detector.py _decode_value)."""
    kind = _schema_type(schema)
    if kind == 'string':
        return raw
    try:
        v = json.loads(raw)
    except ValueError:
        return raw
    if kind == 'integer':
        return v if isinstance(v, int) and not isinstance(v, bool) else int(v) if isinstance(v, float) and \
            v.is_integer() else raw
    want = {'number': (int, float), 'boolean': bool, 'object': dict, 'array': list}.get(kind)
    if want is not None:
        return v if isinstance(v, want) and (kind != 'number' or not isinstance(v, bool)) else raw
    if kind == 'null':
        return None if v is None else raw
    return v


def tool_props(tools):
    """tools -> {name: parameter schemas by key} (for decode_value)."""
    out = {}
    for t in tools or []:
        fn = t.get('function', t) if isinstance(t, dict) else {}
        props = (fn.get('parameters') or {}).get('properties') if isinstance(fn, dict) else None
        out[fn.get('name')] = props if isinstance(props, dict) else {}
    return out


class Parser:
    """Incremental output parser. feed(id) -> list of (kind, value) deltas: ('reasoning' | 'content', text), and for
    tool calls ('call_start', name), ('call_args', text), ('call_end', {name, arguments}); calls are also collected in
    .tool_calls. think: the prompt ends in <think> (output starts as reasoning), else as content.
    A call streams: call_start once its function line is complete, then one call_args piece per finished parameter
    ('{"key": value' / ', "key": value', then '}' at the end), so the pieces add up to its arguments. At </tool_call>
    the body is parsed whole (encoding_qwen4 regexes); a body that never had a function line, or no name, goes out as
    content text (never an empty call); a call cut short (EOS / max_tokens) after its name ends with what streamed.
    Text is decoded incrementally: only the tokens after the last emitted delta (byte-level BPE: a decode that doesn't
    end in U+FFFD ends on a whole character, so decode(a + b) == decode(a) + decode(b) there)."""

    def __init__(self, tok, think=True, tools=None):
        self.tok, self.kind, self.props = tok, 'reasoning' if think else 'content', tool_props(tools)
        self.body, self.sent, self.tool_calls = [], 0, []
        self._new_call()

    def _new_call(self):
        self.text, self.name, self.apos, self.args, self.dead = '', None, 0, '', False

    def feed(self, t):
        k = self.kind
        if k is None:  # (after EOS)
            return []
        if t in EOS:
            out = self._tool_end(False) if k == 'tool' else self._flush(final=True)
            self.kind = None
            return out
        if t == THINK_C and k == 'reasoning' or t == TOOL_O and k != 'tool':
            out = self._flush(final=True)
            self.kind, self.body, self.sent = 'content' if t == THINK_C else 'tool', [], 0
            self._new_call()
            return out
        if t == TOOL_C and k == 'tool':
            out = self._tool_end(True)
            self.kind, self.body, self.sent = 'content', [], 0
            return out
        self.body.append(t)
        return self._tool_flush() if k == 'tool' else self._flush()

    def _flush(self, final=False):
        if self.kind not in ('reasoning', 'content'):
            return []
        d = self.tok.decode(self.body[self.sent:])
        if not final and d.endswith('�'):  # wait for the rest of a multi-byte char
            return []
        self.sent = len(self.body)
        return [(self.kind, d)] if d else []

    def _tool_flush(self, final=False):
        d = self.tok.decode(self.body[self.sent:])
        if not final and d.endswith('�'):
            return []
        self.sent, self.text, out = len(self.body), self.text + d, []
        if self.name is None and not self.dead:
            m = FUNC_RE.match(self.text)
            if m and m.group(1).strip():
                self.name, self.apos = m.group(1).strip(), m.end()
                out.append(('call_start', self.name))
            elif m or not any(f.startswith(self.text) or self.text.startswith(f) for f in ('\n<function=',
                                                                                         '\r\n<function=')):
                self.dead = True  # not a call written as rendered: parsed (or sent as text) at the end
        while self.name is not None and (m := PARAM_RE.match(self.text, self.apos)):
            v = decode_value(m.group('value'), self.props.get(self.name, {}).get(m.group('key')))
            piece = (', ' if self.args else '{') + json.dumps(m.group('key'), ensure_ascii=False) + ': ' + \
                json.dumps(v, ensure_ascii=False)
            self.args, self.apos = self.args + piece, m.end()
            out.append(('call_args', piece))
        return out

    def _tool_end(self, closed):
        out = self._tool_flush(final=True)
        call = self._call(self.text) if closed else None
        if self.name is not None:  # streamed: its arguments are the pieces sent (unless the whole parse disagrees)
            streamed = self.args + '}' if self.args else '{}'
            if call is None or json.loads(streamed) == json.loads(call['arguments']):
                call = {'name': self.name, 'arguments': streamed}
                out.append(('call_args', '}' if self.args else '{}'))
        elif call is None:
            out.append(('content', '<tool_call>' + self.text + '</tool_call>' * closed))
            return out
        self.tool_calls.append(call)
        return out + [('call_end', call)]

    def _call(self, text):
        """Whole call body -> {name, arguments} or None (not the call format, or no name)."""
        m = CALL_RE.fullmatch(text)
        if m is None or not m.group('name').strip():
            return None
        name, props = m.group('name').strip(), self.props.get(m.group('name').strip(), {})
        args = {a.group('key'): decode_value(a.group('value'), props.get(a.group('key')))
                for a in PARAM_RE.finditer(m.group('body'))}
        return {'name': name, 'arguments': json.dumps(args, ensure_ascii=False)}


class Stop:
    """OpenAI `stop` on content text. feed(delta) -> (text safe to emit, hit): on a hit the text ends just before the
    earliest stop string; otherwise a tail that could still start a stop string is held back (flush() at the end)."""

    def __init__(self, stops):
        self.stops, self.held = stops, ''

    def feed(self, d):
        s = self.held + d
        hits = [i for i in (s.find(x) for x in self.stops) if i >= 0]
        if hits:
            self.held = ''
            return s[:min(hits)], True
        k = max((j for x in self.stops for j in range(1, min(len(x), len(s) + 1)) if s.endswith(x[:j])), default=0)
        self.held = s[len(s) - k:]
        return s[:len(s) - k], False

    def flush(self):
        out, self.held = self.held, ''
        return out
