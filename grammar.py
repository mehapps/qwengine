"""Token masks via xgrammar: response_format (json_schema / json_object) and tool_choice.

json: the grammar covers the answer text only. Thinking on (the prompt ends in <think>): reasoning is free, then
</think>, then the JSON, then <|im_end|>; thinking off: the JSON from the first token. Generation stops when the grammar
accepts <|im_end|>.
Tool calls (Qwen4 XML, chat.py docstring): the body between the <tool_call> and </tool_call> tokens is held to an
xgrammar structural tag: "\n<function=NAME>\n" for an allowed NAME, its parameters in qwen_xml style (string values
raw, others JSON, checked against the tool's parameters schema; any order, required ones counted; at most 2 whitespace
characters in a row outside string values, so a call can't loop on blank lines), "</function>\n", then </tool_call>.
"""
import json

import torch
import xgrammar as xgr

import chat

VOCAB = chat.VOCAB
_compiler = None
_SHIFTS = {}  # device -> arange(32) int32 (bit positions of a bitmask word)


def compiler(tok):
    """xgrammar compiler over the raw tiktoken bytes (no GPT-2 byte-escaped strings, which xgrammar would misread:
    the HF repo's tokenization_qwen4.init_xgrammar explains it). Special ids stay empty, so xgrammar never allows one
    inside grammar text. No global stop token: each matcher names its own (<|im_end|> for JSON, </tool_call> for a
    call); a global one stays an ordinary empty token for matchers that override it, i.e. allowed anywhere."""
    global _compiler
    if _compiler is None:
        enc = [tok.token_bytes(i) if i < chat.FIRST_SPECIAL else b'' for i in range(VOCAB)]
        info = xgr.TokenizerInfo(enc, xgr.VocabType.RAW, vocab_size=VOCAB, stop_token_ids=[])
        _compiler = xgr.GrammarCompiler(info)
    return _compiler


def compile_format(tok, rf):
    """response_format dict -> CompiledGrammar, or None for plain text. ValueError on a bad request."""
    t = (rf or {}).get('type', 'text')
    if t == 'text':
        return None
    if t == 'json_object':
        schema = {'type': 'object'}
    elif t == 'json_schema':
        js = rf.get('json_schema')
        if not isinstance(js, dict) or not isinstance(js.get('schema', {}), dict):
            raise ValueError('response_format.json_schema.schema must be an object')
        schema = js.get('schema') or {'type': 'object'}
    else:
        raise ValueError(f'unknown response_format type {t!r}')
    try:  # no free whitespace: a model can't loop on spaces/newlines inside the JSON
        return compiler(tok).compile_json_schema(json.dumps(schema), any_whitespace=False)
    except Exception as e:
        raise ValueError(f'bad json schema: {e}')


def mask_rows(lg, cons):
    """lg [R, VOCAB] float, cons [Json / ToolCall or None] per row: every constrained row masked in place. The grammar
    rows' bitmasks go to the device in one copy and are applied there in one masked_fill (no [VOCAB] bool per row on
    the host)."""
    js = []
    for i, c in enumerate(cons):
        if c is None:
            continue
        if c.state == 'json':
            c.m.fill_next_token_bitmask(c.bits)
            js.append(i)
        else:
            c.mask(lg[i])
    if js:
        dev = lg.device
        ok = unpack(torch.cat([cons[i].bits for i in js]), dev)
        if len(js) == lg.shape[0]:
            lg.masked_fill_(~ok, float('-inf'))
        else:
            g = torch.tensor(js, device=dev)
            lg[g] = lg.index_select(0, g).masked_fill_(~ok, float('-inf'))


DEAD = 'dead'  # walk(): a row after the draft finished the constraint (never sampled: the request is done there)
_WALK_BITS = []


def walk(c, draft):
    """Speculative verify rows of constraint c: row j must be masked as plain decoding would after accepting draft[:j].
    Walks c along the draft, cut at its first token c refuses (the target can't sample it there: every later row is
    unreachable) or after one that finishes c (no row after it is ever sampled), then restores c exactly: matcher
    tokens rolled back (no jump-forward is used, so accept_token is the only matcher side effect), state and done
    reset, a matcher created on the way dropped. -> (drafts kept n, per-row states [n + 1]: None = the 'json' state,
    its bitmask in bits[j]; DEAD; else the state to mask() row j with), bits [rows, words] int32 (host)."""
    if not _WALK_BITS or len(_WALK_BITS[0]) < len(draft) + 1:
        _WALK_BITS[:] = [xgr.allocate_token_bitmask(max(17, len(draft) + 1), VOCAB)]
    bits, saved, m0, n0 = _WALK_BITS[0], (c.state, c.done, c.m), c.m, 0
    rows, n = [], 0
    try:
        while True:
            if c.done:
                rows.append(DEAD)
                break
            if c.state == 'json':
                c.m.fill_next_token_bitmask(bits, n)
                rows.append(None)
            else:
                rows.append(c.state)
            if n == len(draft):
                break
            on0 = c.state == 'json' and c.m is m0
            if not c.accept(draft[n], check=True):
                break
            n0 += on0
            n += 1
    finally:
        if n0:
            m0.rollback(n0)
        c.state, c.done, c.m = saved
    return n, rows, bits


def mask_spec(lg, c, rows, bits):
    """lg [len(rows), VOCAB] float: row j masked as walk() recorded (DEAD rows left alone), in place."""
    js = [j for j, s in enumerate(rows) if s is None]
    if js:
        ok = unpack(bits[js], lg.device)
        g = torch.tensor(js, device=lg.device)
        lg[g] = lg.index_select(0, g).masked_fill_(~ok, float('-inf'))
    for j, s in enumerate(rows):
        if s is not None and s != DEAD:
            c.mask(lg[j], s)


def unpack(bits, dev, non_blocking=False):
    """Host bitmask [R, words] int32 -> allowed [R, VOCAB] bool on dev (one copy; non_blocking needs pinned bits)."""
    sh = _SHIFTS.get(dev)
    if sh is None:
        sh = _SHIFTS[dev] = torch.arange(32, dtype=torch.int32, device=dev)
    bits = bits.to(dev, non_blocking=non_blocking)
    return ((bits[:, :, None] >> sh) & 1).bool().view(len(bits), -1)[:, :VOCAB]


def _keep(logits, keep):
    v = logits[keep].clone()
    logits.fill_(float('-inf'))
    logits[keep] = v


class Tools:
    """tool_choice 'required' / a named function (forced) or 'auto' (lazy: a call is constrained only once its
    <tool_call> token is out), compiled once per request: one grammar for the call body over the allowed names.
    ToolCall (per Request) is the matcher."""

    def __init__(self, tok, tools, names, think, parallel, lazy=False):
        by = {t.get('function', t)['name']: t.get('function', t) for t in tools}
        self.think, self.parallel, self.lazy, self.names = think, parallel, lazy, list(names)
        tags = [{'type': 'tag', 'begin': f'\n<function={n}>\n', 'end': '</function>\n',
                 'content': {'type': 'json_schema', 'json_schema': by[n].get('parameters') or {'type': 'object'},
                             'style': 'qwen_xml', 'any_order': True, 'max_whitespace_cnt': 2}} for n in names]
        fmt = tags[0] if len(tags) == 1 else {'type': 'or', 'elements': tags}
        try:
            self.grammar = compiler(tok).compile_structural_tag(json.dumps({'type': 'structural_tag', 'format': fmt}))
        except Exception as e:
            raise ValueError(f'bad parameters schema in tools {names}: {e}')


def compile_tools(tok, tools, choice, think, parallel=True):
    """tool_choice -> Tools for 'required' / a named function, lazy Tools for 'auto' with tools, None for 'none' / no
    tools. ValueError on a bad request."""
    names = [t.get('function', t).get('name') for t in tools or []]
    if choice == 'none' or (choice in (None, 'auto') and not names):
        return None
    if choice in (None, 'auto'):
        return Tools(tok, tools, names, think, parallel, lazy=True)
    if choice == 'required':
        if not names:
            raise ValueError("tool_choice 'required' needs tools")
        return Tools(tok, tools, names, think, parallel)
    if isinstance(choice, dict) and choice.get('type') == 'function' and isinstance(choice.get('function'), dict):
        n = choice['function'].get('name')
        if n not in names:
            raise ValueError(f'tool_choice names {n!r}, which is not in tools')
        # one call, as OpenAI (inkgine: with parallel calls the model went on to the other tools it wanted, all forced
        # into this name)
        return Tools(tok, tools, [n], think, parallel=False)
    raise ValueError(f'unknown tool_choice {choice!r}')


class ToolCall:
    """The tool-call constraint. States: 'free' (unmasked: text, reasoning, EOS; a <tool_call> token starts a held
    call), ('think', n) (forced, thinking on: reasoning, no EOS and no call before </think>; after think_max tokens only
    </think>: inkgine window g2 11-23, a model that wanted a text answer reasoned until max_tokens and never called),
    'start' (forced: only <tool_call>), 'json' (the call body, matcher m; ends with </tool_call>, then 'free', or done
    without parallel calls). Lazy (tool_choice auto) starts in 'free'; a malformed call can't be written, and the parser
    turns anything that still isn't a call into text. Same interface as Json (state / mask / allows / accept / done / m /
    bits) for mask_rows and speculative draft masks; every non-matcher state lives in `state` (immutable), so a draft is
    rolled back by restoring state + done (+ m: a fresh matcher on each entry to 'json')."""

    def __init__(self, tools, think_max=None):
        self.t, self.done, self.m, self.think_max = tools, False, None, think_max
        self.state = 'free' if tools.lazy else ('think', 0) if tools.think else 'start'
        self.bits = xgr.allocate_token_bitmask(1, VOCAB)

    def _thought(self, s):
        return self.think_max is not None and s[1] >= self.think_max

    def mask(self, logits, s=None):
        """s: mask as in that (non-'json') state instead of the current one (speculative rows: mask_spec)."""
        s = self.state if s is None else s
        if s == 'json':
            mask_rows(logits[None], [self])
        elif s == 'start':
            _keep(logits, [chat.TOOL_O])
        elif s != 'free':  # ('think', n)
            if self._thought(s):
                _keep(logits, [chat.THINK_C])  # reasoning budget spent: the call needs the rest
            else:
                logits[[*chat.EOS, chat.TOOL_O]] = float('-inf')  # the call must still come, after </think>
        return logits

    def allows(self, t):
        """Whether mask() leaves token t finite, outside 'json' (host only, no [VOCAB] row)."""
        s = self.state
        if s == 'free':
            return True
        if s == 'start':
            return t == chat.TOOL_O
        return t == chat.THINK_C if self._thought(s) else t not in chat.EOS and t != chat.TOOL_O

    def accept(self, t, check=False):
        """Advance by token t. check: a token mask() bans is refused (-> False, nothing changes) instead of raising
        (json) or being taken unchecked (the other states)."""
        s = self.state
        if s == 'json':
            # (specials but the stop token are never in the bitmask; accept_token would reject them too, with a warning)
            if check and t >= chat.FIRST_SPECIAL and t != chat.TOOL_C or not self.m.accept_token(t):
                if check:
                    return False
                raise RuntimeError(f'grammar rejected token {t}')
            if self.m.is_terminated():
                self.state, self.done = 'free', not self.t.parallel
            return True
        if check and not self.allows(t):
            return False
        if t == chat.TOOL_O and s in ('free', 'start'):
            self.m, self.state = xgr.GrammarMatcher(self.t.grammar, override_stop_tokens=[chat.TOOL_C]), 'json'
        elif s not in ('free', 'start'):
            self.state = 'start' if t == chat.THINK_C else ('think', s[1] + 1)
        return True


class Json:
    def __init__(self, compiled, in_text):
        self.m = xgr.GrammarMatcher(compiled, override_stop_tokens=[chat.IM_END])
        self.state = 'json' if in_text else 'think'
        self.bits = xgr.allocate_token_bitmask(1, VOCAB)
        self.done = False

    def mask(self, logits, s=None):
        """logits [VOCAB] float, masked in place (s: as ToolCall.mask)."""
        if self.state == 'json':
            mask_rows(logits[None], [self])
        else:
            logits[[*chat.EOS, chat.TOOL_O]] = float('-inf')  # the reply must still get its JSON (no calls with it)
        return logits

    def allows(self, t):
        """Whether mask() leaves token t finite, outside 'json' (host only)."""
        return t not in chat.EOS and t != chat.TOOL_O

    def accept(self, t, check=False):
        """As ToolCall.accept."""
        if self.state == 'json':
            if check and t >= chat.FIRST_SPECIAL and t != chat.IM_END or not self.m.accept_token(t):
                if check:
                    return False
                raise RuntimeError(f'grammar rejected token {t}')
            self.done = self.m.is_terminated()
            return True
        if check and not self.allows(t):
            return False
        if t == chat.THINK_C:
            self.state = 'json'
        return True
