"""Prompts for the offline speculative-decoding checks (spec_eval.py, tests/test_spec_ref.py): code, prose, a tool
call, and a long (> 4k tokens) code-edit prompt over this repo's ref.py. Rendered with the engine's chat encoder,
reasoning off (the reply starts right after the generation prompt)."""
import os

import chat

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get('QW_MODEL', os.path.expanduser('~/llm/models/Qwen4-35B-A3B-NVFP4'))

WEATHER = {'type': 'function', 'function': {
    'name': 'get_weather', 'description': 'Get the current weather for a city.',
    'parameters': {'type': 'object', 'properties': {
        'city': {'type': 'string', 'description': 'City name'},
        'unit': {'type': 'string', 'enum': ['celsius', 'fahrenheit']}}, 'required': ['city']}}}


def _long():
    with open(os.path.join(ROOT, 'ref.py')) as f:
        src = f.read()
    src = src[src.index('# small pieces'):src.index('# vision tower')]  # the text model math: ~4.4k tokens
    return [{'role': 'user', 'content': 'Here is a Python module:\n\n```python\n' + src + '```\n\nRewrite the function '
             '`qsa` so that it takes an optional `scale` argument (default 256**-0.5) instead of the hard-coded '
             'constant. Reply with the full updated function only.'}], None


PROMPTS = {
    'code': lambda: ([{'role': 'user', 'content': 'Write a Python function `parse_ini(text: str) -> dict[str, dict[str, '
                       'str]]` that parses INI-file text into a dict of sections. Include a docstring and handle '
                       'comments and blank lines.'}], None),
    'prose': lambda: ([{'role': 'user', 'content': 'Write a short paragraph about the history of the bicycle.'}], None),
    'tool': lambda: ([{'role': 'user', 'content': 'Is it warm enough for a picnic in Lisbon right now?'}], [WEATHER]),
    'long': _long,
}

_TOK = None


def tok():
    global _TOK
    if _TOK is None:
        _TOK = chat.Tok(MODEL)
    return _TOK


# A reply to 'long' for teacher-forced measurement (spec_eval.py tfspec): what the request asks for, mostly copied.
LONG_REPLY = ('```python\ndef qsa(W, x, cos, sin, budget=2048, scale=256**-0.5):\n    T = len(x)\n    a = "self_attn."\n'
              '    q, gate = (x @ W[a + "q_proj.weight"].T).view(T, 16, 512).split(256, -1)\n'
              '    q = apply_rope(rms_norm(q, W[a + "q_norm.weight"]), cos, sin)\n'
              '    k = apply_rope(rms_norm((x @ W[a + "k_proj.weight"].T).view(T, 2, 256), W[a + "k_norm.weight"]), cos, sin)\n'
              '    v = (x @ W[a + "v_proj.weight"].T).view(T, 2, 256)\n'
              '    k, v = k.repeat_interleave(8, 1), v.repeat_interleave(8, 1)  # GQA: kv head j serves q heads 8j..8j+7\n'
              '    s = torch.einsum("thd,shd->hts", q, k) * scale\n'
              '    p = s.masked_fill(~indexer(W, x, cos, sin, budget), float("-inf")).softmax(-1)\n'
              '    o = torch.einsum("hts,shd->thd", p, v).reshape(T, 4096) * torch.sigmoid(gate.reshape(T, 4096))\n'
              '    return edited(W, a + "o_proj.weight", o @ W[a + "o_proj.weight"].T)\n```')


def ids(name):
    """Rendered prompt ids; 'long_reply': the long prompt followed by LONG_REPLY."""
    if name == 'long_reply':
        return ids('long') + tok().encode(LONG_REPLY)
    msgs, tools = PROMPTS[name]()
    return chat.render(tok(), msgs, tools=tools, effort='off')
