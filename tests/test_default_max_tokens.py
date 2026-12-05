"""CPU, no weights: max_tokens None (the client set none) -> engine.DEFAULT_MAX_TOKENS, capped to the context the
prompt leaves; a prompt that fills the context is still a 400. Run: PATH=$PWD/.venv/bin:$PATH python tests/test_default_max_tokens.py"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine  # noqa: E402

engine.Request = lambda ids, images, pos3, max_tokens, **kw: max_tokens  # just the resolved budget
engine.model.mrope_positions = lambda ids, grids: None
eng = SimpleNamespace(max_ctx=200_000, tok=None)
req = lambda n, mt: engine.Engine.request(eng, None, max_tokens=mt, prompt_ids=[1] * n)  # noqa: E731

assert req(1000, None) == engine.DEFAULT_MAX_TOKENS == 131072
assert req(150_000, None) == 50_000  # capped: prompt + default would pass the context
assert req(10, 7) == 7               # an explicit max_tokens is untouched
try:
    req(200_000, None)
    raise AssertionError('a prompt filling the context must be rejected')
except engine.BadRequest:
    pass
print('test_default_max_tokens OK')
