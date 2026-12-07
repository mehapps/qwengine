"""CPU, no model: engine.drop_host_pages on a small safetensors file. The kept tensor's pages stay mapped (resident in
this process), the others' whole pages leave the page tables, and every tensor still reads back the same values.
Run: PATH=$PWD/.venv/bin:$PATH python tests/test_host_pages.py"""
import mmap
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import engine  # noqa: E402
import ref  # noqa: E402


def resident(mm, a, n):
    """Pages of mapping mm in [a, a + n) mapped in this process (/proc/self/pagemap present bit)."""
    base = np.frombuffer(mm._mmap, np.uint8).ctypes.data
    P = mmap.PAGESIZE
    with open('/proc/self/pagemap', 'rb') as f:
        f.seek((base + a) // P * 8)
        e = np.frombuffer(f.read(n // P * 8), np.uint64)
    return int(((e >> np.uint64(63)) & np.uint64(1)).sum())


def test_drop_host_pages():
    g = torch.Generator().manual_seed(0)
    ts = {'a.weight': torch.randn(300_000, generator=g), 'model.embed_tokens.weight': torch.randn(500_000, generator=g),
          'b.weight': torch.randn(700_000, generator=g).bfloat16(), 'c': torch.arange(5)}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'x.safetensors')
        save_file(ts, path)
        ck = ref.Checkpoint([path])
        got = {n: ck.raw(n) for n in ts}
        for n, t in got.items():  # fault every page in
            assert torch.equal(t, ts[n])
        mm = ck._maps[path]
        span = lambda n: (ck.loc[n][1] + ck.loc[n][2]['data_offsets'][0],  # noqa: E731
                          ck.loc[n][2]['data_offsets'][1] - ck.loc[n][2]['data_offsets'][0])
        P = mmap.PAGESIZE
        inner = lambda a, n: (-(-a // P) * P, (a + n) // P * P - -(-a // P) * P)  # noqa: E731
        before = {n: resident(mm, *inner(*span(n))) for n in ('a.weight', 'model.embed_tokens.weight', 'b.weight')}
        assert all(v > 0 for v in before.values()), before
        engine.drop_host_pages(ck)
        after = {n: resident(mm, *inner(*span(n))) for n in before}
        assert after['model.embed_tokens.weight'] == before['model.embed_tokens.weight'], (before, after)
        assert after['a.weight'] == 0 and after['b.weight'] == 0, after
        for n, t in got.items():  # (the dropped ones fault back in from the file)
            assert torch.equal(t, ts[n]), n


if __name__ == '__main__':
    test_drop_host_pages()
    print('ok')
