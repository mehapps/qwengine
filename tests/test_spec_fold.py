"""dflash2: context rows that wait for the drafter graph (State.pt) give the same ring and drafts as writing them
at once: folded inside the round's body (_fold, run here eagerly on CPU) or written when another extend comes."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import dflash2  # noqa: E402
import ref  # noqa: E402

MODEL = os.environ.get('QW_MODEL', os.path.expanduser('~/llm/models/Qwen4-35B-A3B-NVFP4'))
pytestmark = pytest.mark.skipif(not (os.path.exists(os.path.join(dflash2.PATH, 'model.safetensors'))
                                     and os.path.isdir(MODEL)), reason='drafter / target weights not present')
H = dflash2.H


@pytest.fixture(scope='module')
def df():
    embed = ref.Checkpoint.from_dir(MODEL).raw(ref.LM + 'embed_tokens.weight')
    W64 = torch.randn(len(embed), 64, generator=torch.Generator().manual_seed(0)) * 0.5
    return dflash2.DFlash2(lm_head=lambda h: h[:, :64] @ W64.T, embed=embed, dtype=torch.float32)


def _gb(df, st, x0):
    z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt)  # noqa: E731
    pt = z(dflash2.BLOCK, 5 * H)
    if st.dn:
        pt[:st.dn] = st.pt[:st.dn]
    return SimpleNamespace(k=st.k.clone(), v=st.v.clone(), pos=st.pos.clone(), x0row=df.rows(torch.tensor([x0])),
                           p0=torch.tensor(st.n), x0=torch.tensor(x0), temp=torch.tensor(0.0), seed=z((), dt=torch.long),
                           step=z((), dt=torch.long), ids=z(7, dt=torch.long), q=z(7, 16), conf=z(7),
                           cand=z(7, 16, dt=torch.long), G=z(7, df.V), pt=pt, d0=torch.tensor(st.n - st.dn),
                           dn=torch.tensor(st.dn))


@pytest.mark.parametrize('n0', [300, 2045])  # 2045: the waiting rows wrap the 2,048-slot ring
def test_waiting_rows(df, n0):
    g = torch.Generator().manual_seed(n0)
    base, more = torch.randn(n0, 5 * H, generator=g) * 3, torch.randn(8, 5 * H, generator=g) * 3
    a, b = df.state(), df.state()
    df.extend(a, base), df.extend(a, more[:3]), df.extend(a, more[3:8])
    df.extend(b, base)
    df.graph = True  # (only extend's waiting path; nothing captured on CPU)
    try:
        df.extend(b, more[:3]), df.extend(b, more[3:8])
    finally:
        df.graph = False
    assert b.dn == 8 and b.n == a.n
    x0 = 9707
    df.gb = _gb(df, b, x0)
    df._gbody(False)
    want = df.draft(a, x0)
    assert torch.equal(df.gb.pos, a.pos)
    print("max diff", float((df.gb.k - a.k).abs().max()), float((df.gb.v - a.v).abs().max()))
    assert torch.allclose(df.gb.k, a.k, atol=1e-4, rtol=1e-4) and torch.allclose(df.gb.v, a.v, atol=1e-4, rtol=1e-4)
    assert df.gb.ids.tolist() == want.ids
    c = df.state()  # unfolded waiting rows: a longer extend writes them first
    df.extend(c, base)
    df.graph = True
    try:
        df.extend(c, more[:3])
        df.extend(c, more[3:8])
    finally:
        df.graph = False
    tail = torch.randn(100, 5 * H, generator=g)
    df.extend(a, tail), df.extend(c, tail)
    assert c.dn == 0 and torch.equal(c.pos, a.pos) and torch.allclose(c.k, a.k, atol=1e-4, rtol=1e-4)
