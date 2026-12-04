"""Shared helpers for the kernel tests (Triton interpreter on CPU), plus checks of kernels/common.py.

Error gate (ARCHITECTURE §10 level 3, per kernel): rel = |kernel - ref| / |ref| (Frobenius) against the fp32 ref.py
math, judged against `noise`: how far the same fp32 math moves when its bf16 inputs move by +-1 ulp.
"""
import os

os.environ['TRITON_INTERPRET'] = '1'
import sys  # noqa: E402

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kernels import common  # noqa: E402

MODEL = os.environ.get('QW_MODEL')  # NVFP4 checkpoint dir; tests that need real weights skip without it
ACT = os.path.join(ROOT, 'data', 'kact.pt')  # optional captured activations (ref.py layer inputs)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def ulp(x, gen=None):
    """x (a bf16-valued tensor) moved by +-1 bf16 ulp at random."""
    v = x.bfloat16()
    step = torch.randint(0, 2, x.shape, generator=gen, dtype=torch.int16) * 2 - 1
    mag = (v.abs().view(torch.int16) + step).clamp_min(0).view(torch.bfloat16)  # on the magnitude: 0 stays finite
    return torch.where(v < 0, -mag, mag).to(x.dtype)


def noise(fn, *xs, seed=0):
    """rel change of fn(*xs) (fp32 math) when every input moves by +-1 bf16 ulp: the self-noise baseline."""
    g = torch.Generator().manual_seed(seed)
    return rel(fn(*(ulp(x, g) for x in xs)), fn(*xs))


def checkpoint():
    import pytest
    if not MODEL or not os.path.exists(os.path.join(MODEL, 'model.safetensors.index.json')):
        pytest.skip('set QW_MODEL to the NVFP4 checkpoint for the real-weight checks')
    import ref
    return ref.Checkpoint.from_dir(MODEL)


def activations():
    import pytest
    if not os.path.exists(ACT):
        pytest.skip('no data/kact.pt (captured ref.py activations)')
    return torch.load(ACT, weights_only=False)


@triton.jit
def _casts(x_ptr, b_ptr, e_ptr, c_ptr, f_ptr, n):
    i = tl.arange(0, 1024)
    m = i < n
    x = tl.load(x_ptr + i, mask=m)
    tl.store(b_ptr + i, common.to_bf16(x), mask=m)
    tl.store(e_ptr + i, common.to_e4m3(x), mask=m)
    tl.store(f_ptr + i, common.e2m1(tl.load(c_ptr + i, mask=m)), mask=m)


def test_casts_round_to_nearest_even():
    torch.manual_seed(0)
    x = torch.cat([torch.randn(400) * 30, torch.randn(100) * 0.01, torch.tensor([500., -1000., 0., 2. ** -10])])
    x = torch.cat([x, x.bfloat16().float() + 2. ** -9 * x.bfloat16().float().abs()])  # bf16 ties
    n = len(x)
    b = torch.empty(n, dtype=torch.bfloat16)
    e = torch.empty(n, dtype=torch.float8_e4m3fn)
    c = torch.arange(n, dtype=torch.uint8) % 16
    f = torch.empty(n)
    _casts[(1,)](x, b, e, c, f, n)
    assert torch.equal(b, x.bfloat16())
    want = x.clamp(-448, 448).to(torch.float8_e4m3fn)  # GPU cvt.rn.satfinite saturates; torch saturates after clamp
    assert torch.equal(e.view(torch.uint8), want.view(torch.uint8))
    import ref
    assert torch.equal(f, ref.E2M1[c.long()])


def capture(T=300):
    """Write data/kact.pt: ref.py's layer inputs for the first T tokens of oracle prompt 1, layers 0-5 (stock weights).
    Run: QW_MODEL=... python tests/test_k_common.py capture   (CPU, a few minutes)"""
    import ref
    ck = ref.Checkpoint.from_dir(MODEL)
    ids = torch.load(os.path.join(ROOT, 'data', 'prompts.pt'), weights_only=False)[1]['ids'][:T]
    cap, cur, orig = {'ids': ids}, {}, {n: getattr(ref, n) for n in ('qsa', 'deltanet', 'moe', 'ple', 'hc_mix')}

    def wrap(n):
        def f(*a, **k):
            L = cur['L']
            {'qsa': lambda: cap.setdefault(f'qsa{L}', (a[1].clone(), a[2], a[3])),
             'deltanet': lambda: cap.setdefault(f'dn{L}', a[1].clone()),
             'moe': lambda: cap.setdefault(f'moe{L}', a[3][:16].clone()),
             'ple': lambda: cap.setdefault('ple', (a[2][:32].clone(), a[3][:32].clone())),
             'hc_mix': lambda: cap.setdefault(f'hc{L}', [a[2][:120].clone()])}[n]()
            return orig[n](*a, **k)
        return f
    for n in orig:
        setattr(ref, n, wrap(n))
    seqs = [ref.Seq(ids)]
    seqs[0].x = ref.embed(ck, ids)
    for L in range(6):
        cur['L'] = L
        ref.run_layer(ck, L, seqs, edit={})
    for n, f in orig.items():
        setattr(ref, n, f)
    torch.save(cap, ACT)


if __name__ == '__main__' and sys.argv[1:] == ['capture']:
    capture()


def test_edit_matches_torch_and_is_row_independent():
    from kernels import common
    torch.manual_seed(0)
    B, y = torch.randn(2048, 2) * 0.02, torch.randn(5, 2048)
    want = torch.addmm(y, y @ B, B.T, alpha=-1.5)
    got = common.edit(y.clone(), B, 1.5)
    assert (got - want).abs().max() < 1e-5
    assert torch.equal(common.edit(y[2:3].clone(), B, 1.5), got[2:3])  # a row's result doesn't depend on the batch
