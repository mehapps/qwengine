"""spec.gumbel == the noise kernels/sample.py draws with (Triton interpreter on CPU), and settle() == plain sampling.
Run alone (sets TRITON_INTERPRET before triton is imported): python -m pytest tests/test_spec_noise.py"""
import os
import sys

os.environ.setdefault('TRITON_INTERPRET', '1')
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import spec  # noqa: E402


def test_gumbel_matches_device_sampler():
    from kernels import sample
    V, B = 5000, 3
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, V, generator=g)
    seed = torch.tensor([7, 2 ** 40 + 5, 123456789], dtype=torch.int64)
    step = torch.tensor([1, 999, 2 ** 33 + 17], dtype=torch.int64)
    one, zero = torch.ones(B), torch.zeros(B)
    tok = sample.sample(x, one, one, torch.zeros(B, dtype=torch.int32), zero, seed, step, sort=False)
    for r in range(B):
        want = int((x[r] + spec.gumbel(int(seed[r]), int(step[r]), torch.arange(V))).argmax())
        assert int(tok[r]) == want, r


def test_settle():
    assert spec.settle([5, 6, 7], [5, 6, 9, 1]) == [5, 6, 9]
    assert spec.settle([5, 6], [5, 6, 2]) == [5, 6, 2]
    assert spec.settle([], [4]) == [4]
