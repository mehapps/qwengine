"""kernels/sample.py from first principles (Triton interpreter): processing formulas, greedy, the kept sets of
top-k / top-p / min-p, sampling frequencies, reproducibility and grammar masks."""
import math

import torch

import test_k_common  # noqa: F401 (sets TRITON_INTERPRET)
from kernels import sample


def bits_of(allowed):
    """allowed [B, V] bool -> xgrammar-style int32 words [B, ceil(V / 32)]."""
    B, V = allowed.shape
    pad = torch.zeros(B, -V % 32, dtype=torch.bool)
    a = torch.cat([allowed, pad], 1).view(B, -1, 32).long()
    w = (a << torch.arange(32)).sum(-1)
    return torch.where(w >= 2**31, w - 2**32, w).int()


def params(B, temp=1.0, top_p=1.0, top_k=0, min_p=0.0, seed=0):
    f = lambda v: torch.full((B,), float(v))  # noqa: E731
    return f(temp), f(top_p), torch.full((B,), top_k, dtype=torch.int32), f(min_p), \
        torch.arange(B, dtype=torch.int64) + seed, torch.zeros(B, dtype=torch.int64)


def test_process_formulas():
    torch.manual_seed(0)
    B, V = 3, 5000
    x = torch.randn(B, V) * 3
    bias = torch.zeros(B, V)
    bias[0, 7], bias[2, 4999] = 5.0, -100.0
    counts = torch.randint(0, 3, (B, V), dtype=torch.int32) * (torch.rand(B, V) < 0.01)
    seen = (torch.rand(B, V) < 0.02).to(torch.uint8)
    rep, freq, pres = torch.tensor([1.0, 1.3, 0.8]), torch.tensor([0.0, 0.5, 0.2]), torch.tensor([0.0, 0.25, 1.0])
    allowed = torch.rand(B, V) < 0.5
    allowed[1] = True
    want = x + bias
    hit = (seen != 0) | (counts > 0)
    want = torch.where(hit, torch.where(want > 0, want / rep[:, None], want * rep[:, None]), want)
    want = want - freq[:, None] * counts - pres[:, None] * (counts > 0)
    ban = (torch.rand(2, V) < 0.01).to(torch.uint8)  # per slot; rows 0, 2 use slots 1, 0, row 1 none (-1)
    bsel = torch.tensor([1, -1, 0])
    want[0] = want[0].masked_fill(ban[1] != 0, float('-inf'))
    want[2] = want[2].masked_fill(ban[0] != 0, float('-inf'))
    want = want.masked_fill(~allowed, float('-inf'))
    got = sample.process(x.clone(), bias, counts, seen, rep, freq, pres, bits_of(allowed), ban, bsel)
    assert torch.equal(got.isinf(), want.isinf()) and torch.allclose(got[~got.isinf()], want[~want.isinf()])
    assert torch.equal(sample.process(x.clone()), x)


def test_greedy_and_mask():
    torch.manual_seed(1)
    B, V = 4, 9000  # several vocab blocks
    x = torch.randn(B, V)
    x[1, 8999] = 10.0
    x[2, :] = 1.0  # all tied: the first index
    tok = sample.sample(x, *params(B, temp=0.0))
    assert tok.tolist() == x.argmax(-1).tolist() and tok[2] == 0
    allowed = torch.zeros(B, V, dtype=torch.bool)
    allowed[:, 100:110] = True
    xm = sample.process(x.clone(), bits=bits_of(allowed))
    for temp in (0.0, 1.0, 5.0):
        tok = sample.sample(xm, *params(B, temp=temp, seed=3))
        assert ((tok >= 100) & (tok < 110)).all(), temp


def kept_set(x, temp, top_p, top_k, min_p):
    """The documented kept set, by brute force on one row."""
    y = x / temp
    order = y.argsort(descending=True)
    keep = torch.ones_like(y, dtype=torch.bool)
    if 0 < top_k < len(y):
        keep &= y >= y[order[top_k - 1]]
    p = torch.where(keep, y, -float('inf')).softmax(-1)
    if top_p < 1:
        ps = p[order]
        j = max(1, int(((ps.cumsum(0) - ps) < top_p).sum()))
        keep &= y >= y[order[j - 1]]
    if min_p > 0:
        keep &= y >= y.max() + math.log(min_p)
    return keep


def test_kept_sets_and_frequencies():
    V, N = 40, 4000
    torch.manual_seed(2)
    x = torch.randn(V) * 1.5
    x[5] = x[6]  # a tie
    for temp, top_p, top_k, min_p in ((1.0, 1.0, 0, 0.0), (0.7, 1.0, 5, 0.0), (1.3, 0.6, 0, 0.0), (1.0, 0.8, 10, 0.0),
                                      (1.0, 1.0, 0, 0.1), (2.0, 0.9, 8, 0.05)):
        keep = kept_set(x, temp, top_p, top_k, min_p)
        tok = sample.sample(x.expand(N, V).contiguous(), *params(N, temp, top_p, top_k, min_p, seed=11))
        freq = torch.bincount(tok, minlength=V).float() / N
        p = torch.where(keep, x / temp, -float('inf')).softmax(-1)
        assert (freq[~keep] == 0).all(), (temp, top_p, top_k, min_p)
        # each kept token's frequency within 5 binomial standard deviations
        sd = (p * (1 - p) / N).sqrt()
        assert ((freq - p).abs() <= 5 * sd + 1e-3).all(), (temp, top_p, top_k, min_p, (freq - p).abs().max())
        print(f'T={temp} top_p={top_p} top_k={top_k} min_p={min_p}: {int(keep.sum())} kept, '
              f'max |freq - p| {float((freq - p).abs().max()):.4f}')


def test_reproducible_and_batch_independent():
    torch.manual_seed(3)
    V = 6000
    x = torch.randn(6, V)
    a = sample.sample(x, *params(6, temp=1.0, top_p=0.95, seed=100))
    b = sample.sample(x, *params(6, temp=1.0, top_p=0.95, seed=100))
    assert torch.equal(a, b)
    t, p, k, m, s, st = params(6, temp=1.0, top_p=0.95, seed=100)
    one = sample.sample(x[3:4].contiguous(), t[3:4], p[3:4], k[3:4], m[3:4], s[3:4], st[3:4])
    assert one[0] == a[3]  # a row's draw doesn't depend on the other rows
    # without top-k / top-p / min-p rows the thresholds pass is skipped: same draws, greedy and sampled rows mixed
    t2 = torch.tensor([0.0, 1.0, 0.7, 0.0, 1.3, 1.0])
    x[2, 100:200] = -float('inf')  # (grammar-masked tokens never win)
    full = sample.sample(x, t2, torch.ones(6), torch.zeros(6, dtype=torch.int32), torch.zeros(6), s, st)
    out = torch.empty(6, dtype=torch.int64)
    lean = sample.sample(x, t2, torch.ones(6), torch.zeros(6, dtype=torch.int32), torch.zeros(6), s, st, sort=False,
                         minp=False, out=out)
    assert torch.equal(full, lean) and lean is out and torch.equal(lean[[0, 3]], x[[0, 3]].argmax(-1))
    st2 = st + 1
    c = sample.sample(x, t, p, k, m, s, st2)
    assert not torch.equal(a, c)  # the next step draws fresh noise
    counts = torch.zeros(6, V, dtype=torch.int32)
    sample.count(counts, a)
    sample.count(counts, a)
    assert counts.sum() == 12 and (counts[torch.arange(6), a] == 2).all()


def _fmix(h):  # murmur3 finalizer on uint32 values held in int64 (as the kernel's)
    M = 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M
    return h ^ (h >> 16)


def test_noise_never_infinite():
    """Regression: 24-bit uniforms rounded to u == 1 in fp32, the Gumbel noise was +inf and a random token won ~1.5% of
    untruncated sampled steps (seen in prod as foreign-script junk mid-word). Find (step, token) pairs whose hash has all
    top bits set (the old failure) and check a token 50 logits behind the leader never wins there."""
    V, seed, M = 4096, 0, 0xFFFFFFFF
    ids = torch.arange(V, dtype=torch.int64)
    hits = []
    for step in range(20000):
        key = _fmix((step * 0x9E3779B1 + _fmix(seed)) & M)
        h = _fmix((ids * 0x85EBCA77 + key) & M)
        j = torch.nonzero((h >> 8) == (1 << 24) - 1).flatten()
        if len(j) and j[0] != 0:
            hits.append((step, int(j[0])))
        if len(hits) == 3:
            break
    assert hits, 'no old-failure case in range: widen the search'
    for step, j in hits:
        x = torch.full((1, V), -50.0)
        x[0, 0] = 0.0
        t, tp, tk, mp, sd, st = params(1, seed=seed)
        st[:] = step
        assert sample.sample(x, t, tp, tk, mp, sd, st, sort=False).item() == 0, (step, j)


def test_logprobs():
    """log_softmax of the token and the top K vs torch (values within fp32 rounding: the sum's order differs); ties
    (here -inf, a grammar-masked row) by lowest id."""
    torch.manual_seed(4)
    B, V, K = 3, 9000, 20
    x = torch.randn(B, V) * 4
    x[1, 50:] = -float('inf')  # 50 finite
    x[2, 10:] = -float('inf')  # 10 finite: the rest of the top are -inf ties
    x[0, 7] = x[0, 4000] = 30.0  # a finite tie across blocks
    tok = torch.tensor([4000, 3, 9])
    got = sample.logprobs(x, tok, K)
    ls = torch.log_softmax(x, -1)
    want_lp = ls.gather(1, tok[:, None])[:, 0]
    assert torch.allclose(got[:, 0], want_lp, rtol=1e-6, atol=1e-6)
    order = torch.sort(-ls, stable=True).indices[:, :K]  # by value, ties by lowest id
    assert torch.equal(got[:, 1:K + 1].long(), order), got[:, 1:K + 1]
    want_v = ls.gather(1, order)
    fin = want_v.isfinite()
    assert torch.equal(got[:, K + 1:].isfinite(), fin)
    assert torch.allclose(got[:, K + 1:][fin], want_v[fin], rtol=1e-6, atol=1e-6)
    assert got[0, 1] == 7 and got[0, 2] == 4000
