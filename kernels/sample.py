"""On-device logit processing and sampling for a batch of rows, no host sync (CUDA-graph safe).

process (one Triton pass, in place): logit_bias, then penalties, then the min_tokens ban, then the grammar mask.
  x += bias                                         dense per-row bias (OpenAI logit_bias scattered by the caller)
  repetition (HF/vLLM): for tokens seen in the prompt or the output, x / r if x > 0 else x * r
  presence / frequency (OpenAI): x -= frequency * count + presence * (count > 0), count = times generated so far
  ban: x = -inf where ban[bsel[r]] is set (bsel[r] < 0: no ban; min_tokens holds EOS + stop ids off by slot)
  mask: x = -inf where the row's bitmask bit is 0 (xgrammar layout: bit j of int32 word w is token 32 w + j)
sample: temperature <= 0 is greedy (argmax). Otherwise y = x / temperature, then the kept set is
  top-k (k > 0: y >= the k-th largest, ties kept), then top-p on the top-k renormalized distribution (the smallest
  prefix of the sorted tokens whose mass reaches p; ties with its last value kept), then min-p (p >= min_p * p_max,
  i.e. y >= max(y) + ln(min_p)); the token is argmax over the kept set of y + Gumbel noise, an exact sample from
  softmax(y) restricted to it. The noise is a counter hash of (seed, step, token): reproducible per request and
  independent of batch composition (n > 1 uses seed + i, as the server does).

API (B rows, V = vocab; per-row parameters are device tensors [B])
    process(x, bias=None, counts=None, seen=None, rep=None, freq=None, pres=None, bits=None, ban=None, bsel=None)
        x [B, V] fp32 in place; counts [B, V] int32, seen [B, V] uint8 (prompt tokens), bits [B, ceil(V/32)] int32,
        ban [S, V] uint8 (banned ids per slot), bsel [B] int64 (the row's ban row, or -1)
    tok = sample(x, temp, top_p, top_k, min_p, seed, step, sort=True, minp=True, out=None)
        -> int64 [B] (into out). sort=False skips the sort when no row uses top-k / top-p, minp=False the
        full-vocab max when no row uses min-p (the caller knows from the requests): with neither, 2 launches.
    count(counts, tok)    counts[r, tok[r]] += 1
    logprobs(x, tok, K, out=None) -> fp32 [B, 1 + 2K]: log_softmax(x)[r, tok[r]], then the top K ids (as floats, exact
        below 2^24), then their log_softmax values; ties (e.g. -inf) by lowest id. Two launches (per-block max, sum of
        exp and top K; then a merge per row); torch's single-row log_softmax + topk over the vocab cost ~90 us.
        Value order as torch's epilogue, (x - max) - log(sum); the sum's order differs (last-bit differences).
"""
import torch
import triton
import triton.language as tl

from .common import PDL, gdc_launch_dependents, gdc_wait

BV, PBV = 4096, 1024  # vocab per program: pick (fewer partials), process (fewer registers)


@triton.jit
def _process_kernel(x_ptr, bias_ptr, cnt_ptr, seen_ptr, rep_ptr, freq_ptr, pres_ptr, ban_ptr, bsel_ptr, bits_ptr, V,
                    nw, HAS_BIAS: tl.constexpr, HAS_PEN: tl.constexpr, HAS_BAN: tl.constexpr, HAS_MASK: tl.constexpr,
                    BV: tl.constexpr):
    r = tl.program_id(1)
    v = tl.program_id(0) * BV + tl.arange(0, BV)
    vm = v < V
    off = r.to(tl.int64) * V + v
    gdc_wait()
    gdc_launch_dependents()
    x = tl.load(x_ptr + off, mask=vm, other=0.)
    if HAS_BIAS:
        x += tl.load(bias_ptr + off, mask=vm, other=0.)
    if HAS_PEN:
        c = tl.load(cnt_ptr + off, mask=vm, other=0)
        seen = (tl.load(seen_ptr + off, mask=vm, other=0) != 0) | (c > 0)
        rep = tl.load(rep_ptr + r)
        x = tl.where(seen, tl.where(x > 0, x / rep, x * rep), x)
        x -= tl.load(freq_ptr + r) * c.to(tl.float32) + tl.load(pres_ptr + r) * (c > 0).to(tl.float32)
    if HAS_BAN:
        b = tl.load(bsel_ptr + r)
        hit = tl.load(ban_ptr + tl.maximum(b, 0) * V + v, mask=vm, other=0) != 0
        x = tl.where(hit & (b >= 0), -float('inf'), x)
    if HAS_MASK:
        w = tl.load(bits_ptr + r.to(tl.int64) * nw + v // 32, mask=vm, other=0)
        x = tl.where(((w >> (v % 32)) & 1) != 0, x, -float('inf'))
    tl.store(x_ptr + off, x, mask=vm)


def process(x, bias=None, counts=None, seen=None, rep=None, freq=None, pres=None, bits=None, ban=None, bsel=None):
    B, V = x.shape
    pen = counts is not None
    _process_kernel[(triton.cdiv(V, PBV), B)](
        x, bias if bias is not None else x, counts if pen else x, seen if pen else x, rep if pen else x,
        freq if pen else x, pres if pen else x, ban if ban is not None else x, bsel if ban is not None else x,
        bits if bits is not None else x, V, bits.shape[1] if bits is not None else 0, HAS_BIAS=bias is not None,
        HAS_PEN=pen, HAS_BAN=ban is not None, HAS_MASK=bits is not None, BV=PBV, num_warps=4, launch_pdl=PDL)
    return x


@triton.jit
def _fmix(h):  # murmur3 finalizer (uint32)
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    return h ^ (h >> 16)


@triton.jit
def _pick_kernel(x_ptr, temp_ptr, thr_ptr, seed_ptr, step_ptr, val_ptr, idx_ptr, V, NB, HAS_THR: tl.constexpr,
                 BV: tl.constexpr):
    """Per (row, vocab block): max of y + Gumbel over the kept tokens (or of x for greedy rows), and its index."""
    r, blk = tl.program_id(1), tl.program_id(0)
    v = blk * BV + tl.arange(0, BV)
    vm = v < V
    gdc_wait()
    gdc_launch_dependents()
    x = tl.load(x_ptr + r.to(tl.int64) * V + v, mask=vm, other=-float('inf'))
    temp = tl.load(temp_ptr + r)
    key = _fmix(tl.load(step_ptr + r).to(tl.uint32) * 0x9E3779B1 + _fmix(tl.load(seed_ptr + r).to(tl.uint32)))
    h = _fmix(v.to(tl.uint32) * 0x85EBCA77 + key)
    # 23 bits: (2^23 - 1) + 0.5 is exact in fp32, so u < 1 strictly. With 24 bits it rounded to 2^24, u == 1, and the
    # noise was +inf: ~1.5% of sampled steps (no top-k/top-p cut) emitted a random vocab token.
    u = ((h >> 9).to(tl.float32) + 0.5) * 1.1920928955078125e-07  # (0, 1)
    y = x / tl.where(temp > 0, temp, 1.0)
    noisy = y - tl.log(-tl.log(u))
    if HAS_THR:
        noisy = tl.where(y >= tl.load(thr_ptr + r), noisy, -float('inf'))
    s = tl.where(temp > 0, noisy, x)
    s = tl.where(vm, s, -float('inf'))
    m = tl.max(s, 0)
    i = tl.min(tl.where(s == m, v, 2147483647), 0)  # first index of the max
    tl.store(val_ptr + r * NB + blk, m)
    tl.store(idx_ptr + r * NB + blk, i)


@triton.jit
def _final_kernel(val_ptr, idx_ptr, tok_ptr, NB, BNB: tl.constexpr):
    """Per row: the block winner with the largest value, the first block on ties (= the lowest index)."""
    r = tl.program_id(0)
    b = tl.arange(0, BNB)
    gdc_wait()
    v = tl.load(val_ptr + r * NB + b, mask=b < NB, other=-float('inf'))
    first = tl.min(tl.where(v == tl.max(v, 0), b, BNB), 0)
    tl.store(tok_ptr + r, tl.load(idx_ptr + r * NB + first).to(tl.int64))


def sample(x, temp, top_p, top_k, min_p, seed, step, sort=True, minp=True, out=None):
    B, V = x.shape
    NB = triton.cdiv(V, BV)
    val = torch.empty(B, NB, device=x.device)
    idx = torch.empty(B, NB, dtype=torch.int32, device=x.device)
    tok = torch.empty(B, dtype=torch.int64, device=x.device) if out is None else out
    thr = None
    if sort or minp:
        thr = _thresholds(x, temp, top_p, top_k, min_p, sort)
    _pick_kernel[(NB, B)](x, temp.float().contiguous(), thr if thr is not None else x, seed, step, val, idx, V, NB,
                          HAS_THR=thr is not None, BV=BV, num_warps=4, launch_pdl=PDL)
    _final_kernel[(B,)](val, idx, tok, NB, BNB=triton.next_power_of_2(NB), num_warps=1, launch_pdl=PDL)
    return tok


def _thresholds(x, temp, top_p, top_k, min_p, sort):
    """Per row: the smallest kept y = x / temperature (top-k, top-p, min-p)."""
    B, V = x.shape
    t = torch.where(temp > 0, temp, 1.0)[:, None]
    neg = torch.full((B,), -float('inf'), device=x.device)
    thr = neg
    if sort:
        y = (x / t).sort(-1, descending=True).values
        k = torch.where((top_k > 0) & (top_k < V), top_k, V).long()
        thr_k = y.gather(1, (k - 1)[:, None])[:, 0]
        y = torch.where(torch.arange(V, device=x.device)[None] < k[:, None], y, -float('inf'))
        p = y.softmax(-1)
        keep = ((p.cumsum(-1) - p) < top_p[:, None]).sum(-1).clamp(min=1)  # exclusive mass < p, at least 1
        keep = torch.where(top_p >= 1, k, keep)  # p = 1 keeps everything (the cumsum may round past 1 early)
        thr = torch.maximum(thr_k, y.gather(1, (keep - 1)[:, None])[:, 0])
    ymax = (x / t).amax(-1)
    thr = torch.maximum(thr, torch.where(min_p > 0, ymax + torch.log(min_p.clamp_min(1e-30)), neg))
    return thr.float().contiguous()


@triton.jit
def _lp_part_kernel(x_ptr, m_ptr, s_ptr, cv_ptr, ci_ptr, V, NB, K: tl.constexpr, BV: tl.constexpr):
    """Per (row, vocab block): max, sum of exp(x - max), and the top K (value, id), ties by lowest id."""
    r, blk = tl.program_id(1), tl.program_id(0)
    v = blk * BV + tl.arange(0, BV)
    gdc_wait()
    gdc_launch_dependents()
    x = tl.load(x_ptr + r.to(tl.int64) * V + v, mask=v < V, other=-float('inf'))
    m = tl.max(x, 0)
    tl.store(m_ptr + r * NB + blk, m)
    tl.store(s_ptr + r * NB + blk, tl.sum(tl.where(x > -float('inf'), tl.exp(x - m), 0.), 0))
    alive = v < V
    for j in tl.static_range(K):
        mj = tl.max(tl.where(alive, x, -float('inf')), 0)
        ij = tl.min(tl.where(alive & (x == mj), v, 2147483647), 0)
        tl.store(cv_ptr + (r * NB + blk) * K + j, mj)
        tl.store(ci_ptr + (r * NB + blk) * K + j, ij)
        alive &= v != ij


@triton.jit
def _lp_final_kernel(x_ptr, tok_ptr, m_ptr, s_ptr, cv_ptr, ci_ptr, out_ptr, V, NB, K: tl.constexpr,
                     BNB: tl.constexpr, BC: tl.constexpr):
    """Per row: log-sum-exp from the blocks' partials, the token's logprob, the top K of the blocks' candidates."""
    r = tl.program_id(0)
    b = tl.arange(0, BNB)
    gdc_wait()
    m = tl.load(m_ptr + r * NB + b, mask=b < NB, other=-float('inf'))
    mx = tl.max(m, 0)
    lsum = tl.log(tl.sum(tl.where(m > -float('inf'), tl.load(s_ptr + r * NB + b, mask=b < NB, other=0.) *
                                  tl.exp(m - mx), 0.), 0))
    o = out_ptr + r * (1 + 2 * K)
    xt = tl.load(x_ptr + r.to(tl.int64) * V + tl.load(tok_ptr + r))
    tl.store(o, (xt - mx) - lsum)
    c = tl.arange(0, BC)
    alive = c < NB * K
    cv = tl.load(cv_ptr + r * NB * K + c, mask=alive, other=-float('inf'))
    ci = tl.load(ci_ptr + r * NB * K + c, mask=alive, other=2147483647)
    for j in tl.static_range(K):
        mj = tl.max(tl.where(alive, cv, -float('inf')), 0)
        ij = tl.min(tl.where(alive & (cv == mj), ci, 2147483647), 0)
        tl.store(o + 1 + j, ij.to(tl.float32))
        tl.store(o + 1 + K + j, (mj - mx) - lsum)
        alive &= ci != ij


def logprobs(x, tok, K, out=None):
    B, V = x.shape
    NB = triton.cdiv(V, BV)
    m, s = torch.empty(B, NB, device=x.device), torch.empty(B, NB, device=x.device)
    cv = torch.empty(B, NB * K, device=x.device)
    ci = torch.empty(B, NB * K, dtype=torch.int32, device=x.device)
    out = torch.empty(B, 1 + 2 * K, device=x.device) if out is None else out
    _lp_part_kernel[(NB, B)](x, m, s, cv, ci, V, NB, K=K, BV=BV, num_warps=8, launch_pdl=PDL)
    _lp_final_kernel[(B,)](x, tok, m, s, cv, ci, out, V, NB, K=K, BNB=triton.next_power_of_2(NB),
                           BC=triton.next_power_of_2(NB * K), num_warps=4, launch_pdl=PDL)
    return out


def count(counts, tok):
    counts.scatter_add_(1, tok[:, None], torch.ones_like(tok[:, None], dtype=counts.dtype))


def compile_cases():
    yield ('sample.process', _process_kernel,
           dict(x_ptr='*fp32', bias_ptr='*fp32', cnt_ptr='*i32', seen_ptr='*u8', rep_ptr='*fp32', freq_ptr='*fp32',
                pres_ptr='*fp32', ban_ptr='*u8', bsel_ptr='*i64', bits_ptr='*i32', V='i32', nw='i32'),
           dict(HAS_BIAS=True, HAS_PEN=True, HAS_BAN=True, HAS_MASK=True, BV=PBV), 4)
    yield ('sample.pick', _pick_kernel,
           dict(x_ptr='*fp32', temp_ptr='*fp32', thr_ptr='*fp32', seed_ptr='*i64', step_ptr='*i64', val_ptr='*fp32',
                idx_ptr='*i32', V='i32', NB='i32'), dict(HAS_THR=True, BV=BV), 4)
    yield ('sample.final', _final_kernel, dict(val_ptr='*fp32', idx_ptr='*i32', tok_ptr='*i64', NB='i32'),
           dict(BNB=64), 1)
    yield ('sample.lp_part', _lp_part_kernel, dict(x_ptr='*fp32', m_ptr='*fp32', s_ptr='*fp32', cv_ptr='*fp32',
                                                   ci_ptr='*i32', V='i32', NB='i32'), dict(K=20, BV=BV), 8)
    yield ('sample.lp_final', _lp_final_kernel,
           dict(x_ptr='*fp32', tok_ptr='*i64', m_ptr='*fp32', s_ptr='*fp32', cv_ptr='*fp32', ci_ptr='*i32',
                out_ptr='*fp32', V='i32', NB='i32'), dict(K=20, BNB=64, BC=2048), 4)
