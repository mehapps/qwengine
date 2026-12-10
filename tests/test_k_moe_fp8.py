"""kernels/moe.py and kernels/fp8.py vs the fp32 math of ref.py (Triton interpreter)."""
import torch
import torch.nn.functional as F

from test_k_common import activations, checkpoint, noise, rel
from kernels import fp8, moe
import ref


def test_fp8_gemm_matches_dequantized_math():
    torch.manual_seed(0)
    # GEMV (N <= 640; two K steps at K 1024, N not a multiple of BN), the decode MMA (N > 640), 37 / 130: prefill tiles
    for T, N, K in ((1, 40, 512), (9, 42, 1024), (3, 648, 512), (37, 72, 256), (130, 136, 128)):
        x = torch.randn(T, K).bfloat16()
        w = torch.randn(N, K) * 0.05
        q, s = fp8.quant_w(w)
        want = x.float() @ (q.float() * s[:, None]).T
        y = fp8.gemm(x, q, s, out=torch.empty(T, N))
        assert rel(y, want) < 1e-6, (T, rel(y, want))
        assert torch.equal(fp8.gemm(x, q, s), y.bfloat16())  # bf16 out = the fp32 result rounded once
        wb = w.bfloat16()
        assert rel(fp8.gemm(x, wb, out=torch.empty(T, N)), x.float() @ wb.float().T) < 1e-6
        # informational: the weight rounding itself, vs the self-noise of the bf16 inputs
        q_err, base = rel(want, x.float() @ w.T), noise(lambda a: a @ w.T, x.float())
        assert q_err < 0.04 and base < 0.01


def test_fp8_gemm_decode_rows_match_t1():
    """T <= 16 (decode batches, spec verify): every row bit for bit == that row alone at T = 1, so spec decoding and
    batching don't change greedy output. GEMV (N <= 640) only: the interpreter's tl.dot (BLAS) doesn't keep the tensor
    core's per-row sum order, so the MMA (N > 640) is checked on sm_120 by tests/gpu_fp8_exact.py."""
    torch.manual_seed(0)
    N, K = 40, 1024
    x = torch.randn(16, K).bfloat16()
    q, s = fp8.quant_w(torch.randn(N, K) * 0.05)
    for dt in (torch.float32, torch.bfloat16):
        alone = torch.cat([fp8.gemm(x[i:i + 1], q, s, out=torch.empty(1, N, dtype=dt)) for i in range(16)])
        for T in range(2, 17):
            assert torch.equal(fp8.gemm(x[:T], q, s, out=torch.empty(T, N, dtype=dt)), alone[:T]), (dt, T)


def random_nvfp4(rows, cols, gen):
    w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen)
    s = (torch.rand(rows, cols // 16, generator=gen) * 0.02 + 0.001).to(torch.float8_e4m3fn)
    return w, s


def fake_experts(gen):
    """Random weights in the stacked layout, for a few experts only (the rest zero: never routed)."""
    W = {'w13': torch.zeros(moe.E, 1024, 1024, dtype=torch.uint8),
         's13': torch.zeros(moe.E, 1024, 128).to(torch.float8_e4m3fn),
         'g13': torch.rand(moe.E, 2, generator=gen) + 0.5, 'w2': torch.zeros(moe.E, 2048, 256, dtype=torch.uint8),
         's2': torch.zeros(moe.E, 2048, 32).to(torch.float8_e4m3fn), 'g2': torch.rand(moe.E, generator=gen) + 0.5}
    for e in range(0, moe.E, 23):
        W['w13'][e], W['s13'][e] = random_nvfp4(1024, 2048, gen)
        W['w2'][e], W['s2'][e] = random_nvfp4(2048, 512, gen)
    return W


def dequant(w, s, g):
    codes = torch.stack([w & 15, w >> 4], -1).flatten(-2).long()
    return ref.E2M1[codes] * s.float().repeat_interleave(16, -1) * g


def moe_ref(x, idx, wts, W, act_bf16=False):
    """fp32 math of ref.moe's routed part; act_bf16 rounds SiLU(gate) * up to bf16 as the kernel stores it."""
    out = torch.zeros(x.shape[0], 2048)
    for t in range(x.shape[0]):
        for k in range(8):
            e = int(idx[t, k])
            gate = dequant(W['w13'][e, :512], W['s13'][e, :512], W['g13'][e, 0])
            up = dequant(W['w13'][e, 512:], W['s13'][e, 512:], W['g13'][e, 1])
            down = dequant(W['w2'][e], W['s2'][e], W['g2'][e])
            h = x[t].float()
            act = F.silu(h @ gate.T) * (h @ up.T)
            out[t] += wts[t, k] * ((act.bfloat16().float() if act_bf16 else act) @ down.T)
    return out


def check(name, got, x, idx, wts, W, want=None):
    """Exact vs the same math with the kernel's one extra rounding (act in bf16); vs fp32 within 2x the self-noise."""
    want = moe_ref(x, idx, wts, W) if want is None else want
    exact = rel(got, moe_ref(x, idx, wts, W, act_bf16=True))
    base = noise(lambda a: moe_ref(a, idx, wts, W), x.float())
    print(f'{name}: rel vs fp32 {rel(got, want):.2e}, 1-ulp noise {base:.2e}, vs bf16-act math {exact:.2e}')
    assert exact < 1e-4 and rel(got, want) < 2 * base  # exact: a few act elements round the other way


def test_moe_random_weights_decode_and_prefill_tiles():
    gen = torch.Generator().manual_seed(0)
    W = fake_experts(gen)
    used = torch.arange(0, moe.E, 23)
    for T in (1, 3, 17):  # P = 8, 24 (per-pair GEMV), 136 (BM 64 MMA tiles)
        x = (torch.randn(T, 2048, generator=gen) * 0.5).bfloat16()
        idx = torch.stack([used[torch.randperm(len(used), generator=gen)[:8]] for _ in range(T)])
        if T == 17:
            idx[:, 0] = used[0]  # one expert shared by all tokens (a multi-row block)
        wts = torch.rand(T, 8, generator=gen)
        wts /= wts.sum(-1, keepdim=True)
        check(f'moe random T={T}', moe.moe(x, idx, wts, W), x, idx, wts, W)


def test_moe_real_layer():
    ck = checkpoint()
    cap = activations()
    L = 3
    x = cap[f'moe{L}'][:4].bfloat16()
    W = moe.stack(ck.raw, L)
    gate = ck.f32(f'{ref.LM}layers.{L}.mlp.gate.weight')
    wts, idx = (x.float() @ gate.T).softmax(-1).topk(8, -1)
    wts = wts / wts.sum(-1, keepdim=True)
    want = torch.zeros(len(x), 2048)
    for t in range(len(x)):
        for k in range(8):
            g, u, d = ck.expert(L, int(idx[t, k]))
            want[t] += wts[t, k] * ((F.silu(x[t].float() @ g.T) * (x[t].float() @ u.T)) @ d.T)
    check(f'moe real layer {L}', moe.moe(x, idx, wts, W), x, idx, wts, W, want)


def test_route_matches_torch_topk_softmax():
    torch.manual_seed(0)
    for T in (1, 4, 37):
        lg = torch.randn(T, 256)
        idx, wts = moe.route(lg)
        val, want = lg.topk(8, -1)
        assert torch.equal(idx.long(), want)
        assert torch.allclose(wts, val.softmax(-1), atol=1e-6)
    lg = torch.zeros(1, 256)
    lg[0, [7, 3, 200]] = 1.0
    assert moe.route(lg)[0][0, :4].tolist() == [3, 7, 200, 0]  # ties: lower expert first


def test_route_pairs_fused_routing_and_shared_pair():
    """route_pairs == route then pairs, bit for bit (ties, -0 included); the shared expert as a 9th pair matches its
    fp32 math within the bf16 act rounding, and routed outputs/weights don't change with it."""
    gen = torch.Generator().manual_seed(1)
    W = fake_experts(gen)
    used = torch.arange(0, moe.E, 23)
    T = 2
    x = (torch.randn(T, 2048, generator=gen) * 0.5).bfloat16()
    lg = torch.full((T, 257), -50.)  # strided view below, as model.py's fused router | shared gate GEMM
    lg[:, used] = torch.randn(T, len(used), generator=gen).round()  # ties
    lg[0, used[:3]] = -0.0
    lg[1, used[:2]] = 0.0
    idx, wts = moe.route(lg[:, :256])
    y, w = moe.route_pairs(x, lg[:, :256], W)
    assert torch.equal(w, wts) and torch.equal(y, moe.pairs(x, idx, W))
    gq, gs = fp8.quant_w(torch.randn(1024, 2048, generator=gen) * 0.05)
    dq, ds = fp8.quant_w(torch.randn(2048, 512, generator=gen) * 0.05)
    y2, w2, sh = moe.route_pairs(x, lg[:, :256], W, (gq, gs, dq, ds))
    assert torch.equal(y2, y) and torch.equal(w2, w)
    g = gq.float() * gs[:, None]
    act = (F.silu(x.float() @ g[:512].T) * (x.float() @ g[512:].T)).bfloat16().float()
    assert rel(sh, act @ (dq.float() * ds[:, None]).T) < 1e-4  # (a few act elements may round the other way)


def test_moe_prefill_weights_in_w2_same_bits():
    """The prefill w2 kernel multiplies by the routing weights itself: y[pair] == (expert output * weight_scale_2) *
    wts, the two rounded fp32 products the old torch combine did (then the same torch sum). Same blocks both ways (the
    interpreter's dot isn't per-row invariant; tile shapes are checked on the GPU, tests/kbench.py)."""
    gen = torch.Generator().manual_seed(3)
    W = fake_experts(gen)
    T, H = 17, moe.H
    used = torch.arange(0, moe.E, 23)
    x = (torch.randn(T, 2048, generator=gen) * 0.5).bfloat16()
    idx = torch.stack([used[torch.randperm(len(used), generator=gen)[:8]] for _ in range(T)])
    wts = torch.rand(T, 8, generator=gen)
    wts /= wts.sum(-1, keepdim=True)
    BM, BN13, BN2, BK, nw, _ = moe.cfg(8 * T)
    sorted_e, pair = idx.reshape(-1).sort(stable=True)
    n_blk = min(moe.E, 8 * T) + 8 * T // BM
    be, b0, b1 = moe.blocks(sorted_e, BM, n_blk)
    pair = pair.int()
    act = torch.empty(8 * T, moe.NI, dtype=torch.bfloat16)
    moe._w13_kernel[(moe.NI // BN13, n_blk)](x, pair, be, b0, b1, W['w13'], W['s13'], W['g13'], act, BM=BM, BN=BN13,
                                             BK=BK, H=H, NI=moe.NI)
    ys = []
    for w in (torch.ones(T, 8), wts):
        y = torch.empty(8 * T, H)
        moe._w2_kernel[(H // BN2, n_blk)](act, pair, be, b0, b1, W['w2'], W['s2'], W['g2'], y, w.contiguous(), BM=BM,
                                          BN=BN2, BK=BK, H=H, NI=moe.NI)
        ys.append(y)
    assert torch.equal(ys[1], ys[0] * wts.reshape(-1, 1))
