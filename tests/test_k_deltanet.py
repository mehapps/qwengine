"""kernels/deltanet.py vs ref.deltanet's math (Triton interpreter): prefill (chunked WY form), decode, and the
speculative verify / commit replay."""
import torch
import torch.nn.functional as F

from test_k_common import activations, checkpoint, noise, rel
from kernels import common, deltanet as dn
import ref


def dn_ref(qkv, a, b, z, W, S0, hist):
    """ref.deltanet from the projection outputs on, continuing from state S0 [32, 128, 128] and conv history
    hist [3, 8192] -> (o [T, 4096] = the out_proj input, final state)."""
    T = len(qkv)
    y = ref.causal_conv(torch.cat([hist.float(), qkv.float()]), W['conv'].float().reshape(8192, 1, 4))[3:]
    q, k, v = y.split([2048, 2048, 4096], -1)
    q = ref.l2norm(q.reshape(T, 16, 128)).repeat_interleave(2, 1) * 128**-0.5
    k = ref.l2norm(k.reshape(T, 16, 128)).repeat_interleave(2, 1)
    beta = torch.sigmoid(b.float())
    g = -W['A_log'].float().exp() * F.softplus(a.float() + W['dt_bias'].float())
    o, S = ref.gated_delta_rule(q, k, v.reshape(T, 32, 128), g, beta, S0)
    zz = z.float().view(T, 32, 128)
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * W['norm'].float() * torch.sigmoid(zz)
    return o.flatten(1), S


def random_case(T, gen, scale=1.0):
    r = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    W = {'conv': (r(8192, 1, 4) * 0.4).bfloat16(), 'A_log': (r(32) * 0.5).bfloat16(), 'dt_bias': r(32).bfloat16(),
         'norm': (1 + 0.1 * r(128)).bfloat16()}
    qkv, a, b, z = (r(T, 8192) * scale).bfloat16(), (r(T, 32) * 2).bfloat16(), r(T, 32).bfloat16(), \
        r(T, 4096).bfloat16()
    return W, qkv, a, b, z, r(32, 128, 128) * 0.05, (r(3, 8192) * scale).bfloat16()


def pools(S0, hist, S=3, slot=1):
    state = torch.zeros(S, 32, 128, 128)
    conv = torch.zeros(S, 3, 8192, dtype=torch.bfloat16)
    state[slot], conv[slot] = S0, hist
    return state, conv


def check(name, got, want, base, tol=2.0):
    print(f'{name}: rel {rel(got, want):.2e} (1-ulp noise {base:.2e})')
    assert rel(got, want) < tol * base


def run_prefill(name, W, qkv, a, b, z, S0, hist, cuts=()):
    want, S_want = dn_ref(qkv, a, b, z, W, S0, hist)
    base = noise(lambda q, a_, b_, z_: dn_ref(q, a_, b_, z_, W, S0, hist)[0], qkv, a, b, z)
    state, conv = pools(S0, hist)
    outs, s0 = [], 0
    for e in list(cuts) + [len(qkv)]:
        outs.append(dn.prefill(qkv[s0:e], a[s0:e], b[s0:e], z[s0:e], W, state, conv, 1))
        s0 = e
    check(f'{name} prefill cuts={list(cuts)} out', torch.cat(outs), want, base)
    print(f'   final state rel {rel(state[1], S_want):.2e}')
    assert rel(state[1], S_want) < base
    assert torch.equal(conv[1], torch.cat([hist, qkv])[-3:]) and not state[0].any() and not state[2].any()


def test_prefill_random():
    gen = torch.Generator().manual_seed(0)
    W, qkv, a, b, z, S0, hist = random_case(150, gen)
    run_prefill('random T=150', W, qkv, a, b, z, S0, hist)  # 2 full chunks + a partial one
    run_prefill('random T=150', W, qkv, a, b, z, S0, hist, cuts=(37, 101))  # state + conv history carried


def test_prefill_alike_keys():
    """Near-identical keys, beta ~ 1, no decay: (I + A) is far from I (the case real activations hit)."""
    gen = torch.Generator().manual_seed(2)
    W, qkv, a, b, z, S0, hist = random_case(96, gen)
    qkv = qkv.float()
    qkv[:, 2048:4096] = qkv[:1, 2048:4096] + 0.05 * qkv[:, 2048:4096]
    a, b = torch.full_like(a, -30.), torch.full_like(b, 8.)
    run_prefill('alike keys T=96', W, qkv.bfloat16(), a, b, z, S0, hist)


def test_step_decode_verify_commit():
    gen = torch.Generator().manual_seed(1)
    n = 5
    W, qkv, a, b, z, S0, hist = random_case(2 * n, gen)
    # 2 sequences in slots 2 and 0 with their own states; sequence i uses rows i*n .. i*n+n-1
    state, conv = torch.zeros(3, 32, 128, 128), torch.zeros(3, 3, 8192, dtype=torch.bfloat16)
    slots = torch.tensor([2, 0], dtype=torch.int32)
    state[2], state[0] = S0, S0.flip(0)
    conv[2], conv[0] = hist, hist.flip(0)
    S_init, c_init = state.clone(), conv.clone()
    seq = lambda x: x.view(2, n, *x.shape[1:])  # noqa: E731
    wants = [dn_ref(seq(qkv)[i], seq(a)[i], seq(b)[i], seq(z)[i], W, S_init[s], c_init[s])
             for i, s in enumerate((2, 0))]

    # plain decode, one token per step
    outs = []
    for t in range(n):
        sl = lambda x: seq(x)[:, t:t + 1].contiguous()  # noqa: E731
        outs.append(dn.step(sl(qkv), sl(a), sl(b), sl(z), W, state, conv, slots))
        common.commit_hist(conv, slots, sl(qkv))
    dec = torch.cat(outs, 1)
    for i in range(2):
        base = noise(lambda q, a_, b_, z_: dn_ref(q, a_, b_, z_, W, S_init[(2, 0)[i]], c_init[(2, 0)[i]])[0],
                     seq(qkv)[i], seq(a)[i], seq(b)[i], seq(z)[i])
        check(f'decode seq {i}', dec[i], wants[i][0], base)
        assert rel(state[(2, 0)[i]], wants[i][1]) < base
    S_dec, c_dec = state.clone(), conv.clone()

    # verify all n at once without writing the state, then commit 3 of seq 0 and all of seq 1
    state.copy_(S_init)
    conv.copy_(c_init)
    ver = dn.step(seq(qkv), seq(a), seq(b), seq(z), W, state, conv, slots, write_state=False)
    assert torch.equal(state, S_init) and torch.equal(ver, dec)  # same kernel, same order: bit-identical outputs
    counts = torch.tensor([3, n], dtype=torch.int32)
    dn.step(seq(qkv), seq(a), seq(b), seq(z), W, state, conv, slots, counts=counts)
    common.commit_hist(conv, slots, seq(qkv), counts)
    assert torch.equal(state[0], S_dec[0]) and torch.equal(conv[0], c_dec[0])  # all accepted == plain decode
    want3 = dn_ref(seq(qkv)[0, :3], seq(a)[0, :3], seq(b)[0, :3], seq(z)[0, :3], W, S_init[2], c_init[2])[1]
    assert rel(state[2], want3) < 1e-5
    assert torch.equal(conv[2], torch.cat([c_init[2], seq(qkv)[0, :3]])[-3:])


def test_real_layer():
    ck = checkpoint()
    x = activations()['dn0'][:150].bfloat16().float()
    W0 = ref.load_layer(ck, 0)
    p = 'linear_attn.'
    W = {'conv': W0[p + 'conv1d.weight'], 'A_log': W0[p + 'A_log'], 'dt_bias': W0[p + 'dt_bias'],
         'norm': W0[p + 'norm.weight']}
    proj = lambda n: (x @ W0[p + n].T).bfloat16()  # noqa: E731
    qkv, a, b, z = (proj(f'in_proj_{n}.weight') for n in ('qkv', 'a', 'b', 'z'))
    S0, hist = torch.zeros(32, 128, 128), torch.zeros(3, 8192, dtype=torch.bfloat16)
    # the restated reference equals ref.deltanet (fed the same bf16-rounded projections)
    want, _ = dn_ref(qkv, a, b, z, W, S0, hist)
    full = ref.deltanet({k: (v.bfloat16().float() if 'in_proj' in k else v) for k, v in W0.items()}, x)
    assert rel(want @ W0[p + 'out_proj.weight'].T, full) < 3e-3  # (ref.deltanet keeps its projections in fp32)
    run_prefill('real layer 0', W, qkv, a, b, z, S0, hist, cuts=(70,))


def test_fused_ab_views_match_contiguous():
    """a / b as column views of one [.., 64] a|b GEMM output (row stride 64) give bit-identical results."""
    gen = torch.Generator().manual_seed(3)
    W, qkv, a, b, z, S0, hist = random_case(70, gen)
    ab = torch.cat([a, b], -1)
    outs = []
    for aa, bb in ((a, b), (ab[:, :32], ab[:, 32:])):
        state, conv = pools(S0, hist)
        o = dn.prefill(qkv[:67], aa[:67], bb[:67], z[:67], W, state, conv, 1)
        r = lambda x: x[67:].view(1, 3, -1)  # noqa: E731 (3 decode rows of slot 1)
        o2 = dn.step(r(qkv), r(aa), r(bb), r(z), W, state, conv, torch.tensor([1], dtype=torch.int32))
        r1 = lambda x: x[67:68].view(1, 1, -1)  # noqa: E731 (n = 1: the size-1 dim's stride is arbitrary)
        o3 = dn.step(r1(qkv), r1(aa), r1(bb), r1(z), W, state.clone(), conv.clone(),
                     torch.tensor([1], dtype=torch.int32))
        outs.append((o, o2, o3, state[1].clone()))
    assert all(torch.equal(x, y) for x, y in zip(*outs))


def test_step_hist_fused():
    """step(hist=True) == step + common.commit_hist, bit for bit (decode and commit counts; NV 1 and 4)."""
    gen = torch.Generator().manual_seed(4)
    n = 3
    W, qkv, a, b, z, S0, hist = random_case(2 * n, gen)
    slots, counts = torch.tensor([2, 0], dtype=torch.int32), torch.tensor([2, n], dtype=torch.int32)
    seq = lambda x: x.view(2, n, *x.shape[1:])  # noqa: E731
    state, conv = pools(S0, hist)
    state[0], conv[0] = S0.flip(0), hist.flip(0)
    for nv in (1, 4):
        for cnt in (None, counts):
            runs = []
            for fused in (False, True):
                st, cv = state.clone(), conv.clone()
                for t in range(n) if cnt is None else (None,):
                    sl = (lambda x: seq(x)[:, t:t + 1]) if cnt is None else seq  # noqa: E731
                    o = dn.step(sl(qkv), sl(a), sl(b), sl(z), W, st, cv, slots, counts=cnt, nv=nv, hist=fused)
                    if not fused:
                        common.commit_hist(cv, slots, sl(qkv), cnt)
                runs.append((o[0, :2], o[1], st, cv))  # (rows past a sequence's count aren't written)
            assert all(torch.equal(x, y) for x, y in zip(*runs))
            assert not torch.equal(runs[1][3], conv)  # (the history moved)
            if cnt is not None:  # out=False (the commit replay): same state and history, no outputs
                st, cv = state.clone(), conv.clone()
                dn.step(seq(qkv), seq(a), seq(b), seq(z), W, st, cv, slots, counts=cnt, nv=nv, hist=True, out=False)
                assert torch.equal(st, runs[1][2]) and torch.equal(cv, runs[1][3])
