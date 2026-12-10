"""GPU (sm_120), tiny (< 200 MB, ~1 min with a warm Triton cache); safe next to prod. The decode-path kernels outside
fp8 / moe (those: gpu_fp8_exact.py, gpu_moe_exact.py), checked the way speculative decoding needs them: every row of a
T = 2..16 call bit for bit == that row alone at T = 1.
  - fp8.gemm on the fused projection widths (DeltaNet qkv|z|a|b 12352, QSA q|k|v 9216, router|gate 257 BF16)
  - common.silu_mul, common.moe_out (8 weighted pairs + both edits + gate)
  - deltanet.step for NV = 1, 2, 4: a verify of n rows == n plain T = 1 steps (outputs), commit (counts) == the state
    and conv history after those steps; strided (fused GEMM) inputs == contiguous ones
  - qsa.attention on a strided q (decode, 8 splits): rows of n = 16 == each alone; == contiguous q
  - common.commit_hist, qsa.commit_tail vs the torch reference (the previous implementation)
Then microbenchmarks (CUDA graph of 100 calls, median of 7): old torch glue vs the new launches.
    .venv/bin/python tests/gpu_decode_exact.py [--bench-only]
"""
import os
import statistics
import sys

os.environ.pop('TRITON_INTERPRET', None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import kvpool  # noqa: E402
from kernels import common, deltanet, fp8, qsa  # noqa: E402

d, bf = 'cuda', torch.bfloat16
torch.manual_seed(0)
bad = []


def check(name, ok):
    if not ok:
        bad.append(name)
    print(f'  {name}: {"ok" if ok else "MISMATCH"}', flush=True)


def rows_alone(f, X, T=16):
    """f(X[:t]) for t = 2..T == cat(f(X[i:i+1])) bit for bit."""
    alone = torch.cat([f(X[i:i + 1]) for i in range(T)])
    return all(torch.equal(f(X[:t]), alone[:t]) for t in range(2, T + 1))


def exact():
    print('exactness (rows of T = 2..16 == T = 1)')
    for N, wdt in ((12352, 'fp8'), (9216, 'fp8'), (257, 'bf16')):
        x = torch.randn(16, 2048, device=d).bfloat16()
        w = torch.randn(N, 2048, device=d) * .05
        q, s = (w.to(torch.float8_e4m3fn), torch.rand(N, device=d) + .5) if wdt == 'fp8' else (w.bfloat16(), None)
        for dt in (torch.float32, bf):
            check(f'fp8.gemm N={N} {wdt} -> {str(dt)[6:]}',
                  rows_alone(lambda a: fp8.gemm(a, q, s, torch.empty(len(a), N, device=d, dtype=dt)), x))
    gu = torch.randn(16, 1100, device=d)[:, :1024]  # strided rows
    check('common.silu_mul', rows_alone(common.silu_mul, gu))
    y8, wts = torch.randn(128, 2048, device=d), torch.rand(16, 8, device=d)
    sh, lg = torch.randn(16, 2048, device=d), torch.randn(16, 257, device=d)
    B1, B2 = (torch.linalg.qr(torch.randn(2048, 2, device=d))[0].contiguous() for _ in range(2))
    for ee, se in ((None, None), ((B1, 1.5), (B2, 1.5))):
        f = lambda i: common.moe_out(y8[8 * i[0]:8 * (i[-1] + 1)].contiguous(), wts[i[0]:i[-1] + 1].contiguous(),  # noqa
                                     sh[i[0]:i[-1] + 1].contiguous(), lg[i[0]:i[-1] + 1, 256], ee, se)
        check(f'common.moe_out edits={ee is not None}', rows_alone(f, torch.arange(16)))
    out = common.moe_out(y8, wts, sh, lg[:, 256], (B1, 1.5), (B2, 1.5))
    r = (y8.view(16, 8, -1) * wts[..., None]).sum(1)
    r = r - 1.5 * (r @ B1) @ B1.T
    s2 = sh - 1.5 * (sh @ B2) @ B2.T
    check('common.moe_out vs torch (rel < 1e-5)', ((out - (r + torch.sigmoid(lg[:, 256:]) * s2)).norm() / out.norm()) < 1e-5)

    # deltanet.step: a verify of n rows vs n plain steps; commit(counts) vs those steps' state
    W = {'conv': torch.randn(8192, 1, 4, device=d) * .3, 'A_log': torch.randn(32, device=d) * .5,
         'dt_bias': torch.randn(32, device=d) * .5, 'norm': torch.rand(128, device=d) + .5}
    S0, cv0 = torch.randn(1, 32, 128, 128, device=d) * .1, torch.randn(1, 3, 8192, device=d).bfloat16()
    P = torch.randn(16, 12352 + 64, device=d).bfloat16()[:, :12352]  # strided like the fused GEMM output
    qkv, z, ab = P[:, :8192], P[:, 8192:12288], P[:, 12288:]
    sl = torch.zeros(1, dtype=torch.int32, device=d)
    r3 = lambda t, n: t.view(1, n, -1)  # noqa: E731
    for nv in (1, 2, 4):
        S, cv, outs, states = S0.clone(), cv0.clone(), [], []
        for t in range(16):
            o = deltanet.step(r3(qkv[t:t + 1], 1), r3(ab[t:t + 1, :32], 1), r3(ab[t:t + 1, 32:], 1),
                              r3(z[t:t + 1], 1), W, S, cv, sl, nv=nv)
            common.commit_hist(cv, sl, r3(qkv[t:t + 1], 1))
            outs.append(o.view(1, -1))
            states.append((S.clone(), cv.clone()))
        want = torch.cat(outs)
        S, cv, ok_f = S0.clone(), cv0.clone(), True  # step(hist=True) == step + commit_hist (decode and commit)
        for t in range(16):
            o = deltanet.step(r3(qkv[t:t + 1], 1), r3(ab[t:t + 1, :32], 1), r3(ab[t:t + 1, 32:], 1),
                              r3(z[t:t + 1], 1), W, S, cv, sl, nv=nv, hist=True)
            ok_f &= torch.equal(o.view(1, -1), want[t:t + 1]) and torch.equal(S, states[t][0]) and \
                torch.equal(cv, states[t][1])
        ok = ok_c = True
        for n in range(2, 17):
            S, cv = S0.clone(), cv0.clone()
            o = deltanet.step(r3(qkv[:n], n), r3(ab[:n, :32], n), r3(ab[:n, 32:], n), r3(z[:n], n), W, S, cv, sl,
                              write_state=False, nv=nv)
            ok &= torch.equal(o.view(n, -1), want[:n]) and torch.equal(S, S0)
            a = torch.tensor([n - 1], dtype=torch.int32, device=d)  # commit n - 1 accepted rows
            deltanet.step(r3(qkv[:n], n), r3(ab[:n, :32], n), r3(ab[:n, 32:], n), r3(z[:n], n), W, S, cv, sl, a, nv=nv)
            common.commit_hist(cv, sl, r3(qkv[:n], n), a)
            ok_c &= torch.equal(S, states[n - 2][0]) and torch.equal(cv, states[n - 2][1])
            S, cv = S0.clone(), cv0.clone()
            deltanet.step(r3(qkv[:n], n), r3(ab[:n, :32], n), r3(ab[:n, 32:], n), r3(z[:n], n), W, S, cv, sl, a, nv=nv,
                          hist=True)
            ok_f &= torch.equal(S, states[n - 2][0]) and torch.equal(cv, states[n - 2][1])
            S, cv = S0.clone(), cv0.clone()  # the commit replay as model.py runs it (no outputs)
            deltanet.step(r3(qkv[:n], n), r3(ab[:n, :32], n), r3(ab[:n, 32:], n), r3(z[:n], n), W, S, cv, sl, a, nv=nv,
                          hist=True, out=False)
            ok_f &= torch.equal(S, states[n - 2][0]) and torch.equal(cv, states[n - 2][1])
        check(f'deltanet.step NV={nv}: verify n = 2..16 == plain steps', ok)
        check(f'deltanet.step NV={nv}: commit(counts) == plain steps (state, conv history)', ok_c)
        check(f'deltanet.step NV={nv}: hist=True == step + commit_hist (decode, commit)', ok_f)
        if nv == 1:
            base = want
        else:
            check(f'deltanet.step NV={nv} vs NV=1 (rel < 1e-3)', ((want.float() - base.float()).norm() / base.float().norm()) < 1e-3)
    c = [t.contiguous() for t in (qkv, ab, z)]
    S1, S2 = S0.clone(), S0.clone()
    o1 = deltanet.step(r3(qkv, 16), r3(ab[:, :32], 16), r3(ab[:, 32:], 16), r3(z, 16), W, S1, cv0.clone(), sl)
    o2 = deltanet.step(r3(c[0], 16), r3(c[1][:, :32], 16), r3(c[1][:, 32:], 16), r3(c[2], 16), W, S2, cv0.clone(), sl)
    check('deltanet.step strided == contiguous inputs', torch.equal(o1, o2) and torch.equal(S1, S2))

    # hc.mix with a pending write-back, fp8 weights: rows of T = 2..16 == alone (a, inject, new residual)
    from kernels import hc
    Wh = {'norm': torch.randn(8192, device=d).bfloat16() * .1,
          'down': ((torch.randn(256, 8192, device=d) * .05).to(torch.float8_e4m3fn), torch.rand(256, device=d)),
          'up': ((torch.randn(8192, 256, device=d) * .05).to(torch.float8_e4m3fn), torch.rand(8192, device=d)),
          'inject': torch.randn(4, 8192, device=d).bfloat16() * .05}
    xh, yh, ih = torch.randn(16, 8192, device=d), torch.randn(16, 2048, device=d), torch.rand(16, 4, device=d)

    def mixf(i):
        xo = torch.empty(len(i), 8192, device=d)
        a, inj = hc.mix(xh[i[0]:i[-1] + 1], Wh, (yh[i[0]:i[-1] + 1], ih[i[0]:i[-1] + 1]), xo)
        return torch.cat([a.float(), inj, xo], 1)
    check('hc.mix (fused write-back, inject)', rows_alone(mixf, torch.arange(16)))
    ok, first = True, mixf(torch.arange(16))
    for _ in range(3):  # the atomic counts are left at zero: repeated calls give the same bits
        ok &= torch.equal(mixf(torch.arange(16)), first)
    check('hc.mix repeatable', ok)

    # commit_hist / commit_tail vs the previous torch versions
    def hist_ref(hist, slots, rows, counts=None):
        B, n = rows.shape[:2]
        K = hist.shape[1]
        e = torch.cat([hist[slots.long()], rows.to(hist.dtype)], 1)
        cnt = torch.full((B,), n, device=d) if counts is None else counts.long()
        idx = (cnt[:, None] + torch.arange(K, device=d))[:, :, None].expand(B, K, e.shape[2])
        hist.index_copy_(0, slots.long(), e.gather(1, idx))
    ok = True
    for K, C in ((3, 8192), (9, 8192)):
        for B, n in ((1, 1), (3, 1), (1, 2), (1, 7), (1, 16), (1, 40)):
            h = torch.randn(4, K, C, device=d).bfloat16()
            rows = torch.randn(B, n, C + 64, device=d).bfloat16()[:, :, :C]
            slots = torch.tensor([2, 0, 3][:B], dtype=torch.int32, device=d)
            for cnt in (None, torch.randint(1, n + 1, (B,), dtype=torch.int32, device=d)):
                h1, h2 = h.clone(), h.clone()
                common.commit_hist(h1, slots, rows, cnt)
                hist_ref(h2, slots, rows, cnt)
                ok &= torch.equal(h1, h2)
    check('common.commit_hist == torch reference', ok)

    def tail_ref(itail, irope, slots, ik, cos, sin, P0, counts=None):
        B, n = ik.shape[:2]
        sl = slots.long()
        cnt = torch.full((B,), n, device=d) if counts is None else counts.long()
        P0 = P0.long()
        start = (P0 + cnt) // 4 * 4
        q = start[:, None] + torch.arange(3, device=d)
        new_rows = ik.gather(1, (q - P0[:, None]).clamp(0, n - 1)[:, :, None].expand(B, 3, 128))
        old_rows = itail[sl].gather(1, (q % 4)[:, :, None].expand(B, 3, 128))
        itail.index_copy_(0, sl, torch.where((q >= P0[:, None])[:, :, None], new_rows.to(itail.dtype), old_rows))
        i = (start - P0).clamp(0, n - 1)
        cs = torch.stack([cos[torch.arange(B, device=d), i], sin[torch.arange(B, device=d), i]], 1)
        irope.index_copy_(0, sl, torch.where(((start >= P0) & (start < P0 + cnt))[:, None, None], cs.to(irope.dtype), irope[sl]))
    ok = True
    for B, n in ((1, 1), (3, 1), (1, 5), (1, 16)):
        for p0 in range(8):
            it, ir = torch.randn(4, 3, 128, device=d).bfloat16(), torch.randn(4, 2, 64, device=d)
            ik = torch.randn(B, n, 640, device=d).bfloat16()[:, :, 512:]
            cs, sn = torch.randn(B, n, 64, device=d), torch.randn(B, n, 64, device=d)
            slots = torch.tensor([1, 3, 0][:B], dtype=torch.int32, device=d)
            P0 = torch.tensor([p0, p0 + 5, p0 + 2][:B], dtype=torch.int32, device=d)
            for cnt in (None, torch.randint(1, n + 1, (B,), dtype=torch.int32, device=d)):
                a, b = (it.clone(), ir.clone()), (it.clone(), ir.clone())
                qsa.commit_tail(*a, slots, ik, cs, sn, P0, cnt)
                tail_ref(*b, slots, ik, cs, sn, P0, cnt)
                ok &= torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    check('qsa.commit_tail == torch reference', ok)

    # qsa.attention, decode (sparse, 8 splits) on a strided q: rows of n = 16 == alone, == contiguous
    pool = {k: (torch.rand(8, rows, *sh, device=d) if dt == torch.float32 else
                torch.randint(0, 120, (8, rows, *sh), dtype=torch.uint8, device=d).view(dt) if dt != bf else
                torch.randn(8, rows, *sh, device=d).bfloat16())
            for k, (rows, sh, dt) in kvpool.PAGE_LAYOUT.items()}
    for k in ('ks', 'vs'):
        if pool[k].dtype == torch.float8_e4m3fn:
            pool[k] = (torch.rand(pool[k].shape, device=d) * .02).to(torch.float8_e4m3fn)
    Wq = {'q_norm': torch.randn(256, device=d).bfloat16() * .1}
    tbl = torch.arange(8, device=d)[None]
    qg = torch.randn(16, 9216, device=d).bfloat16()
    cs, sn = torch.randn(16, 64, device=d), torch.randn(16, 64, device=d)
    P0 = 300
    full = qsa.attention(qg[:, :8192], cs, sn, Wq, pool, 3, tbl, torch.tensor([P0], dtype=torch.int32, device=d), 16)
    alone = torch.cat([qsa.attention(qg[i:i + 1, :8192], cs[i:i + 1], sn[i:i + 1], Wq, pool, 3, tbl,
                                     torch.tensor([P0 + i], dtype=torch.int32, device=d), 1) for i in range(16)])
    cont = qsa.attention(qg[:, :8192].contiguous(), cs, sn, Wq, pool, 3, tbl,
                         torch.tensor([P0], dtype=torch.int32, device=d), 16)
    # qsa.write with the decode tail commit fused (n = 1) == write then commit_tail, every position mod 4
    Wk = {'k_norm': torch.randn(256, device=d).bfloat16() * .1, 'ik_norm': torch.randn(128, device=d).bfloat16() * .1}
    ok = True
    for p0 in range(296, 304):
        P0t = torch.tensor([p0, p0 + 1], dtype=torch.int32, device=d)  # two sequences, slots 2 and 0
        slots = torch.tensor([2, 0], dtype=torch.int32, device=d)
        tb2 = torch.stack([torch.arange(8, device=d), torch.arange(8, device=d).flip(0)])
        kv = torch.randn(2, 9216, device=d).bfloat16()
        iq = torch.randn(2, 640, device=d).bfloat16()
        c2, s2 = torch.randn(2, 64, device=d), torch.randn(2, 64, device=d)
        it, ir = torch.randn(4, 3, 128, device=d).bfloat16(), torch.randn(4, 2, 64, device=d)
        outs = []
        for fused in (False, True):
            pl, it_, irn = {k: v.clone() for k, v in pool.items()}, it.clone(), ir.clone()
            qsa.write(kv[:, 8192:8704], kv[:, 8704:], iq[:, 512:], c2, s2, Wk, pl, 3, tb2, P0t, it_, ir, slots,
                      irn if fused else None)
            if not fused:
                qsa.commit_tail(it_, irn, slots, iq.view(2, 1, -1)[:, :, 512:], c2.view(2, 1, -1), s2.view(2, 1, -1),
                                P0t)
            outs.append([it_, irn] + [pl[k] for k in sorted(pl)])
        ok &= all(torch.equal(a_.view(torch.uint8) if a_.dtype == torch.float8_e4m3fn else a_,
                              b_.view(torch.uint8) if b_.dtype == torch.float8_e4m3fn else b_) for a_, b_ in zip(*outs))
    check('qsa.write with fused tail == write + commit_tail', ok)
    check('qsa.attention strided q: rows of n = 16 == alone', torch.equal(full, alone))
    check('qsa.attention strided q == contiguous q', torch.equal(full, cont))


def graph_us(fn, reps=7, n=100):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / n)
    return statistics.median(ts)


def bench():
    print('\nmicrobench, T = 1 decode (µs per call, CUDA graph of 100, median of 7; prod traffic adds noise)')
    W = {'conv': torch.randn(8192, 1, 4, device=d) * .3, 'A_log': torch.randn(32, device=d) * .5,
         'dt_bias': torch.randn(32, device=d) * .5, 'norm': torch.rand(128, device=d) + .5}
    S, cv = torch.randn(4, 32, 128, 128, device=d) * .1, torch.randn(4, 3, 8192, device=d).bfloat16()
    P = torch.randn(1, 12352, device=d).bfloat16()
    sl = torch.tensor([2], dtype=torch.int32, device=d)
    v = lambda t: t.view(1, 1, -1)  # noqa: E731
    for nv in (1, 2, 4):
        us = graph_us(lambda: deltanet.step(v(P[:, :8192]), v(P[:, 12288:12320]), v(P[:, 12320:]),
                                            v(P[:, 8192:12288]), W, S, cv, sl, nv=nv))
        print(f'  deltanet.step NV={nv}: {us:6.1f}', flush=True)
    for n in (4, 16):
        Pn = torch.randn(n, 12352, device=d).bfloat16()
        r = lambda t: t.view(1, n, -1)  # noqa: E731
        for nv in (1, 2, 4):
            us = graph_us(lambda: deltanet.step(r(Pn[:, :8192]), r(Pn[:, 12288:12320]), r(Pn[:, 12320:]),
                                                r(Pn[:, 8192:12288]), W, S, cv, sl, write_state=False, nv=nv))
            print(f'  deltanet.step verify n={n} NV={nv}: {us:6.1f}', flush=True)
    sl64 = sl.long()
    old_hist = lambda: cv.index_copy_(0, sl64, torch.cat([cv[sl64], v(P[:, :8192])], 1)[:, 1:])  # noqa: E731
    print(f'  commit_hist: torch {graph_us(old_hist):6.1f} -> kernel {graph_us(lambda: common.commit_hist(cv, sl, v(P[:, :8192]))):6.1f}')
    it, ir = torch.randn(4, 3, 128, device=d).bfloat16(), torch.randn(4, 2, 64, device=d)
    ik, cs, sn = torch.randn(1, 1, 640, device=d).bfloat16()[:, :, 512:], torch.randn(1, 1, 64, device=d), \
        torch.randn(1, 1, 64, device=d)
    P0 = torch.tensor([7], dtype=torch.int32, device=d)
    print(f'  commit_tail: kernel {graph_us(lambda: qsa.commit_tail(it, ir, sl, ik, cs, sn, P0)):6.1f}')
    # MoE glue after w2 (T = 1): old torch ops vs moe_out; shared act: old 3 ops vs silu_mul
    y8, wts = torch.randn(8, 2048, device=d), torch.rand(1, 8, device=d)
    sh, lg, gu = torch.randn(1, 2048, device=d), torch.randn(1, 257, device=d), torch.randn(1, 1024, device=d)
    B1 = torch.randn(2048, 2, device=d)

    def old():
        out = common.edit((y8.view(1, 8, -1) * wts.view(1, 8, 1)).sum(1), B1, 1.5)
        return out + torch.sigmoid(lg[:, 256:]) * common.edit(sh.clone(), B1, 1.5)
    print(f'  moe combine + 2 edits + gate: torch {graph_us(old):6.1f} -> moe_out '
          f'{graph_us(lambda: common.moe_out(y8, wts, sh, lg[:, 256], (B1, 1.5), (B1, 1.5))):6.1f}')
    print(f'  shared act: torch {graph_us(lambda: (F.silu(gu[:, :512]) * gu[:, 512:]).to(bf)):6.1f} -> silu_mul '
          f'{graph_us(lambda: common.silu_mul(gu)):6.1f}')
    for N in (8192 + 4096 + 64, 9216):
        q, s = (torch.randn(N, 2048, device=d) * .05).to(torch.float8_e4m3fn), torch.rand(N, device=d)
        x = torch.randn(1, 2048, device=d).bfloat16()
        o = torch.empty(1, N, device=d, dtype=bf)
        print(f'  fp8.gemm T=1 N={N}: {graph_us(lambda: fp8.gemm(x, q, s, o)):6.1f}')


if __name__ == '__main__':
    if '--bench-only' not in sys.argv:
        exact()
        print(f'{len(bad)} mismatches', bad)
    bench()
    sys.exit(1 if bad else 0)
