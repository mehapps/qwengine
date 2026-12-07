"""GPU (sm_120), small (~250 MB, synthetic weights); safe next to prod. The decode chain around hc.mix as model._k_core
runs it (mix -> out_proj fp8.gemm -> edit -> mix -> router|shared gate-up gemm_pair -> moe.route_pairs -> shared down
-> moe_out, or the unsummed moe_out folded into the next mix on unedited layers -> ... -> final mixer), with edits on
some layers: every row of a T = 2..16 call (a speculative verify) bit for bit == that row alone at T = 1 (a plain
step), for the block inputs a of every mix, the inject weights and the final residual.
    .venv/bin/python tests/gpu_hc_chain.py
"""
import os
import sys

os.environ.pop('TRITON_INTERPRET', None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from kernels import common, fp8, hc, moe  # noqa: E402

d = 'cuda'
g = torch.Generator(device=d).manual_seed(0)
NL, NE = 6, 32  # layers; experts stored (router rows >= NE are pushed down: never picked)
EDITED = (2, 3)  # layers with the MoE edits (the others fold their moe_out into the next mix)


def rnd(*s, sc=1.0, dt=torch.float32):
    return (torch.randn(*s, device=d, generator=g) * sc).to(dt)


def q8(N, K, sc):
    return fp8.quant_w(rnd(N, K, sc=sc))


def mixw(inject=True):
    return {'norm': rnd(8192, sc=.1, dt=torch.bfloat16), 'down': q8(256, 8192, .02), 'up': q8(8192, 256, .05),
            'inject': rnd(4, 8192, sc=.02, dt=torch.bfloat16) if inject else None}


E = {'w13': torch.randint(0, 256, (NE, 1024, 1024), dtype=torch.uint8, device=d, generator=g),
     's13': (torch.rand(NE, 1024, 128, device=d, generator=g) * .01).to(torch.float8_e4m3fn),
     'g13': torch.ones(NE, 2, device=d),
     'w2': torch.randint(0, 256, (NE, 2048, 256), dtype=torch.uint8, device=d, generator=g),
     's2': (torch.rand(NE, 2048, 32, device=d, generator=g) * .01).to(torch.float8_e4m3fn),
     'g2': torch.ones(NE, device=d)}
L = []
for i in range(NL):
    rq, rs = q8(257, 2048, .03)
    ed = {'B': rnd(2048, 2, sc=.02), 's': 1.5} if i in EDITED else None
    L.append(dict(attn=mixw(), mlp=mixw(), out=q8(2048, 4096, .02), router=(rq, rs), gu=q8(1024, 2048, .02),
                  down=q8(2048, 512, .03), ed=ed))
FINAL = mixw(inject=False)
X0, O = rnd(16, 8192), rnd(16, 4096, dt=torch.bfloat16)  # residual in; the attention output stand-in


def gemm(x, w, dt=torch.float32):
    return fp8.gemm(x, w[0], w[1], out=torch.empty(len(x), len(w[0]), dtype=dt, device=d))


def k_moe(W, i, x):
    """model._k_moe's decode path (no SHARED9)."""
    hg = torch.empty(len(x), 1024, dtype=torch.float32, device=d)
    lg = torch.empty(len(x), 257, dtype=torch.float32, device=d)
    hg, lg = fp8.gemm_pair(x, (W['gu'][0], W['gu'][1], hg), (W['router'][0], W['router'][1], lg))
    Lm = dict(E)
    Lm['w13'] = E['w13']
    lg = lg.clone()
    lg[:, NE:256] = -1e4  # only stored experts
    y, wts = moe.route_pairs(x, lg[:, :256], Lm)
    sh = gemm(common.silu_mul(hg), W['down'])
    e = W['ed']
    if i > 0 and e is None:
        return y, wts, sh, lg[:, 256]
    return common.moe_out(y, wts, sh, lg[:, 256], e and (e['B'], e['s']), e and (e['B'], e['s']))


def chain(r0, r1):
    """rows r0:r1 as one call: -> [rows, every mix's a | inject | final residual] fp32."""
    T = r1 - r0
    x, pend, outs = X0[r0:r1].clone(), None, []
    for i, W in enumerate(L):
        if pend is None:
            a, inj = hc.mix(x, W['attn'])
        else:
            xo = torch.empty_like(x)
            a, inj = hc.mix(x, W['attn'], pend, xo)
            x = xo
        outs += [a.float(), inj]
        y = gemm((O[r0:r1].float() + a.float().repeat(1, 2) * .01).bfloat16(), W['out'])
        if W['ed'] is not None:
            y = common.edit(y, W['ed']['B'], W['ed']['s'])
        xo = torch.empty_like(x)
        a, inj = hc.mix(x, W['mlp'], (y, inj), xo)
        x = xo
        outs += [a.float(), inj]
        pend = (k_moe(W, i, a), inj)
    xo = torch.empty_like(x)
    a, _ = hc.mix(x, FINAL, pend, xo)
    assert T > 0
    return torch.cat(outs + [a.float(), xo], 1)


def main():
    alone = torch.cat([chain(i, i + 1) for i in range(16)])
    bad = []
    for n in range(2, 17):
        for s in sorted({0, 16 - n}):
            got = chain(s, s + n)
            if not torch.equal(got, alone[s:s + n]):
                rows = (got != alone[s:s + n]).any(1).nonzero().flatten().tolist()
                bad.append((n, s, rows))
    torch.cuda.synchronize()
    print('hc chain rows of T = 2..16 == alone:', 'ok' if not bad else f'MISMATCH {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
