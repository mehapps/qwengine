"""GPU (sm_120), tiny: moe.route + moe.moe at T = 1..16 (8..128 routed pairs: decode batches, spec verify), each token's
output bit for bit == that token alone at T = 1; routing random per row, and shared across rows (multi-row expert
blocks). Spec verify and batched decode must not change greedy output. ~130 MB of GPU memory, seconds; safe next to prod.

    .venv/bin/python tests/gpu_moe_exact.py
"""
import os
import sys

os.environ.pop('TRITON_INTERPRET', None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from kernels import moe  # noqa: E402

NE = 64  # experts with weights; routing stays below NE (the kernels index by expert, the rest need not exist)
torch.manual_seed(0)
d = 'cuda'
W = {'w13': torch.randint(0, 256, (NE, 1024, 1024), dtype=torch.uint8, device=d),
     's13': (torch.rand(NE, 1024, 128, device=d) * .02 + .001).to(torch.float8_e4m3fn),
     'g13': torch.rand(NE, 2, device=d) + .5,
     'w2': torch.randint(0, 256, (NE, 2048, 256), dtype=torch.uint8, device=d),
     's2': (torch.rand(NE, 2048, 32, device=d) * .02 + .001).to(torch.float8_e4m3fn),
     'g2': torch.rand(NE, device=d) + .5}
x = (torch.randn(16, 2048, device=d) * .5).bfloat16()
wts = torch.rand(16, 8, device=d)
wts /= wts.sum(-1, keepdim=True)
cases = {'random': torch.stack([torch.randperm(NE, device=d)[:8] for _ in range(16)]).int(),
         'shared': torch.stack([torch.randperm(12, device=d)[:8] for _ in range(16)]).int()}  # experts repeat across rows
bad = []
for name, idx in cases.items():
    alone = torch.cat([moe.moe(x[i:i + 1], idx[i:i + 1], wts[i:i + 1], W) for i in range(16)])
    for T in range(2, 17):
        got = moe.moe(x[:T], idx[:T], wts[:T], W)
        if not torch.equal(got, alone[:T]):
            bad.append((name, T, (got - alone[:T]).abs().max().item()))
lg = torch.randn(16, 256, device=d)
ra = [moe.route(lg[i:i + 1]) for i in range(16)]
for T in range(2, 17):
    i, w = moe.route(lg[:T])
    if not (torch.equal(i, torch.cat([a[0] for a in ra[:T]])) and torch.equal(w, torch.cat([a[1] for a in ra[:T]]))):
        bad.append(('route', T))
print(f'moe {list(cases)} x T 2..16 + route: {len(bad)} mismatches', bad[:10])
sys.exit(1 if bad else 0)
