"""GPU (sm_120), tiny: moe.route + moe.moe at T = 1..16 (8..128 routed pairs: decode batches, spec verify), each token's
output bit for bit == that token alone at T = 1; routing random per row, and shared across rows (multi-row expert
blocks). Spec verify and batched decode must not change greedy output. Also: moe.route_pairs (the decode path) on real
verify routings (16 consecutive tokens of a code answer, experts relabeled below NE) == alone and == route + pairs, and
moe._deq (hardware e2m1 convert) == the exact dequant for every code byte x e4m3 scale. ~130 MB of GPU memory,
seconds; safe next to prod.

    .venv/bin/python tests/gpu_moe_exact.py
"""
import os
import sys

os.environ.pop('TRITON_INTERPRET', None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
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

# real routings (gpu_spec code row, layers 3 and 23, 16 consecutive tokens; experts relabeled in order of first use)
REAL = [[[0, 1, 2, 3, 4, 5, 6, 7], [8, 2, 9, 5, 10, 1, 11, 3], [12, 13, 14, 15, 1, 16, 17, 18],
         [14, 19, 20, 13, 21, 22, 3, 8], [1, 0, 2, 3, 5, 23, 24, 4], [1, 25, 2, 26, 27, 3, 6, 28],
         [23, 29, 5, 30, 31, 17, 10, 2], [23, 32, 33, 34, 5, 2, 6, 31], [35, 0, 5, 31, 2, 34, 23, 36],
         [2, 5, 3, 24, 1, 34, 37, 38], [6, 34, 5, 17, 39, 40, 31, 9], [1, 2, 24, 25, 38, 41, 37, 42],
         [43, 44, 13, 45, 46, 47, 48, 2], [12, 49, 13, 16, 50, 14, 1, 18], [14, 44, 16, 13, 49, 17, 21, 50],
         [51, 13, 1, 2, 48, 50, 18, 47]],
        [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 0, 14], [3, 15, 16, 17, 18, 1, 5, 19],
         [3, 4, 12, 9, 20, 5, 21, 22], [13, 23, 24, 25, 26, 8, 27, 18], [20, 16, 10, 2, 17, 3, 11, 28],
         [9, 10, 8, 1, 29, 30, 11, 31], [9, 8, 10, 12, 11, 13, 32, 31], [13, 9, 8, 10, 11, 31, 25, 33],
         [23, 34, 35, 36, 37, 38, 39, 26], [36, 23, 34, 25, 40, 41, 24, 42], [36, 40, 23, 25, 26, 43, 41, 16],
         [36, 25, 23, 24, 14, 41, 43, 44], [24, 25, 44, 36, 14, 26, 23, 41], [40, 45, 36, 23, 14, 46, 3, 47],
         [40, 36, 48, 49, 23, 34, 46, 1]]]
for li, r in enumerate(REAL):
    lg = torch.randn(16, 256, device=d) - 30
    top = 20 - torch.arange(8, device=d) + .5 * torch.rand(16, 8, device=d)  # descending: slot k = r[t][k]
    lg[torch.arange(16, device=d)[:, None], torch.tensor(r, device=d)] = top
    lg = torch.cat([lg, torch.randn(16, 1, device=d)], 1)[:, :256]  # strided rows, as the fused router GEMM's view
    ya = [moe.route_pairs(x[i:i + 1], lg[i:i + 1], W) for i in range(16)]
    for T in range(1, 17):
        y, w = moe.route_pairs(x[:T], lg[:T], W)
        i, wr = moe.route(lg[:T])
        alone = [torch.cat([a[j] for a in ya[:T]]) for j in (0, 1)]
        if not (torch.equal(i.cpu(), torch.tensor(r[:T], dtype=torch.int32)) and torch.equal(w, wr)
                and torch.equal(y, alone[0]) and torch.equal(w, alone[1]) and torch.equal(y, moe.pairs(x[:T], i, W))):
            bad.append(('real routes', li, T))


@triton.jit
def _deq_k(q_ptr, s_ptr, o_ptr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    lo, hi = moe._deq(tl.load(q_ptr + i), tl.load(s_ptr + i))
    tl.store(o_ptr + 2 * i, lo)
    tl.store(o_ptr + 2 * i + 1, hi)


G = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
G = torch.cat([G, -G])
s8 = torch.arange(256, dtype=torch.uint8).repeat_interleave(256)
q = torch.arange(256, dtype=torch.uint8).repeat(256)[(s8 & 0x7F) != 0x7F]
s8 = s8[(s8 & 0x7F) != 0x7F]  # (no NaN scales)
sf = s8.view(torch.float8_e4m3fn).float()
want = torch.stack([G[(q & 15).long()] * sf, G[(q >> 4).long()] * sf], -1).flatten()
o = torch.empty(2 * len(q), device=d)
_deq_k[(len(q) // 128,)](q.to(d), s8.view(torch.float8_e4m3fn).to(d), o, B=128)
if not torch.equal(o.cpu().view(torch.int32), want.view(torch.int32)):  # (bits: -0 too)
    bad.append(('_deq', (o.cpu() != want).sum().item()))
# shared expert as a 9th pair (QW_SHARED9): compiles on the GPU and each token == that token alone
sh = (torch.randn(1024, 2048, device=d).clamp(-4, 4).to(torch.float8_e4m3fn), torch.rand(1024, device=d) * .01 + .001,
      torch.randn(2048, 512, device=d).clamp(-4, 4).to(torch.float8_e4m3fn), torch.rand(2048, device=d) * .01 + .001)
lg = torch.randn(16, 256, device=d)
lg[:, NE:] = -1e9  # (routing below NE)
one = [moe.route_pairs(x[i:i + 1], lg[i:i + 1], W, shared=sh) for i in range(16)]
for T in (1, 4, 8, 16):
    got = moe.route_pairs(x[:T], lg[:T], W, shared=sh)
    if not all(torch.equal(got[j], torch.cat([o[j] for o in one[:T]])) for j in range(3)):
        bad.append(('shared9', T))
print(f'moe {list(cases)} x T 2..16 + route + real routes + _deq + shared9: {len(bad)} mismatches', bad[:10])
sys.exit(1 if bad else 0)
