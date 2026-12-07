"""GPU (sm_120), tiny: fp8.gemm at T = 1..16 on every decode projection shape, each row bit for bit == that row alone
at T = 1 (fp32 and bf16 out). Spec verify (T = 2..16) and batched decode must not change greedy output.
~100 MB of GPU memory, a few seconds; safe next to prod.

    .venv/bin/python tests/gpu_fp8_exact.py
"""
import os
import sys

os.environ.pop('TRITON_INTERPRET', None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from kernels import fp8  # noqa: E402

# (N, K) of the decode GEMMs: dn qkv / qsa q / ple k, dn z, dn out / qsa o, shared down, ple v, shared gu, idx qk,
# qsa k / v, router, dn a|b, shared gate, lm_head (64k-row slice), dn qkv|z|a|b, qsa q|k|v
SHAPES = [(8192, 2048), (4096, 2048), (2048, 4096), (2048, 512), (2048, 2048), (1024, 2048), (640, 2048), (512, 2048),
          (256, 2048), (64, 2048), (1, 2048), (65536, 2048), (12352, 2048), (9216, 2048)]
torch.manual_seed(0)
bad = []
for N, K in SHAPES:
    q = (torch.randn(N, K, device='cuda') * .1).to(torch.float8_e4m3fn)
    s = torch.rand(N, device='cuda') + .5
    x = torch.randn(16, K, device='cuda').bfloat16()
    for dt in (torch.float32, torch.bfloat16):
        alone = torch.cat([fp8.gemm(x[i:i + 1], q, s, torch.empty(1, N, device='cuda', dtype=dt)) for i in range(16)])
        for T in range(2, 17):
            if not torch.equal(fp8.gemm(x[:T], q, s, torch.empty(T, N, device='cuda', dtype=dt)), alone[:T]):
                bad.append((N, K, str(dt), T))
# gemm_pair (fp8 MMA + bf16 GEMV in one launch: qsa q|k|v + indexer qk, shared gu + router) == two gemm calls
for N1, N2 in ((9216, 640), (1024, 257)):
    q1 = (torch.randn(N1, 2048, device='cuda') * .1).to(torch.float8_e4m3fn)
    s1 = torch.rand(N1, device='cuda') + .5
    w2 = (torch.randn(N2, 2048, device='cuda') * .05).bfloat16()
    x = torch.randn(16, 2048, device='cuda').bfloat16()
    for dt in (torch.float32, torch.bfloat16):
        for T in range(1, 17):
            y1, y2 = (torch.empty(T, n, device='cuda', dtype=dt) for n in (N1, N2))
            fp8.gemm_pair(x[:T], (q1, s1, y1), (w2, None, y2))
            if not (torch.equal(y1, fp8.gemm(x[:T], q1, s1, torch.empty_like(y1))) and
                    torch.equal(y2, fp8.gemm(x[:T], w2, None, torch.empty_like(y2)))):
                bad.append(('pair', N1, N2, str(dt), T))
print(f'{len(SHAPES)} shapes x T 2..16 x fp32/bf16 + gemm_pair: {len(bad)} mismatches', bad[:10])
sys.exit(1 if bad else 0)
