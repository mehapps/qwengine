"""kernels/fp8.py gemm_pair (Triton interpreter): two projections in one launch == two gemm calls bit for bit; glu ==
common.silu_mul of the gate | up product."""
import torch

from kernels import common, fp8


def test_gemm_pair_matches_two_gemms():
    gen = torch.Generator().manual_seed(0)
    K = 1024
    q1, s1 = fp8.quant_w(torch.randn(1056, K, generator=gen) * 0.05)  # MMA (N > 640, a partial last tile)
    w2 = (torch.randn(257, K, generator=gen) * 0.05).bfloat16()  # GEMV, bf16, no scale
    x = torch.randn(5, K, generator=gen).bfloat16()
    for T in (1, 3):
        for dt in (torch.float32, torch.bfloat16):
            y1, y2 = torch.empty(T, 1056, dtype=dt), torch.empty(T, 257, dtype=dt)
            fp8.gemm_pair(x[:T], (q1, s1, y1), (w2, None, y2))
            assert torch.equal(y1, fp8.gemm(x[:T], q1, s1, out=torch.empty_like(y1)))
            assert torch.equal(y2, fp8.gemm(x[:T], w2, out=torch.empty_like(y2)))
    y1, y2 = torch.empty(20, 1056), torch.empty(20, 257)  # prefill rows: two gemm calls
    fp8.gemm_pair(torch.randn(20, K, generator=gen).bfloat16(), (q1, s1, y1), (w2, None, y2))



def test_gemm_pair_glu_matches_silu_mul():
    gen = torch.Generator().manual_seed(1)
    K = 512
    q1, s1 = fp8.quant_w(torch.randn(2 * 512, K, generator=gen) * 0.2)  # gate | up: the MMA (prod shape)
    w2 = (torch.randn(9, K, generator=gen) * 0.05).bfloat16()
    x = torch.randn(20, K, generator=gen).bfloat16()
    for T in (1, 3, 20):  # (20: prefill rows, the two-call fallback)
        y1, y2 = torch.empty(T, 512, dtype=torch.bfloat16), torch.empty(T, 9)
        fp8.gemm_pair(x[:T], (q1, s1, y1), (w2, None, y2), glu=True)
        assert torch.equal(y1, common.silu_mul(fp8.gemm(x[:T], q1, s1, out=torch.empty(T, 1024))))
        assert torch.equal(y2, fp8.gemm(x[:T], w2, out=torch.empty_like(y2)))
