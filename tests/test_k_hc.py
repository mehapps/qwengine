"""kernels/hc.py vs ref.hc_mix / ref.hc_write (Triton interpreter)."""
import torch

from test_k_common import activations, checkpoint, noise, rel
from kernels import fp8, hc
import ref


def ref_weights(W):
    """ref.py's dict for the kernel's weights (fp8 dequantized: the kernel's own weight rounding is not under test)."""
    (qd, sd), (qu, su) = W['down'], W['up']
    out = {'p.hc_norm.weight': W['norm'].float(), 'p.input_mix_weight_down.weight': qd.float() * sd[:, None],
           'p.input_mix_weight_up.weight': qu.float() * su[:, None]}
    if W.get('inject') is not None:
        out['p.block_inject_weight.weight'] = W['inject'].float()
    return out


def kernel_weights(norm, down, up, inject):
    return {'norm': norm.bfloat16(), 'down': fp8.quant_w(down), 'up': fp8.quant_w(up),
            'inject': None if inject is None else inject.bfloat16()}


def run_check(name, x, W, prev=None):
    Wr = ref_weights(W)

    def want_fn(x):
        x = ref.hc_write(x, prev[0].float(), prev[1]) if prev is not None else x
        a, inj = ref.hc_mix(Wr, 'p.', x)
        return a, inj, x

    a_ref, inj_ref, x_ref = want_fn(x)
    x_out = torch.empty_like(x) if prev is not None else None
    a, inj = hc.mix(x, W, prev, x_out)
    base = noise(lambda x: want_fn(x)[0], x)
    print(f'{name}: a rel {rel(a, a_ref):.2e} (1-ulp noise {base:.2e})' +
          (f', inject rel {rel(inj, inj_ref):.2e}' if inj is not None else ''))
    assert rel(a, a_ref) < 2 * base
    if inj is not None:
        assert rel(inj, inj_ref) < base
    if prev is not None:
        assert rel(x_out, x_ref) < 1e-6


def test_hc_random():
    torch.manual_seed(0)
    norm, down, up, inject = torch.randn(8192) * 0.1, torch.randn(256, 8192) * 0.02, torch.randn(8192, 256) * 0.05, \
        torch.randn(4, 8192) * 0.02
    W = kernel_weights(norm, down, up, inject)
    for T in (1, 5, 20):  # decode tiles; prefill tiles (T > 16)
        x = torch.randn(T, 8192)
        run_check(f'hc random T={T}', x, W)
        run_check(f'hc random T={T} +write', x, W, prev=(torch.randn(T, 2048).bfloat16(), torch.rand(T, 4) * 2))
    run_check('hc random final mixer', torch.randn(3, 8192), dict(W, inject=None))


def test_hc_real_layer():
    ck = checkpoint()
    cap = activations()
    for L in (2, 5):
        p = f'{ref.LM}layers.{L}.attn_hyper_connection.'
        g = lambda n: ck.f32(p + n)  # noqa: E731
        W = kernel_weights(g('hc_norm.weight'), g('input_mix_weight_down.weight'), g('input_mix_weight_up.weight'),
                           g('block_inject_weight.weight'))
        run_check(f'hc real layer {L}', cap[f'hc{L}'][0][100:105], W)


def test_hc_moe_fold():
    """prev = an unsummed moe_out (pairs, wts, sh, gate): the same bits as common.moe_out, then the mix."""
    from kernels import common
    torch.manual_seed(1)
    W = kernel_weights(torch.randn(8192) * 0.1, torch.randn(256, 8192) * 0.02, torch.randn(8192, 256) * 0.05,
                       torch.randn(4, 8192) * 0.02)
    for T in (1, 3):
        x, pairs, sh, lg = torch.randn(T, 8192), torch.randn(8 * T, 2048), torch.randn(T, 2048), torch.randn(T, 257)
        wts, inj = torch.rand(T, 8), torch.rand(T, 4) * 2
        xo1, xo2 = torch.empty_like(x), torch.empty_like(x)
        a1, i1 = hc.mix(x, W, (common.moe_out(pairs, wts, sh, lg[:, 256]), inj), xo1)
        a2, i2 = hc.mix(x, W, ((pairs, wts, sh, lg[:, 256]), inj), xo2)
        assert torch.equal(a1, a2) and torch.equal(i1, i2) and torch.equal(xo1, xo2), T
