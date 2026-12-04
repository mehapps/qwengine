"""CPU under the Triton interpreter: the prefix cache on the kernel path (model._k_core + model.Decoder, the layout
the GPU runs), as tests/test_engine_cache.py checks the torch path. 4 layers; a synthetic QWEN_EDIT-style edit on
every edited writer of those layers (the real edit starts at layer 8), so common.edit's in-place update runs on every
chunk; routed experts skipped (the interpreter needs ~2 min per MoE call; restores don't depend on them: the shared
expert and its edit stay); lm_head cut to its first 2,048 rows. Each warm run == a cold run over the same chunk
boundaries, bit for bit (logits, greedy tokens):
1. turn 2 from the GPU park, 2. turn 3 from disk (parked states pushed out, pages evicted, pool rebuilt).
(Preemption resume: the same park path, checked on the torch path by test_engine_cache.py.)
Run: TRITON_INTERPRET=1 QW_MODEL=... PATH=$PWD/.venv/bin:$PATH python tests/test_engine_cache_kernels.py   (~45 min)"""
import os
import shutil
import sys

assert os.environ.get('TRITON_INTERPRET') == '1', 'run under TRITON_INTERPRET=1'
os.environ.update(QW_KERNELS='1', QW_CHUNK='48', QW_SNAP_EVERY='64', QW_DISK_MIN='100', QW_SNAP_MIN='16')
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import engine  # noqa: E402
import kvpool  # noqa: E402
import model  # noqa: E402
import ref  # noqa: E402
import test_engine_cache as T  # noqa: E402

V = 2048


def synthetic_edit():
    g, out = torch.Generator().manual_seed(3), {}
    for layer in range(4):
        p = f'{model.LM}layers.{layer}.'
        names = ['mlp.shared_expert.down_proj.weight', 'mlp.experts.down_proj',
                 'self_attn.o_proj.weight' if layer == 3 else 'linear_attn.out_proj.weight']
        for n in names:
            out[p + n] = {'B': torch.linalg.qr(torch.randn(2048, 2, generator=g))[0], 's': 1.5}
    return out


def shared_only(m):
    """_k_moe without the routed experts (the shared expert, its gate and edit as model._k_moe runs them)."""
    def moe(W, layer, x):
        g, s = m._g, 'mlp.shared_expert.'
        gu = g(x, W['k/shared_gu'])
        sh = g((torch.nn.functional.silu(gu[:, :512]) * gu[:, 512:]).to(torch.bfloat16), W[s + 'down_proj.weight'])
        return torch.sigmoid(g(x, W['mlp.shared_expert_gate.weight'])) * m._edited(W, s + 'down_proj.weight', sh)
    return moe


def main():
    ref.load_edit = lambda path=None: synthetic_edit()
    eng = engine.Engine('cpu', max_ctx=2048, cache_dir=T.D, layers=4, wid='test-kernels')
    m = eng.model
    assert m.K is not None and eng.dec is not None
    assert sum(k.startswith('edit/') for W in m.L for k in W) == 12
    m._k_moe = shared_only(m)
    m.lm_head = model.Lin(m.ck.raw('lm_head.weight')[:V], m.dev, model.FP8_DENSE)
    eng.dec = model.Decoder(m, engine.SLOTS)
    fwd = m.forward
    m.forward = lambda s, ids, *a, **k: (T.CUTS.append((s.pos, len(ids))), fwd(s, ids, *a, **k))[1]
    text = open(os.path.join(os.path.dirname(HERE), 'LICENSE')).read()
    t1 = [{'role': 'user', 'content': 'Read: ' + text[:500]},
          {'role': 'assistant', 'content': 'Done reading.'},
          {'role': 'user', 'content': 'Name the license.'}]
    g1 = T.run(eng, t1)
    assert g1[2] == 0
    t2 = t1 + [{'role': 'assistant', 'content': 'Apache 2.0.'}, {'role': 'user', 'content': 'Which version?'}]
    g2 = T.run(eng, t2)
    assert g2[2] == g1[2] + sum(n for _, n in g1[3]) and g2[3], (g2[2], g2[3])
    T.check('kernel path, turn 2 from the GPU park', eng, t2, g1[3] + g2[3], g2)

    eng.mem_free = lambda: 0
    eng.free_vram(1)
    eng.mem_free = None
    eng.pool._evict(len(eng.pool.evict))
    eng.pool.flush()
    eng.pool = m.pool = kvpool.KVPool(eng.max_ctx, 'cpu', eng.pool.wid, cache_dir=T.D, min_free_gb=0)
    t3 = t2 + [{'role': 'assistant', 'content': 'Version 2.0.'}, {'role': 'user', 'content': 'Thanks.'}]
    g3 = T.run(eng, t3)
    assert g3[2] == g2[2] + sum(n for _, n in g2[3]), g3[2]
    T.check('kernel path, turn 3 from disk', eng, t3, g1[3] + g2[3] + g3[3], g3)

    print('ALL OK')


if __name__ == '__main__':
    try:
        main()
    finally:
        shutil.rmtree(T.D, ignore_errors=True)
