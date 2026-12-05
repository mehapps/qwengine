"""CPU under the Triton interpreter (TRITON_INTERPRET=1), real weights, first 4 layers, MoE stubbed (as
test_spec_kernels.py): the drafter taps every kernel path hands DFlash2 agree for the same tokens. model.TAPS is
pointed at layers 0-3 (the real taps sit at layers 20-36).
- prefill whose taps are written by the mix itself (T <= TAP_ROWS) == prefill that copies its last TAP_ROWS rows;
- a decode step's taps (Decoder.step) ~= the prefill taps of that position (other kernels: rounding only);
- a verify's taps == the decode steps' taps for the same tokens, bit for bit.
Run: TRITON_INTERPRET=1 QW_MODEL=... PATH=$PWD/.venv/bin:$PATH python tests/test_spec_taps.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import model  # noqa: E402
from engine import MODEL_DIR  # noqa: E402
from kvpool import KVPool  # noqa: E402

assert os.environ.get('TRITON_INTERPRET') == '1', 'run under TRITON_INTERPRET=1'
torch.set_num_threads(int(os.environ.get('QW_THREADS', 4)))
V = 2048


def main():
    os.environ['QW_KERNELS'] = '1'
    model.TAPS = (0, 1, 2, 3)
    pool = KVPool(1024, 'cpu', 'test', cache_dir=None)
    m = model.Model(MODEL_DIR, 'cpu', pool, edit={}, layers=4)
    m.lm_head = model.Lin(m.ck.raw('lm_head.weight')[:V], m.dev, model.FP8_DENSE)
    m._k_moe = lambda W, i, x: torch.zeros(len(x), 2048)
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, 200000, (9,), generator=g).tolist()
    toks = [ids[8]] + torch.randint(0, V, (2,), generator=g).tolist()

    def seq(n, taps=False):
        tbl = pool.new_table()
        assert pool.reserve(tbl, 32)
        s = model.Seq(m.dev, tbl.t, kern=True)
        out = m.forward(s, ids[:n], model.mrope_positions(ids[:n]), taps=taps)
        return s, out

    _, (_, direct) = seq(9, taps=True)
    rows = model.TAP_ROWS
    model.TAP_ROWS = 4
    try:
        _, (_, copied) = seq(9, taps=True)
    finally:
        model.TAP_ROWS = rows
    ok1 = direct.shape == (9, 4, 2048) and torch.equal(copied, direct[-4:])
    print(f'prefill taps: mix-written == copied last rows: {ok1}', flush=True)

    s8, _ = seq(8)
    sp = (0.0, 1.0, 0, 0.0, 1.0, 0.0, 0.0, 0)
    dec = model.Decoder(m, 2)
    dec.load(0, s8)
    steps = []
    for t in toks:
        dec.step([(0, t, sp)])
        steps.append(dec.taps[0].clone())
    a, b = steps[0].float(), direct[8].float()
    err = ((a - b).norm(dim=-1) / b.norm(dim=-1)).max().item()
    ok2 = err < 0.03
    print(f'decode step taps vs prefill taps (same position): max relative error per tap {err:.4f} (< 0.03: {ok2})',
          flush=True)

    dec.load(1, s8)
    _, _, tv = dec.verify(1, toks, sp)
    ok3 = all(torch.equal(tv[i], steps[i]) for i in range(3))
    print(f'verify taps == decode step taps: {ok3}', flush=True)
    ok = ok1 and ok2 and ok3
    print('ALL OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
