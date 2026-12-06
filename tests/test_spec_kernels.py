"""CPU under the Triton interpreter (TRITON_INTERPRET=1), real weights, first 4 layers (DeltaNet 0-2 + PLE, QSA 3), MoE
stubbed as in test_model_kernels.py: Decoder.verify / commit vs plain Decoder.step, bit for bit.
A sequence is prefilled once and loaded into two slots. Slot 0 decodes 4 teacher-forced tokens with step(); slot 1
verifies the same 4 tokens in one call, then commits:
- all 4 rows: logits rows == step()'s (torch.equal), sampled tokens == step()'s (greedy and seeded sampling), and the
  recurrent state / positions / PLE context afterwards == slot 0's;
- 2 rows, then step() for the other 2: same logits and the same final state (a partial accept replays only its rows).
Also with presence / frequency / repetition penalties + logit_bias on repeated tokens (row i counts the drafts before
it; commit(count=True) leaves the slot's counts as the steps did).
Run: TRITON_INTERPRET=1 QW_MODEL=... PATH=$PWD/.venv/bin:$PATH python tests/test_spec_kernels.py (~10 min)"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import model  # noqa: E402
from engine import MODEL_DIR  # noqa: E402
from kvpool import KVPool  # noqa: E402

assert os.environ.get('TRITON_INTERPRET') == '1', 'run under TRITON_INTERPRET=1'
torch.set_num_threads(int(os.environ.get('QW_THREADS', 4)))
V, STATE = 2048, ('dn', 'conv', 'pconv', 'itail', 'irope')


def state(dec, k):
    s = dec.seqs[k]
    return [getattr(dec.state, n)[k].clone() for n in STATE] + [dec.counts[k].clone(), s.pos, s.rpos, s.ple]


def same_state(a, b):
    return all(torch.equal(x, y) if torch.is_tensor(x) else x == y for x, y in zip(a, b))


def main():
    os.environ['QW_KERNELS'] = '1'
    pool = KVPool(1024, 'cpu', 'test', cache_dir=None)
    m = model.Model(MODEL_DIR, 'cpu', pool, edit={}, layers=4)
    m.lm_head = model.Lin(m.ck.raw('lm_head.weight')[:V], m.dev, model.FP8_DENSE)
    m._k_moe = lambda W, i, x: torch.zeros(len(x), 2048)
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, 200000, (9,), generator=g).tolist()
    toks = torch.randint(0, V, (4,), generator=g).tolist()
    toks[2:] = [toks[0], toks[0]]  # repeats: the penalties bite
    tbl = pool.new_table()
    assert pool.reserve(tbl, 32)
    seq = model.Seq(m.dev, tbl.t, kern=True)
    m.forward(seq, ids, model.mrope_positions(ids))
    ok = True
    bias = (torch.tensor([toks[1], 7]), torch.tensor([3.0, -2.0]))
    for name, sp, b in (('greedy', (0.0, 1.0, 0, 0.0, 1.0, 0.0, 0.0, 0), None),
                        ('sampled', (0.8, 0.9, 50, 0.0, 1.0, 0.0, 0.0, 1234), None),
                        ('penalties + bias, greedy', (0.0, 1.0, 0, 0.0, 1.3, 0.5, 1.5, 0), bias),
                        ('penalties + bias + min_p, sampled', (0.8, 1.0, 0, 0.05, 1.3, 0.5, 1.5, 99), bias)):
        pen = sp[4:7] != (1.0, 0.0, 0.0)
        dec = model.Decoder(m, 2)
        dec.load(0, seq, b)
        want, wtok = [], []
        for t in toks:
            lg, tk = dec.step([(0, t, sp)])
            want.append(lg[0].clone())
            wtok += tk
        end = state(dec, 0)

        dec.load(1, seq, b)  # all 4 rows accepted
        lg, tk, taps = dec.verify(1, toks, sp)
        rows = all(torch.equal(lg[i], want[i]) for i in range(4))
        dec.commit(1, toks, 4, count=pen)
        full = rows and tk == wtok and same_state(state(dec, 1), end) and taps.shape == (4, len(model.TAPS), 2048)
        print(f'{name}: verify rows == step rows {rows}, tokens {tk} == {wtok}, state after commit(4) == step: {full}',
              flush=True)

        dec.load(1, seq, b)  # 2 rows accepted, then plain steps
        dec.verify(1, toks, sp)
        dec.commit(1, toks, 2, count=pen)
        lgs = [dec.step([(1, t, sp)])[0][0].clone() for t in toks[2:]]
        part = torch.equal(lgs[0], want[2]) and torch.equal(lgs[1], want[3]) and same_state(state(dec, 1), end)
        print(f'{name}: commit(2) + 2 steps == 4 steps (logits, state): {part}', flush=True)
        ok &= full and part
    print('ALL OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
