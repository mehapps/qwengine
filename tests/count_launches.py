"""CPU, no GPU, ~1-2 min: device launches per decode token of the kernel path, by section and op. Triton kernels run as
no-ops (counted by name) under the interpreter; torch ops are counted with a dispatch mode (views and allocations
excluded: they launch nothing). Loads the first 4 layers (DeltaNet 0-2, QSA 3) with edits on every edit target and
extrapolates per section to the 40-layer model: 30 DeltaNet, 10 QSA, 81 mixes, 40 MoE, edits as prod's edit.pt (26
MoE layers x 2, 20 out_proj, 6 o_proj). Counts are of the CPU dispatch; on CUDA a few ops launch 0 or 2 kernels.
Run: TRITON_INTERPRET=1 PATH=$PWD/.venv/bin:$PATH python tests/count_launches.py [-v]"""
import collections
import os
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
assert os.environ.get('TRITON_INTERPRET') == '1', 'run under TRITON_INTERPRET=1'
from triton.runtime import interpreter  # noqa: E402

import model  # noqa: E402
from engine import MODEL_DIR  # noqa: E402
from kvpool import KVPool  # noqa: E402

FREE = {'empty', 'empty_strided', 'view', '_unsafe_view', 'as_strided', 'slice', 'select', 't', 'transpose',
        'unsqueeze', 'squeeze', 'expand', 'reshape', 'detach', 'alias', 'lift_fresh', 'unbind', 'split', 'permute',
        'split_with_sizes', 'unflatten', 'flatten', '_reshape_alias', 'view_as', 'is_pinned', 'pin_memory',
        '_pin_memory', 'empty_like', 'set_', 'resolve_conj', 'resolve_neg', 'diagonal', 'chunk', 'narrow'}
sec, log = ['host'], []  # host: Decoder's CPU prep (n-gram hash, packing), not counted


class Count(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        n = func.overloadpacket.__name__
        if n not in FREE and sec[-1] != 'host':
            log.append((sec[-1], n))
        return func(*args, **(kwargs or {}))


def _run(self, *a, grid, warmup, **k):
    if not warmup and sec[-1] != 'host':
        log.append((sec[-1], 'K:' + self.fn.__name__))


interpreter.InterpretedFunction.run = _run


def tag(obj, name, label):
    f = getattr(obj, name)

    def g(*a, **k):
        sec.append(label)
        try:
            return f(*a, **k)
        finally:
            sec.pop()
    setattr(obj, name, g)


def main():
    verbose = '-v' in sys.argv
    pool = KVPool(16384, 'cpu', 'test', cache_dir=None)
    B = torch.zeros(2048, 2)
    edit = {f'{model.LM}layers.{i}.{n}': {'B': B, 's': 1.0} for i in range(4) for n in
            ('mlp.shared_expert.down_proj.weight', 'mlp.experts.down_proj', 'linear_attn.out_proj.weight',
             'self_attn.o_proj.weight')}
    m = model.Model(MODEL_DIR, 'cpu', pool, edit=edit, layers=4)
    m.lm_head = model.Lin(m.ck.raw('lm_head.weight')[:2048], m.dev, model.FP8_DENSE)
    assert m.K is not None
    for n, lab in (('_mix', 'mix'), ('_k_ple', 'ple'), ('_k_deltanet', 'dn'), ('_k_qsa', 'qsa'), ('_k_moe', 'moe')):
        tag(m, n, lab)
    dec = model.Decoder(m, 2)
    tag(dec, '_launch', 'top')  # H2D copy, the graph body, D2H tokens
    tag(dec, '_commit_body', 'top')
    tbl = pool.new_table()
    assert pool.reserve(tbl, 9000)
    dec.tbl[0].copy_(tbl.t)
    greedy, samp = (0.0, 1.0, 0, 0.0, 1.0, 0.0, 0.0, 0), (0.8, 0.9, 50, 0.0, 1.0, 0.0, 0.0, 7)
    s = dec.seqs[0]
    runs = {}
    for name, fn in (('decode greedy', lambda: dec.step([(0, 11, greedy)])),
                     ('decode top-p/k', lambda: dec.step([(0, 11, samp)])),
                     ('decode greedy @8k ctx', lambda: (setattr(s, 'pos', 8000), dec.step([(0, 11, greedy)]))),
                     ('verify n=4', lambda: (setattr(s, 'pos', 100), dec.verify(0, [1, 2, 3, 4], greedy))),
                     ('commit n=4', lambda: dec.commit(0, [1, 2, 3, 4], 2))):
        log.clear()
        with Count():
            fn()
        runs[name] = list(log)
    mult = {'top': 1, 'mix': 81 / 9, 'ple': 1, 'dn': 30 / 3, 'qsa': 10, 'moe': 40 / 4}
    real_edits = {'moe': 52, 'dn': 20, 'qsa': 6}
    for name, ops in runs.items():
        by = collections.defaultdict(collections.Counter)
        for s_, n in ops:
            by[s_][n] += 1
        tot, line = 0, []
        for s_, c in by.items():
            k = mult[s_] if not name.startswith('commit') else 1  # commit: the 4-layer count as is
            edits = c.pop('K:_edit_kernel', 0)
            n_ = sum(c.values()) * k + (real_edits.get(s_, 0) if edits and k != 1 else edits)
            tot += n_
            line.append(f'{s_} {n_:.0f}')
        print(f'{name}: ~{tot:.0f} launches per step (40 layers, prod edits) = {", ".join(line)}')
        if verbose:
            for s_, c in by.items():
                print(f'   [{s_}] x{mult[s_]:g}: ' + ', '.join(f'{n} {v}' for n, v in c.most_common()))


if __name__ == '__main__':
    with torch.no_grad():
        main()
