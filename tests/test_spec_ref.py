"""CPU, real weights: greedy speculative decoding with ref.py as the target is token-identical to plain greedy.
3 prompts (code, prose, tool call), 32 tokens each, under spec.Spec's own policy (drafter + gate + copies); every
verify is a full teacher-forced ref.py forward (spec_eval.generate). Plain greedy is checked the way test_engine.py
checks it: one ref.py forward over prompt + output must pick every output token as its argmax (greedy is unique, so
this is the plain greedy sequence, without 32 sequential forwards). Takes ~30 min on 4 threads.
Run: QW_MODEL=... [QWEN_EDIT=...] PATH=$PWD/.venv/bin:$PATH python tests/test_spec_ref.py [tokens, default 32]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ref  # noqa: E402
import spec_eval  # noqa: E402
import spec_prompts  # noqa: E402


def main(names=('code', 'prose', 'tool'), n=32):
    torch.set_num_threads(int(os.environ.get('QW_THREADS', 4)))
    ck, edit = ref.Checkpoint.from_dir(spec_eval.MODEL), ref.load_edit()
    df = spec_eval.drafter(ck)
    prompts = [spec_prompts.ids(m) for m in names]
    runs = spec_eval.generate(ck, df, [dict(ids=p) for p in prompts], n, edit, log=lambda m: print(m, flush=True))
    recs = spec_eval.record(ck, [p + r['out'] for p, r in zip(prompts, runs)], edit)
    ok = True
    for name, p, r, rec in zip(names, prompts, runs, recs):
        same = rec['top_i'][len(p) - 1:-1, 0].tolist() == r['out']  # row t predicts position t + 1
        ok &= same
        print(f'{name}: {len(r["out"])} tokens in {r["steps"]} verify steps (tau {spec_eval.tau(r):.2f}), '
              f'{"==" if same else "!="} plain greedy; {spec_prompts.tok().decode(r["out"])!r}', flush=True)
    assert ok


if __name__ == '__main__':
    main(n=int(sys.argv[1]) if len(sys.argv) > 1 else 32)
