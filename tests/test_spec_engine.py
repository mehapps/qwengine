"""CPU, real weights, a 4-layer model (torch path): speculative decoding through the Engine gives the same tokens as
plain decoding (per-request `spec: false`), greedy and seeded sampling, and it really verified drafts. The truncated
model has no tap layers (the drafter sees zero taps), so most accepted drafts are prompt copies; exactness doesn't
depend on the drafts.
Run: QW_MODEL=... QWEN_EDIT=... PATH=$PWD/.venv/bin:$PATH python tests/test_spec_engine.py   (~10 min, ~5 GB RAM)"""
import os
import sys

os.environ['QW_SPEC'] = '1'
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import engine  # noqa: E402

torch.set_num_threads(int(os.environ.get('QW_THREADS', 4)))
N = 24


def main():
    eng = engine.Engine('cpu', cache_dir=None, layers=4)
    eng.park_auto = 0  # every run prefills cold
    assert eng.spec is not None, 'QW_SPEC=1 but no drafter (QW_DFLASH2)'
    prompt = [5000 + i % 7 for i in range(60)]
    for kw in (dict(temperature=0), dict(temperature=0.8, top_p=0.95, seed=7)):
        _, plain = eng.generate(prompt_ids=prompt, max_tokens=N, spec=False, **kw)
        assert plain.stats.get('tm', {}).get('spec_rounds', 0) == 0, 'spec: false still speculated'
        print(kw, 'plain', plain.out)
        # an OpenAI `prediction` becomes copy drafts: the right output (accepted), then a corrupted one (rejections)
        bad = [t if i % 5 else t + 1 for i, t in enumerate(plain.out)]
        for name, pred in (('right prediction', plain.out), ('bad prediction', bad), ('none', None)):
            before = dict(eng.spec.n)
            _, fast = eng.generate(prompt_ids=prompt, max_tokens=N, prediction=pred, **kw)
            n = {k: eng.spec.n[k] - before[k] for k in before}
            print(kw, name, n)
            assert fast.out == plain.out, f'{name}: speculative output differs from plain decoding: {fast.out}'
            if pred is not None:
                assert n['rounds'] > 0, f'{name}: no verify step ran'
            if pred is plain.out:
                assert n['kept'] > 0, 'right prediction: nothing accepted'
    print('ALL OK')


if __name__ == '__main__':
    main()
