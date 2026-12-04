"""CPU only, no GPU: compile every Triton kernel in kernels/ for the RTX 5090 (sm_120) with Triton's offline compiler
(ptxas ships with Triton) and fail on register spills or shared memory over 101,376 B per block (a launch above that
fails on the GPU; the compile alone doesn't). Also catches GPU-only compile errors the interpreter accepts.
Each kernel module lists its launch configurations in compile_cases(): (name, kernel, arg types, constexprs,
num_warps or a dict of launch options).

    PATH=$PWD/.venv/bin:$PATH .venv/bin/python tests/compile_sm120.py [name filter]
"""
import os
import re
import subprocess
import sys
import tempfile

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.pop('TRITON_INTERPRET', None)
os.environ.setdefault('TRITON_DEFAULT_FP_FUSION', '1')  # the runtime default in Triton 3.9
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from kernels import common, deltanet, fp8, hc, moe, ple, qsa, sample  # noqa: E402

SMEM = 101376


def source(fn, types, consts):
    """Unlisted parameters keep their default as a constexpr. Pointers are marked 16-B aligned, as a launch on torch
    storage sees them (otherwise loads don't vectorize and the register counts are not the real ones)."""
    consts = dict(consts)
    sig = {}
    for i, n in enumerate(fn.arg_names):
        if n not in consts and n not in types:
            consts[n] = fn.params[i].default
        sig[n] = 'constexpr' if n in consts else types[n]
    attrs = {(i,): [['tt.divisibility', 16]] for i, n in enumerate(fn.arg_names) if str(sig[n]).startswith('*')}
    return ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)


def ptxas(k):
    exe = os.path.join(os.path.dirname(triton.__file__), 'backends/nvidia/bin/ptxas-blackwell')
    with tempfile.NamedTemporaryFile('w', suffix='.ptx') as f:
        f.write(k.asm['ptx'])
        f.flush()
        r = subprocess.run([exe, '-v', '-arch=sm_120a', f.name, '-o', '/dev/null'], capture_output=True, text=True)
    regs = re.search(r'Used (\d+) registers', r.stderr)
    spill = sum(int(x) for x in re.findall(r'(\d+) bytes spill', r.stderr))
    return (int(regs.group(1)) if regs else -1), spill


def main():
    want = sys.argv[1] if len(sys.argv) > 1 else ''
    tgt, bad = GPUTarget('cuda', 120, 32), 0
    for mod in (common, fp8, moe, hc, ple, deltanet, qsa, sample):
        for name, fn, types, consts, nw in mod.compile_cases():
            if want not in name:
                continue
            try:
                opts = nw if isinstance(nw, dict) else dict(num_warps=nw)  # num_warps, or launch options
                k = triton.compile(source(fn, types, consts), target=tgt, options=opts)
                nw = opts['num_warps']
                regs, spill = ptxas(k)
                err = ('SHARED > %d ' % SMEM if k.metadata.shared > SMEM else '')
                err += f'SPILLS {spill} B' if spill else ''
                bad += bool(err)
                print(f'{name:44s} {err or "ok":10s} shared {k.metadata.shared:6d}  warps {nw}  regs {regs}',
                      flush=True)
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f'{name:44s} FAILED: {str(e).splitlines()[0] if str(e) else type(e).__name__}', flush=True)
                if os.environ.get('V'):
                    import traceback
                    traceback.print_exc()
    print('COMPILE OK' if not bad else f'{bad} FAILED')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
