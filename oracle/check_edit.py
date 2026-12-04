"""Check that a published edited checkpoint shard equals the stock shard with a runtime edit applied:
edited tensors W' == bf16(W - s B B^T W) computed in fp32, every other tensor byte-identical.

    python oracle/check_edit.py --stock <stock shard> --edited <edited shard> --edit $QWEN_EDIT
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ref  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", required=True)
    ap.add_argument("--edited", required=True)
    ap.add_argument("--edit", default=os.environ.get("QWEN_EDIT"))
    args = ap.parse_args()
    edit = ref.load_edit(args.edit)
    a, b = ref.Checkpoint([args.stock]), ref.Checkpoint([args.edited])
    assert set(a.loc) == set(b.loc)
    out = {"identical": 0, "differ_untouched": [], "edited": {}}
    for name in sorted(a.loc):
        wa, wb = a.raw(name), b.raw(name)
        if name not in edit:
            if torch.equal(wa.view(torch.uint8) if wa.element_size() == 1 else wa, wb):
                out["identical"] += 1
            else:
                out["differ_untouched"].append(name)
            continue
        B, s = edit[name]["B"], edit[name]["s"]
        w = wa.float()
        want = (w - s * B @ (B.T @ w)).to(torch.bfloat16)  # [out, in] or [experts, out, in]
        diff = want.float() - wb.float()
        ulp = (want.float().abs().clamp_min(1e-30).log2().floor() - 7).exp2()  # one bf16 ulp at each value
        out["edited"][name] = {
            "exact_fraction": (diff == 0).float().mean().item(),
            "max_ulps": (diff.abs() / ulp).max().item(),
            "rel_err": (diff.norm() / wb.float().norm()).item(),
            "refusal_component_ratio": ((B.T @ wb.float()).norm() / (B.T @ w).norm()).item(),
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
