"""Level 2 (ARCHITECTURE.md section 10): stream the BF16 checkpoint shard by shard through ref.py, in lockstep with the
NVFP4 checkpoint, and write the oracle file (top-256 BF16 logits per position) plus a drift report.

The BF16 model (113.6 GB) never sits on disk whole. Each shard is downloaded, every layer whose tensors are now all
present runs (BF16 and NVFP4 side by side), the tensors still needed later are copied to a small store, and the shard
is deleted. Shard 31 holds layer 39's experts and shard 32 lm_head; both are fetched a second time at the end instead
of being kept, so the peak stays near 8.5 GB [e]. Progress (residuals, PLE rows, store) survives a restart.

    python oracle/level2.py --nvfp4 $QWEN4_NVFP4 --prompts data/prompts.pt --scratch data/bf16 [--edit $QWEN_EDIT]

With --edit, two more chains run with the runtime weight edit (ref.load_edit) on both checkpoints. The edited BF16
chain equals the published edited checkpoint up to BF16 rounding of its edited tensors (oracle/check_edit.py), so its
oracle is written too, without downloading that checkpoint.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

import torch
from safetensors.torch import load_file, save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import ref  # noqa: E402

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
LATE = re.compile(r"^(lm_head\.weight|model\.language_model\.layers\.39\.mlp\.experts\..*)$")
STEPS = (
    [(31, "early"), (32, "early"), (33, "all")]
    + [(k, "all") for k in range(1, 31)]
    + [(31, "late"), (32, "late")]
)
EMBED = ref.LM + "embed_tokens.weight"
TABLE = ref.LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_"


def shard_file(k):
    return f"model-{k:05d}-of-00033.safetensors"


def unit_of(name):
    """Which computation consumes a tensor: 'embed', a layer number, 'final', or None (not needed)."""
    if name.startswith(("mtp.", TABLE)):
        return None
    if name == EMBED or name.startswith("model.visual."):
        return "embed"
    if name == "lm_head.weight" or "hyper_connection_mixer" in name:
        return "final"
    return int(name.split(".")[3])


def hf_download(files, scratch):
    env = dict(os.environ, HF_HOME=os.path.join(scratch, "hf-home"), HF_XET_CHUNK_CACHE_SIZE_BYTES="0")
    subprocess.run(
        ["uvx", "--from", "huggingface_hub[hf_xet]", "hf", "download", REPO, *files,
         "--revision", REVISION, "--local-dir", scratch],
        check=True, env=env, stdout=subprocess.DEVNULL,
    )


class Stream(ref.Checkpoint):
    """The BF16 tensors on disk right now (store + current shard); PLE rows come from the gathered table."""

    def __init__(self, files, ple_ids, ple_vals):
        super().__init__(files)
        self.ple_ids, self.ple_vals = ple_ids, ple_vals

    def ple_rows(self, rows):
        return self.ple_vals[torch.searchsorted(self.ple_ids, rows.flatten())].view(*rows.shape, 128)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvfp4", default=os.environ.get("QWEN4_NVFP4", "models/Qwen4-35B-A3B-NVFP4"))
    ap.add_argument("--prompts", default="data/prompts.pt")
    ap.add_argument("--scratch", default="data/bf16")
    ap.add_argument("--oracle", default="data/oracle_bf16.pt")
    ap.add_argument("--report", default="data/level2.json")
    ap.add_argument("--edit", default=os.environ.get("QWEN_EDIT"))
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    S = args.scratch
    store_dir = os.path.join(S, "store")
    os.makedirs(store_dir, exist_ok=True)
    state_path = os.path.join(S, "state.pt")
    t0 = time.time()

    if not os.path.exists(os.path.join(S, "model.safetensors.index.json")):
        hf_download(["model.safetensors.index.json"], S)
    with open(os.path.join(S, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    needs = {}
    for name in weight_map:
        u = unit_of(name)
        if u is not None:
            needs.setdefault(u, set()).add(name)

    nv = ref.Checkpoint.from_dir(args.nvfp4)
    prompts = torch.load(args.prompts, weights_only=False)
    all_ids = torch.cat([p["ids"] for p in prompts])
    edit = ref.load_edit(args.edit)
    chains = ["bf16", "nvfp4"] + (["bf16_edit", "nvfp4_edit"] if edit else [])
    seqs = {k: [ref.Seq(p["ids"], p["grids"]) for p in prompts] for k in chains}

    if os.path.exists(state_path):
        st = torch.load(state_path, weights_only=False)
        print(f"resuming at step {st['step']}, layer {st['layer']}", flush=True)
    else:
        mult = nv.raw(ref.LM + "layers.1.ple.ple_embedding.layer_multipliers")  # identical in BF16 (checked below)
        sizes = nv.raw(ref.LM + "layers.1.ple.ple_embedding.ngram_heads_vocab_sizes")
        offs = nv.raw(ref.LM + "layers.1.ple.ple_embedding.ngram_heads_offsets")
        ple_ids = torch.cat([ref.ngram_rows(p["ids"], mult, sizes, offs) for p in prompts]).flatten().unique()
        st = {"step": 0, "layer": 0, "embedded": False, "store": {}, "ple_ids": ple_ids,
              "ple_vals": torch.full((len(ple_ids), 128), float("nan")), "x": None, "report": {"layers": []}}
    report = st["report"]
    if st["x"] is not None:
        assert st["embedded"] is False or set(st["x"]) == set(seqs), "resume with the same --edit setting"
        for k in set(seqs) & set(st["x"]):
            for s, x in zip(seqs[k], st["x"][k]):
                s.x = x

    for i, (k, which) in enumerate(STEPS):
        if i < st["step"]:
            continue
        name = shard_file(k)
        hf_download([name], S)
        path = os.path.join(S, name)
        header, _ = ref.read_header(path)
        here = {n for n in header if which == "all" or (which == "late") == bool(LATE.match(n))}
        shard = ref.Checkpoint([path])

        # PLE table rows needed by the prompts
        per_shard = None
        for n in sorted(x for x in here if x.startswith(TABLE)):
            table = shard.raw(n)
            per_shard = per_shard or table.shape[0]
            j = int(n[len(TABLE):].split(".")[0])
            sel = st["ple_ids"] // per_shard == j
            st["ple_vals"][sel] = table[st["ple_ids"][sel] % per_shard].float()
            if j == 0:  # rows-per-shard must match what ref.Checkpoint assumes for the NVFP4 table
                assert nv.loc[TABLE + "0.weight"][2]["shape"][0] == per_shard

        # token embedding rows, kept instead of the 1 GB table
        if EMBED in here:
            uniq = all_ids.unique()
            rows_file = os.path.join(store_dir, "embed_rows.safetensors")
            save_file({"ids": uniq, "rows": shard.raw(EMBED)[uniq].clone()}, rows_file)
            st["store"][EMBED] = rows_file

        def ckpt():
            files = sorted(set(st["store"].values()) - {os.path.join(store_dir, "embed_rows.safetensors")})
            return Stream(files + [path], st["ple_ids"], st["ple_vals"])

        def have(u):
            return all(n in st["store"] or n in here for n in needs[u])

        if not st["embedded"] and have("embed"):
            c = ckpt()
            e = load_file(st["store"][EMBED])
            for side, ck in (("bf16", c), ("nvfp4", nv)):
                for s, p in zip(seqs[side], prompts):
                    feats = ref.vision(ck, p["pixels"], p["grids"]) if p["pixels"] is not None else None
                    if side == "bf16":
                        x = e["rows"][torch.searchsorted(e["ids"], s.ids)].float()
                        if feats is not None:
                            x[s.ids == ref.IMAGE_PAD] = feats
                        s.x = x.repeat(1, ref.HC)
                    else:
                        s.x = ref.embed(ck, s.ids, feats)
            for k2 in chains[2:]:  # the edit starts at layer 8; edited chains share the embeddings
                for s, s0 in zip(seqs[k2], seqs[k2.removesuffix("_edit")]):
                    s.x = s0.x.clone()
            report["embed_rel"] = rel(torch.cat([s.x for s in seqs["nvfp4"]]), torch.cat([s.x for s in seqs["bf16"]]))
            st["embedded"] = True
            print(f"embedded, nvfp4 vs bf16 rel {report['embed_rel']:.2e}", flush=True)

        ple_done = not st["ple_vals"].isnan().any()
        while st["embedded"] and st["layer"] < 40 and have(st["layer"]) and (st["layer"] != 1 or ple_done):
            L = st["layer"]
            c = ckpt()
            W = ref.load_layer(c, L)
            W_nv = ref.load_layer(nv, L)
            row = {"layer": L, "dense_tensors_differ": sorted(n for n in W if n in W_nv and not torch.equal(W[n], W_nv[n]))}
            g_bf, u_bf, d_bf = c.expert(L, 0)
            g_nv, u_nv, d_nv = nv.expert(L, 0)
            row["expert0_dequant_rel"] = [rel(g_nv, g_bf), rel(u_nv, u_bf), rel(d_nv, d_bf)]
            if L == 1:
                report["ple_rows_fp8_rel"] = rel(nv.ple_rows(st["ple_ids"]), st["ple_vals"])
            for k2 in chains:
                ck, w = (c, W) if k2.startswith("bf16") else (nv, W_nv)
                if k2.endswith("_edit"):
                    w = {**w, **{n: e for n, e in ref.load_layer(ck, L, edit).items() if n.startswith("edit/")}}
                ref.run_layer(ck, L, seqs[k2], w)
            for name, a, b in pairs(chains):
                row[f"residual_rel_{name}"] = rel(torch.cat([s.x for s in seqs[b]]), torch.cat([s.x for s in seqs[a]]))
            row["residual_rel"] = row["residual_rel_stock"]
            report["layers"].append(row)
            print(f"layer {L:2d} nvfp4 vs bf16 residual rel {row['residual_rel']:.3e} expert0 dequant rel "
                  f"{row['expert0_dequant_rel'][0]:.3f} differing dense {len(row['dense_tensors_differ'])} "
                  f"{time.time() - t0:.0f}s", flush=True)
            for n in needs[L]:
                f = st["store"].pop(n, None)
                if f and f not in st["store"].values() and os.path.exists(f):
                    os.remove(f)
            st["layer"] += 1

        if st["layer"] == 40 and have("final"):
            final(ckpt(), nv, prompts, seqs, chains, report, args.oracle)

        # keep what later steps need, drop the shard
        keep = {}
        for n in here:
            u = unit_of(n)
            if u is None or n == EMBED or n in st["store"]:
                continue
            done = (u == "embed" and st["embedded"]) or (isinstance(u, int) and u < st["layer"]) or u == "final" and "drift" in report
            if not done:
                keep[n] = shard.raw(n).clone()
        if keep:
            f = os.path.join(store_dir, f"step{i:02d}.safetensors")
            save_file(keep, f)
            st["store"].update({n: f for n in keep})
        if st["embedded"] and EMBED in st["store"]:
            os.remove(st["store"].pop(EMBED))
        del shard
        os.remove(path)
        st["step"] = i + 1
        st["x"] = {k2: [s.x for s in seqs[k2]] for k2 in seqs}
        torch.save(st, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        used = sum(os.path.getsize(os.path.join(store_dir, f)) for f in os.listdir(store_dir))
        print(f"step {i} shard {k} ({which}) done; layer {st['layer']}; store {used / 1e9:.2f} GB; "
              f"{time.time() - t0:.0f}s", flush=True)

    with open(args.report, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "layers"}, indent=1))
    shutil.rmtree(os.path.join(S, "hf-home"), ignore_errors=True)


def pairs(chains):
    """(report name, reference chain, compared chain)"""
    out = [("stock", "bf16", "nvfp4")]
    if "bf16_edit" in chains:
        out += [("edited", "bf16_edit", "nvfp4_edit"), ("edit_vs_stock_bf16", "bf16", "bf16_edit")]
    return out


def final(c, nv, prompts, seqs, chains, report, oracle_path):
    """Oracle files (BF16 top-256 logits per position, stock and edited) and the KL / top-1 of each pair."""
    report["lm_head_identical"] = torch.equal(c.raw("lm_head.weight"), nv.raw("lm_head.weight"))
    hidden = {k: [ref.final_hidden(c if k.startswith("bf16") else nv, s.x) for s in seqs[k]] for k in chains}
    stats = {name: {} for name, _, _ in pairs(chains)}
    oracles = {k: [] for k in chains if k.startswith("bf16")}
    for i, p in enumerate(prompts):
        acc = {name: ([], []) for name in stats}
        tops = {k: ([], [], []) for k in oracles}
        for j in range(0, len(p["ids"]), 128):
            logits = {k: ref.lm_head(c if k.startswith("bf16") else nv, hidden[k][i][j : j + 128]) for k in chains}
            for k in oracles:
                v, idx = logits[k].topk(256, -1)
                tops[k][0].append(v)
                tops[k][1].append(idx.int())
                tops[k][2].append(logits[k].logsumexp(-1))
            for name, a, b in pairs(chains):
                la, lb = logits[a].log_softmax(-1), logits[b].log_softmax(-1)
                acc[name][0].append((la.exp() * (la - lb)).sum(-1))  # KL(reference || compared)
                acc[name][1].append((la.argmax(-1) == lb.argmax(-1)).float())
        for k in oracles:
            oracles[k].append({"name": p["name"], "ids": p["ids"], "top_logits": torch.cat(tops[k][0]),
                               "top_ids": torch.cat(tops[k][1]), "logsumexp": torch.cat(tops[k][2]),
                               "hidden": hidden[k][i]})
        for name in stats:
            stats[name][p["name"]] = (torch.cat(acc[name][0]), torch.cat(acc[name][1]))
    report["drift"] = {}
    for name, per in stats.items():
        kl, top1 = torch.cat([v[0] for v in per.values()]), torch.cat([v[1] for v in per.values()])
        report["drift"][name] = {
            "mean_kl": kl.mean().item(), "median_kl": kl.median().item(), "max_kl": kl.max().item(),
            "top1_agree": top1.mean().item(),
            "per_prompt": {n: {"tokens": len(k), "mean_kl": k.mean().item(), "max_kl": k.max().item(),
                               "top1_agree": t.mean().item()} for n, (k, t) in per.items()},
        }
    for k, rows in oracles.items():
        path = oracle_path if k == "bf16" else oracle_path.replace(".pt", "_edited.pt")
        torch.save({"model": f"{REPO}@{REVISION}" + (" + runtime edit" if k != "bf16" else ""),
                    "dtype": "bf16 weights, fp32 ref.py math", "prompts": rows}, path)
    print("drift", json.dumps({n: {k: v for k, v in d.items() if k != "per_prompt"} for n, d in report["drift"].items()},
                              indent=1), flush=True)


if __name__ == "__main__":
    main()
