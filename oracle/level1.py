"""Level 1 (ARCHITECTURE.md section 10): ref.py vs transformers' own qwen4_moe modules at a pinned commit, same weights
and inputs, on CPU in fp32.

Each HF decoder layer is built on the meta device, given the layer's weights (the NVFP4 experts dequantized exactly as
ref.py does), and run twice: teacher-forced on ref.py's input to that layer, and free-running on its own previous
output. Gates: per-layer relative error <= 1e-4 (on the layer's update, out - in) and logit KL <= 1e-4.

    PYTHONPATH=.venv/oracle-tf python oracle/level1.py --model $QWEN4_NVFP4 --prompts data/prompts.pt
"""

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import ref  # noqa: E402

from transformers import AutoConfig  # noqa: E402
from transformers.masking_utils import create_compression_mask  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf  # noqa: E402


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def kl_stats(logits_p, logits_q):
    """KL(p || q) per position, and top-1 agreement."""
    lp, lq = logits_p.log_softmax(-1), logits_q.log_softmax(-1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return kl, (logits_p.argmax(-1) == logits_q.argmax(-1)).float()


class RowGather(torch.nn.Module):
    """Stands in for HF's 160M-row n-gram nn.Embedding: same lookup, rows read from the mmapped checkpoint."""

    def __init__(self, ckpt):
        super().__init__()
        self.ckpt = ckpt
        self.weight = torch.empty(0)  # HF reads .weight.device

    def forward(self, rows):
        return self.ckpt.ple_rows(rows)


def hf_layer(tc, layer, ckpt, W, notes):
    with torch.device("meta"):
        m = hf.Qwen4MoeTextDecoderLayer(tc, layer)
    sd = {k: v for k, v in W.items() if not k.startswith("ple.ple_embedding.")}
    experts = [ckpt.expert(layer, e) for e in range(256)]
    sd["mlp.experts.gate_up_proj"] = torch.stack([torch.cat([g, u]) for g, u, _ in experts])
    sd["mlp.experts.down_proj"] = torch.stack([d for _, _, d in experts])
    del experts
    if m.ple is not None:
        e = m.ple.ple_embedding
        # HF derives the hash constants from the config; ref.py reads the checkpoint's buffers. They must agree.
        own = {
            "layer_multipliers": hf._build_layer_multipliers(e.unigram_vocab_size, e.ngram_size, e.ple_layer_index, e.seed),
            "ngram_heads_vocab_sizes": torch.tensor(e.head_vocab_sizes),
            "ngram_heads_offsets": torch.tensor(e.head_offsets),
        }
        for k, v in own.items():
            sd["ple.ple_embedding." + k] = v
            notes[f"ple_{k}_hf_equals_checkpoint"] = torch.equal(v, W["ple.ple_embedding." + k])
        notes["ple_table_rows_hf"] = int(e.ngram_embedding.num_embeddings)
        e.ngram_embedding = RowGather(ckpt)
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected and not [k for k in missing if "ngram_embedding" not in k], (missing, unexpected)
    return m.eval()


def hf_rope_index(config, ids, grids):
    """transformers' get_rope_index (it only needs the config from the model)."""
    stub = type("Stub", (), {})()
    stub.config = config
    stub.get_vision_position_ids = lambda *a, **k: hf.Qwen4MoeModel.get_vision_position_ids(None, *a, **k)
    mm = (ids == ref.IMAGE_PAD).int()[None]
    pos, _ = hf.Qwen4MoeModel.get_rope_index(stub, ids[None], mm, image_grid_thw=torch.tensor(grids) if grids else None)
    return pos  # [3, 1, T]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("QWEN4_NVFP4", "models/Qwen4-35B-A3B-NVFP4"))
    ap.add_argument("--prompts", default="data/prompts.pt")
    ap.add_argument("--out", default="data/level1.json")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--hf-vision-in-chain", action="store_true",
                    help="start the free-running HF chain from HF's own image features (vision is gated on its own)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    torch.manual_seed(0)

    ckpt = ref.Checkpoint.from_dir(args.model)
    config = AutoConfig.from_pretrained(args.model)
    tc = config.text_config
    tc._attn_implementation = "eager"
    tc._experts_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    prompts = torch.load(args.prompts, weights_only=False)
    report = {"notes": {}, "layers": [], "prompts": {p["name"]: len(p["ids"]) for p in prompts}}
    notes = report["notes"]
    t0 = time.time()

    # positions and rotary tables
    rotary = hf.Qwen4MoeTextRotaryEmbedding(tc)
    seqs, hf_pe = [], []
    for p in prompts:
        s = ref.Seq(p["ids"], p["grids"])
        pos_hf = hf_rope_index(config, p["ids"], p["grids"]) if p["grids"] else torch.arange(len(p["ids"])).expand(3, 1, -1)
        assert torch.equal(pos_hf[:, 0], ref.mrope_positions(p["ids"].tolist(), p["grids"])), p["name"]
        cos, sin = rotary(torch.zeros(1, dtype=torch.float32), pos_hf)
        notes[f"rope_cos_maxdiff_{p['name']}"] = (cos[0] - s.cos).abs().max().item()
        seqs.append(s)
        hf_pe.append((cos, sin))

    # vision
    feats_ref, feats_hf = [], []
    for p in prompts:
        if p["pixels"] is None:
            feats_ref.append(None)
            feats_hf.append(None)
            continue
        f_ref = ref.vision(ckpt, p["pixels"], p["grids"])
        with torch.device("meta"):
            vm = hf.Qwen4MoeVisionModel(config.vision_config)
        missing, unexpected = vm.load_state_dict(ckpt.prefix("model.visual."), strict=False, assign=True)
        assert not missing and not unexpected, (missing, unexpected)
        vm.rotary_emb = hf.Qwen4MoeVisionRotaryEmbedding(config.vision_config)
        with torch.no_grad():
            f_hf = vm(p["pixels"].float(), grid_thw=torch.tensor(p["grids"])).pooler_output
        notes[f"vision_rel_err_{p['name']}"] = rel(f_ref, f_hf)
        feats_ref.append(f_ref)
        feats_hf.append(f_hf)
        del vm
    print(f"vision done {time.time() - t0:.0f}s {notes}", flush=True)

    for s, p, f in zip(seqs, prompts, feats_ref):
        s.x = ref.embed(ckpt, s.ids, f)
    xs_hf = [ref.embed(ckpt, s.ids, f) for s, f in zip(seqs, feats_hf if args.hf_vision_in_chain else feats_ref)]

    for layer in range(args.layers):
        W = ref.load_layer(ckpt, layer)
        m = hf_layer(tc, layer, ckpt, W, notes)
        x_in = [s.x for s in seqs]
        tf_out, free_out = [], []
        with torch.no_grad():
            for s, (cos, sin), x_ref, x_hf in zip(seqs, hf_pe, x_in, xs_hf):
                mask = create_compression_mask(config=tc, inputs_embeds=x_ref[None], attention_mask=None, cache=None)
                kw = dict(position_embeddings=(cos, sin), attention_mask=mask, conv_mask=None, cache=None,
                          ple_input_ids=s.ids[None])
                tf_out.append(m(x_ref[None], **kw)[0])
                free_out.append(m(x_hf[None], **kw)[0])
        ref.run_layer(ckpt, layer, seqs, W)
        r_out = torch.cat([s.x for s in seqs])
        tf, fr, xin = torch.cat(tf_out), torch.cat(free_out), torch.cat(x_in)
        row = {
            "layer": layer,
            "type": "deltanet" if ref.is_linear(layer) else "qsa",
            "rel_update_tf": rel(r_out - xin, tf - xin),
            "rel_out_tf": rel(r_out, tf),
            "rel_out_free": rel(r_out, fr),
            "per_prompt_rel_out_free": {
                p["name"]: rel(s.x, b) for p, s, b in zip(prompts, seqs, free_out)
            },
            "per_prompt_rel_update_tf": {
                p["name"]: rel(s.x - a, b - a) for p, s, a, b in zip(prompts, seqs, x_in, tf_out)
            },
        }
        report["layers"].append(row)
        print(f"layer {layer:2d} {row['type']:8s} upd {row['rel_update_tf']:.2e} out {row['rel_out_tf']:.2e} "
              f"free {row['rel_out_free']:.2e}  {time.time() - t0:.0f}s", flush=True)

        if layer == 3:  # exercise the indexer's top-k (prompts <= 2k tokens make it a no-op at the real budget)
            i = [p["name"] for p in prompts].index("long")
            a = ref.hc_mix(W, "attn_hyper_connection.", x_in[i])[0]
            m.self_attn.indexer.token_budget = 256
            with torch.no_grad():
                mask = create_compression_mask(config=tc, inputs_embeds=a[None], attention_mask=None, cache=None)
                y_hf = m.self_attn(a[None], hf_pe[i], attention_mask=mask)[0][0]
            y_ref = ref.qsa(W, a, seqs[i].cos, seqs[i].sin, budget=256)
            notes["qsa_budget256_rel_err_long"] = rel(y_ref, y_hf)
            print("indexer budget-256 check", notes["qsa_budget256_rel_err_long"], flush=True)

        xs_hf = list(fr.split([len(s.ids) for s in seqs]))
        del m, W

    if args.layers == 40:
        mixer = ckpt.prefix(ref.LM + "hyper_connection_mixer.")
        with torch.device("meta"):
            hm = hf.Qwen4MoeTextGatedResidual(tc, use_combine=False)
        hm.load_state_dict(mixer, assign=True)
        kls, top1 = {}, {}
        all_kl, all_top1 = [], []
        with torch.no_grad():
            for p, s, x_hf in zip(prompts, seqs, xs_hf):
                h_ref = ref.final_hidden(ckpt, s.x)
                h_hf = hm(x_hf[None])[0]
                kl, agree = [], []
                for i in range(0, len(h_ref), 256):
                    k, a = kl_stats(ref.lm_head(ckpt, h_ref[i : i + 256]), ref.lm_head(ckpt, h_hf[i : i + 256]))
                    kl.append(k)
                    agree.append(a)
                kl, agree = torch.cat(kl), torch.cat(agree)
                kls[p["name"]] = {"mean": kl.mean().item(), "max": kl.max().item()}
                top1[p["name"]] = agree.mean().item()
                all_kl.append(kl)
                all_top1.append(agree)
        all_kl, all_top1 = torch.cat(all_kl), torch.cat(all_top1)
        report["logit_kl"] = {"mean": all_kl.mean().item(), "max": all_kl.max().item(), "per_prompt": kls}
        report["top1_agreement"] = {"all": all_top1.mean().item(), "per_prompt": top1}

    worst = max(r["rel_update_tf"] for r in report["layers"])
    report["gate"] = {
        "max_rel_update_tf": worst,
        "max_rel_out_free": max(r["rel_out_free"] for r in report["layers"]),
        "rel_pass": worst <= 1e-4,
        "kl_pass": report.get("logit_kl", {}).get("max", 1.0) <= 1e-4,
    }
    report["seconds"] = time.time() - t0
    print(json.dumps({k: report[k] for k in ("gate", "notes")}, indent=1), flush=True)
    if "logit_kl" in report:
        print(json.dumps({k: report[k] for k in ("logit_kl", "top1_agreement")}, indent=1))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
