"""The 6 oracle prompts (text, long text, tool call, multi-turn reasoning, image, raw text across an EOS), tokenized
with the vendored chat encoder, saved as one .pt file that levels 1 and 2 both read.

    python oracle/prompts.py --model $QWEN4_NVFP4 --out data/prompts.pt

--model needs tiktoken.model, tokenizer_config.json and preprocessor_config.json (any Qwen4 checkpoint dir).
The image is drawn here (no download) and preprocessed by transformers' Qwen2VLImageProcessor, so this script needs
the pinned transformers + torchvision (PYTHONPATH=.venv/oracle-tf, see oracle/level1.py).
"""

import argparse
import json
import os
import sys

import tiktoken
import torch
from tiktoken.load import load_tiktoken_bpe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from encoding_qwen4 import Qwen4ChatEncoder  # noqa: E402

import ref  # noqa: E402

# Pre-tokenizer pattern and special-token layout of the model's tiktoken tokenizer (tokenization_qwen4.py)
PAT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class Tokenizer:
    def __init__(self, model_dir):
        ranks = load_tiktoken_bpe(os.path.join(model_dir, "tiktoken.model"))
        with open(os.path.join(model_dir, "tokenizer_config.json")) as f:
            named = {int(i): t["content"] for i, t in json.load(f)["added_tokens_decoder"].items()}
        first = len(ranks)
        specials = {named.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + 276)}
        self.enc = tiktoken.Encoding("qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=specials)
        assert self.enc.n_vocab == ref.VOCAB

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def decode(self, ids, **kw):
        return self.enc.decode([ids] if isinstance(ids, int) else ids)


def test_image():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 480), (245, 240, 230))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 260, 200], fill=(200, 30, 30))
    d.ellipse([340, 60, 560, 280], fill=(30, 90, 200))
    d.polygon([(120, 440), (300, 260), (480, 440)], fill=(40, 160, 60))
    d.text((60, 220), "QWENGINE 42", fill=(0, 0, 0))
    return img


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}


def chats(license_text):
    long_text = license_text[:5200]
    return [
        ("chat", dict(reasoning_effort="off"), None, [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Explain the difference between a mutex and a semaphore in two sentences."},
            {"role": "assistant", "content": "A mutex is a lock that only one thread can hold at a time, and only "
             "the thread that locked it may unlock it. A semaphore is a counter that lets up to N threads in at once "
             "and can be signalled by any thread."},
        ]),
        ("long", dict(reasoning_effort="low"), None, [
            {"role": "user", "content": "Here is a license text:\n\n" + long_text + "\n\nWhat does section 2 grant?"},
            {"role": "assistant", "reasoning_content": "Section 2 is the copyright license grant.",
             "content": "Section 2 grants a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable "
             "copyright license to reproduce, prepare derivative works of, publicly display, publicly perform, "
             "sublicense, and distribute the Work and such Derivative Works."},
        ]),
        ("tool", dict(reasoning_effort="high"), [WEATHER_TOOL], [
            {"role": "user", "content": "Is it warm enough for a picnic in Lisbon right now?"},
            {"role": "assistant", "reasoning_content": "I should check the weather in Lisbon first.", "content": "",
             "tool_calls": [{"id": "call_1", "type": "function", "function": {
                 "name": "get_weather", "arguments": json.dumps({"city": "Lisbon", "unit": "celsius"})}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"temp_c": 23, "sky": "sunny"})},
            {"role": "assistant", "reasoning_content": "23 C and sunny is good picnic weather.",
             "content": "Yes: it's 23 °C and sunny in Lisbon, which is great picnic weather."},
        ]),
        ("multiturn", dict(reasoning_effort="high"), None, [
            {"role": "user", "content": "What is 17 * 23?"},
            {"role": "assistant", "reasoning_content": "17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391.",
             "content": "17 × 23 = 391."},
            {"role": "user", "content": "And that number plus 9, then divided by 4?"},
            {"role": "assistant", "reasoning_content": "391 + 9 = 400, 400 / 4 = 100.", "content": "(391 + 9) / 4 = 100."},
        ]),
        ("image", dict(reasoning_effort="off"), None, [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image briefly."}]},
            {"role": "assistant", "content": "A red rectangle at the top left, a blue circle at the top right, a green "
             "triangle at the bottom, and the text \"QWENGINE 42\" in black."},
        ]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("QWEN4_NVFP4", "models/Qwen4-35B-A3B-NVFP4"))
    ap.add_argument("--out", default="data/prompts.pt")
    args = ap.parse_args()

    tok = Tokenizer(args.model)
    enc = Qwen4ChatEncoder(tok)
    with open(os.path.join(ROOT, "LICENSE")) as f:
        license_text = f.read()

    from transformers import Qwen2VLImageProcessor

    proc = Qwen2VLImageProcessor.from_pretrained(args.model)
    image = proc(images=[test_image()], return_tensors="pt")
    grid = tuple(image["image_grid_thw"][0].tolist())
    n_pads = grid[0] * grid[1] * grid[2] // 4

    prompts = []
    for name, kw, tools, msgs in chats(license_text):
        ids = enc.render_tokens(msgs, tools, **kw)
        p = {"name": name, "grids": [], "pixels": None}
        if name == "image":
            i = ids.index(ref.IMAGE_PAD)  # the encoder emits one pad per image; the model wants one per merged patch
            ids = ids[:i] + [ref.IMAGE_PAD] * n_pads + ids[i + 1 :]
            p.update(grids=[grid], pixels=image["pixel_values"])
        p["ids"] = torch.tensor(ids)
        prompts.append(p)
    # raw text (no chat template) across an <|endoftext|>: exercises the PLE n-gram reset
    raw = tok.tokenize_segment("The quick brown fox jumps over the lazy dog. " * 3)
    raw += [ref.EOS] + tok.tokenize_segment("def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n")
    prompts.append({"name": "raw_eos", "ids": torch.tensor(raw), "grids": [], "pixels": None})

    for p in prompts:
        assert len(p["ids"]) <= 2048, (p["name"], len(p["ids"]))
        print(f"{p['name']:10s} {len(p['ids']):5d} tokens", p["grids"] or "")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(prompts, args.out)


if __name__ == "__main__":
    main()
