"""vision_pre == transformers' Qwen2VLImageProcessor (the pinned commit in .venv/oracle-tf), bit for bit: pixel_values
and grid_thw for PNG / JPEG / WebP / RGBA / grayscale / palette / EXIF-rotated images of several sizes, including one at
the 16.7 MP cap and one above it (downscaled by the processor's own rule), plus the header-only grid.
Run: PYTHONPATH=.venv/oracle-tf .venv/bin/python tests/test_model_vision_pre.py"""
import io
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import vision_pre
from engine import MODEL_DIR

from transformers import Qwen2VLImageProcessor  # noqa: E402

proc = Qwen2VLImageProcessor.from_pretrained(MODEL_DIR)
cfg = vision_pre.config(MODEL_DIR)


def img(w, h, mode='RGB', seed=0):
    rng = np.random.default_rng(seed)
    # smooth gradients + noise: resampling differences show up everywhere, not only at edges
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack([(x * 255 // max(w - 1, 1)), (y * 255 // max(h - 1, 1)), ((x + y) % 256)], -1)
    a = np.clip(base + rng.integers(-40, 40, (h, w, 3)), 0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    if mode == 'RGBA':
        im.putalpha(Image.fromarray(rng.integers(0, 256, (h, w), dtype=np.uint8)))
    elif mode != 'RGB':
        im = im.convert(mode)
    return im


def enc(im, fmt, **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def check(name, raw):
    # the processor gets the upright decoded image (it composites alpha on white itself, as Qwen's own fetch_image
    # does; transformers.load_image would drop alpha with a plain convert first)
    want = proc(images=[ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))], return_tensors='pt')
    got, g = vision_pre.preprocess(raw, cfg)
    wg = tuple(want['image_grid_thw'][0].tolist())
    assert g == wg == vision_pre.grid(raw, cfg), (name, g, wg, vision_pre.grid(raw, cfg))
    assert got.dtype == want['pixel_values'].dtype and torch.equal(got, want['pixel_values']), \
        (name, (got - want['pixel_values']).abs().max())
    print(f'{name}: grid {g}, {got.shape[0]} patches: equal')


exif = Image.Exif()
exif[0x0112] = 6  # rotate 90 CW on display
cases = [
    ('png 640x480 (oracle size)', enc(img(640, 480), 'PNG')),
    ('jpeg 1000x750', enc(img(1000, 750, seed=1), 'JPEG', quality=90)),
    ('webp 333x517 (odd)', enc(img(333, 517, seed=2), 'WEBP', quality=80)),
    ('png rgba 300x200', enc(img(300, 200, 'RGBA', seed=3), 'PNG')),
    ('png gray 64x64 (upscaled to min pixels)', enc(img(64, 64, 'L', seed=4), 'PNG')),
    ('gif palette 257x129', enc(img(257, 129, 'P', seed=5), 'GIF')),
    ('jpeg exif-rotated 800x600', enc(img(800, 600, seed=6), 'JPEG', exif=exif)),
    ('png 4096x4096 (16.7 MP, at the cap)', enc(img(4096, 4096, seed=7), 'PNG')),
    ('jpeg 5000x3500 (17.5 MP, over the cap)', enc(img(5000, 3500, seed=8), 'JPEG', quality=85)),
]
for name, raw in cases:
    check(name, raw)
print('ALL OK')
