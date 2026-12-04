"""Image bytes -> (pixel_values, grid_thw) exactly as transformers' Qwen2VLImageProcessor (torchvision backend) makes them
for Qwen4's preprocessor_config.json: EXIF upright, RGB (alpha composited on white), smart_resize to multiples of 32
within [shortest_edge, longest_edge] pixels, bicubic antialiased resize on uint8 (skipped when the size is unchanged),
(x - 127.5) / 127.5, then 16x16 patches in 2x2 merge-block order, each repeated over the 2 temporal frames.
No downscaling beyond the processor's own longest_edge (16,777,216 px, ARCHITECTURE §14.3).
The arithmetic restates transformers' image_processing_qwen2_vl.py / image_transforms.convert_to_rgb and torchvision's
resize_image (Apache-2.0 / BSD-3-Clause); tests/test_model_vision_pre.py checks equality against the pinned processor."""
import io
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 1 << 30  # requests carry big photos on purpose; the pixel cap is smart_resize's job


def config(model_dir):
    with open(os.path.join(model_dir, 'preprocessor_config.json')) as f:
        c = json.load(f)
    return dict(patch=c['patch_size'], merge=c['merge_size'], temporal=c['temporal_patch_size'],
                min_px=c['size']['shortest_edge'], max_px=c['size']['longest_edge'],
                mean=c['image_mean'], std=c['image_std'])


def smart_resize(h, w, factor, min_px, max_px):
    if max(h, w) / min(h, w) > 200:
        raise ValueError(f'absolute aspect ratio must be smaller than 200, got {max(h, w) / min(h, w)}')
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_px:
        beta = math.sqrt(h * w / max_px)
        hb, wb = max(factor, math.floor(h / beta / factor) * factor), max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_px:
        beta = math.sqrt(min_px / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


def _upright_size(im):
    w, h = im.size
    return (h, w) if im.getexif().get(0x0112, 1) in (5, 6, 7, 8) else (w, h)  # EXIF orientations that transpose


def grid(raw, cfg):
    """(1, rows, cols) in patches from the header alone (no pixel decode)."""
    w, h = _upright_size(Image.open(io.BytesIO(raw)))
    hr, wr = smart_resize(h, w, cfg['patch'] * cfg['merge'], cfg['min_px'], cfg['max_px'])
    return 1, hr // cfg['patch'], wr // cfg['patch']


def preprocess(raw, cfg):
    """-> pixel_values [rows * cols, 3 * temporal * patch * patch] float32, grid (1, rows, cols)."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
    if 'A' in im.getbands() or im.info.get('transparency') is not None:
        im = Image.alpha_composite(Image.new('RGBA', im.size, (255, 255, 255, 255)), im.convert('RGBA'))
    x = torch.from_numpy(np.array(im.convert('RGB'))).permute(2, 0, 1).contiguous()
    p, m, tp = cfg['patch'], cfg['merge'], cfg['temporal']
    h, w = smart_resize(x.shape[1], x.shape[2], p * m, cfg['min_px'], cfg['max_px'])
    if (h, w) != tuple(x.shape[1:]):  # torch's native uint8 bicubic-AA path, as torchvision takes on CPU
        x = F.interpolate(x[None], size=[h, w], mode='bicubic', align_corners=False, antialias=True)[0]
    mean, std = (torch.tensor(v) * (1.0 / (1 / 255)) for v in (cfg['mean'], cfg['std']))  # rescale fused in, as HF
    x = (x.float() - mean[:, None, None]) / std[:, None, None]
    gh, gw = h // p, w // p
    x = x.reshape(3, gh // m, m, p, gw // m, m, p).permute(1, 4, 2, 5, 0, 3, 6)  # [h/m, w/m, m, m, C, p, p]
    x = x.unsqueeze(5).expand(-1, -1, -1, -1, -1, tp, -1, -1).reshape(gh * gw, 3 * tp * p * p)
    return x, (1, gh, gw)
