"""RandAugment variant used by FixMatch ("RA" in Table 2 of Sohn et al., 2020).

For every image: pick `n` operations at random from the list below, apply each with probability 0.5
and a magnitude sampled uniformly from [1, m] (RandAugment with *random* magnitude, Sec. 2.3 /
Appendix E of the FixMatch paper), then always apply Cutout (a gray square of up to half the image).
"""
import random

import numpy as np
import PIL
from PIL import Image, ImageEnhance, ImageOps

FILL = (128, 128, 128)
MAX_LEVEL = 10


def _float(v, max_v):
    return float(v) * max_v / MAX_LEVEL


def _int(v, max_v):
    return int(v * max_v / MAX_LEVEL)


def AutoContrast(img, **kw):
    return ImageOps.autocontrast(img)


def Brightness(img, v, max_v, bias=0):
    return ImageEnhance.Brightness(img).enhance(_float(v, max_v) + bias)


def Color(img, v, max_v, bias=0):
    return ImageEnhance.Color(img).enhance(_float(v, max_v) + bias)


def Contrast(img, v, max_v, bias=0):
    return ImageEnhance.Contrast(img).enhance(_float(v, max_v) + bias)


def Equalize(img, **kw):
    return ImageOps.equalize(img)


def Identity(img, **kw):
    return img


def Posterize(img, v, max_v, bias=0):
    return ImageOps.posterize(img, _int(v, max_v) + bias)


def Rotate(img, v, max_v, bias=0):
    v = _int(v, max_v) * random.choice([-1, 1])
    return img.rotate(v, fillcolor=FILL)


def Sharpness(img, v, max_v, bias=0):
    return ImageEnhance.Sharpness(img).enhance(_float(v, max_v) + bias)


def ShearX(img, v, max_v, bias=0):
    v = (_float(v, max_v) + bias) * random.choice([-1, 1])
    return img.transform(img.size, PIL.Image.AFFINE, (1, v, 0, 0, 1, 0), fillcolor=FILL)


def ShearY(img, v, max_v, bias=0):
    v = (_float(v, max_v) + bias) * random.choice([-1, 1])
    return img.transform(img.size, PIL.Image.AFFINE, (1, 0, 0, v, 1, 0), fillcolor=FILL)


def Solarize(img, v, max_v, bias=0):
    return ImageOps.solarize(img, 256 - _int(v, max_v))


def TranslateX(img, v, max_v, bias=0):
    v = int((_float(v, max_v) + bias) * img.size[0]) * random.choice([-1, 1])
    return img.transform(img.size, PIL.Image.AFFINE, (1, 0, v, 0, 1, 0), fillcolor=FILL)


def TranslateY(img, v, max_v, bias=0):
    v = int((_float(v, max_v) + bias) * img.size[1]) * random.choice([-1, 1])
    return img.transform(img.size, PIL.Image.AFFINE, (1, 0, 0, 0, 1, v), fillcolor=FILL)


def Cutout(img, size_frac=0.5):
    """Paste a gray square whose side is uniform in (0, size_frac * width] at a random position."""
    w, h = img.size
    s = int(w * random.uniform(0, size_frac))
    if s <= 0:
        return img
    x0, y0 = np.random.randint(0, w), np.random.randint(0, h)
    box = (max(0, x0 - s // 2), max(0, y0 - s // 2), min(w, x0 + s // 2), min(h, y0 + s // 2))
    img = img.copy()
    PIL.ImageDraw.Draw(img).rectangle(box, fill=FILL)
    return img


def fixmatch_ops():
    # (op, max_v, bias) — same list and ranges as the reference FixMatch PyTorch implementations
    return [
        (AutoContrast, None, None), (Brightness, 0.9, 0.05), (Color, 0.9, 0.05),
        (Contrast, 0.9, 0.05), (Equalize, None, None), (Identity, None, None),
        (Posterize, 4, 4), (Rotate, 30, 0), (Sharpness, 0.9, 0.05), (ShearX, 0.3, 0),
        (ShearY, 0.3, 0), (Solarize, 256, 0), (TranslateX, 0.3, 0), (TranslateY, 0.3, 0),
    ]


class RandAugmentMC:
    def __init__(self, n=2, m=10):
        import PIL.ImageDraw  # noqa: F401  (makes PIL.ImageDraw available for Cutout)
        self.n, self.m, self.ops = n, m, fixmatch_ops()

    def __call__(self, img: Image.Image) -> Image.Image:
        for op, max_v, bias in random.choices(self.ops, k=self.n):
            v = np.random.randint(1, self.m + 1)
            if random.random() < 0.5:
                img = op(img, v=v, max_v=max_v, bias=bias)
        return Cutout(img, 0.5)
