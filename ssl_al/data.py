"""CIFAR-10 data, shared by all four cells of the 2x2 experiment.

Same augmentations as Demo 1 (FixMatch, Sohn et al., 2020):
    weak   = random horizontal flip + random translation (pad 4, reflect) + crop 32
    strong = weak + RandAugment (2 random ops, random magnitude) + Cutout

Dataset wrappers:
    LabeledDataset    -> (weak(x), y)
    UnlabeledDataset  -> (weak(x), strong(x), y_hidden)   y_hidden is only used for logging
    TestDataset       -> (normalize(x), y)                 also used to score the pool for queries
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from .randaugment import RandAugmentMC

ROOT = Path(__file__).resolve().parents[1]          # repo root
DATA_DIR = ROOT / "data"
SPLIT_DIR = ROOT / "splits"

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
NUM_CLASSES = 10

normalize = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])

weak_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
])

strong_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
    RandAugmentMC(n=2, m=10),
])


def load_cifar10(data_dir=DATA_DIR, synthetic=False):
    """Return (x_train uint8 [N,32,32,3], y_train, x_test, y_test). Downloads on first use (~170 MB).

    synthetic=True returns small random arrays, only for a quick code check without the dataset.
    """
    if synthetic:
        rng = np.random.default_rng(0)
        y_tr, y_te = np.arange(2000) % 10, np.arange(500) % 10
        x_tr = rng.integers(0, 256, (2000, 32, 32, 3), dtype=np.uint8)
        x_te = rng.integers(0, 256, (500, 32, 32, 3), dtype=np.uint8)
        return x_tr, y_tr, x_te, y_te
    tr = datasets.CIFAR10(str(data_dir), train=True, download=True)
    te = datasets.CIFAR10(str(data_dir), train=False, download=True)
    return tr.data, np.array(tr.targets), te.data, np.array(te.targets)


def initial_labeled_set(y_train, num_labels=250, seed=0, mode="balanced"):
    """The labeled set every cell starts from (round 0).

    balanced : `num_labels / 10` images per class, exactly the same images as Demo 1's split
               (same RNG calls), so round 0 of the FixMatch cells reproduces Demo 1.
    random   : `num_labels` images drawn uniformly at random (classes may be unbalanced),
               the usual active learning setting (as in Demo 2).
    """
    if mode == "balanced":
        path = SPLIT_DIR / f"cifar10_{num_labels}_seed{seed}.json"
        if path.exists() and len(y_train) == 50000:
            return np.array(json.loads(path.read_text())["labeled_idx"])
        rng = np.random.default_rng(seed)
        per_class = num_labels // NUM_CLASSES
        idx = np.concatenate([rng.choice(np.where(y_train == c)[0], per_class, replace=False)
                              for c in range(NUM_CLASSES)])
        idx = np.sort(idx)
        if len(y_train) == 50000:           # never cache splits of the synthetic data
            SPLIT_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"num_labels": num_labels, "seed": seed,
                                        "labeled_idx": idx.tolist()}))
        return idx
    if mode == "random":
        return np.sort(np.random.default_rng(seed).choice(len(y_train), num_labels, replace=False))
    raise ValueError(f"unknown init mode {mode!r}")


class LabeledDataset(Dataset):
    def __init__(self, x, y, transform=weak_transform):
        self.x, self.y, self.transform = x, y, transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = Image.fromarray(self.x[i])
        return normalize(self.transform(img)), int(self.y[i])


class UnlabeledDataset(Dataset):
    """FixMatch uses *all* training images (labeled ones included) as unlabeled data."""

    def __init__(self, x, y_hidden):
        self.x, self.y = x, y_hidden

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = Image.fromarray(self.x[i])
        return (normalize(weak_transform(img)), normalize(strong_transform(img)), int(self.y[i]))


class TestDataset(Dataset):
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return normalize(Image.fromarray(self.x[i])), int(self.y[i])


def denormalize(t):
    """Tensor [3,32,32] (normalized) -> numpy HWC in [0,1], for plotting."""
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return (t.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
