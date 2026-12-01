import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from crnn import encode

IMG_H, IMG_W = 32, 128


def augment(img):
    """Random rotation, brightness/contrast, blur, noise. img: uint8 grayscale."""
    h, w = img.shape
    angle = random.uniform(-3, 3)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, random.uniform(0.9, 1.05))
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    img = cv2.convertScaleAbs(img, alpha=random.uniform(0.6, 1.4),
                              beta=random.uniform(-40, 40))
    if random.random() < 0.5:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if random.random() < 0.5:
        noise = np.random.normal(0, random.uniform(2, 12), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def to_tensor(img):
    img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    img = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(img).unsqueeze(0)  # (1, 32, 128)


class PlateDataset(Dataset):
    """Reads <root>/<split>/labels.csv (columns: filename,text) and the images next to it."""

    def __init__(self, root, split, augment=False):
        self.dir = Path(root) / split
        self.augment = augment
        csv_path = self.dir / "labels.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing {csv_path}")
        self.items = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.items.append((row["filename"], row["text"].replace(" ", "").upper()))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        name, text = self.items[idx]
        img = cv2.imread(str(self.dir / name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read {self.dir / name}")
        if self.augment:
            img = augment(img)
        return to_tensor(img), text


class SyntheticDataset(Dataset):
    """Fake plate lines like '2AB1234' drawn with OpenCV. Only for testing the pipeline."""

    def __init__(self, n=5000, augment=True, seed=None):
        self.n, self.augment, self.seed = n, augment, seed

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = random.Random(self.seed + idx) if self.seed is not None else random
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        text = (str(rng.randint(1, 9))
                + "".join(rng.choice(letters) for _ in range(rng.choice([1, 2])))
                + "".join(str(rng.randint(0, 9)) for _ in range(4)))
        bg, fg = rng.randint(150, 255), rng.randint(0, 80)
        img = np.full((64, 256), bg, np.uint8)
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.6, rng.choice([2, 3, 4])
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        cv2.putText(img, text, (max((256 - tw) // 2, 2), (64 + th) // 2),
                    font, scale, int(fg), thick, cv2.LINE_AA)
        if self.augment:
            img = augment(img)
        return to_tensor(img), text


def collate(batch):
    imgs, texts = zip(*batch)
    targets = [torch.tensor(encode(t), dtype=torch.long) for t in texts]
    lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    return torch.stack(imgs), torch.cat(targets), lengths, list(texts)