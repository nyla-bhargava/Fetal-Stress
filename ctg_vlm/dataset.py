from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .captions import caption_for_window
from .data import CtgRecord
from .render import augment_image, render_ctg_image
from .tokenizer import SimpleTokenizer

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CtgVlmDataset(Dataset):
    def __init__(self, records: list[CtgRecord], tokenizer: SimpleTokenizer,
                 train: bool = True, seed: int = 0):
        self.records = records
        self.tokenizer = tokenizer
        self.train = train
        self.rng = np.random.default_rng(seed)
        # Precompute images + captions once (deterministic given record); augmentation
        # is applied fresh per __getitem__ call when train=True.
        self.images = [render_ctg_image(r.fhr, r.uc) for r in records]
        self.captions = [caption_for_window(r.fhr, r.uc) for r in records]
        self.labels = [r.label for r in records]

    def __len__(self):
        return len(self.records)

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32))

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.train:
            img = augment_image(img, self.rng)
        return dict(
            image=self._to_tensor(img),
            caption_ids=self.tokenizer.encode(self.captions[idx]),
            label=torch.tensor(float(self.labels[idx])),
            record_id=self.records[idx].record_id,
        )
