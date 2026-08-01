"""Minimal whitespace tokenizer for the templated caption vocabulary.
The caption grammar is fixed and small (see captions.py), so a learned
subword tokenizer is unnecessary overhead — build vocab from the training
fold's captions only, to keep this leakage-safe like everything else."""
from __future__ import annotations

import re

import torch

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"


class SimpleTokenizer:
    def __init__(self, max_len: int = 96):
        self.max_len = max_len
        self.stoi = {PAD: 0, UNK: 1, BOS: 2, EOS: 3}
        self.itos = {v: k for k, v in self.stoi.items()}

    def fit(self, texts: list[str]) -> "SimpleTokenizer":
        for text in texts:
            for tok in self._split(text):
                if tok not in self.stoi:
                    idx = len(self.stoi)
                    self.stoi[tok] = idx
                    self.itos[idx] = tok
        return self

    @staticmethod
    def _split(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z]+|\d+\.?\d*|[.,]", text.lower())

    def encode(self, text: str) -> torch.Tensor:
        ids = [self.stoi[BOS]] + [
            self.stoi.get(tok, self.stoi[UNK]) for tok in self._split(text)
        ] + [self.stoi[EOS]]
        ids = ids[: self.max_len]
        ids += [self.stoi[PAD]] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def encode_batch(self, texts: list[str]) -> torch.Tensor:
        return torch.stack([self.encode(t) for t in texts])

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)
