"""
CTG-VLM architecture.

Vision encoder: ConvNeXt-Tiny (ImageNet-pretrained via timm). ImageNet
pretraining is the substitute for the paper's 2,444h unlabeled CTG corpus —
we don't have that corpus, but we DO get to inherit general-purpose visual
feature extractors (edges, textures, periodicity detectors) for free, which
is exactly the kind of low-level feature the FHR/UC images need (a decel is,
visually, just a dip; a scalogram band is just a texture).

Text encoder: a small transformer trained from scratch on the auto-generated
captions (vocab is tiny and domain-specific, so no benefit to a large
pretrained LM here — if you have internet access to HuggingFace weights in
your run environment, swap in a pretrained clinical BERT via
`AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")` for a likely
further boost; the interface below (`TextEncoder`) is written to be a
drop-in replacement).

Two training/inference paths, both implemented:
  1. Contrastive (CLIP-style) alignment between image and its own caption —
     self-supervised, uses no outcome label, safe to run on 100% of a fold's
     training data including images whose label you're about to hold out
     nothing from (captions are derived from signal, not from pH/outcome).
  2. Supervised fusion classifier: image embedding + [learned prompt
     embeddings for "high risk" / "reassuring"] combined via cross-attention
     into a single risk logit. The prompt embeddings give the classifier a
     head start from the same clinical-language space learned in stage 1,
     rather than learning risk purely from 552 labels.
"""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class VisionEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256, backbone: str = "convnext_tiny"):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)
        feat_dim = self.backbone.num_features
        self.proj = nn.Linear(feat_dim, embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(images)  # (B, feat_dim)
        return self.proj(feats)        # (B, embed_dim)


class TextEncoder(nn.Module):
    """Small transformer text encoder trained from scratch on caption vocab.
    Swap for a pretrained HF model if you have network access (see module docstring).
    """

    def __init__(self, vocab_size: int, embed_dim: int = 256, n_layers: int = 4,
                 n_heads: int = 4, max_len: int = 96):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 4,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.cls_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (B, L), 0 = pad
        mask = token_ids == 0
        x = self.tok_embed(token_ids) + self.pos_embed[:, : token_ids.size(1)]
        x = self.encoder(x, src_key_padding_mask=mask)
        pooled = (x * (~mask).unsqueeze(-1)).sum(1) / (~mask).sum(1, keepdim=True).clamp(min=1)
        return self.cls_proj(pooled)


class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim: int = 256, n_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2), nn.GELU(), nn.Linear(embed_dim * 2, embed_dim)
        )

    def forward(self, img_emb: torch.Tensor, prompt_embs: torch.Tensor) -> torch.Tensor:
        # img_emb: (B, D) as query; prompt_embs: (P, D) shared prompt bank as key/value
        q = img_emb.unsqueeze(1)  # (B, 1, D)
        kv = prompt_embs.unsqueeze(0).expand(img_emb.size(0), -1, -1)  # (B, P, D)
        attn_out, _ = self.attn(q, kv, kv)
        x = self.norm(q + attn_out).squeeze(1)
        return x + self.mlp(x)


class CtgVLM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 256):
        super().__init__()
        self.vision = VisionEncoder(embed_dim)
        self.text = TextEncoder(vocab_size, embed_dim)
        self.fusion = CrossAttentionFusion(embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(embed_dim // 2, 1),
        )

    def contrastive_forward(self, images, captions):
        img_e = F.normalize(self.vision(images), dim=-1)
        txt_e = F.normalize(self.text(captions), dim=-1)
        scale = self.logit_scale.exp()
        logits_per_image = scale * img_e @ txt_e.t()
        return logits_per_image, img_e, txt_e

    def classify(self, images, prompt_bank_tokens):
        img_e = self.vision(images)
        with torch.no_grad() if not self.training else torch.enable_grad():
            prompt_e = self.text(prompt_bank_tokens)  # (P, D), e.g. P=2: [reassuring, high-risk]
        fused = self.fusion(img_e, prompt_e)
        return self.classifier(fused).squeeze(-1)  # (B,) raw logit


def clip_contrastive_loss(logits_per_image: torch.Tensor) -> torch.Tensor:
    n = logits_per_image.size(0)
    target = torch.arange(n, device=logits_per_image.device)
    loss_i = F.cross_entropy(logits_per_image, target)
    loss_t = F.cross_entropy(logits_per_image.t(), target)
    return (loss_i + loss_t) / 2


def asymmetric_focal_loss(logits: torch.Tensor, targets: torch.Tensor,
                           alpha: float = 0.75, gamma: float = 2.0) -> torch.Tensor:
    """Per earlier project work: per-fold data-driven alpha/gamma recommended
    (alpha ~ 1 - positive_rate, gamma tuned on val AUPRC)."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t) ** gamma * ce).mean()
