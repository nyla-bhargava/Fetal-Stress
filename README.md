# CTG-VLM: Vision-Language Model for Intrapartum Fetal Stress Prediction

Benchmark target: Fridman & Ben Shachar, AUC 0.83 (full test set) / 0.853
(uncomplicated vaginal deliveries) on CTU-UHB, using a PatchTST time-series
transformer self-supervised on 2,444h of unlabeled CTG.

This project takes a genuinely different architecture — a **vision-language
model** — rather than a relabeled time-series transformer, because that's
what you asked for, and because it opens up a source of "extra information"
the paper's approach can't use: transfer learning from natural images, and
weak language supervision auto-derived from the signal itself.

## Why this can plausibly beat the paper, despite having *less* pretraining data

The paper's whole contribution is solving data scarcity via 2,444h of
*unlabeled CTG* for self-supervised pretraining. You don't have that corpus.
So the strategy here substitutes three different sources of "free"
information instead:

1. **ImageNet-pretrained vision backbone.** By rendering FHR/UC as images,
   the vision encoder (ConvNeXt-Tiny) starts from millions of natural
   images' worth of edge/texture/periodicity detectors — features that
   transfer surprisingly well to line-plot morphology and scalogram
   texture. This is a real, if indirect, substitute for large-scale
   pretraining, and it's essentially free (no CTG-specific unlabeled
   corpus required).

2. **Auto-generated clinical captions as free text supervision.** Every
   window gets a templated description of its own SisPorto-style features
   (baseline, variability, accel/decel counts) — computed from the signal,
   not from the outcome label. CLIP-style contrastive pretraining between
   the image and its caption is a genuine self-supervised task (no labels
   touched) that forces the vision encoder to represent clinically
   meaningful structure rather than arbitrary pixels, using only the 552
   recordings you have. It's a weaker signal than 2,444h of masked-signal
   pretraining, but it's *pattern-aware* pretraining rather than
   *reconstruction-aware* pretraining, which may transfer better to a
   pattern-classification target.

3. **Two-channel spatial encoding of FHR-vs-UC timing.** Late/early/variable
   deceleration classification is fundamentally about the *relative timing*
   of two signals — a spatial reasoning problem. Stacking FHR and UC as
   separate image channels on a shared time axis lets a vision encoder's
   convolutional/attention machinery do that alignment natively, which a
   single-channel time-series transformer has to learn from scratch.

**Be honest with yourself about the risk**: 552 recordings is genuinely
small for fine-tuning even a frozen-ish vision backbone, and there's a real
chance this underperforms the paper's approach, which is specifically
engineered around data scarcity. Treat items 1–3 above as hypotheses, and
run the ablations in "Suggested experiments" below to find out which one
(if any) is doing the work, rather than assuming the VLM framing wins by
default.

## Leakage safety (important, and where most home-grown CTG pipelines break)

Every stage below — vocab fitting, contrastive pretraining, focal-loss
alpha, fine-tuning — is refit **inside each CV fold**, using only that
fold's training data. This matches the leakage-prevention pattern from
earlier CTU-UHB pipeline work on this project (fold-scoped augmentation,
fold-scoped normalization) and is easy to accidentally violate here
specifically because the "self-supervised" stage looks label-free — it's
label-free, but it still needs to be fold-scoped, or you leak validation
recordings' pixel statistics and caption vocabulary into training.

## Files

- `ctg_vlm/data.py` — WFDB loading, pH-based labeling, windowing, dropout interpolation
- `ctg_vlm/render.py` — signal→image rendering (FHR trace, UC trace, CWT scalogram as R/G/B) + augmentation
- `ctg_vlm/captions.py` — SisPorto-style feature extraction → templated caption text
- `ctg_vlm/tokenizer.py` — tiny domain vocab tokenizer (fold-scoped)
- `ctg_vlm/model.py` — ConvNeXt vision encoder, transformer text encoder, cross-attention fusion classifier, CLIP loss, asymmetric focal loss
- `ctg_vlm/dataset.py` — PyTorch `Dataset` wrapping the above
- `ctg_vlm/train.py` — leakage-safe K-fold: SSL pretrain → supervised fine-tune → OOF eval, bootstrap CI
- `run.py` — CLI entry point

## Running it

You'll need the CTU-UHB database (PhysioNet) locally — same source as the
earlier pipeline work on this project — since this sandbox has no network
access to PhysioNet or a GPU.

```bash
pip install -r requirements.txt
python run.py --data_dir /path/to/ctu-uhb-ctgdb-1.0.0 --n_folds 5
```

This prints per-fold AUC, pooled out-of-fold AUC with a bootstrap 95% CI,
and the uncomplicated-vaginal-delivery subset AUC, formatted directly
against the paper's reported 0.83 / 0.853.

## Suggested experiments once it's running

1. **Ablate the three "free information" sources independently**: (a) random-init vs. ImageNet-pretrained vision backbone, (b) with/without the contrastive captioning stage, (c) FHR-only single-channel image vs. the full 3-channel FHR/UC/scalogram encoding. This tells you which of the three hypotheses above is actually carrying the result.
2. **Sweep the pH threshold** (7.05 / 7.10 / 7.15 / 7.20) — the paper doesn't specify theirs in what you pasted; matching it matters for a fair comparison, and 552 recordings means the choice can move AUC by a few points on its own.
3. **If you get PhysioNet/HuggingFace access in your run environment**, swap `TextEncoder` for a pretrained clinical BERT (interface is a drop-in — see `model.py` docstring) and try adding a second, larger unlabeled CTG-image corpus (even non-CTU-UHB, e.g. other PhysioNet fetal databases rendered the same way) for a closer match to the paper's 2,444h SSL setup.
4. **Try MAE-style masked-patch image reconstruction** as a second self-supervised objective alongside the contrastive one — closer in spirit to the paper's masked-reconstruction pretraining, just in image space instead of raw-signal space.
