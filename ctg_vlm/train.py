"""
End-to-end training/eval, matching the paper's evaluation protocol
(stratified K-fold on CTU-UHB, report full-test-set AUC and the
uncomplicated-vaginal-deliveries subset AUC) while keeping every stage
fold-safe:

  Per fold:
    1. Build caption tokenizer vocab from TRAIN fold captions only.
    2. Stage 1 (self-supervised): CLIP-style image<->caption contrastive
       pretraining on TRAIN fold only (no labels touched at all — this is
       the in-domain substitute for the paper's separate 2,444h unlabeled
       corpus; because it's derived and fit per-fold, it cannot leak test
       information even though we don't have a truly held-out unlabeled set).
    3. Stage 2 (supervised): fine-tune the fusion classifier with
       per-fold data-driven asymmetric focal loss (alpha from train fold
       positive rate — same recipe used in the earlier CTU-UHB pipeline
       work on this project) on TRAIN fold.
    4. Evaluate on the held-out fold: overall AUC, AUC on the
       "uncomplicated vaginal delivery" subset (meta field-dependent —
       see `is_uncomplicated_vaginal`), bootstrap 95% CI.

  Aggregate across folds (pooled OOF predictions) for the headline numbers,
  matching how the paper reports a single AUC on "the test set" rather than
  a mean-of-folds average (mean-of-folds is also reported for transparency).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .data import CtgRecord
from .dataset import CtgVlmDataset
from .model import CtgVLM, asymmetric_focal_loss, clip_contrastive_loss
from .tokenizer import SimpleTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROMPT_BANK = ["Reassuring fetal status with normal variability and no decelerations.",
               "Non-reassuring pattern with reduced variability and recurrent decelerations."]


def is_uncomplicated_vaginal(rec: CtgRecord) -> bool:
    """Adjust field names to match your CTU-UHB header parse (data.py meta dict).
    CTU-UHB headers typically expose 'Deliv.' (1=vaginal) among other fields."""
    deliv = rec.meta.get("Deliv.")
    return deliv is not None and float(deliv) == 1.0


def pretrain_ssl(model: CtgVLM, loader: DataLoader, epochs: int, lr: float = 1e-4):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))
    model.train()
    for _ in range(epochs):
        for batch in loader:
            images = batch["image"].to(DEVICE)
            captions = batch["caption_ids"].to(DEVICE)
            logits_per_image, _, _ = model.contrastive_forward(images, captions)
            loss = clip_contrastive_loss(logits_per_image)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model


def finetune_supervised(model: CtgVLM, loader: DataLoader, tokenizer: SimpleTokenizer,
                         epochs: int, alpha: float, lr: float = 3e-5):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))
    prompt_tokens = tokenizer.encode_batch(PROMPT_BANK).to(DEVICE)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            images = batch["image"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            logits = model.classify(images, prompt_tokens)
            loss = asymmetric_focal_loss(logits, labels, alpha=alpha)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model


@torch.no_grad()
def predict(model: CtgVLM, loader: DataLoader, tokenizer: SimpleTokenizer) -> dict[str, float]:
    prompt_tokens = tokenizer.encode_batch(PROMPT_BANK).to(DEVICE)
    model.eval()
    preds = {}
    for batch in loader:
        images = batch["image"].to(DEVICE)
        logits = model.classify(images, prompt_tokens)
        probs = torch.sigmoid(logits).cpu().numpy()
        for rid, p in zip(batch["record_id"], probs):
            preds[rid] = float(p)
    return preds


def bootstrap_auc_ci(y_true, y_score, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], y_score[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def run_kfold(records: list[CtgRecord], n_folds: int = 5, ssl_epochs: int = 30,
              ft_epochs: int = 15, batch_size: int = 16, seed: int = 42):
    labels = np.array([r.label for r in records])
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    oof_pred = {}
    fold_aucs = []

    for fold_i, (train_idx, val_idx) in enumerate(skf.split(records, labels)):
        train_recs = [records[i] for i in train_idx]
        val_recs = [records[i] for i in val_idx]

        tokenizer = SimpleTokenizer()
        # Fit vocab on train fold captions ONLY (regenerate captions here, cheap).
        from .captions import caption_for_window
        train_captions = [caption_for_window(r.fhr, r.uc) for r in train_recs]
        tokenizer.fit(train_captions + PROMPT_BANK)

        train_ds = CtgVlmDataset(train_recs, tokenizer, train=True, seed=seed + fold_i)
        val_ds = CtgVlmDataset(val_recs, tokenizer, train=False, seed=seed + fold_i)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = CtgVLM(vocab_size=tokenizer.vocab_size).to(DEVICE)
        model = pretrain_ssl(model, train_loader, epochs=ssl_epochs)

        pos_rate = float(np.mean([r.label for r in train_recs]))
        alpha = 1.0 - pos_rate
        model = finetune_supervised(model, train_loader, tokenizer, epochs=ft_epochs, alpha=alpha)

        fold_preds = predict(model, val_loader, tokenizer)
        oof_pred.update(fold_preds)

        y_val = [r.label for r in val_recs]
        p_val = [fold_preds[r.record_id] for r in val_recs]
        fold_auc = roc_auc_score(y_val, p_val)
        fold_aucs.append(fold_auc)
        print(f"[fold {fold_i}] n_train={len(train_recs)} n_val={len(val_recs)} "
              f"pos_rate={pos_rate:.3f} AUC={fold_auc:.3f}")

    all_y = [r.label for r in records]
    all_p = [oof_pred[r.record_id] for r in records]
    overall_auc = roc_auc_score(all_y, all_p)
    ci_lo, ci_hi = bootstrap_auc_ci(all_y, all_p)

    uv_records = [r for r in records if is_uncomplicated_vaginal(r)]
    uv_y = [r.label for r in uv_records]
    uv_p = [oof_pred[r.record_id] for r in uv_records]
    uv_auc = roc_auc_score(uv_y, uv_p) if len(set(uv_y)) > 1 else float("nan")

    print("\n=== Pooled out-of-fold results ===")
    print(f"Full test set AUC: {overall_auc:.3f}  (95% CI {ci_lo:.3f}-{ci_hi:.3f})  "
          f"[paper: 0.83]")
    print(f"Mean-of-folds AUC: {np.mean(fold_aucs):.3f} +/- {np.std(fold_aucs):.3f}")
    print(f"Uncomplicated vaginal delivery AUC: {uv_auc:.3f}  [paper: 0.853]  "
          f"(n={len(uv_records)})")

    return dict(overall_auc=overall_auc, ci=(ci_lo, ci_hi), uv_auc=uv_auc,
                fold_aucs=fold_aucs, oof_pred=oof_pred)
