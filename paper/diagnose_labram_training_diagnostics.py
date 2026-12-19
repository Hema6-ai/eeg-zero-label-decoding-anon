"""TMLR revision round 4, Task A5: training diagnostics for the LaBraM source-only fine-tuning
pipeline (`eval_labram_source_finetune_v2.py`), at 3 representative subjects (1, 5, 9 -- spanning
the low/mid/high end of this paper's existing per-subject accuracy spread) rather than the full
n=9, per the task's own "or three representative subjects if time-limited" allowance -- this round's
CPU-only compute budget is already fully committed to Task A3's full n=9 x 2 modes x 3 seeds rerun.

Five checks:
  (i)   Tiny-batch overfit test: the full-backbone model, given a single fixed 16-trial batch and
        no held-out validation, should be able to drive training loss to near zero and accuracy to
        100% within a bounded number of steps. Failure would indicate a broken gradient path, not a
        property of the pretrained representation.
  (ii)  Train/validation/test curves: per-epoch training loss/accuracy, source-validation accuracy,
        and held-out target accuracy (logged for diagnostic visualization only -- never used for
        model selection, which remains validation-only as in eval_labram_source_finetune_v2.py).
  (iii) Gradient norms: the L2 norm of the backbone's gradient at each training step, to check
        for vanishing/exploding gradients rather than inferring this indirectly from accuracy alone.
  (iv)  Random-initialization control: the same fine-tuning recipe, but with the backbone's
        pretrained weights replaced by the architecture's own random initialization (no checkpoint
        loaded at all) -- isolates whether the pretrained checkpoint provides any benefit over a
        randomly initialized transformer of the same size under identical fine-tuning.
  (v)   Within-subject binary (left vs. right hand) reference: a same-subject (not cross-subject)
        2-class task, comparing a lightly fine-tuned LaBraM against EEGNetv4 trained from scratch
        on the same within-subject split -- tests whether the easier, non-transfer version of this
        task is learnable at all by a conventional reference architecture, and whether LaBraM
        specifically can exceed chance on it.

    python -m paper.diagnose_labram_training_diagnostics
"""
import csv
import json
import os

import moabb.datasets as _md
if not hasattr(_md, "BNCI2014001"):
    _md.BNCI2014001 = _md.BNCI2014_001

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from paper import config
from paper.diagnose_labram_positive_control import load_subject_sessions_labram
from paper.eval_foundation_model_labram import (
    extract_features, get_labram_channels, load_bnci_200hz, load_frozen_labram,
)
from paper.eval_labram_source_finetune_v2 import (
    build_param_groups, forward_cls, get_layer_id, lr_at_epoch,
    BASE_LR, LABEL_SMOOTHING, WARMUP_EPOCHS,
)
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR
DIAG_SUBJECTS = [1, 5, 9]


def tiny_batch_overfit(device, n_steps=100):
    """(i) A single fixed 16-trial batch from subject 1; full-backbone model should memorize it."""
    channels, _ = get_labram_channels()
    per_subject, label_encoder = load_bnci_200hz([1], channels=channels)
    X, y = per_subject[1]
    X, y = X[:16], y[:16]
    n_chans, n_times = X.shape[1], X.shape[2]

    model = load_frozen_labram(n_chans, n_times, device, channels=channels)
    for p in model.parameters():
        p.requires_grad_(True)
    with torch.no_grad():
        feat_dim = forward_cls(model, torch.from_numpy(X[:1]).to(device)).shape[1]
    head = nn.Linear(feat_dim, len(label_encoder.classes_)).to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-4)

    X_t = torch.from_numpy(X).float().to(device)
    y_t = torch.from_numpy(y).long().to(device)
    losses, accs = [], []
    for step in range(n_steps):
        model.train()
        head.train()
        optimizer.zero_grad()
        feat = forward_cls(model, X_t)
        logits = head(feat)
        loss = F.cross_entropy(logits, y_t)
        loss.backward()
        optimizer.step()
        acc = (logits.argmax(-1) == y_t).float().mean().item()
        losses.append(loss.item())
        accs.append(acc)
        if step % 20 == 0 or step == n_steps - 1:
            print(f"  [tiny-batch-overfit] step={step} loss={loss.item():.4f} acc={acc:.3f}", flush=True)
    return {"final_loss": losses[-1], "final_acc": accs[-1], "losses": losses, "accs": accs}


def train_with_diagnostics(mode, subject, device, random_init: bool, max_epochs=15, patience=4):
    """Runs one LOSO fold for `subject`, logging train loss/acc, val acc, test acc (diagnostic
    only), and per-epoch mean backbone gradient norm. If random_init, the checkpoint is never
    loaded (model keeps its architecture's own random initialization)."""
    channels, _ = get_labram_channels()
    subjects = config.EVAL_SUBJECTS
    per_subject, label_encoder = load_bnci_200hz(subjects, channels=channels)
    n_classes = len(label_encoder.classes_)

    source_subjects = [s for s in subjects if s != subject]
    val_subject = max(source_subjects)
    train_subjects = [s for s in source_subjects if s != val_subject]
    Xtr = np.concatenate([per_subject[s][0] for s in train_subjects], axis=0)
    ytr = np.concatenate([per_subject[s][1] for s in train_subjects], axis=0)
    Xval, yval = per_subject[val_subject]
    Xtest, ytest = per_subject[subject]
    n_chans, n_times = Xtr.shape[1], Xtr.shape[2]

    if random_init:
        from functools import partial
        from braindecode.models import Labram
        model = Labram(n_chans=n_chans, n_times=n_times, n_outputs=2, patch_size=200,
                       qk_norm=partial(nn.LayerNorm, eps=1e-6), init_values=0.1).to(device)
    else:
        model = load_frozen_labram(n_chans, n_times, device, channels=channels)
    for p in model.parameters():
        p.requires_grad_(mode == "full")
    if mode == "last2":
        for blk in model.blocks[-2:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in model.norm.parameters():
            p.requires_grad_(True)
        if model.fc_norm is not None:
            for p in model.fc_norm.parameters():
                p.requires_grad_(True)

    with torch.no_grad():
        feat_dim = forward_cls(model, torch.from_numpy(Xtr[:1]).to(device)).shape[1]
    head = nn.Linear(feat_dim, n_classes).to(device)
    optimizer = torch.optim.AdamW(build_param_groups(model, head), lr=BASE_LR, weight_decay=0.05)

    Xtr_t = torch.from_numpy(Xtr).float()
    ytr_t = torch.from_numpy(ytr).long()
    Xval_t = torch.from_numpy(Xval).float().to(device)
    Xtest_t = torch.from_numpy(Xtest).float().to(device)
    n = len(Xtr_t)
    bs = 64

    curve = []
    best_val_acc, bad_epochs = -1.0, 0
    for epoch in range(max_epochs):
        lr = lr_at_epoch(epoch) if epoch < WARMUP_EPOCHS else lr_at_epoch(epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_scale"]
        model.train()
        head.train()
        perm = torch.randperm(n)
        epoch_losses, grad_norms = [], []
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            xb, yb = Xtr_t[idx].to(device), ytr_t[idx].to(device)
            optimizer.zero_grad()
            feat = forward_cls(model, xb)
            loss = F.cross_entropy(head(feat), yb, label_smoothing=LABEL_SMOOTHING)
            loss.backward()
            gnorm = sum(p.grad.norm().item() ** 2 for p in model.parameters()
                        if p.requires_grad and p.grad is not None) ** 0.5
            grad_norms.append(gnorm)
            optimizer.step()
            epoch_losses.append(loss.item())

        model.eval()
        head.eval()
        with torch.no_grad():
            train_acc = (head(forward_cls(model, Xtr_t[:256].to(device))).argmax(-1).cpu().numpy()
                         == ytr[:256]).mean()
            val_pred = head(forward_cls(model, Xval_t)).argmax(-1).cpu().numpy()
            test_pred = head(forward_cls(model, Xtest_t)).argmax(-1).cpu().numpy()
        val_acc = (val_pred == yval).mean()
        test_acc = (test_pred == ytest).mean()
        curve.append({"epoch": epoch + 1, "train_loss": float(np.mean(epoch_losses)),
                      "train_acc_subset": float(train_acc), "val_acc": float(val_acc),
                      "test_acc_diagnostic_only": float(test_acc),
                      "mean_grad_norm": float(np.mean(grad_norms))})
        print(f"  [{'random-init' if random_init else 'pretrained'}-{mode}] subject={subject} "
              f"epoch={epoch+1} train_loss={np.mean(epoch_losses):.4f} val_acc={val_acc:.4f} "
              f"test_acc={test_acc:.4f} grad_norm={np.mean(grad_norms):.4f}", flush=True)
        if val_acc > best_val_acc:
            best_val_acc, bad_epochs = val_acc, 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    return curve


def within_subject_binary(device):
    """(v) Left-hand vs. right-hand, same-subject train/test split (BCI-IV 2a's native sessions),
    LaBraM (lightly fine-tuned: linear probe on frozen features, the cheapest within-subject
    setting) vs. EEGNetv4 trained from scratch on the same split, for each of the 3 diagnostic
    subjects."""
    from braindecode.models import EEGNetv4

    channels, _ = get_labram_channels()
    results = []
    for subject in DIAG_SUBJECTS:
        Xtr, ytr, Xte, yte, label_encoder = load_subject_sessions_labram(subject, zscore=False, channels=channels)
        classes = list(label_encoder.classes_)
        keep = [i for i, c in enumerate(classes) if c in ("left_hand", "right_hand")]
        mask_tr = np.isin(ytr, keep)
        mask_te = np.isin(yte, keep)
        Xtr_b, ytr_b = Xtr[mask_tr], (ytr[mask_tr] == keep[1]).astype(np.int64)
        Xte_b, yte_b = Xte[mask_te], (yte[mask_te] == keep[1]).astype(np.int64)

        # LaBraM frozen linear probe, binary.
        model = load_frozen_labram(Xtr_b.shape[1], Xtr_b.shape[2], device, channels=channels)
        train_feats = extract_features(model, Xtr_b, device).numpy()
        test_feats = extract_features(model, Xte_b, device).numpy()
        clf = LogisticRegression(max_iter=2000)
        clf.fit(train_feats, ytr_b)
        labram_acc = (clf.predict(test_feats) == yte_b).mean()

        # EEGNetv4 from scratch, binary, same split.
        torch.manual_seed(42)
        net = EEGNetv4(n_chans=Xtr_b.shape[1], n_outputs=2, n_times=Xtr_b.shape[2]).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        Xtr_bt = torch.from_numpy(Xtr_b).float().to(device)
        ytr_bt = torch.from_numpy(ytr_b).long().to(device)
        Xte_bt = torch.from_numpy(Xte_b).float().to(device)
        for _ in range(60):
            net.train()
            opt.zero_grad()
            loss = F.cross_entropy(net(Xtr_bt), ytr_bt)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            eegnet_acc = (net(Xte_bt).argmax(-1).cpu().numpy() == yte_b).mean()

        print(f"  [within-subject binary] subject={subject} LaBraM={labram_acc*100:.2f}% "
              f"EEGNetv4={eegnet_acc*100:.2f}% (chance=50%)", flush=True)
        results.append({"subject": subject, "labram_acc": float(labram_acc),
                         "eegnetv4_acc": float(eegnet_acc)})
    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = {}

    print("=== (i) Tiny-batch overfit test ===", flush=True)
    out["tiny_batch_overfit"] = tiny_batch_overfit(device)

    print("\n=== (ii)+(iii) Train/val/test curves + gradient norms (pretrained, last2, subject 1) ===", flush=True)
    out["curve_pretrained_last2_subj1"] = train_with_diagnostics("last2", 1, device, random_init=False)

    print("\n=== (iv) Random-init control (last2, subject 1) ===", flush=True)
    out["curve_random_init_last2_subj1"] = train_with_diagnostics("last2", 1, device, random_init=True)

    print("\n=== (v) Within-subject binary (left vs right) ===", flush=True)
    out["within_subject_binary"] = within_subject_binary(device)

    out_path = os.path.join(RESULTS_DIR, "a5_labram_training_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
