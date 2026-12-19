"""LaBraM source-only fine-tuning, rerun with (a) the qk-norm/layer-scale
weight-loading fix (paper/eval_foundation_model_labram.py::load_frozen_labram) applied to the
frozen starting point, and (b) hyperparameters matching the
official repository's own fine-tuning recipe as closely as this project's much smaller, 9-subject
LOSO setting allows (verified against the official repo's own argparse defaults in
`run_class_finetuning.py`, this session):
  - optimizer: AdamW, weight_decay=0.05 (no decay on bias/norm/1-D params, matching the official
    `get_parameter_groups` convention)
  - lr=5e-4, warmup_lr=1e-6, min_lr=1e-6, warmup_epochs=5, epochs=30 (all official defaults)
  - layer-wise learning-rate decay (layer_decay=0.9), matching the official
    `get_num_layer_for_vit`/`LayerDecayValueAssigner` scheme exactly: patch_embed/cls_token/
    position_embedding/temporal_embedding at layer 0, block i at layer i+1, everything else
    (head, norm, fc_norm) at the top layer (full learning rate, no decay)
  - label smoothing 0.1 (PyTorch's native `F.cross_entropy(..., label_smoothing=...)`)
  - batch_size=64 (official default)
This remains a zero-label-legal, source-only regime (same LOSO/val-subject split discipline as
`eval_labram_source_finetune.py`): the held-out target subject is never touched during training or
early stopping. Early stopping against the source-validation subject is an addition this project
makes on top of the official recipe (which trains a fixed 30 epochs with no held-out validation,
since its downstream datasets are orders of magnitude larger) -- justified here because training a
12-layer transformer against ~4000 trials for a fixed 30 epochs without any check risks overfitting
in a way the official recipe's own larger-data setting does not face; 30 epochs remains the budget
ceiling, not the target.

At least 3 seeds per (fold, mode) are run; per-subject accuracy is reported as the across-seed mean.

    python -m paper.eval_labram_source_finetune_v2 --mode full
    python -m paper.eval_labram_source_finetune_v2 --mode last2
"""
import argparse
import csv
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from paper import config
from paper.eval_foundation_model_labram import get_labram_channels, load_bnci_200hz, load_frozen_labram
from paper.utils import classification_metrics

MAX_EPOCHS = 30
WARMUP_EPOCHS = 5
PATIENCE = 6
BATCH_SIZE = 64
BASE_LR = 5e-4
WARMUP_LR = 1e-6
MIN_LR = 1e-6
WEIGHT_DECAY = 0.05
LAYER_DECAY = 0.9
LABEL_SMOOTHING = 0.1
N_LAST_BLOCKS = 2
SEEDS = [42, 0, 123]


def set_trainable(model, mode):
    for p in model.parameters():
        p.requires_grad_(mode == "full")
    if mode == "last2":
        for blk in model.blocks[-N_LAST_BLOCKS:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in model.norm.parameters():
            p.requires_grad_(True)
        if model.fc_norm is not None:
            for p in model.fc_norm.parameters():
                p.requires_grad_(True)


def get_layer_id(name, num_layers=12):
    """Verbatim port of the official repo's get_num_layer_for_vit (optim_factory.py), adapted to
    braindecode's parameter names (position_embedding/temporal_embedding instead of pos_embed/
    time_embed; patch_embed prefix and blocks.N indexing are identical in both)."""
    num_max_layer = num_layers + 2  # matches official: len(values) = num_layers + 2
    if name in ("cls_token", "position_embedding", "temporal_embedding"):
        return 0
    if name.startswith("patch_embed"):
        return 0
    if name.startswith("blocks."):
        return int(name.split(".")[1]) + 1
    return num_max_layer - 1


def build_param_groups(model, head):
    num_layers = len(model.blocks)
    num_max_layer = num_layers + 2
    layer_scales = [LAYER_DECAY ** (num_layers + 1 - i) for i in range(num_max_layer)]

    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        layer_id = get_layer_id(name, num_layers)
        no_decay = p.ndim <= 1 or name.endswith(".bias")
        key = (layer_id, no_decay)
        if key not in groups:
            groups[key] = {"params": [], "lr_scale": layer_scales[layer_id],
                           "weight_decay": 0.0 if no_decay else WEIGHT_DECAY}
        groups[key]["params"].append(p)

    # Head: full learning rate (top layer, scale 1.0), standard weight decay on the weight matrix.
    groups[("head", False)] = {"params": [p for n, p in head.named_parameters() if p.ndim > 1],
                                "lr_scale": 1.0, "weight_decay": WEIGHT_DECAY}
    groups[("head", True)] = {"params": [p for n, p in head.named_parameters() if p.ndim <= 1],
                               "lr_scale": 1.0, "weight_decay": 0.0}
    return [g for g in groups.values() if g["params"]]


def lr_at_epoch(epoch):
    """Linear warmup (WARMUP_LR -> BASE_LR) over WARMUP_EPOCHS, then cosine decay (BASE_LR ->
    MIN_LR) over the remaining epochs -- matches the official repo's own `utils.cosine_scheduler`
    warmup+cosine convention."""
    if epoch < WARMUP_EPOCHS:
        return WARMUP_LR + (BASE_LR - WARMUP_LR) * (epoch / max(1, WARMUP_EPOCHS))
    progress = (epoch - WARMUP_EPOCHS) / max(1, MAX_EPOCHS - WARMUP_EPOCHS)
    return MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1 + math.cos(math.pi * progress))


def forward_cls(model, x):
    return model.forward_features(x, return_all_tokens=False, return_patch_tokens=False)


def train_one_fold(mode, Xtr, ytr, Xval, yval, Xtest, ytest, n_chans, n_times, n_classes, device,
                    channels, seed):
    torch.manual_seed(seed)
    model = load_frozen_labram(n_chans, n_times, device, channels=channels)
    set_trainable(model, mode)

    with torch.no_grad():
        sample_feat = forward_cls(model, torch.from_numpy(Xtr[:1]).to(device))
    head = torch.nn.Linear(sample_feat.shape[1], n_classes).to(device)
    torch.nn.init.trunc_normal_(head.weight, std=0.02)
    torch.nn.init.zeros_(head.bias)

    param_groups = build_param_groups(model, head)
    optimizer = torch.optim.AdamW(param_groups, lr=BASE_LR, weight_decay=WEIGHT_DECAY)

    Xtr_t = torch.from_numpy(Xtr).float()
    ytr_t = torch.from_numpy(ytr).long()
    Xval_t = torch.from_numpy(Xval).float().to(device)
    Xtest_t = torch.from_numpy(Xtest).float().to(device)
    n = len(Xtr_t)

    best_val_acc, best_state, bad_epochs = -1.0, None, 0
    final_epoch = 0
    for epoch in range(MAX_EPOCHS):
        lr = lr_at_epoch(epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_scale"]

        model.train()
        head.train()
        perm = torch.randperm(n)
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            xb = Xtr_t[idx].to(device)
            yb = ytr_t[idx].to(device)
            optimizer.zero_grad()
            feat = forward_cls(model, xb)
            loss = F.cross_entropy(head(feat), yb, label_smoothing=LABEL_SMOOTHING)
            loss.backward()
            optimizer.step()

        model.eval()
        head.eval()
        with torch.no_grad():
            val_feat = forward_cls(model, Xval_t)
            val_pred = head(val_feat).argmax(dim=1).cpu().numpy()
        val_acc = (val_pred == yval).mean()
        final_epoch = epoch + 1
        print(f"    epoch={final_epoch} lr={lr:.2e} val_acc={val_acc:.4f} "
              f"best={max(best_val_acc, val_acc):.4f}", flush=True)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = ({k: v.detach().clone() for k, v in model.state_dict().items()},
                           {k: v.detach().clone() for k, v in head.state_dict().items()})
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    model.load_state_dict(best_state[0])
    head.load_state_dict(best_state[1])
    model.eval()
    head.eval()
    with torch.no_grad():
        test_feat = forward_cls(model, Xtest_t)
        test_pred = head(test_feat).argmax(dim=1).cpu().numpy()
    metrics = classification_metrics(ytest, test_pred)
    return metrics, final_epoch, best_val_acc


def run(mode, subjects=None, device=None, seeds=None):
    config.set_seed(config.SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    subjects = subjects or config.EVAL_SUBJECTS
    seeds = seeds or SEEDS

    used_channels, dropped_channels = get_labram_channels()
    per_subject, label_encoder = load_bnci_200hz(subjects, channels=used_channels)
    n_classes = len(label_encoder.classes_)
    n_chans, n_times = next(iter(per_subject.values()))[0].shape[1:]
    print(f"LaBraM v2 source-only fine-tune (mode={mode}, official recipe): n_chans={n_chans} "
          f"(dropped {dropped_channels}), n_times={n_times}, n_classes={n_classes}, "
          f"seeds={seeds}", flush=True)

    seed_tag = "-".join(str(s) for s in seeds)
    out_path = os.path.join(config.RESULTS_DIR, f"a3_labram_finetune_v2_{mode}_seeds{seed_tag}.csv")
    done = set()
    fold_results = []
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["held_out_subject"]), int(row["seed"])))
                fold_results.append(row)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    write_header = not os.path.exists(out_path)
    f_out = open(out_path, "a", newline="")
    writer = csv.DictWriter(f_out, fieldnames=["held_out_subject", "seed", "accuracy", "kappa",
                                                "n_epochs", "best_val_acc"])
    if write_header:
        writer.writeheader()
        f_out.flush()

    for held_out in subjects:
        source_subjects = [s for s in subjects if s != held_out]
        val_subject = max(source_subjects)
        train_subjects = [s for s in source_subjects if s != val_subject]
        Xtr = np.concatenate([per_subject[s][0] for s in train_subjects], axis=0)
        ytr = np.concatenate([per_subject[s][1] for s in train_subjects], axis=0)
        Xval, yval = per_subject[val_subject]
        Xtest, ytest = per_subject[held_out]

        for seed in seeds:
            if (held_out, seed) in done:
                continue
            metrics, n_epochs, best_val_acc = train_one_fold(
                mode, Xtr, ytr, Xval, yval, Xtest, ytest, n_chans, n_times, n_classes, device,
                used_channels, seed)
            row = {"held_out_subject": held_out, "seed": seed, "accuracy": metrics["accuracy"],
                   "kappa": metrics["kappa"], "n_epochs": n_epochs, "best_val_acc": best_val_acc}
            fold_results.append(row)
            writer.writerow(row)
            f_out.flush()
            print(f"[v2-finetune-{mode}] held_out={held_out} seed={seed} "
                  f"acc={metrics['accuracy']:.4f} kappa={metrics['kappa']:.4f} "
                  f"epochs={n_epochs} val_acc={best_val_acc:.4f}", flush=True)

    f_out.close()

    # Per-subject mean across seeds, then across-subject mean +/- std (matches this project's
    # established multi-seed aggregation convention).
    by_subject = {}
    for r in fold_results:
        s = int(r["held_out_subject"])
        by_subject.setdefault(s, []).append(float(r["accuracy"]))
    subj_means = np.array([np.mean(v) for v in by_subject.values()])
    print(f"\n=== LaBraM v2 source-only fine-tune ({mode}): {subj_means.mean()*100:.2f}% +/- "
          f"{subj_means.std()*100:.2f}% (n_subjects={len(subj_means)}, seeds/subject="
          f"{len(seeds)}) ===", flush=True)
    return subj_means.mean(), subj_means.std()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "last2"], default="full")
    parser.add_argument("--subjects", type=int, nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None,
                         help="Override MAX_EPOCHS (default 30, the official budget).")
    parser.add_argument("--patience", type=int, default=None,
                         help="Override PATIENCE (default 6).")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.max_epochs is not None:
        MAX_EPOCHS = args.max_epochs
    if args.patience is not None:
        PATIENCE = args.patience
    run(args.mode, subjects=args.subjects, seeds=args.seeds)
