"""Reviewer BqRQ, Round 9, Task C3: the matched-protocol SPDNet anomaly.

Task as given (verbatim): "SPDNet anomaly (matched-protocol SPDNet 2.22pp below the
9-subject-pretrained SPDNet at n=109): report matched SPDNet's train, validation and test
accuracy per fold, loss curves, gradient norms, and effects of epochs, learning rate, batch size
and early-stopping patience. Run a source-pool-size curve for matched SPDNet and EEGNetv4 (source
subjects in {8, 16, 32, 64, all}, PhysioNet, 3 seeds, same targets). State the cause if found. If
not found, say it was not identified and scope the 'geometric DL does not beat classical' claim to
the recipes tested."

The "2.22pp below" figure is tmlr_2026.tex's existing Table 13 row ("vs. original-protocol
SPDNet", $-2.22$pp, $p=0.0010$, PhysioNet-full n=109) -- the gap between matched-protocol SPDNet
(trained source-only, LOSO, like every other deep baseline in this paper) and the ORIGINAL,
population-swapped-protocol SPDNet (paper/train_spdnet.py, pretrained across a disjoint subject
population before a per-subject linear head, from an earlier round). This script addresses this
task's two parts:

PART A -- per-fold diagnostics (train/val/test accuracy, loss curves, gradient norms, effects of
epochs/lr/batch_size/patience) for the TUNED matched-protocol SPDNet configuration
(dims=(22,22), lr=1e-3, from paper/tune_spdnet_matched_protocol.py, already used throughout
Section 13.3). Effects of lr/epoch_cap/batch_size are read directly from
paper/eval_c1_equal_budget_tuning.py's own search-trial CSVs for arch="spdnet_matched"
(c1_search_trials_spdnet_matched_{dataset}.csv) -- run that search first; this script does not
duplicate it. Loss curves and gradient norms are NOT captured by C1's search (which only records
the winning validation accuracy per trial), so this script adds one small, SEPARATE instrumented
run: 3 representative PhysioNet-full held-out-subject folds (the SAME 3 folds
tab:diagnostics already reports for ShallowFBCSPNet/ATCNet, for direct comparability), using the
already-tuned configuration, logging per-epoch train loss and mean gradient norm. A dedicated
early-stopping-patience sweep (patience in {5, 10, 20, 40}; not part of C1's search space) is run
on the SAME 3 folds, holding every other hyperparameter at its tuned value.

PART B -- source-pool-size curve: matched SPDNet and EEGNetv4, source pool size in
{8, 16, 32, 64, all (104)} subjects, PhysioNet, 3 seeds, "same targets" held constant across every
pool size. DISCLOSED DESIGN CHOICE: rather than a full nested LOSO at every pool size (which would
multiply this curve's cost by however many distinct held-out subjects are scored), a single FIXED
set of N_TARGETS=5 held-out target subjects (deterministic seed=42 sample from
config.PRETRAIN_SUBJECTS, excluded from every source pool at every scale) is evaluated as one
pooled test set per (architecture, pool_size, seed) cell -- "same targets," literally, exactly as
the task specifies, at a disclosed, reduced target-set size (5, not the full remaining
population) to keep the 5-pool-size x 2-architecture x 3-seed = 30-cell grid tractable. The "all"
pool size uses every PhysioNet subject not in the 5 fixed targets (104 subjects).

    python -m paper.eval_c3_spdnet_diagnostics --part diagnostics
    python -m paper.eval_c3_spdnet_diagnostics --part poolcurve
"""
import argparse
import csv
import importlib
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from pyriemann.estimation import Covariances
from sklearn.metrics import cohen_kappa_score

import moabb.datasets as _moabb_datasets
if not hasattr(_moabb_datasets, "BNCI2014001"):
    _moabb_datasets.BNCI2014001 = _moabb_datasets.BNCI2014_001

from paper import config
from paper.models.spdnet import SPDNetModel
from paper.run_dl_loso_sweep import load_window_subjects, set_all_seeds, build_model as build_dl_model

RESULTS_DIR = config.RESULTS_DIR
TUNED_DIMS = (22, 22)
TUNED_LR = 1e-3
COV_ESTIMATOR = "lwf"
DEFAULT_WINDOW = (0.0, 3.0)
DIAGNOSTIC_FOLDS = [4, 5, 12]  # same 3 PhysioNet subjects as tab:diagnostics, for comparability
PATIENCE_GRID = [5, 10, 20, 40]
DEFAULT_PATIENCE = 20
N_TARGETS = 5
TARGET_SEED = 42
POOL_SIZES = [8, 16, 32, 64, "all"]
POOLCURVE_SEEDS = [42, 0, 123]


def covariances_for(per_subject):
    out = {}
    for s, (X, y) in per_subject.items():
        covs = Covariances(estimator=COV_ESTIMATOR).fit_transform(X.astype(np.float64)).astype(np.float32)
        out[s] = (covs, y)
    return out


def fixed_targets():
    rng = random.Random(TARGET_SEED)
    return sorted(rng.sample(list(config.PRETRAIN_SUBJECTS), N_TARGETS))


def train_fold_instrumented(Xtr, ytr, Xval, yval, Xtest, ytest, seed, n_classes, device,
                             patience=DEFAULT_PATIENCE, max_epochs=150):
    set_all_seeds(seed)
    model = SPDNetModel(dims=TUNED_DIMS, n_classes=n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TUNED_LR, weight_decay=config.SPDNET_WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss()

    Xtr_t = torch.from_numpy(Xtr).float()
    ytr_t = torch.from_numpy(ytr).long()
    Xval_t = torch.from_numpy(Xval).float().to(device)
    Xtest_t = torch.from_numpy(Xtest).float().to(device)

    n = Xtr_t.shape[0]
    batch_size = config.SPDNET_BATCH_SIZE
    best_val_acc, best_state, bad_epochs = -1.0, None, 0
    train_losses, grad_norms, val_accs = [], [], []
    epoch = 0
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        epoch_loss, epoch_grad_norm, n_batches = 0.0, 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = Xtr_t[idx].to(device)
            yb = ytr_t[idx].to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            total_norm = sum(float(p.grad.norm()) ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
            epoch_grad_norm += total_norm
            n_batches += 1
            opt.step()
            epoch_loss += float(loss.item()) * len(idx)
        train_losses.append(epoch_loss / n)
        grad_norms.append(epoch_grad_norm / max(n_batches, 1))

        model.eval()
        with torch.no_grad():
            val_pred = model(Xval_t).argmax(dim=1).cpu().numpy()
        val_acc = (val_pred == yval).mean()
        val_accs.append(float(val_acc))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_pred_list = []
        for start in range(0, n, batch_size):
            train_pred_list.append(model(Xtr_t[start:start + batch_size].to(device)).argmax(dim=1).cpu().numpy())
        train_pred = np.concatenate(train_pred_list)
        test_pred = model(Xtest_t).argmax(dim=1).cpu().numpy()
    train_acc = (train_pred == ytr).mean()
    test_acc = (test_pred == ytest).mean()
    kappa = cohen_kappa_score(ytest, test_pred)
    return {
        "train_accuracy": float(train_acc), "val_accuracy": float(best_val_acc),
        "test_accuracy": float(test_acc), "kappa": float(kappa), "n_epochs": epoch + 1,
        "train_losses": train_losses, "grad_norms": grad_norms, "val_accs": val_accs,
    }


def _load_physionet_covs(subjects, ea="ea"):
    config.TMIN, config.TMAX = DEFAULT_WINDOW
    import paper.data as data_mod
    importlib.reload(data_mod)
    per_subject, label_encoder, _ = data_mod.load_physionet_zeroshot(subjects, align=ea)
    n_times_per_subject = {s: X.shape[-1] for s, (X, y) in per_subject.items()}
    min_n, max_n = min(n_times_per_subject.values()), max(n_times_per_subject.values())
    if max_n - min_n > 1:
        raise RuntimeError(f"Unexpected trial-length mismatch: {n_times_per_subject}")
    if min_n != max_n:
        per_subject = {s: (X[..., :min_n], y) for s, (X, y) in per_subject.items()}
    return covariances_for(per_subject), label_encoder


def run_diagnostics(device):
    subjects = sorted(config.PRETRAIN_SUBJECTS)
    per_subject, label_encoder = _load_physionet_covs(subjects)
    n_classes = len(label_encoder.classes_)
    available = [s for s in subjects if s in per_subject]

    diag_rows = []
    curve_rows = []
    for held_out in DIAGNOSTIC_FOLDS:
        if held_out not in available:
            print(f"[diagnostics] subject {held_out} not available, skipping", flush=True)
            continue
        source_subjects = [s for s in available if s != held_out]
        val_subject = max(source_subjects)
        train_subjects = [s for s in source_subjects if s != val_subject]
        Xtr = np.concatenate([per_subject[s][0] for s in train_subjects], axis=0)
        ytr = np.concatenate([per_subject[s][1] for s in train_subjects], axis=0)
        Xval, yval = per_subject[val_subject]
        Xtest, ytest = per_subject[held_out]

        t0 = time.time()
        result = train_fold_instrumented(Xtr, ytr, Xval, yval, Xtest, ytest, seed=42, n_classes=n_classes,
                                          device=device)
        elapsed = time.time() - t0
        print(f"[diagnostics] held_out={held_out} train_acc={result['train_accuracy']*100:.2f}% "
              f"val_acc={result['val_accuracy']*100:.2f}% test_acc={result['test_accuracy']*100:.2f}% "
              f"epochs={result['n_epochs']} final_grad_norm={result['grad_norms'][-1]:.4f} "
              f"({elapsed:.1f}s)", flush=True)
        diag_rows.append({
            "held_out_subject": held_out, "train_accuracy": result["train_accuracy"],
            "val_accuracy": result["val_accuracy"], "test_accuracy": result["test_accuracy"],
            "kappa": result["kappa"], "n_epochs": result["n_epochs"],
            "final_train_loss": result["train_losses"][-1], "final_grad_norm": result["grad_norms"][-1],
            "train_loss_curve": ";".join(f"{x:.4f}" for x in result["train_losses"]),
            "grad_norm_curve": ";".join(f"{x:.4f}" for x in result["grad_norms"]),
            "val_acc_curve": ";".join(f"{x:.4f}" for x in result["val_accs"]),
        })

        for patience in PATIENCE_GRID:
            t0 = time.time()
            r = train_fold_instrumented(Xtr, ytr, Xval, yval, Xtest, ytest, seed=42, n_classes=n_classes,
                                         device=device, patience=patience)
            elapsed = time.time() - t0
            print(f"[patience sweep] held_out={held_out} patience={patience} "
                  f"test_acc={r['test_accuracy']*100:.2f}% epochs={r['n_epochs']} ({elapsed:.1f}s)",
                  flush=True)
            curve_rows.append({
                "held_out_subject": held_out, "patience": patience,
                "test_accuracy": r["test_accuracy"], "val_accuracy": r["val_accuracy"],
                "n_epochs": r["n_epochs"],
            })

    os.makedirs(RESULTS_DIR, exist_ok=True)
    diag_path = os.path.join(RESULTS_DIR, "c3_spdnet_perfold_diagnostics.csv")
    with open(diag_path, "w", newline="") as f:
        if diag_rows:
            writer = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
            writer.writeheader()
            writer.writerows(diag_rows)
    print(f"Wrote {len(diag_rows)} rows to {diag_path}", flush=True)

    patience_path = os.path.join(RESULTS_DIR, "c3_spdnet_patience_sweep.csv")
    with open(patience_path, "w", newline="") as f:
        if curve_rows:
            writer = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
            writer.writeheader()
            writer.writerows(curve_rows)
    print(f"Wrote {len(curve_rows)} rows to {patience_path}", flush=True)


def _poolcurve_csv_path():
    return os.path.join(RESULTS_DIR, "c3_source_pool_curve.csv")


def _load_poolcurve_done():
    path = _poolcurve_csv_path()
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {(r["arch"], r["pool_size"], int(r["seed"])) for r in csv.DictReader(f)}


def _append_poolcurve_row(row):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = _poolcurve_csv_path()
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_poolcurve(device):
    targets = fixed_targets()
    print(f"[poolcurve] fixed targets (held out at every pool size): {targets}", flush=True)
    remaining = [s for s in config.PRETRAIN_SUBJECTS if s not in targets]

    done = _load_poolcurve_done()
    per_subject, label_encoder = _load_physionet_covs(sorted(config.PRETRAIN_SUBJECTS))
    n_classes = len(label_encoder.classes_)

    config.TMIN, config.TMAX = DEFAULT_WINDOW
    import paper.data as data_mod
    importlib.reload(data_mod)
    per_subject_raw, _, _ = data_mod.load_physionet_zeroshot(sorted(config.PRETRAIN_SUBJECTS), align="ea")

    Xtest_spd = np.concatenate([per_subject[s][0] for s in targets if s in per_subject], axis=0)
    ytest_spd = np.concatenate([per_subject[s][1] for s in targets if s in per_subject], axis=0)
    Xtest_raw = np.concatenate([per_subject_raw[s][0] for s in targets if s in per_subject_raw], axis=0)
    ytest_raw = np.concatenate([per_subject_raw[s][1] for s in targets if s in per_subject_raw], axis=0)

    for pool_size in POOL_SIZES:
        n_pool = len(remaining) if pool_size == "all" else pool_size
        for seed in POOLCURVE_SEEDS:
            rng = random.Random(seed)
            pool_subjects = sorted(rng.sample(remaining, min(n_pool, len(remaining))))
            val_subject = pool_subjects[-1]
            train_subjects = pool_subjects[:-1]

            for arch in ["spdnet_matched", "eegnetv4"]:
                key = (arch, str(pool_size), seed)
                if key in done:
                    continue
                if arch == "spdnet_matched":
                    Xtr = np.concatenate([per_subject[s][0] for s in train_subjects], axis=0)
                    ytr = np.concatenate([per_subject[s][1] for s in train_subjects], axis=0)
                    Xval, yval = per_subject[val_subject]
                    Xtest, ytest = Xtest_spd, ytest_spd
                    t0 = time.time()
                    result = train_fold_instrumented(Xtr, ytr, Xval, yval, Xtest, ytest, seed, n_classes, device)
                    elapsed = time.time() - t0
                else:
                    Xtr = np.concatenate([per_subject_raw[s][0] for s in train_subjects], axis=0)
                    ytr = np.concatenate([per_subject_raw[s][1] for s in train_subjects], axis=0)
                    Xval, yval = per_subject_raw[val_subject]
                    Xtest, ytest = Xtest_raw, ytest_raw
                    set_all_seeds(seed)
                    model = build_dl_model("eegnetv4", Xtr.shape[1], Xtr.shape[2], n_classes).to(device)
                    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
                    crit = nn.CrossEntropyLoss()
                    Xtr_t, ytr_t = torch.from_numpy(Xtr).float(), torch.from_numpy(ytr).long()
                    Xval_t = torch.from_numpy(Xval).float().to(device)
                    Xtest_t = torch.from_numpy(Xtest).float().to(device)
                    n = Xtr_t.shape[0]
                    best_val_acc, best_state, bad_epochs = -1.0, None, 0
                    t0 = time.time()
                    ep = 0
                    for ep in range(150):
                        model.train()
                        perm = torch.randperm(n)
                        for start in range(0, n, 64):
                            idx = perm[start:start + 64]
                            opt.zero_grad()
                            loss = crit(model(Xtr_t[idx].to(device)), ytr_t[idx].to(device))
                            loss.backward()
                            opt.step()
                        model.eval()
                        with torch.no_grad():
                            val_pred = model(Xval_t).argmax(dim=1).cpu().numpy()
                        val_acc = (val_pred == yval).mean()
                        if val_acc > best_val_acc:
                            best_val_acc, bad_epochs = val_acc, 0
                            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        else:
                            bad_epochs += 1
                            if bad_epochs >= 20:
                                break
                    model.load_state_dict(best_state)
                    model.eval()
                    with torch.no_grad():
                        test_pred = model(Xtest_t).argmax(dim=1).cpu().numpy()
                    elapsed = time.time() - t0
                    result = {"test_accuracy": float((test_pred == ytest).mean()),
                               "kappa": float(cohen_kappa_score(ytest, test_pred)), "n_epochs": ep + 1}

                print(f"[poolcurve] arch={arch} pool_size={pool_size} seed={seed} "
                      f"test_acc={result['test_accuracy']*100:.2f}% ({elapsed:.1f}s)", flush=True)
                _append_poolcurve_row({
                    "arch": arch, "pool_size": pool_size, "n_pool_subjects": len(train_subjects) + 1,
                    "seed": seed, "test_accuracy": result["test_accuracy"], "kappa": result["kappa"],
                    "n_epochs": result["n_epochs"],
                })
                done.add(key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["diagnostics", "poolcurve", "all"], default="all")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    original_tmin, original_tmax = config.TMIN, config.TMAX
    try:
        if args.part in ("diagnostics", "all"):
            run_diagnostics(device)
        if args.part in ("poolcurve", "all"):
            run_poolcurve(device)
    finally:
        config.TMIN, config.TMAX = original_tmin, original_tmax


if __name__ == "__main__":
    main()
