"""Task B8 (Reviewer BqRQ, Round 9): real, measured per-method compute cost.

Single-fold wall-clock timing (not an accuracy result) on one BCI-IV 2a LOSO fold (subject
config.EVAL_SUBJECTS[0] held out, the rest as source), run once (not seed-averaged, since
wall-clock variance across runs is far smaller than the accuracy variance already reported
elsewhere in this paper), forced onto CPU even if a GPU is visible, so every method is measured
on the same hardware. Reuses each method's existing real data-loading/training code rather than a
synthetic stand-in:
  - FgMDM, MEKT-lite (tuned k=50/lam=1.0/n_iter=10, the BCI-IV-2a-tuned config from
    paper/eval_mekt_ensemble.py): paper.align / paper.data.load_bnci_all / paper.eval_mekt.mekt_lite.
  - SPDNet (matched protocol, default window, EA on): the exact model/training-loop code from
    paper.eval_spdnet_matched_protocol (SPDNetModel, config.SPDNET_* hyperparameters), reimplemented
    inline only so training-loop time and final test-inference time can be timed separately (the
    original train_fold_spdnet bundles both into one return value).
  - EEGNetv4 (matched LOSO protocol, default window, EA on): the exact model/training-loop code
    from paper.run_dl_loso_sweep (build_model, LR/WEIGHT_DECAY/BATCH_SIZE/MAX_EPOCHS/PATIENCE),
    reimplemented inline for the same train/inference-timing-separation reason.
  - LaBraM: NOT measured here. Its fine-tuning step requires a GPU (run on Kaggle in earlier
    rounds of this project); this is a CPU-only probe, so LaBraM is omitted rather than compared on
    mismatched hardware. Its frozen zero-shot forward pass alone is technically CPU-feasible but is
    a different, non-comparable step (no training), so it is left out of this table entirely rather
    than mixed in as a partial/misleading row.

MEKT-lite is transductive (its JDA iterations use the held-out target's unlabeled trials during
fitting, unlike FgMDM's ordinary fit-then-predict), so it has no separately measurable
"inference-only" step: its "training time" below is the full adaptation+classification call, and
its "inference time per trial" is that same total divided by the number of target trials -- an
amortized number, not a separately-measured forward pass like the other three methods have.

    python -m paper.measure_compute_cost
"""
import csv
import os
import platform
import time

import numpy as np
import torch
import torch.nn as nn
from pyriemann.classification import FgMDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.metrics import cohen_kappa_score

from paper import config
from paper.data import load_bnci_all
from paper.eval_mekt import mekt_lite
from paper.eval_mekt_ensemble import MEKT_K as TUNED_K, MEKT_LAM as TUNED_LAM, MEKT_N_ITER as TUNED_N_ITER
from paper.models.spdnet import SPDNetModel
from paper.run_dl_loso_sweep import build_model, set_all_seeds, LR, WEIGHT_DECAY, BATCH_SIZE, MAX_EPOCHS, PATIENCE

RESULTS_DIR = config.RESULTS_DIR
DEVICE = torch.device("cpu")
SEED = 42


def hardware_string():
    return (f"System: {platform.system()} ({platform.platform()}); "
            f"Processor: {platform.processor()}; Logical CPUs: {os.cpu_count()}")


def get_fold(subjects, held_out, align="ea"):
    per_subject, label_encoder = load_bnci_all(subjects, align=align)
    source_subjects = [s for s in subjects if s != held_out]
    Xtr = np.concatenate([per_subject[s][0] for s in source_subjects], axis=0)
    ytr = np.concatenate([per_subject[s][1] for s in source_subjects], axis=0)
    Xtest, ytest = per_subject[held_out]
    return Xtr, ytr, Xtest, ytest, label_encoder


def time_fgmdm(Xtr, ytr, Xtest, ytest):
    cov = Covariances(estimator="lwf")
    train_covs = cov.fit_transform(Xtr.astype(np.float64))
    test_covs = cov.transform(Xtest.astype(np.float64))

    t0 = time.perf_counter()
    clf = FgMDM(metric="riemann", tsupdate=False)
    clf.fit(train_covs, ytr)
    t_train = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = clf.predict(test_covs)
    t_infer_total = time.perf_counter() - t0
    acc = float((pred == ytest).mean())
    return t_train, t_infer_total / len(ytest), acc, len(ytest)


def time_mekt_lite(Xtr, ytr, Xtest, ytest):
    cov = Covariances(estimator="lwf")
    train_covs = cov.fit_transform(Xtr.astype(np.float64))
    test_covs = cov.transform(Xtest.astype(np.float64))
    ts = TangentSpace(metric="riemann")
    Xs = ts.fit_transform(train_covs)
    Xt = ts.transform(test_covs)
    classes = np.unique(ytr)
    k_eff = min(TUNED_K, Xs.shape[1])

    t0 = time.perf_counter()
    pred = mekt_lite(Xs, ytr, Xt, classes, k=k_eff, lam=TUNED_LAM, n_iter=TUNED_N_ITER)
    t_total = time.perf_counter() - t0
    acc = float((pred == ytest).mean())
    return t_total, t_total / len(ytest), acc, len(ytest)


def time_spdnet(subjects, held_out, seed=SEED):
    per_subject, label_encoder = load_bnci_all(subjects, align="ea")
    cov_est = Covariances(estimator="lwf")
    covs = {s: (cov_est.fit_transform(X.astype(np.float64)).astype(np.float32), y)
            for s, (X, y) in per_subject.items()}
    source_subjects = [s for s in subjects if s != held_out]
    val_subject = max(source_subjects)
    train_subjects = [s for s in source_subjects if s != val_subject]

    Xtr = np.concatenate([covs[s][0] for s in train_subjects], axis=0)
    ytr = np.concatenate([covs[s][1] for s in train_subjects], axis=0)
    Xval, yval = covs[val_subject]
    Xtest, ytest = covs[held_out]
    n_classes = len(label_encoder.classes_)

    set_all_seeds(seed)
    model = SPDNetModel(dims=config.SPDNET_DIMS, n_classes=n_classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=config.SPDNET_LR, weight_decay=config.SPDNET_WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss()

    Xtr_t = torch.from_numpy(Xtr).float()
    ytr_t = torch.from_numpy(ytr).long()
    Xval_t = torch.from_numpy(Xval).float().to(DEVICE)
    Xtest_t = torch.from_numpy(Xtest).float().to(DEVICE)

    n = Xtr_t.shape[0]
    batch_size = config.SPDNET_BATCH_SIZE
    best_val_acc, best_state, bad_epochs = -1.0, None, 0

    t0 = time.perf_counter()
    for epoch in range(config.SPDNET_EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = Xtr_t[idx].to(DEVICE)
            yb = ytr_t[idx].to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(Xval_t).argmax(dim=1).cpu().numpy()
        val_acc = (val_pred == yval).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    t_train = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        test_pred = model(Xtest_t).argmax(dim=1).cpu().numpy()
    t_infer_total = time.perf_counter() - t0
    acc = float((test_pred == ytest).mean())
    return t_train, t_infer_total / len(ytest), acc, len(ytest), epoch + 1


def time_eegnetv4(subjects, held_out, seed=SEED):
    per_subject, label_encoder = load_bnci_all(subjects, align="ea")
    source_subjects = [s for s in subjects if s != held_out]
    val_subject = max(source_subjects)
    train_subjects = [s for s in source_subjects if s != val_subject]

    Xtr = np.concatenate([per_subject[s][0] for s in train_subjects], axis=0)
    ytr = np.concatenate([per_subject[s][1] for s in train_subjects], axis=0)
    Xval, yval = per_subject[val_subject]
    Xtest, ytest = per_subject[held_out]
    n_classes = len(label_encoder.classes_)

    set_all_seeds(seed)
    n_chans, n_times = Xtr.shape[1], Xtr.shape[2]
    model = build_model("eegnetv4", n_chans, n_times, n_classes).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss()

    Xtr_t = torch.from_numpy(Xtr).float()
    ytr_t = torch.from_numpy(ytr).long()
    Xval_t = torch.from_numpy(Xval).float().to(DEVICE)
    Xtest_t = torch.from_numpy(Xtest).float().to(DEVICE)

    n = Xtr_t.shape[0]
    best_val_acc, best_state, bad_epochs = -1.0, None, 0

    t0 = time.perf_counter()
    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            xb = Xtr_t[idx].to(DEVICE)
            yb = ytr_t[idx].to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(Xval_t).argmax(dim=1).cpu().numpy()
        val_acc = (val_pred == yval).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    t_train = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        test_pred = model(Xtest_t).argmax(dim=1).cpu().numpy()
    t_infer_total = time.perf_counter() - t0
    acc = float((test_pred == ytest).mean())
    return t_train, t_infer_total / len(ytest), acc, len(ytest), epoch + 1


def main():
    subjects = sorted(config.EVAL_SUBJECTS)
    held_out = subjects[0]
    print(f"Hardware: {hardware_string()}")
    print(f"BCI-IV 2a LOSO fold: held_out={held_out}, source_subjects={[s for s in subjects if s != held_out]}")

    rows = []

    Xtr, ytr, Xtest, ytest, _ = get_fold(subjects, held_out, align="ea")

    t_train, t_infer, acc, n_test = time_fgmdm(Xtr, ytr, Xtest, ytest)
    print(f"[FgMDM] train={t_train:.4f}s infer/trial={t_infer*1000:.4f}ms acc={acc:.4f} n_test={n_test}")
    rows.append({"method": "FgMDM", "train_time_s": t_train, "infer_time_per_trial_s": t_infer,
                 "fold_accuracy": acc, "n_test_trials": n_test, "note": ""})

    t_train, t_infer, acc, n_test = time_mekt_lite(Xtr, ytr, Xtest, ytest)
    print(f"[MEKT-lite tuned] total={t_train:.4f}s amortized-infer/trial={t_infer*1000:.4f}ms "
          f"acc={acc:.4f} n_test={n_test}")
    rows.append({"method": "MEKT-lite (tuned)", "train_time_s": t_train, "infer_time_per_trial_s": t_infer,
                 "fold_accuracy": acc, "n_test_trials": n_test,
                 "note": "transductive: total time is adaptation+classification combined; "
                          "infer/trial is that total amortized per trial, not a separate forward pass"})

    t_train, t_infer, acc, n_test, n_epochs = time_spdnet(subjects, held_out, seed=SEED)
    print(f"[SPDNet matched] train={t_train:.4f}s infer/trial={t_infer*1000:.4f}ms "
          f"acc={acc:.4f} n_test={n_test} epochs={n_epochs}")
    rows.append({"method": "SPDNet (matched protocol)", "train_time_s": t_train,
                 "infer_time_per_trial_s": t_infer, "fold_accuracy": acc, "n_test_trials": n_test,
                 "note": f"{n_epochs} epochs run before early stopping (patience={PATIENCE})"})

    t_train, t_infer, acc, n_test, n_epochs = time_eegnetv4(subjects, held_out, seed=SEED)
    print(f"[EEGNetv4] train={t_train:.4f}s infer/trial={t_infer*1000:.4f}ms "
          f"acc={acc:.4f} n_test={n_test} epochs={n_epochs}")
    rows.append({"method": "EEGNetv4", "train_time_s": t_train, "infer_time_per_trial_s": t_infer,
                 "fold_accuracy": acc, "n_test_trials": n_test,
                 "note": f"{n_epochs} epochs run before early stopping (patience={PATIENCE})"})

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "b8_compute_cost.csv")
    with open(out_path, "w", newline="") as f:
        f.write(f"# {hardware_string()}\n")
        f.write(f"# Single BCI-IV 2a LOSO fold, held_out_subject={held_out}, seed={SEED}, device=cpu\n")
        writer = csv.DictWriter(f, fieldnames=["method", "train_time_s", "infer_time_per_trial_s",
                                                "fold_accuracy", "n_test_trials", "note"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
