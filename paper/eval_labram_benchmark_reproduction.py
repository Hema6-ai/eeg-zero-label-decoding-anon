"""Best-effort reproduction of published LaBraM-on-BCI-IV-2a
numbers (CBraMod, arXiv 2412.07236; EEG-FM-Bench, arXiv 2508.17742), under the one protocol
element both papers specify identically -- a fixed subject split (1-5 train, 6-7 validation,
8-9 test, "subject-independent", not LOSO) and a 4-second post-cue window -- using the OFFICIAL
LaBraM repository code and checkpoint, LaBraM's own official preprocessing and fine-tuning
recipe (since neither paper gives a usable LaBraM-specific recipe; see
reports/labram_benchmark.md for exactly what each paper does and does not specify).

This is NOT a literal reproduction of either paper's exact number -- no paper's protocol is fully
specified (both are missing LaBraM's own learning rate and/or the exact channel list, and the two
papers' own numbers for "the same" split disagree with each other by ~15pp). It reproduces the
one shared, well-specified protocol element (the split and window) with LaBraM's own official
recipe substituted for the missing pieces, and reports the gap to both published numbers.

Preprocessing: 0.1-75Hz bandpass + 50Hz notch + 200Hz resample + microvolt/100 scaling (LaBraM's
own official convention, matching zhou2026eegfmaudit's explicit "foundation-model pathway" spec
and this project's own official-implementation checks elsewhere, e.g. paper/eval_labram_official.py).
Window: 4s post-cue (tmin=0, tmax=4 under this project's existing moabb/BNCI2014_001 convention;
both papers describe a "4-second" window without giving the exact tmin/tmax reference point, so
this is the standard cue-relative convention nearly universal in BCI-IV-2a deep-learning papers,
disclosed as an assumption).
Recipe: the official LaBraM fine-tuning recipe already verified directly against the official
repository (AdamW, lr=5e-4, layer-wise decay 0.9, label smoothing 0.1, warmup 5 epochs, max 30
epochs, batch 64), full backbone trainable (matching both papers' "fully fine-tuned" headline
configuration), early-stopped on the validation subjects {6,7} the split itself specifies.

    python -m paper.eval_labram_benchmark_reproduction --seeds 42 0 123
"""
import argparse
import csv
import math
import os

import moabb.datasets as _md
if not hasattr(_md, "BNCI2014001"):
    _md.BNCI2014001 = _md.BNCI2014_001

import mne
import numpy as np
import torch
import torch.nn.functional as F

from paper import config
from paper.eval_foundation_model_labram import get_input_chans, get_labram_channels
from paper.eval_labram_official import (
    BASE_LR, LABEL_SMOOTHING, LAYER_DECAY, MAX_EPOCHS, MIN_LR, PATIENCE, WARMUP_EPOCHS, WARMUP_LR,
    WEIGHT_DECAY, build_param_groups_official, forward_cls_official, load_official_model,
)
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR
PATCH_SIZE = 200
LABRAM_SFREQ = 200
BENCH_TMIN, BENCH_TMAX = 0.0, 4.0  # 4s post-cue, see module docstring
EVENT_ID = {"feet": 0, "left_hand": 1, "right_hand": 2, "tongue": 3}
TRAIN_SUBJECTS = [1, 2, 3, 4, 5]
VAL_SUBJECTS = [6, 7]
TEST_SUBJECTS = [8, 9]
SEEDS = [42, 0, 123]
BATCH_SIZE = 64


def _load_subject_pooled(subject, channels):
    """Both of BCI-IV-2a's native sessions pooled per subject (the CBraMod/EEG-FM-Bench subject
    split is orthogonal to the dataset's own train/test session labels), LaBraM's own official
    preprocessing, 4s post-cue window."""
    from moabb.datasets import BNCI2014_001

    dataset = BNCI2014_001()
    data = dataset.get_data(subjects=[subject])[subject]

    Xs, ys = [], []
    for runs in data.values():
        for run in runs.values():
            raw = run.copy()
            raw.pick(channels)
            raw.reorder_channels(channels)
            raw.filter(l_freq=0.1, h_freq=75.0, verbose=False)
            raw.notch_filter(50.0, verbose=False)
            raw.resample(LABRAM_SFREQ, verbose=False)

            events, _ = mne.events_from_annotations(raw, event_id=EVENT_ID, verbose=False)
            epochs = mne.Epochs(raw, events, event_id=EVENT_ID, tmin=BENCH_TMIN, tmax=BENCH_TMAX,
                                 baseline=None, preload=True, verbose=False)
            X = epochs.get_data(units="uV")
            y_codes = epochs.events[:, 2]
            inv_event_id = {v: k for k, v in EVENT_ID.items()}
            y = np.array([inv_event_id[c] for c in y_codes])
            Xs.append(X)
            ys.append(y)

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    n_times_exact = (X.shape[-1] // PATCH_SIZE) * PATCH_SIZE
    X = (X[..., :n_times_exact] / 100.0).astype(np.float32)  # official normalization, not z-score
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    le.fit(list(EVENT_ID.keys()))
    return X, le.transform(y)


def _load_subject_pooled_with_sessions(subject, channels):
    """Like _load_subject_pooled, but also returns is_train (per-trial boolean, True for BCI-IV
    2a's native training session) -- used by the benchmark-preprocessing positive
    control (paper/verify_all_claims.py), which needs the same-subject native train/test session
    split, not pooled sessions."""
    from moabb.datasets import BNCI2014_001

    dataset = BNCI2014_001()
    data = dataset.get_data(subjects=[subject])[subject]

    Xs, ys, trains = [], [], []
    for session_name, runs in data.items():
        is_train_session = "train" in session_name.lower()
        for run in runs.values():
            raw = run.copy()
            raw.pick(channels)
            raw.reorder_channels(channels)
            raw.filter(l_freq=0.1, h_freq=75.0, verbose=False)
            raw.notch_filter(50.0, verbose=False)
            raw.resample(LABRAM_SFREQ, verbose=False)

            events, _ = mne.events_from_annotations(raw, event_id=EVENT_ID, verbose=False)
            epochs = mne.Epochs(raw, events, event_id=EVENT_ID, tmin=BENCH_TMIN, tmax=BENCH_TMAX,
                                 baseline=None, preload=True, verbose=False)
            X = epochs.get_data(units="uV")
            y_codes = epochs.events[:, 2]
            inv_event_id = {v: k for k, v in EVENT_ID.items()}
            y = np.array([inv_event_id[c] for c in y_codes])
            Xs.append(X)
            ys.append(y)
            trains.append(np.full(len(y), is_train_session))

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    is_train = np.concatenate(trains, axis=0)
    n_times_exact = (X.shape[-1] // PATCH_SIZE) * PATCH_SIZE
    X = (X[..., :n_times_exact] / 100.0).astype(np.float32)
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    le.fit(list(EVENT_ID.keys()))
    return X, le.transform(y), is_train


def load_split(channels):
    per_subject = {}
    for s in TRAIN_SUBJECTS + VAL_SUBJECTS + TEST_SUBJECTS:
        per_subject[s] = _load_subject_pooled(s, channels)
    Xtr = np.concatenate([per_subject[s][0] for s in TRAIN_SUBJECTS], axis=0)
    ytr = np.concatenate([per_subject[s][1] for s in TRAIN_SUBJECTS], axis=0)
    Xval = np.concatenate([per_subject[s][0] for s in VAL_SUBJECTS], axis=0)
    yval = np.concatenate([per_subject[s][1] for s in VAL_SUBJECTS], axis=0)
    Xtest = np.concatenate([per_subject[s][0] for s in TEST_SUBJECTS], axis=0)
    ytest = np.concatenate([per_subject[s][1] for s in TEST_SUBJECTS], axis=0)
    return Xtr, ytr, Xval, yval, Xtest, ytest


def lr_at_epoch(epoch):
    if epoch < WARMUP_EPOCHS:
        return WARMUP_LR + (BASE_LR - WARMUP_LR) * (epoch / max(1, WARMUP_EPOCHS))
    progress = (epoch - WARMUP_EPOCHS) / max(1, MAX_EPOCHS - WARMUP_EPOCHS)
    return MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1 + math.cos(math.pi * progress))


def run_one_seed(seed, Xtr, ytr, Xval, yval, Xtest, ytest, input_chans, n_classes, device):
    torch.manual_seed(seed)
    model = load_official_model(device, num_classes=0)
    for p in model.parameters():
        p.requires_grad_(True)

    with torch.no_grad():
        sample_feat = forward_cls_official(model, torch.from_numpy(Xtr[:1]).float().to(device),
                                            input_chans, device)
    head = torch.nn.Linear(sample_feat.shape[1], n_classes).to(device)
    torch.nn.init.trunc_normal_(head.weight, std=0.02)
    torch.nn.init.zeros_(head.bias)

    param_groups = build_param_groups_official(model, head)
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
            feat = forward_cls_official(model, xb, input_chans, device)
            loss = F.cross_entropy(head(feat), yb, label_smoothing=LABEL_SMOOTHING)
            loss.backward()
            optimizer.step()

        model.eval()
        head.eval()
        with torch.no_grad():
            val_pred = head(forward_cls_official(model, Xval_t, input_chans, device)).argmax(dim=1).cpu().numpy()
        val_acc = (val_pred == yval).mean()
        final_epoch = epoch + 1
        print(f"    seed={seed} epoch={final_epoch} lr={lr:.2e} val_acc={val_acc:.4f} "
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
        test_pred = head(forward_cls_official(model, Xtest_t, input_chans, device)).argmax(dim=1).cpu().numpy()
    metrics = classification_metrics(ytest, test_pred)

    from sklearn.metrics import balanced_accuracy_score
    bal_acc = balanced_accuracy_score(ytest, test_pred)
    return metrics, bal_acc, final_epoch, best_val_acc


def run(seeds=None, device=None):
    config.set_seed(config.SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seeds = seeds or SEEDS

    used_channels, dropped_channels = get_labram_channels()
    input_chans = get_input_chans(used_channels)
    print(f"Benchmark-protocol reproduction: n_chans={len(used_channels)} (dropped {dropped_channels}), "
          f"split train={TRAIN_SUBJECTS} val={VAL_SUBJECTS} test={TEST_SUBJECTS}, "
          f"window=[{BENCH_TMIN},{BENCH_TMAX}]s, seeds={seeds}", flush=True)

    Xtr, ytr, Xval, yval, Xtest, ytest = load_split(used_channels)
    n_classes = 4

    out_path = os.path.join(RESULTS_DIR, "a6_labram_benchmark_reproduction.csv")
    done = set()
    rows = []
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add(int(row["seed"]))
                rows.append(row)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_header = not os.path.exists(out_path)
    f_out = open(out_path, "a", newline="")
    writer = csv.DictWriter(f_out, fieldnames=["seed", "accuracy", "balanced_accuracy", "kappa",
                                                "n_epochs", "best_val_acc"])
    if write_header:
        writer.writeheader()
        f_out.flush()

    for seed in seeds:
        if seed in done:
            continue
        metrics, bal_acc, n_epochs, best_val_acc = run_one_seed(
            seed, Xtr, ytr, Xval, yval, Xtest, ytest, input_chans, n_classes, device)
        row = {"seed": seed, "accuracy": metrics["accuracy"], "balanced_accuracy": bal_acc,
               "kappa": metrics["kappa"], "n_epochs": n_epochs, "best_val_acc": best_val_acc}
        rows.append(row)
        writer.writerow(row)
        f_out.flush()
        print(f"[benchmark-repro] seed={seed} acc={metrics['accuracy']:.4f} "
              f"bal_acc={bal_acc:.4f} kappa={metrics['kappa']:.4f} epochs={n_epochs}", flush=True)

    f_out.close()

    accs = np.array([float(r["accuracy"]) for r in rows])
    bal_accs = np.array([float(r["balanced_accuracy"]) for r in rows])
    kappas = np.array([float(r["kappa"]) for r in rows])
    print(f"\n=== Benchmark-protocol reproduction (n_seeds={len(rows)}) ===")
    print(f"  accuracy: {accs.mean()*100:.2f}%+/-{accs.std()*100:.2f}%")
    print(f"  balanced accuracy: {bal_accs.mean()*100:.2f}%+/-{bal_accs.std()*100:.2f}%")
    print(f"  kappa: {kappas.mean():.4f}+/-{kappas.std():.4f}")
    print(f"  CBraMod published: 48.69%+/-0.85% (balanced acc), kappa 0.3159+/-0.0154")
    print(f"  EEG-FM-Bench published (full-param, single-task): 32.37%+/-0.21% (balanced acc), "
          f"kappa 0.098+/-0.003")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    run(seeds=args.seeds)
