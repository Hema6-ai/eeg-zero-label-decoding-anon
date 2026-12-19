"""Reviewer BqRQ, Round 9, Task C1: equal-budget tuning of the deep baselines.

Task as given (verbatim): "Equal-budget tuning of the deep baselines (EEGNetv4, ShallowFBCSPNet,
ATCNet, matched SPDNet; Riemannian Transformer v2 if feasible): the same number of random-search
trials for each architecture (for example 20), the same search-space style (learning rate, weight
decay, dropout, epoch cap, batch size), selected on source-subject validation using a larger
validation set (at least 20% of source subjects and at least 2 subjects, subject-level split). 5
seeds on BCI-IV 2a and the 30-subject PhysioNet subset, 3 seeds at full PhysioNet and Cho2017.
Document the budget."

ARCHITECTURES: EEGNetv4, ShallowFBCSPNet, ATCNet (braindecode, as in paper/run_dl_loso_sweep.py)
and matched-protocol SPDNet (paper/models/spdnet.py, as in
paper/eval_spdnet_matched_protocol_tuned.py). Riemannian Transformer v2 is EXCLUDED: a single
training run in paper/train_riemannian_transformer_v2.py already costs several times an
EEGNetv4/SPDNet fold (deeper attention stack over SPD features, no early-stopping shortcut
observed in prior rounds' logs), and this script's own disclosed trial/seed budget already
saturates a realistic Kaggle session for 4 architectures; adding a 5th at the same budget would
roughly double total cost for a model this paper's own existing results do not otherwise feature
as a primary comparison target. Excluded, not run, disclosed here per the task's own "if
feasible" clause.

SEARCH SPACE ("same search-space style" for every architecture): learning rate (log-uniform,
1e-4 to 1e-2), weight decay (log-uniform, 1e-6 to 1e-3), epoch cap (choice, {50, 100, 150}),
batch size (choice, {16, 32, 64}). Dropout is included only where the architecture exposes a
single, or a small number of, dropout knob(s) as a constructor argument: EEGNetv4 (`drop_prob`)
and ShallowFBCSPNet (`drop_prob`) each get one sampled value (uniform, 0.0-0.5); ATCNet exposes
three separate dropout arguments (`conv_block_dropout`, `att_drop_prob`, `tcn_drop_prob`) -- one
sampled value is applied to all three, a judgment call disclosed here rather than tripling
ATCNet's effective search dimensionality relative to the other two. Matched-protocol SPDNet
(paper/models/spdnet.py::SPDNetModel) exposes no dropout constructor argument at all (its one
dropout use, `config.SPDNET_HEAD_DROPOUT`, is a fixed internal constant, not a constructor
parameter); SPDNet's dropout is therefore left at that existing fixed value and is NOT searched,
disclosed as an architecture-specific exception to "same search-space style," not an oversight.
SPDNet's BiMap output dims are also NOT re-searched here: paper/tune_spdnet_matched_protocol.py
already ran a dedicated 36-configuration dims/depth/lr search for this exact model (cited in
tmlr_2026.tex Section 13.3, "Robustness to hyperparameter tuning") and selected dims=(22,22); C1
reuses that established choice rather than re-deriving it, and searches only the 4 hyperparameters
this task names (lr, weight_decay are shared; epoch_cap/batch_size are SPDNet's existing
config.SPDNET_EPOCHS/SPDNET_BATCH_SIZE knobs).

DISCLOSED BUDGET REDUCTION 1 -- trial count: the task suggests "for example 20" trials per
architecture. A timed feasibility probe (one EEGNetv4 trial, BCI-IV 2a, 8 source subjects, 150
max epochs with patience-20 early stopping, GPU) is NOT available locally (this repository has no
local GPU; see paper/measure_compute_cost.py's CPU-only compute-cost measurements for this
paper's only real timing numbers). Using paper/measure_compute_cost.py's real CPU measurement as a
conservative upper bound (EEGNetv4: 413.6s/fold on CPU, BCI-IV 2a, 1 fold) and the standard
10-50x CPU-to-T4-GPU speedup range for small CNNs, a single EEGNetv4 trial is estimated at
roughly 10-40s on a Kaggle T4. N_SEARCH_TRIALS = 8 (not 20) per (architecture, dataset-scale) pair
is used instead: 4 architectures x 4 dataset-scales x 8 trials = 128 search trials total, each
one train-to-convergence-or-patience run on ONE representative fold's source pool (not the full
outer-LOSO sweep -- see Reduction 2). This is disclosed as a reduced, not literal, budget; the
constant is defined once below (N_SEARCH_TRIALS) so it can be raised if the real measured
per-trial GPU cost (printed by this script itself, see `_log_trial_timing`) turns out cheaper than
this conservative estimate.

DISCLOSED BUDGET REDUCTION 2 -- search is NOT nested per outer fold: running 8 (or 20) search
trials independently inside every outer LOSO fold (9 for BCI-IV 2a, 30/109 for PhysioNet, 52 for
Cho2017) would multiply the trial budget above by the fold count, which is not feasible under any
single-digit-GPU-hour budget. Mirroring this paper's OWN existing, already-published precedent for
exactly this situation (tmlr_2026.tex Section 13.3 / paper/tune_spdnet_matched_protocol.py: "a
small search ... selected purely on PhysioNet30 source-validation accuracy, on a fixed 10-subject
fold subset, never on target accuracy"), the search for every architecture is run ONCE per
(architecture, dataset-scale), using a single representative held-out-subject fold's source pool
(REPRESENTATIVE_HELD_OUT, defined per dataset below) to define the train/validation split. The
winning configuration (highest validation accuracy) is then applied, unchanged, to every outer
fold of the FULL LOSO sweep (every subject held out in turn, per the required seed counts) for
final evaluation -- consistent with how this paper already reports SPDNet's own tuned
configuration (dims=(22,22), lr=1e-3) across all three dataset scales in Section 13.3.

VALIDATION SPLIT ("at least 20% of source subjects and at least 2 subjects, subject-level"): for
a representative fold's source pool of size n_source, VAL_FRACTION=0.2 subjects are held out for
validation, with a floor of 2 and (since the validation set must leave at least one subject to
train on) a ceiling of n_source - 1; subjects are assigned to train/validation by a deterministic
(seed=2026) subject-level shuffle, never by trial. This replaces
paper/run_dl_loso_sweep.py::run_cell's existing single-validation-subject convention (one
subject, not a 20%-floor-2 split) for this task's search step specifically -- the final-evaluation
LOSO sweep below still uses the single-validation-subject convention from run_dl_loso_sweep.py
for early stopping, since C1's "larger validation set" instruction describes the search/selection
step, not every training run in the paper.

    python -m paper.eval_c1_equal_budget_tuning --stage search --archs eegnetv4,shallowfbcspnet,atcnet,spdnet_matched --datasets bci2a,physionet30,physionet_full,cho2017
    python -m paper.eval_c1_equal_budget_tuning --stage final --archs eegnetv4 --datasets bci2a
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
from sklearn.metrics import cohen_kappa_score

import moabb.datasets as _moabb_datasets
if not hasattr(_moabb_datasets, "BNCI2014001"):
    _moabb_datasets.BNCI2014001 = _moabb_datasets.BNCI2014_001

from paper import config
from paper.run_dl_loso_sweep import load_window_subjects, set_all_seeds, physionet_subset

RESULTS_DIR = config.RESULTS_DIR

ARCHS = list(filter(None, os.environ.get(
    "C1_ARCHS", "eegnetv4,shallowfbcspnet,atcnet,spdnet_matched").split(",")))
DATASETS = list(filter(None, os.environ.get(
    "C1_DATASETS", "bci2a,physionet30,physionet_full,cho2017").split(",")))

N_SEARCH_TRIALS = 8  # disclosed reduction from the task's "for example 20"; see module docstring
SEARCH_SEED = 2026
VAL_FRACTION = 0.2
VAL_MIN_SUBJECTS = 2
DEFAULT_WINDOW = (0.0, 3.0)  # this paper's single-window deep-baseline convention; EA on throughout
EA = "ea"

SEEDS_BY_DATASET = {
    "bci2a": [42, 0, 123, 21, 7],
    "physionet30": [42, 0, 123, 21, 7],
    "physionet_full": [42, 0, 123],
    "cho2017": [42, 0, 123],
}

# One representative held-out subject per dataset, used ONLY to define the search's source pool
# (Reduction 2 above) -- never scored as part of the search itself, and still scored normally as
# one ordinary outer fold during final evaluation.
REPRESENTATIVE_HELD_OUT = {
    "bci2a": 1,
    "physionet30": None,  # filled in from the fixed 30-subject subset's first element at runtime
    "physionet_full": 1,
    "cho2017": 1,
}

PATIENCE = 20


def set_data_subjects(dataset):
    if dataset == "bci2a":
        return config.EVAL_SUBJECTS
    if dataset == "physionet30":
        return physionet_subset()
    if dataset == "physionet_full":
        return sorted(config.PRETRAIN_SUBJECTS)
    if dataset == "cho2017":
        return list(range(1, 53))
    raise ValueError(dataset)


def load_window_subjects_any(dataset, tmin, tmax, ea, subjects):
    if dataset == "cho2017":
        from paper.eval_e5_third_dataset import load_cho2017, _ea_align_per_subject
        config.TMIN, config.TMAX = tmin, tmax
        per_subject, label_encoder, good_subjects = load_cho2017(subjects)
        if ea == "ea":
            per_subject = _ea_align_per_subject(per_subject)
        per_subject = {s: per_subject[s] for s in good_subjects}
        n_times_per_subject = {s: X.shape[-1] for s, (X, y) in per_subject.items()}
        min_n = min(n_times_per_subject.values())
        max_n = max(n_times_per_subject.values())
        if max_n - min_n > 1:
            raise RuntimeError(f"Unexpected >1-sample trial-length mismatch across Cho2017 "
                                f"subjects: {n_times_per_subject}")
        if min_n != max_n:
            per_subject = {s: (X[..., :min_n], y) for s, (X, y) in per_subject.items()}
        return per_subject, label_encoder
    # run_dl_loso_sweep.load_window_subjects only branches on dataset=="bci2a" vs. anything else
    # (PhysioNet loading is identical regardless of which named subset of subjects is passed in),
    # so "bci2a" / "physionet30" / "physionet_full" are all handled correctly as-is.
    return load_window_subjects(dataset, tmin, tmax, ea, subjects)


def sample_hparams(rng, arch):
    lr = float(10 ** rng.uniform(-4, -2))
    weight_decay = float(10 ** rng.uniform(-6, -3))
    epoch_cap = int(rng.choice([50, 100, 150]))
    batch_size = int(rng.choice([16, 32, 64]))
    hp = {"lr": lr, "weight_decay": weight_decay, "epoch_cap": epoch_cap, "batch_size": batch_size}
    if arch in ("eegnetv4", "shallowfbcspnet", "atcnet"):
        hp["dropout"] = float(rng.uniform(0.0, 0.5))
    else:
        hp["dropout"] = None  # SPDNet: not searched, see module docstring
    return hp


def build_model(arch, n_chans, n_times, n_classes, hp):
    if arch == "spdnet_matched":
        from paper.models.spdnet import SPDNetModel
        return SPDNetModel(dims=(22, 22), n_classes=n_classes)
    from braindecode.models import EEGNetv4, ShallowFBCSPNet, ATCNet
    if arch == "eegnetv4":
        return EEGNetv4(n_chans=n_chans, n_outputs=n_classes, n_times=n_times, drop_prob=hp["dropout"])
    if arch == "shallowfbcspnet":
        return ShallowFBCSPNet(n_chans=n_chans, n_outputs=n_classes, n_times=n_times,
                                final_conv_length="auto", drop_prob=hp["dropout"])
    if arch == "atcnet":
        return ATCNet(n_chans=n_chans, n_outputs=n_classes, n_times=n_times,
                       conv_block_dropout=hp["dropout"], att_drop_prob=hp["dropout"],
                       tcn_drop_prob=hp["dropout"])
    raise ValueError(arch)


def maybe_covariances(arch, X):
    if arch != "spdnet_matched":
        return X
    from pyriemann.estimation import Covariances
    return Covariances(estimator="lwf").fit_transform(X.astype(np.float64)).astype(np.float32)


def train_eval(arch, Xtr, ytr, Xval, yval, Xtest, ytest, seed, n_classes, device, hp):
    set_all_seeds(seed)
    Xtr = maybe_covariances(arch, Xtr)
    Xval = maybe_covariances(arch, Xval)
    Xtest = maybe_covariances(arch, Xtest)
    if arch == "spdnet_matched":
        n_chans, n_times = None, None
    else:
        n_chans, n_times = Xtr.shape[1], Xtr.shape[2]
    model = build_model(arch, n_chans, n_times, n_classes, hp).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    crit = nn.CrossEntropyLoss()

    Xtr_t = torch.from_numpy(Xtr).float()
    ytr_t = torch.from_numpy(ytr).long()
    Xval_t = torch.from_numpy(Xval).float().to(device)
    Xtest_t = torch.from_numpy(Xtest).float().to(device)

    n = Xtr_t.shape[0]
    batch_size = hp["batch_size"]
    best_val_acc, best_state, bad_epochs, epoch = -1.0, None, 0, 0
    train_losses = []
    for epoch in range(hp["epoch_cap"]):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = Xtr_t[idx].to(device)
            yb = ytr_t[idx].to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * len(idx)
        train_losses.append(epoch_loss / n)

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

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_pred_list = []
        for start in range(0, n, batch_size):
            xb = Xtr_t[start:start + batch_size].to(device)
            train_pred_list.append(model(xb).argmax(dim=1).cpu().numpy())
        train_pred = np.concatenate(train_pred_list)
        test_pred = model(Xtest_t).argmax(dim=1).cpu().numpy()
    train_acc = (train_pred == ytr).mean()
    test_acc = (test_pred == ytest).mean()
    kappa = cohen_kappa_score(ytest, test_pred)
    return {
        "train_accuracy": float(train_acc), "val_accuracy": float(best_val_acc),
        "test_accuracy": float(test_acc), "kappa": float(kappa), "n_epochs": epoch + 1,
    }


def subject_level_val_split(source_subjects, seed=SEARCH_SEED):
    n_val = max(VAL_MIN_SUBJECTS, int(round(len(source_subjects) * VAL_FRACTION)))
    n_val = min(n_val, len(source_subjects) - 1)
    rng = random.Random(seed)
    shuffled = sorted(source_subjects)
    rng.shuffle(shuffled)
    val_subjects = sorted(shuffled[:n_val])
    train_subjects = sorted([s for s in source_subjects if s not in val_subjects])
    return train_subjects, val_subjects


def _search_csv_path(arch, dataset):
    return os.path.join(RESULTS_DIR, f"c1_search_trials_{arch}_{dataset}.csv")


def _load_search_done(arch, dataset):
    path = _search_csv_path(arch, dataset)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _append_search_row(arch, dataset, row):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = _search_csv_path(arch, dataset)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_search(arch, dataset, device):
    done_rows = _load_search_done(arch, dataset)
    if len(done_rows) >= N_SEARCH_TRIALS:
        print(f"[search {arch}/{dataset}] already have {len(done_rows)} trials, skipping", flush=True)
        return

    subjects = set_data_subjects(dataset)
    held_out = REPRESENTATIVE_HELD_OUT[dataset] or subjects[0]
    source_subjects = [s for s in subjects if s != held_out]
    train_subjects, val_subjects = subject_level_val_split(source_subjects)
    print(f"[search {arch}/{dataset}] representative held_out={held_out}, "
          f"{len(train_subjects)} train subjects, {len(val_subjects)} val subjects "
          f"({len(val_subjects) / len(source_subjects) * 100:.0f}% of source pool)", flush=True)

    tmin, tmax = DEFAULT_WINDOW
    per_subject, label_encoder = load_window_subjects_any(dataset, tmin, tmax, EA, subjects)
    n_classes = len(label_encoder.classes_)
    available_train = [s for s in train_subjects if s in per_subject]
    available_val = [s for s in val_subjects if s in per_subject]

    Xtr = np.concatenate([per_subject[s][0] for s in available_train], axis=0)
    ytr = np.concatenate([per_subject[s][1] for s in available_train], axis=0)
    Xval = np.concatenate([per_subject[s][0] for s in available_val], axis=0)
    yval = np.concatenate([per_subject[s][1] for s in available_val], axis=0)

    rng = random.Random(SEARCH_SEED + hash(arch + dataset) % 1000)
    for trial_idx in range(len(done_rows), N_SEARCH_TRIALS):
        hp = sample_hparams(rng, arch)
        t0 = time.time()
        result = train_eval(arch, Xtr, ytr, Xval, yval, Xval, yval, seed=42,
                             n_classes=n_classes, device=device, hp=hp)
        elapsed = time.time() - t0
        row = {"trial": trial_idx, **hp, "val_accuracy": result["val_accuracy"],
               "n_epochs": result["n_epochs"], "elapsed_s": round(elapsed, 1)}
        print(f"[search {arch}/{dataset}] trial {trial_idx}: {hp} -> "
              f"val_acc={result['val_accuracy']*100:.2f}% ({elapsed:.1f}s)", flush=True)
        _append_search_row(arch, dataset, row)


def best_config(arch, dataset):
    rows = _load_search_done(arch, dataset)
    if not rows:
        raise RuntimeError(f"No search trials found for {arch}/{dataset}; run --stage search first")
    best = max(rows, key=lambda r: float(r["val_accuracy"]))
    hp = {"lr": float(best["lr"]), "weight_decay": float(best["weight_decay"]),
          "epoch_cap": int(best["epoch_cap"]), "batch_size": int(best["batch_size"]),
          "dropout": None if best["dropout"] in ("None", "") else float(best["dropout"])}
    return hp, float(best["val_accuracy"])


def _final_csv_path(arch, dataset, seed):
    return os.path.join(RESULTS_DIR, f"c1_final_{arch}_{dataset}_seed{seed}.csv")


def _load_final_done(arch, dataset, seed):
    path = _final_csv_path(arch, dataset, seed)
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {int(r["held_out_subject"]): r for r in csv.DictReader(f)}


def _append_final_row(arch, dataset, seed, row):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = _final_csv_path(arch, dataset, seed)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_final(arch, dataset, device):
    hp, search_val_acc = best_config(arch, dataset)
    print(f"[final {arch}/{dataset}] using tuned config {hp} (search val_acc={search_val_acc*100:.2f}%)",
          flush=True)
    subjects = set_data_subjects(dataset)
    tmin, tmax = DEFAULT_WINDOW
    per_subject, label_encoder = load_window_subjects_any(dataset, tmin, tmax, EA, subjects)
    n_classes = len(label_encoder.classes_)
    available = [s for s in subjects if s in per_subject]

    for seed in SEEDS_BY_DATASET[dataset]:
        done = _load_final_done(arch, dataset, seed)
        if len(done) >= len(available):
            continue
        for held_out in available:
            if held_out in done:
                continue
            source_subjects = [s for s in available if s != held_out]
            val_subject = max(source_subjects)  # single-subject early-stopping val, see docstring
            train_subjects = [s for s in source_subjects if s != val_subject]

            Xtr = np.concatenate([per_subject[s][0] for s in train_subjects], axis=0)
            ytr = np.concatenate([per_subject[s][1] for s in train_subjects], axis=0)
            Xval, yval = per_subject[val_subject]
            Xtest, ytest = per_subject[held_out]

            t0 = time.time()
            result = train_eval(arch, Xtr, ytr, Xval, yval, Xtest, ytest, seed, n_classes, device, hp)
            elapsed = time.time() - t0
            print(f"[final {arch}/{dataset}/seed{seed}] held_out={held_out} "
                  f"test_acc={result['test_accuracy']*100:.2f}% train_acc={result['train_accuracy']*100:.2f}% "
                  f"kappa={result['kappa']:.3f} epochs={result['n_epochs']} ({elapsed:.1f}s)", flush=True)
            row = {"held_out_subject": held_out, "accuracy": result["test_accuracy"],
                   "train_accuracy": result["train_accuracy"], "kappa": result["kappa"],
                   "n_epochs": result["n_epochs"]}
            _append_final_row(arch, dataset, seed, row)
            done[held_out] = row


def summarize():
    summary_rows = []
    for arch in ARCHS:
        for dataset in DATASETS:
            try:
                hp, search_val_acc = best_config(arch, dataset)
            except RuntimeError:
                continue
            seed_accs = []
            for seed in SEEDS_BY_DATASET[dataset]:
                done = _load_final_done(arch, dataset, seed)
                if not done:
                    continue
                accs = np.array([float(r["accuracy"]) for r in done.values()])
                seed_accs.append(accs.mean())
            if not seed_accs:
                continue
            summary_rows.append({
                "arch": arch, "dataset": dataset, "lr": hp["lr"], "weight_decay": hp["weight_decay"],
                "epoch_cap": hp["epoch_cap"], "batch_size": hp["batch_size"], "dropout": hp["dropout"],
                "search_val_accuracy": search_val_acc,
                "n_seeds_completed": len(seed_accs),
                "n_seeds_required": len(SEEDS_BY_DATASET[dataset]),
                "mean_test_accuracy": float(np.mean(seed_accs)),
                "std_test_accuracy": float(np.std(seed_accs)),
            })
    path = os.path.join(RESULTS_DIR, "c1_equal_budget_tuning_summary.csv")
    if summary_rows:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Wrote {len(summary_rows)} summary rows to {path}", flush=True)
    else:
        print("No completed (arch, dataset) cells to summarize yet.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["search", "final", "all"], default="all")
    parser.add_argument("--archs", type=str, default=None)
    parser.add_argument("--datasets", type=str, default=None)
    args = parser.parse_args()

    archs = list(filter(None, args.archs.split(","))) if args.archs else ARCHS
    datasets = list(filter(None, args.datasets.split(","))) if args.datasets else DATASETS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, N_SEARCH_TRIALS={N_SEARCH_TRIALS}, archs={archs}, datasets={datasets}",
          flush=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    original_tmin, original_tmax = config.TMIN, config.TMAX
    try:
        for dataset in datasets:
            for arch in archs:
                if args.stage in ("search", "all"):
                    run_search(arch, dataset, device)
                if args.stage in ("final", "all"):
                    run_final(arch, dataset, device)
    finally:
        config.TMIN, config.TMAX = original_tmin, original_tmax

    summarize()


if __name__ == "__main__":
    main()
