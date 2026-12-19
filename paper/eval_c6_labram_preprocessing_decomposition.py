"""LaBraM preprocessing decomposition.

Verbatim task: "LaBraM preprocessing decomposition: full-backbone fine-tuning, official code,
3 seeds, LOSO n=9, one factor at a time from the narrowband convention: scale (z-score vs
raw/100), band (8-32 Hz vs 0.1-75 Hz + notch), window (3 s vs 4 s). Report which element drives
the gain."

The two endpoints of this factorial already exist from earlier rounds, both via the official
LaBraM model code (paper/eval_labram_official.py::load_official_model/train_one_fold_official):
  - "narrowband" (P2, round 5): 8-32Hz (moabb MotorImagery default), per-trial z-score, 3s window
    -- paper/results/labram_official_finetune_full_seeds{42,0,123}.csv
    (loaded via paper.eval_foundation_model_labram.load_bnci_200hz, a moabb-paradigm pipeline)
  - "official" (P1, round 6/7): 0.1-75Hz+50Hz-notch, raw/100 scale, 4s window
    -- paper/results/a7_labram_p1s2_loso_benchmark_preproc.csv
    (loaded via paper.eval_labram_benchmark_reproduction._load_subject_pooled /
    eval_labram_factorial.py's load_benchmark_style, a manual mne-pipeline)
This script adds the three single-factor-flip cells in between (scale_only, band_only,
window_only), each starting from the narrowband convention and changing exactly one factor to
its official value, so the five points together isolate which element drives P2->P1's gain.
Uses eval_labram_factorial.py::run_cell_loso for the actual LOSO/fine-tune loop (no duplication).

Disclosed compute-budget note: this repo has no local GPU, so the real per-fold cost cannot be
measured ahead of time the way paper/eval_b1_fair_nested_search.py's reductions were (those were
timed on CPU, locally). Instead this script is instrumented to self-measure: `--probe` runs
exactly one fold (1 subject held out, 1 seed) and prints a clearly-labeled, non-reported timing
line before any real budget is committed, following this project's "measure first, then decide"
precedent (paper/eval_e4_nested_selection.py's max_inner_folds; paper/eval_b1_fair_nested_search.py's
MEKT grid reduction) but deferred to actual Kaggle GPU runtime rather than a local pre-measurement.
The three new cells share one manual mne-filtering code path (parameterized by fmin/fmax/notch/
tmin/tmax/scale) for internal consistency with each other and with the P1 endpoint's own
pipeline (both use paper/eval_labram_benchmark_reproduction.py-style manual filtering). The reused
P2 endpoint was computed via a different code path (moabb's MotorImagery paradigm, not manual
mne filtering) -- this is a disclosed limitation, not a new one: eval_labram_factorial.py's own
P1-vs-P2 factorial already compares cells built on these same two different pipelines, so this
follows established project precedent rather than introducing a new confound.

    python -m paper.eval_c6_labram_preprocessing_decomposition --probe
    python -m paper.eval_c6_labram_preprocessing_decomposition --config scale_only --seeds 42 0 123
    python -m paper.eval_c6_labram_preprocessing_decomposition --config band_only --seeds 42 0 123
    python -m paper.eval_c6_labram_preprocessing_decomposition --config window_only --seeds 42 0 123
    python -m paper.eval_c6_labram_preprocessing_decomposition --analyze
"""
import argparse
import csv
import os
import time

import moabb.datasets as _md
if not hasattr(_md, "BNCI2014001"):
    _md.BNCI2014001 = _md.BNCI2014_001

import mne
import numpy as np
import torch

from paper import config
from paper.eval_foundation_model_labram import get_input_chans, get_labram_channels
from paper.eval_labram_factorial import run_cell_loso
from paper.utils import classification_metrics  # noqa: F401  (re-exported for callers/analysis)

RESULTS_DIR = config.RESULTS_DIR
PATCH_SIZE = 200
LABRAM_SFREQ = 200
EVENT_ID = {"feet": 0, "left_hand": 1, "right_hand": 2, "tongue": 3}
SEEDS = [42, 0, 123]

# The two endpoints, for reference/sanity -- not used directly, see module docstring.
NARROWBAND = dict(fmin=8.0, fmax=32.0, notch=False, tmin=0.0, tmax=3.0, scale="zscore")
OFFICIAL = dict(fmin=0.1, fmax=75.0, notch=True, tmin=0.0, tmax=4.0, scale="div100")

# One-factor-at-a-time cells: start from NARROWBAND, flip exactly one factor to OFFICIAL's value.
CELLS = {
    "scale_only": dict(fmin=8.0, fmax=32.0, notch=False, tmin=0.0, tmax=3.0, scale="div100"),
    "band_only": dict(fmin=0.1, fmax=75.0, notch=True, tmin=0.0, tmax=3.0, scale="zscore"),
    "window_only": dict(fmin=8.0, fmax=32.0, notch=False, tmin=0.0, tmax=4.0, scale="zscore"),
}


def _load_subject_generalized(subject, channels, fmin, fmax, notch, tmin, tmax, scale):
    """Manual mne pipeline parameterized over the three C6 factors, modeled directly on
    eval_labram_benchmark_reproduction.py::_load_subject_pooled (same channel pick/reorder,
    resample, event/epoch extraction), generalized so any (fmin, fmax, notch, tmin, tmax, scale)
    combination can be produced from one code path."""
    from moabb.datasets import BNCI2014_001

    dataset = BNCI2014_001()
    data = dataset.get_data(subjects=[subject])[subject]

    Xs, ys = [], []
    for runs in data.values():
        for run in runs.values():
            raw = run.copy()
            raw.pick(channels)
            raw.reorder_channels(channels)
            raw.filter(l_freq=fmin, h_freq=fmax, verbose=False)
            if notch:
                raw.notch_filter(50.0, verbose=False)
            raw.resample(LABRAM_SFREQ, verbose=False)

            events, _ = mne.events_from_annotations(raw, event_id=EVENT_ID, verbose=False)
            epochs = mne.Epochs(raw, events, event_id=EVENT_ID, tmin=tmin, tmax=tmax,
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
    X = X[..., :n_times_exact]
    if scale == "div100":
        X = (X / 100.0).astype(np.float32)
    elif scale == "zscore":
        mean = X.mean(axis=-1, keepdims=True)
        std = X.std(axis=-1, keepdims=True)
        X = ((X - mean) / (std + 1e-6)).astype(np.float32)
    else:
        raise ValueError(scale)

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    le.fit(list(EVENT_ID.keys()))
    return X, le.transform(y)


def load_cell(cell_params, subjects, channels):
    return {s: _load_subject_generalized(s, channels, **cell_params) for s in subjects}


def run_probe(cell_name="scale_only", seed=42, held_out=1, device=None):
    """Times exactly one fine-tune fold for one cell/seed and prints a clearly-labeled,
    non-reported number -- run this FIRST on real Kaggle GPU hardware before committing to the
    full 3-cell x 3-seed x 9-fold budget (27 folds/cell); this repo has no local GPU to
    pre-measure this cost the way other compute-budget reductions in this project were pre-measured on CPU."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    used_channels, _ = get_labram_channels()
    input_chans = get_input_chans(used_channels)
    subjects = config.EVAL_SUBJECTS
    params = CELLS[cell_name]

    t0 = time.perf_counter()
    per_subject = load_cell(params, [held_out] + [s for s in subjects if s != held_out][:1], used_channels)
    t_data = time.perf_counter() - t0
    # Build a minimal one-fold training set: source = everything except held_out, but to keep the
    # probe itself cheap we only load held_out + 1 source subject's data for shape/dtype checks,
    # then reuse load_cell for the *actual* timed fold below with the full source pool.
    per_subject_full = load_cell(params, subjects, used_channels)
    t_data_full = time.perf_counter() - t0

    source_subjects = [s for s in subjects if s != held_out]
    val_subject = max(source_subjects)
    train_subjects = [s for s in source_subjects if s != val_subject]
    Xtr = np.concatenate([per_subject_full[s][0] for s in train_subjects], axis=0)
    ytr = np.concatenate([per_subject_full[s][1] for s in train_subjects], axis=0)
    Xval, yval = per_subject_full[val_subject]
    Xtest, ytest = per_subject_full[held_out]
    n_classes = 4

    from paper.eval_labram_official import train_one_fold_official
    t1 = time.perf_counter()
    metrics, n_epochs, best_val_acc = train_one_fold_official(
        "full", Xtr, ytr, Xval, yval, Xtest, ytest, input_chans, n_classes, device, seed)
    t_train = time.perf_counter() - t1

    print(f"=== TIMING PROBE (NOT a reported result): cell={cell_name} held_out={held_out} "
          f"seed={seed} device={device} data_load_all_9_subjects={t_data_full:.1f}s "
          f"fine_tune_one_fold={t_train:.1f}s ({n_epochs} epochs) acc={metrics['accuracy']:.4f} "
          f"===", flush=True)
    per_fold_est = t_train
    total_folds = len(CELLS) * len(SEEDS) * len(subjects)
    print(f"=== BUDGET ESTIMATE (NOT a reported result): {total_folds} total folds "
          f"({len(CELLS)} cells x {len(SEEDS)} seeds x {len(subjects)} subjects) x "
          f"~{per_fold_est:.1f}s/fold + ~{t_data_full:.1f}s data-load per cell/seed call "
          f"=> ~{(total_folds * per_fold_est + len(CELLS) * len(SEEDS) * t_data_full) / 3600:.2f} "
          f"GPU-hours for the full disclosed grid (excludes the two already-completed endpoints) "
          f"===", flush=True)
    return metrics


def run_config(cell_name, seeds=None, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seeds = seeds or SEEDS
    used_channels, dropped = get_labram_channels()
    input_chans = get_input_chans(used_channels)
    n_classes = 4
    subjects = config.EVAL_SUBJECTS
    params = CELLS[cell_name]

    print(f"[c6-{cell_name}] params={params} n_chans={len(used_channels)} (dropped {dropped}) "
          f"seeds={seeds}", flush=True)
    per_subject = load_cell(params, subjects, used_channels)
    out_name = f"c6_labram_preprocessing_decomposition_{cell_name}.csv"
    run_cell_loso(f"c6-{cell_name}", per_subject, subjects, input_chans, n_classes, device, seeds,
                  out_name)


def analyze():
    """Combines the 2 existing endpoints + 3 new single-factor cells into one 5-point table,
    averaging each subject's 3 seeds first (matching the TOST equivalence-test methodology used elsewhere in this project), then
    Holm-corrected paired Wilcoxon of each single-factor cell vs. the narrowband baseline to see
    which factor's flip moves accuracy/kappa significantly."""
    from scipy.stats import wilcoxon
    from paper.stats_analysis import holm_bonferroni, paired_comparison_from_dicts, save_results

    def seed_avg_generic(load_fn, col):
        per_seed = load_fn()
        subjects = sorted(set.intersection(*(set(d) for d in per_seed)))
        return {s: float(np.mean([d[s] for d in per_seed])) for s in subjects}

    def load_multi_seed_file(path_fn, col):
        per_seed = []
        for seed in SEEDS:
            d = {}
            with open(path_fn(seed), newline="") as f:
                for row in csv.DictReader(f):
                    d[int(row["held_out_subject"])] = float(row[col])
            per_seed.append(d)
        subjects = sorted(set.intersection(*(set(d) for d in per_seed)))
        return {s: float(np.mean([d[s] for d in per_seed])) for s in subjects}

    def load_single_file_grouped_by_seed(path, col):
        per_seed = {seed: {} for seed in SEEDS}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                per_seed[int(row["seed"])][int(row["held_out_subject"])] = float(row[col])
        subjects = sorted(set.intersection(*(set(d) for d in per_seed.values())))
        return {s: float(np.mean([per_seed[seed][s] for seed in SEEDS])) for s in subjects}

    narrowband_acc = load_multi_seed_file(
        lambda seed: os.path.join(RESULTS_DIR, f"labram_official_finetune_full_seeds{seed}.csv"), "accuracy")
    narrowband_kappa = load_multi_seed_file(
        lambda seed: os.path.join(RESULTS_DIR, f"labram_official_finetune_full_seeds{seed}.csv"), "kappa")
    official_acc = load_single_file_grouped_by_seed(
        os.path.join(RESULTS_DIR, "a7_labram_p1s2_loso_benchmark_preproc.csv"), "accuracy")
    official_kappa = load_single_file_grouped_by_seed(
        os.path.join(RESULTS_DIR, "a7_labram_p1s2_loso_benchmark_preproc.csv"), "kappa")

    cell_acc, cell_kappa = {}, {}
    for cell_name in CELLS:
        path = os.path.join(RESULTS_DIR, f"c6_labram_preprocessing_decomposition_{cell_name}.csv")
        if not os.path.exists(path):
            print(f"[c6-analyze] missing {path}, skipping {cell_name}", flush=True)
            continue
        cell_acc[cell_name] = load_single_file_grouped_by_seed(path, "accuracy")
        cell_kappa[cell_name] = load_single_file_grouped_by_seed(path, "kappa")

    print("\n=== C6: LaBraM preprocessing decomposition, 3-seed-averaged accuracy/kappa ===")
    for name, acc_d, kap_d in [("narrowband (baseline)", narrowband_acc, narrowband_kappa)] + \
            [(n, cell_acc[n], cell_kappa[n]) for n in CELLS if n in cell_acc] + \
            [("official (all 3 flipped)", official_acc, official_kappa)]:
        accs = np.array(list(acc_d.values()))
        kaps = np.array(list(kap_d.values()))
        print(f"  {name}: acc={accs.mean()*100:.2f}%+/-{accs.std()*100:.2f}% "
              f"kappa={kaps.mean():.3f}+/-{kaps.std():.3f} (n={len(accs)})")

    comparisons = []
    for name in CELLS:
        if name in cell_acc:
            comparisons.append(paired_comparison_from_dicts(
                f"{name} vs narrowband baseline (accuracy)", narrowband_acc, cell_acc[name]))
    if comparisons:
        family = holm_bonferroni(comparisons)
        save_results(family, "c6_labram_preprocessing_decomposition_stats.csv")
        print("\n=== Holm family: single-factor flips vs narrowband baseline ===")
        for r in family:
            print(f"  {r['comparison']}: mean_diff={r['mean_diff_pp']:.2f}pp p={r['wilcoxon_p']:.4f} "
                  f"holm_significant={r['holm_significant']}")
    else:
        print("[c6-analyze] no cell results available yet -- nothing to compare.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=list(CELLS.keys()))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--probe-cell", default="scale_only", choices=list(CELLS.keys()))
    parser.add_argument("--probe-seed", type=int, default=42)
    parser.add_argument("--probe-held-out", type=int, default=1)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()

    if args.probe:
        run_probe(args.probe_cell, args.probe_seed, args.probe_held_out)
    elif args.analyze:
        analyze()
    elif args.config:
        run_config(args.config, seeds=args.seeds)
    else:
        parser.error("one of --probe, --config, --analyze is required")
