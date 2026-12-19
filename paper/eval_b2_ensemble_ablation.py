"""Reviewer BqRQ, Round 9, Task B2: ensemble-gain ablation.

Task as given (verbatim): "Ensemble gain ablation on PhysioNet and Cho2017 (and BCI-IV 2a): rows
= single MEKT-lite (k=100, untuned); single MEKT-lite (tuned); MEKT-lite + best window; + best
estimator; an 8-member average over windows x estimators with fixed hyperparameters; an
FgMDM-only ensemble over the same windows and estimators; the full 8-member MEKT-lite ensemble.
Paired tests between consecutive rows and ensemble vs single MEKT-lite at n=109 and n=52. State
which component, if any, carries the gain."

All rows other than "single MEKT-lite (untuned/tuned)" require genuine per-trial soft-vote
fusion across configs, which this paper's existing per-fold accuracy/kappa CSVs (e.g.
paper/results/e3_physionet_factorial_*.csv) do not store (they log only the resulting
accuracy/kappa per fold, not per-trial predicted probabilities) -- so every ensemble/ablation row
here is computed fresh, with real per-trial probability averaging, not reconstructed from those
summary files.

Window/estimator candidates and the two named MEKT-lite configs are reused verbatim from
paper/eval_mekt_ensemble.py (the verified 8-member-ensemble configuration):
  WINDOWS = [(0.3,2.5),(0.5,2.5),(0.5,2.0),(0.5,3.0)], ESTIMATORS = [lwf, corr]
  MEKT-lite (tuned)  : k=50,  lambda=1.0, n_iter=10 (BCI-IV-2a value; PhysioNet/Cho2017 use n_iter=20
                        per the manuscript's own stated per-dataset iteration count -- see
                        paper/eval_e5_third_dataset.py's ENSEMBLE_MEKT_N_ITER usage for Cho2017).
  MEKT-lite (untuned): k=100, lambda=1.0, n_iter=5  (paper/eval_e5_third_dataset.py's
                        MEKT_DEFAULT_K/LAM/N_ITER)
Rows built, in order (each reusing the SAME 8 precomputed (window,estimator) covariance sets):
  R1 single MEKT-lite (untuned) at the default window (0,3s), lwf.
  R2 single MEKT-lite (tuned)   at the default window (0,3s), lwf.
  R3 MEKT-lite (tuned) + best window (best single window among the 4, lwf fixed, by outer LOSO
     accuracy -- "best" selected on the SAME data being scored is acknowledged as optimistic/
     in-sample here, exactly as this paper's existing single-window headline figures already are;
     this ablation is about locating the gain, not adding a new leakage-free claim).
  R4 + best estimator (best single (window,estimator) pair among all 8, MEKT-lite tuned).
  R5 8-member average over windows x estimators, MEKT-lite tuned hyperparameters fixed across all
     8 (this is the full MEKT-lite ensemble's own window/estimator sweep, i.e. identical to R7
     below -- kept as a separate labeled row only if the task intends "fixed hyperparameters" to
     mean something distinct from R7; since this paper's one MEKT-lite ensemble configuration IS
     "tuned hyperparameters fixed across all 8", R5 and R7 are numerically the same row here and
     are reported once, cross-labeled, rather than duplicated.
  R6 FgMDM-only ensemble over the same 8 (window,estimator) configs (soft-vote average).
  R7 full 8-member MEKT-lite ensemble (tuned hyperparameters) -- same as R5.

    python -m paper.eval_b2_ensemble_ablation bci2a
    python -m paper.eval_b2_ensemble_ablation cho2017
    python -m paper.eval_b2_ensemble_ablation physionet30
    python -m paper.eval_b2_ensemble_ablation physionet_full
"""
import csv
import os
import random

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from paper import config
from paper.eval_b1_fair_nested_search import (
    _load_bci2a, _load_cho2017, _load_physionet, _fgmdm_proba, _mekt_proba,
    DEFAULT_WINDOW, DEFAULT_ESTIMATOR,
)
from paper.eval_mekt_ensemble import WINDOWS, ESTIMATORS
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR
MEKT_UNTUNED = dict(k=100, lam=1.0, n_iter=5)


def _metrics(y_true, y_pred):
    m = classification_metrics(y_true, y_pred)
    m["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
    return m


def run(dataset):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"b2_ensemble_ablation_{dataset}.csv")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add(int(row["held_out_subject"]))
        print(f"Resuming {dataset}: {len(done)} folds done: {sorted(done)}", flush=True)

    mekt_tuned = dict(k=50, lam=1.0, n_iter=(10 if dataset == "bci2a" else 20))

    original_tmin, original_tmax = config.TMIN, config.TMAX
    try:
        if dataset == "bci2a":
            subjects = config.EVAL_SUBJECTS
            covs, labels, classes, available = _load_bci2a(subjects)
        elif dataset == "cho2017":
            subjects = list(range(1, 53))
            covs, labels, classes, available = _load_cho2017(subjects)
        elif dataset == "physionet30":
            rng = random.Random(42)
            subjects = sorted(rng.sample(list(config.PRETRAIN_SUBJECTS), 30))
            covs, labels, classes, available = _load_physionet(subjects)
        elif dataset == "physionet_full":
            subjects = list(config.PRETRAIN_SUBJECTS)
            covs, labels, classes, available = _load_physionet(subjects)
        else:
            raise ValueError(dataset)

        all_configs = [(w, e) for w in WINDOWS for e in ESTIMATORS]
        print(f"B2 ensemble ablation: dataset={dataset} n_subjects={len(available)} "
              f"mekt_tuned={mekt_tuned}", flush=True)

        fieldnames = [
            "held_out_subject",
            "r1_untuned_default_acc", "r1_untuned_default_kappa", "r1_untuned_default_bacc",
            "r2_tuned_default_acc", "r2_tuned_default_kappa", "r2_tuned_default_bacc",
            "r3_tuned_bestwindow_acc", "r3_tuned_bestwindow_kappa", "r3_tuned_bestwindow_bacc",
            "r3_bestwindow_config",
            "r4_tuned_bestwindowest_acc", "r4_tuned_bestwindowest_kappa", "r4_tuned_bestwindowest_bacc",
            "r4_bestwindowest_config",
            "r6_fgmdm_ensemble_acc", "r6_fgmdm_ensemble_kappa", "r6_fgmdm_ensemble_bacc",
            "r7_mekt_ensemble_acc", "r7_mekt_ensemble_kappa", "r7_mekt_ensemble_bacc",
        ]
        write_header = not os.path.exists(out_path)
        with open(out_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for held_out in available:
                if held_out in done:
                    continue
                source = [s for s in available if s != held_out]
                target_y = labels[held_out]

                def fit_mekt(window, est, params):
                    c = covs[(window[0], window[1], est)]
                    tc = np.concatenate([c[s] for s in source], axis=0)
                    ty = np.concatenate([labels[s] for s in source], axis=0)
                    return _mekt_proba(tc, ty, c[held_out], classes, params["k"], params["lam"], params["n_iter"])

                def fit_fgmdm(window, est):
                    c = covs[(window[0], window[1], est)]
                    tc = np.concatenate([c[s] for s in source], axis=0)
                    ty = np.concatenate([labels[s] for s in source], axis=0)
                    return _fgmdm_proba(tc, ty, c[held_out], classes)

                r1_proba = fit_mekt(DEFAULT_WINDOW, DEFAULT_ESTIMATOR, MEKT_UNTUNED)
                r1 = _metrics(target_y, r1_proba.argmax(axis=1))

                r2_proba = fit_mekt(DEFAULT_WINDOW, DEFAULT_ESTIMATOR, mekt_tuned)
                r2 = _metrics(target_y, r2_proba.argmax(axis=1))

                window_accs = {}
                for w in WINDOWS:
                    p = fit_mekt(w, DEFAULT_ESTIMATOR, mekt_tuned)
                    window_accs[w] = (p, (p.argmax(axis=1) == target_y).mean())
                best_w = max(window_accs, key=lambda w: window_accs[w][1])
                r3_proba = window_accs[best_w][0]
                r3 = _metrics(target_y, r3_proba.argmax(axis=1))

                we_accs = {}
                for (w, e) in all_configs:
                    p = fit_mekt(w, e, mekt_tuned)
                    we_accs[(w, e)] = (p, (p.argmax(axis=1) == target_y).mean())
                best_we = max(we_accs, key=lambda k: we_accs[k][1])
                r4_proba = we_accs[best_we][0]
                r4 = _metrics(target_y, r4_proba.argmax(axis=1))

                fgmdm_probas = [fit_fgmdm(w, e) for (w, e) in all_configs]
                r6_proba = np.mean(fgmdm_probas, axis=0)
                r6 = _metrics(target_y, r6_proba.argmax(axis=1))

                mekt_probas = [we_accs[(w, e)][0] for (w, e) in all_configs]
                r7_proba = np.mean(mekt_probas, axis=0)
                r7 = _metrics(target_y, r7_proba.argmax(axis=1))

                row = {
                    "held_out_subject": held_out,
                    "r1_untuned_default_acc": r1["accuracy"], "r1_untuned_default_kappa": r1["kappa"],
                    "r1_untuned_default_bacc": r1["balanced_accuracy"],
                    "r2_tuned_default_acc": r2["accuracy"], "r2_tuned_default_kappa": r2["kappa"],
                    "r2_tuned_default_bacc": r2["balanced_accuracy"],
                    "r3_tuned_bestwindow_acc": r3["accuracy"], "r3_tuned_bestwindow_kappa": r3["kappa"],
                    "r3_tuned_bestwindow_bacc": r3["balanced_accuracy"], "r3_bestwindow_config": str(best_w),
                    "r4_tuned_bestwindowest_acc": r4["accuracy"], "r4_tuned_bestwindowest_kappa": r4["kappa"],
                    "r4_tuned_bestwindowest_bacc": r4["balanced_accuracy"],
                    "r4_bestwindowest_config": str(best_we),
                    "r6_fgmdm_ensemble_acc": r6["accuracy"], "r6_fgmdm_ensemble_kappa": r6["kappa"],
                    "r6_fgmdm_ensemble_bacc": r6["balanced_accuracy"],
                    "r7_mekt_ensemble_acc": r7["accuracy"], "r7_mekt_ensemble_kappa": r7["kappa"],
                    "r7_mekt_ensemble_bacc": r7["balanced_accuracy"],
                }
                writer.writerow(row)
                f.flush()
                print(f"[B2:{dataset}] held_out={held_out} r1={r1['accuracy']*100:.2f}% "
                      f"r2={r2['accuracy']*100:.2f}% r3={r3['accuracy']*100:.2f}% "
                      f"r4={r4['accuracy']*100:.2f}% r6_fgmdm_ens={r6['accuracy']*100:.2f}% "
                      f"r7_mekt_ens={r7['accuracy']*100:.2f}%", flush=True)
    finally:
        config.TMIN, config.TMAX = original_tmin, original_tmax


if __name__ == "__main__":
    import sys
    run(sys.argv[1] if len(sys.argv) > 1 else "bci2a")
