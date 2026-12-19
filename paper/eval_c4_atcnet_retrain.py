"""Reviewer BqRQ, Round 9, Task C4: ATCNet underfitting.

Task as given (verbatim): "ATCNet underfitting: Table 22 shows training accuracy of 48-51% in two
of three inspected folds, which contradicts 'not underfitting'. Retrain with the C1 configuration
and report training accuracy; correct the wording to the observed pattern."

"Table 22" is tmlr_2026.tex's Table~\\ref{tab:diagnostics} (held-out subjects 4, 5, 12 on
PhysioNet30): ATCNet's train accuracy there is 51.20%, 48.00%, 78.40% -- two of the three folds
(4 and 5) are indeed only marginally above the fixed-hyperparameter training accuracy one would
expect from a model that has not yet converged, not "well above chance" in a way that confidently
rules out underfitting (the manuscript's own current claim). This script retrains ATCNet on
exactly the same 3 folds, same dataset (PhysioNet30) and same window/EA convention, using
paper/eval_c1_equal_budget_tuning.py's tuned ATCNet configuration (run that script's atcnet /
physionet30 cell first) instead of run_dl_loso_sweep.py's fixed, untuned
lr=1e-3/weight_decay=1e-4/batch_size=64/epoch_cap=150 defaults, and reports the resulting training
accuracy on the SAME 3 folds for direct comparison -- not a new, cherry-picked set of folds.

This directly operationalizes the task: if tuned training accuracy still lands in the
sub-80%-but-above-chance range the original Table 22 shows for 2 of 3 folds, that is evidence FOR
underfitting under this recipe (the model has not been given a configuration/training length that
lets it fit its own training set), and the manuscript's "not underfitting" wording must be
corrected to acknowledge it. If tuned training accuracy now reaches near-ceiling (as
ShallowFBCSPNet's existing untuned numbers already do: 79.40%, 99.40%, 74.60% in the same table),
the comparison instead shows ATCNet's generalization failure is NOT explained by underfitting
even under better optimization -- also reportable, and the more favorable of the two outcomes is
NOT assumed in advance.

    python -m paper.eval_c1_equal_budget_tuning --stage search --archs atcnet --datasets physionet30
    python -m paper.eval_c4_atcnet_retrain
"""
import csv
import os

import numpy as np
import torch

import moabb.datasets as _moabb_datasets
if not hasattr(_moabb_datasets, "BNCI2014001"):
    _moabb_datasets.BNCI2014001 = _moabb_datasets.BNCI2014_001

from paper import config
from paper.eval_c1_equal_budget_tuning import (
    best_config, load_window_subjects_any, train_eval, DEFAULT_WINDOW, EA,
)

RESULTS_DIR = config.RESULTS_DIR
DIAGNOSTIC_FOLDS = [4, 5, 12]  # same 3 subjects as the existing Table~\ref{tab:diagnostics}
DATASET = "physionet30"
ARCH = "atcnet"
SEED = 42

ORIGINAL_TABLE22_ATCNET = {4: 0.5120, 5: 0.4800, 12: 0.7840}  # train accuracy, untuned config


def main():
    hp, search_val_acc = best_config(ARCH, DATASET)
    print(f"Using C1-tuned ATCNet config: {hp} (search val_acc={search_val_acc*100:.2f}%)", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from paper.eval_c1_equal_budget_tuning import set_data_subjects
    subjects = set_data_subjects(DATASET)
    tmin, tmax = DEFAULT_WINDOW
    per_subject, label_encoder = load_window_subjects_any(DATASET, tmin, tmax, EA, subjects)
    n_classes = len(label_encoder.classes_)
    available = [s for s in subjects if s in per_subject]

    rows = []
    for held_out in DIAGNOSTIC_FOLDS:
        if held_out not in available:
            print(f"subject {held_out} not available in {DATASET}, skipping", flush=True)
            continue
        source_subjects = [s for s in available if s != held_out]
        val_subject = max(source_subjects)
        train_subjects = [s for s in source_subjects if s != val_subject]

        Xtr = np.concatenate([per_subject[s][0] for s in train_subjects], axis=0)
        ytr = np.concatenate([per_subject[s][1] for s in train_subjects], axis=0)
        Xval, yval = per_subject[val_subject]
        Xtest, ytest = per_subject[held_out]

        result = train_eval(ARCH, Xtr, ytr, Xval, yval, Xtest, ytest, SEED, n_classes, device, hp)
        old_train_acc = ORIGINAL_TABLE22_ATCNET.get(held_out)
        print(f"held_out={held_out}: tuned train_acc={result['train_accuracy']*100:.2f}% "
              f"(untuned was {old_train_acc*100:.2f}%), test_acc={result['test_accuracy']*100:.2f}%, "
              f"epochs={result['n_epochs']}", flush=True)
        rows.append({
            "held_out_subject": held_out,
            "untuned_train_accuracy": old_train_acc,
            "tuned_train_accuracy": result["train_accuracy"],
            "tuned_val_accuracy": result["val_accuracy"],
            "tuned_test_accuracy": result["test_accuracy"],
            "tuned_kappa": result["kappa"],
            "tuned_n_epochs": result["n_epochs"],
            "tuned_config": str(hp),
        })

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "c4_atcnet_retrain.csv")
    with open(path, "w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}", flush=True)

    if rows:
        still_low = [r for r in rows if r["tuned_train_accuracy"] < 0.80]
        print(f"\n{len(still_low)}/{len(rows)} folds still show tuned training accuracy below 80% "
              f"-- {'underfitting is NOT ruled out by tuning' if still_low else 'tuning resolves the low training-accuracy pattern'}.",
              flush=True)


if __name__ == "__main__":
    main()
