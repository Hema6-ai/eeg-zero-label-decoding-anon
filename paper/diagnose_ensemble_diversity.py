"""TMLR round-3 revision, Task E1: ensemble diversity. Reuses
`paper.eval_mekt_ensemble`'s exact, verified computation (does not modify or re-tune that module,
per its own "do not tune" docstring) to additionally report, per held-out fold:
  - each of the 8 members' own (argmax) accuracy
  - pairwise disagreement rate between members (fraction of target trials where member i and
    member j predict different classes), averaged over all 28 member pairs
  - the soft-voted ensemble's gain over its single best member that fold

Changes nothing about the reported 52.39% headline result -- it is recomputed identically and
reported again here only as a cross-check that this script's reuse of the pipeline matches.

    python -m paper.diagnose_ensemble_diversity
"""
import csv
import itertools
import os

import numpy as np

from paper import config
from paper.eval_mekt_ensemble import _precompute_covariances, _member_proba, WINDOWS, ESTIMATORS
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR


def main():
    config.set_seed(config.SEED)
    subjects = config.EVAL_SUBJECTS
    candidate_keys = [(tmin, tmax, est) for tmin, tmax in WINDOWS for est in ESTIMATORS]
    member_names = [f"w[{tmin},{tmax}]_{est}" for tmin, tmax, est in candidate_keys]

    covs, labels, classes = _precompute_covariances(subjects)

    rows = []
    ensemble_accs = []
    for held_out in subjects:
        source_subjects = [s for s in subjects if s != held_out]
        member_probs = [
            _member_proba(covs[key], labels, source_subjects, held_out, classes)
            for key in candidate_keys
        ]
        member_preds = [p.argmax(axis=1) for p in member_probs]
        true_y = labels[held_out]

        member_accs = [classification_metrics(true_y, pred)["accuracy"] for pred in member_preds]
        ensemble_proba = sum(member_probs) / len(member_probs)
        ensemble_pred = ensemble_proba.argmax(axis=1)
        ensemble_acc = classification_metrics(true_y, ensemble_pred)["accuracy"]
        ensemble_accs.append(ensemble_acc)

        pairwise_disagreements = []
        for i, j in itertools.combinations(range(len(member_preds)), 2):
            disagreement = (member_preds[i] != member_preds[j]).mean()
            pairwise_disagreements.append(disagreement)
        mean_disagreement = float(np.mean(pairwise_disagreements))

        best_member_acc = max(member_accs)
        best_member_name = member_names[int(np.argmax(member_accs))]
        gain_over_best = ensemble_acc - best_member_acc

        row = {
            "held_out_subject": held_out,
            "ensemble_accuracy": ensemble_acc,
            "best_member_accuracy": best_member_acc,
            "best_member_name": best_member_name,
            "gain_over_best_member": gain_over_best,
            "mean_pairwise_disagreement": mean_disagreement,
        }
        for name, acc in zip(member_names, member_accs):
            row[f"acc_{name}"] = acc
        rows.append(row)
        print(f"[diversity] subject={held_out} ensemble_acc={ensemble_acc:.4f} "
              f"best_member_acc={best_member_acc:.4f} ({best_member_name}) "
              f"gain={gain_over_best:+.4f} mean_pairwise_disagreement={mean_disagreement:.4f}",
              flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "e1_ensemble_diversity.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out_path}")

    mean_gain = np.mean([r["gain_over_best_member"] for r in rows])
    mean_disagreement_overall = np.mean([r["mean_pairwise_disagreement"] for r in rows])
    ensemble_mean = np.mean(ensemble_accs)
    print(f"\n=== Summary across {len(subjects)} folds ===")
    print(f"Ensemble mean accuracy: {ensemble_mean*100:.2f}% "
          f"(cross-check vs. manuscript's 52.39%: {'OK' if abs(ensemble_mean-0.5239) < 0.001 else 'MISMATCH'})")
    print(f"Mean gain of soft-voted ensemble over its own best single member per fold: "
          f"{mean_gain*100:+.2f}pp")
    print(f"Mean pairwise disagreement across all 28 member pairs: {mean_disagreement_overall*100:.2f}%")
    return rows


if __name__ == "__main__":
    main()
