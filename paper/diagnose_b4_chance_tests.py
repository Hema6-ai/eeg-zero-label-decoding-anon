"""Task B4 (Reviewer BqRQ, Round 9): replace every "<30% accuracy" BCI-illiteracy cutoff with a
one-sided binomial test against the dataset-specific chance level, using each subject's actual
number of LOSO test trials. No accuracy is re-run here -- this script only recovers the number of
test trials per subject (by reloading the same data each existing script already loads) and
reruns the existing, already-reported per-subject accuracy numbers through
`scipy.stats.binomtest` (one-sided, greater than chance). Chance levels: BCI-IV 2a 4-class 25%,
PhysioNet 3-class (feet/left_hand/right_hand) 33.33%, Cho2017 2-class 50%.

    python -m paper.diagnose_b4_chance_tests
"""
import csv
import os

import numpy as np
from scipy.stats import binomtest

from paper import config
from paper.data import load_bnci_all, load_physionet_zeroshot
from paper.eval_e5_third_dataset import load_cho2017

RESULTS_DIR = config.RESULTS_DIR


def trial_counts_bci2a():
    per_subject, _ = load_bnci_all(config.EVAL_SUBJECTS)
    return {s: len(X) for s, (X, y) in per_subject.items()}


def trial_counts_physionet(subjects):
    per_subject, _, good_subjects = load_physionet_zeroshot(subjects, align="none")
    return {s: len(per_subject[s][0]) for s in good_subjects}


def trial_counts_cho2017(subjects):
    per_subject, _, good_subjects = load_cho2017(subjects)
    return {s: len(per_subject[s][0]) for s in good_subjects}


def one_sided_test(accuracy: float, n_trials: int, chance: float):
    n_correct = int(round(accuracy * n_trials))
    result = binomtest(n_correct, n_trials, chance, alternative="greater")
    return n_correct, result.pvalue


def load_perfold_csv(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def analyze(name, csv_path, trial_counts, chance, acc_key="accuracy", subj_key="held_out_subject"):
    rows = load_perfold_csv(csv_path)
    out = []
    for r in rows:
        subj = int(r[subj_key])
        acc = float(r[acc_key])
        n = trial_counts.get(subj)
        if n is None:
            print(f"  [WARN] {name}: no trial count for subject {subj}, skipping")
            continue
        n_correct, p = one_sided_test(acc, n, chance)
        out.append({"method": name, "subject": subj, "accuracy": acc, "n_trials": n,
                     "n_correct": n_correct, "chance": chance, "p_value": p,
                     "above_chance_at_0.05": p < 0.05})
    n_not_above = sum(1 for r in out if not r["above_chance_at_0.05"])
    print(f"[{name}] n={len(out)}: {n_not_above}/{len(out)} subjects NOT above chance at alpha=0.05 "
          f"({100*n_not_above/len(out):.1f}%)")
    return out


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_rows = []

    print("Loading BCI-IV 2a trial counts (9 subjects)...")
    bci2a_counts = trial_counts_bci2a()
    print(f"  counts: {bci2a_counts}")

    print("Loading PhysioNet 30-subject subset trial counts (seed=42)...")
    rng = np.random.RandomState(42)
    candidate_30 = rng.choice(np.arange(1, 110), 30, replace=False).tolist()
    pn30_counts = trial_counts_physionet(candidate_30)
    print(f"  {len(pn30_counts)} good subjects")

    print("Loading PhysioNet full-population trial counts (1-109)...")
    pn_full_counts = trial_counts_physionet(list(range(1, 110)))
    print(f"  {len(pn_full_counts)} good subjects")

    # ---- BCI-IV 2a per-method chance tests (methods with per-subject CSVs on 9 subjects) ----
    bci2a_methods = {
        "FgMDM_BCI2a_mainresults": "paper/results/zero_shot_ensemble.csv",  # placeholder check below
    }
    # Discover actual per-subject CSVs relevant to the figure-heatmap / illiteracy claims.
    candidates = {
        "MEKT_BCI2a": "paper/results/zero_shot_mekt.csv",
        "MEKTensemble_BCI2a": "paper/results/zero_shot_mekt_ensemble.csv",
    }
    for name, path in candidates.items():
        if os.path.exists(path):
            all_rows += analyze(name, path, bci2a_counts, 0.25)

    # ---- PhysioNet 30-subject subset: FgMDM / MEKT-lite (Table crossdataset row) ----
    pn30_candidates = {
        "FgMDM_PhysioNet30": "paper/results/e3_physionet_factorial_fgmdm_t0.0_3.0_lwf.csv",
        "MEKTlite_PhysioNet30": "paper/results/e3_physionet_factorial_mekt_default_t0.0_3.0_lwf.csv",
    }
    for name, path in pn30_candidates.items():
        if os.path.exists(path):
            all_rows += analyze(name, path, pn30_counts, 1.0 / 3)

    # ---- PhysioNet full 109: FgMDM / MEKT-lite tuned (Table crossdataset row) ----
    pn_full_candidates = {
        "FgMDM_PhysioNet109": "paper/results/physionet_comprehensive_ea_fgmdm.csv",
        "MEKTlite_PhysioNet109_tuned": "paper/results/physionet_comprehensive_mekt_tuned.csv",
        "MEKTlite_PhysioNet109_default": "paper/results/physionet_comprehensive_mekt_default.csv",
    }
    for name, path in pn_full_candidates.items():
        if os.path.exists(path):
            all_rows += analyze(name, path, pn_full_counts, 1.0 / 3)

    with open(os.path.join(RESULTS_DIR, "b4_chance_tests_perfold.csv"), "w", newline="") as f:
        fieldnames = ["method", "subject", "accuracy", "n_trials", "n_correct", "chance",
                      "p_value", "above_chance_at_0.05"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow(r)

    print("\n=== Illiteracy-fraction recomputation (binomial, alpha=0.05) ===")
    import collections
    by_method = collections.defaultdict(list)
    for r in all_rows:
        by_method[r["method"]].append(r)
    summary_rows = []
    for method, rs in by_method.items():
        n_not_above = sum(1 for r in rs if not r["above_chance_at_0.05"])
        frac = n_not_above / len(rs)
        print(f"  {method}: {n_not_above}/{len(rs)} ({frac*100:.1f}%) not-above-chance "
              f"[old rule(<30% acc): {sum(1 for r in rs if r['accuracy'] < 0.30)}/{len(rs)}]")
        summary_rows.append({"method": method, "n": len(rs), "n_not_above_chance_0.05": n_not_above,
                              "fraction_not_above_chance_0.05": frac,
                              "n_below_30pct_old_rule": sum(1 for r in rs if r["accuracy"] < 0.30)})
    with open(os.path.join(RESULTS_DIR, "b4_chance_tests_summary.csv"), "w", newline="") as f:
        fieldnames = ["method", "n", "n_not_above_chance_0.05", "fraction_not_above_chance_0.05",
                      "n_below_30pct_old_rule"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in summary_rows:
            writer.writerow(r)

    # Special check: BCI-IV2a Subject 2's ~32% claim (Figure heatmap)
    print("\n=== Figure heatmap claim check: BCI-IV 2a subject 2, 'never exceeds ~32% under any method' ===")
    n2 = bci2a_counts.get(2)
    if n2:
        n_correct, p = one_sided_test(0.32, n2, 0.25)
        print(f"  subject 2: n_trials={n2}, accuracy=32% -> n_correct={n_correct}, "
              f"one-sided binomial p (vs 25% chance) = {p:.4f} "
              f"({'ABOVE' if p < 0.05 else 'NOT above'} chance at alpha=0.05)")


if __name__ == "__main__":
    main()
