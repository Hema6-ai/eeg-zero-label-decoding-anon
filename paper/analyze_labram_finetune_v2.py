"""Final analysis of the Task-A3 LaBraM official-recipe fine-tuning campaign: aggregates the
6 per-seed per-mode CSVs written by eval_labram_source_finetune_v2.py (9 LOSO folds x {full,
last2} x seeds {42,0,123} = 54 runs total) into seed-averaged per-subject numbers, then runs
paired tests against EEGNetv4+EA (same 3 seeds, same n=9 BCI-IV 2a subjects) and against chance
(kappa vs. 0, one-sample Wilcoxon), with Holm-Bonferroni correction across the resulting family
of 4 tests.

    python -m paper.analyze_labram_finetune_v2
"""
import csv
import os

import numpy as np
from scipy.stats import wilcoxon

from paper import config
from paper.stats_analysis import paired_comparison_from_dicts, holm_bonferroni, save_results

RESULTS_DIR = config.RESULTS_DIR
SEEDS = [42, 0, 123]
MODES = ["full", "last2"]


def _load_per_subject(path, value_col):
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out[int(row["held_out_subject"])] = float(row[value_col])
    return out


def seed_averaged(mode, value_col):
    """Mean across the 3 seeds, per subject -> {subject: mean_value}."""
    per_seed = []
    for seed in SEEDS:
        path = os.path.join(RESULTS_DIR, f"a3_labram_finetune_v2_{mode}_seeds{seed}.csv")
        per_seed.append(_load_per_subject(path, value_col))
    subjects = sorted(set.intersection(*(set(d) for d in per_seed)))
    assert len(subjects) == 9, f"expected 9 complete subjects for mode={mode}, got {len(subjects)}"
    return {s: float(np.mean([d[s] for d in per_seed])) for s in subjects}


def main():
    summary_rows = []
    per_mode_acc = {}
    per_mode_kappa = {}
    for mode in MODES:
        acc = seed_averaged(mode, "accuracy")
        kappa = seed_averaged(mode, "kappa")
        per_mode_acc[mode] = acc
        per_mode_kappa[mode] = kappa
        accs = np.array(list(acc.values()))
        kappas = np.array(list(kappa.values()))
        print(f"[a3-{mode}] seed-averaged (seeds={SEEDS}, n=9): "
              f"acc={accs.mean()*100:.2f}%+/-{accs.std()*100:.2f}% "
              f"kappa={kappas.mean():.3f}+/-{kappas.std():.3f}")
        summary_rows.append({
            "mode": mode, "n_subjects": len(acc), "seeds": "/".join(map(str, SEEDS)),
            "accuracy_mean": accs.mean(), "accuracy_std": accs.std(),
            "kappa_mean": kappas.mean(), "kappa_std": kappas.std(),
        })

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "a3_labram_finetune_v2_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"Saved seed-averaged summary to {RESULTS_DIR}/a3_labram_finetune_v2_summary.csv")

    # EEGNetv4+EA reference, same 3 seeds, same BCI-IV 2a subjects, "default" hyperparameters.
    eegnet_per_seed = [
        _load_per_subject(
            os.path.join(RESULTS_DIR, f"e1_dlloso_eegnetv4_ea_default_seed{seed}_bci2a.csv"),
            "accuracy")
        for seed in SEEDS
    ]
    eegnet_subjects = sorted(set.intersection(*(set(d) for d in eegnet_per_seed)))
    eegnet_acc = {s: float(np.mean([d[s] for d in eegnet_per_seed])) for s in eegnet_subjects}

    comparisons = []
    for mode in MODES:
        comparisons.append(paired_comparison_from_dicts(
            f"LaBraM v2 fine-tune ({mode}) vs EEGNetv4+EA (seed-avg 42/0/123, BCI-IV 2a)",
            eegnet_acc, per_mode_acc[mode]))

    # vs. chance: one-sample Wilcoxon signed-rank test of seed-averaged per-subject kappa
    # against 0 (kappa=0 <-> 25% accuracy at 4-class chance).
    chance_results = []
    for mode in MODES:
        kappas = np.array(list(per_mode_kappa[mode].values()))
        if np.all(kappas == 0):
            p = 1.0
        else:
            _, p = wilcoxon(kappas, alternative="two-sided", zero_method="wilcox")
        print(f"[a3-{mode} vs chance] kappa mean={kappas.mean():.3f} n={len(kappas)} "
              f"wilcoxon_p={p:.4f}")
        chance_results.append({
            "comparison": f"LaBraM v2 fine-tune ({mode}) kappa vs chance (kappa=0)",
            "n_subjects": len(kappas), "mean_diff_pp": float("nan"),
            "ci_lo_pp": float("nan"), "ci_hi_pp": float("nan"), "bootstrap_se_pp": float("nan"),
            "wilcoxon_p": p, "rank_biserial": float("nan"), "n_improved": int((kappas > 0).sum()),
            "n_worse": int((kappas < 0).sum()),
        })

    family = holm_bonferroni(comparisons + chance_results)
    save_results(family, "a3_labram_finetune_v2_stats.csv")

    print("\n--- Holm-corrected family (A3: LaBraM fine-tune vs EEGNetv4+EA and vs chance) ---")
    for r in family:
        print(f"  {r['comparison']}: p={r['wilcoxon_p']:.4f} holm_significant={r['holm_significant']}")


if __name__ == "__main__":
    main()
