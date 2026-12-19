"""Paired significance tests (Wilcoxon, Holm-corrected, bootstrap CI, rank-biserial effect size --
same machinery as paper/stats_analysis.py, reused directly) over
paper/results/b3_representation_probes_perfold.csv, to decide whether the trained representation
beats the unsupervised handcrafted baselines. Two comparison families, each independently
Holm-corrected:

  FAMILY 1 (strict, matched dimensionality): trained MAE vs random-init MAE, at 256-d (raw CLS
  features) and at 3-d (after supervised LDA projection), in both protocols -- 4 comparisons x
  2 metrics (accuracy, kappa) = 8 tests.
  FAMILY 2 (cross-dimensionality, descriptive): trained MAE (256-d) vs each unsupervised
  handcrafted alternative (log band-power 44-d, tangent-space covariance 253-d), in both
  protocols -- 4 comparisons x 2 metrics = 8 tests. Not matched in dimensionality; included
  because this is the literal comparison the "no better than unsupervised log band-power" claim
  asks for.

    python -m paper.stats_b3_representation_probes
"""
import csv
import os
from collections import defaultdict

from paper import config
from paper.stats_analysis import holm_bonferroni, paired_comparison_from_dicts, save_results

RESULTS_DIR = config.RESULTS_DIR
PERFOLD = os.path.join(RESULTS_DIR, "b3_representation_probes_perfold.csv")


def load_grouped():
    data = defaultdict(lambda: defaultdict(dict))  # data[protocol][row][metric] = {subject: val}
    with open(PERFOLD, newline="") as f:
        for r in csv.DictReader(f):
            protocol, row, subj = r["protocol"], r["row"], int(r["subject"])
            for metric in ("accuracy", "kappa"):
                data[protocol][row].setdefault(metric, {})[subj] = float(r[metric])
    return data


def main():
    data = load_grouped()
    family1, family2 = [], []

    for protocol in ("in_distribution", "cross_subject"):
        for metric in ("accuracy", "kappa"):
            trained = data[protocol]["mae_only_trained"][metric]
            random_ = data[protocol]["mae_only_random_init"][metric]
            family1.append(paired_comparison_from_dicts(
                f"F1_{protocol}_256d_trained_vs_random_{metric}", random_, trained))

            trained_lda = data[protocol]["mae_trained_lda"][metric]
            random_lda = data[protocol]["mae_random_lda"][metric]
            family1.append(paired_comparison_from_dicts(
                f"F1_{protocol}_3d-LDA_trained_vs_random_{metric}", random_lda, trained_lda))

            bandpower = data[protocol]["log_bandpower"][metric]
            family2.append(paired_comparison_from_dicts(
                f"F2_{protocol}_trained256d_vs_bandpower44d_{metric}", bandpower, trained))

            tangent = data[protocol]["tangent_space_cov"][metric]
            family2.append(paired_comparison_from_dicts(
                f"F2_{protocol}_trained256d_vs_tangentspace253d_{metric}", tangent, trained))

    family1 = holm_bonferroni(family1)
    family2 = holm_bonferroni(family2)

    print("\n=== FAMILY 1: strict same-dimensionality (trained MAE vs random-init MAE) ===")
    for r in family1:
        print(f"  {r['comparison']}: diff={r['mean_diff_pp']:+.2f}pp p={r['wilcoxon_p']:.4f} "
              f"Holm-sig={r['holm_significant']}")
    save_results(family1, "b3_family1_trained_vs_random.csv")

    print("\n=== FAMILY 2: cross-dimensionality (trained MAE vs handcrafted unsupervised) ===")
    for r in family2:
        print(f"  {r['comparison']}: diff={r['mean_diff_pp']:+.2f}pp p={r['wilcoxon_p']:.4f} "
              f"Holm-sig={r['holm_significant']}")
    save_results(family2, "b3_family2_trained_vs_handcrafted.csv")


if __name__ == "__main__":
    main()
