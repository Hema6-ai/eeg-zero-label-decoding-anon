"""Reviewer BqRQ, Round 9, Task C2: ShallowFBCSPNet and ATCNet at the full PhysioNet population.

Task as given (verbatim): "ShallowFBCSPNet and ATCNet at the full PhysioNet population (3 seeds,
EA on, default window, tuned configuration from C1). If infeasible, say so and soften every claim
about them to n=30."

This task does NOT need a new training loop: paper/eval_c1_equal_budget_tuning.py's own
`run_final()` stage, invoked for arch in {shallowfbcspnet, atcnet} and dataset="physionet_full",
already implements exactly this cell (C1's tuned configuration, 3 seeds [42, 0, 123] for
dataset="physionet_full" per C1_SEEDS_BY_DATASET, EA on, the default (0.0, 3.0) window). Run that
first:

    python -m paper.eval_c1_equal_budget_tuning --stage search --archs shallowfbcspnet,atcnet --datasets physionet_full
    python -m paper.eval_c1_equal_budget_tuning --stage final  --archs shallowfbcspnet,atcnet --datasets physionet_full

This script is a thin aggregator/reporter on top of that: it reads C1's per-seed result CSVs,
checks completeness against the full 109-subject population, and:
  - if BOTH architectures completed all 3 seeds x (up to) 109 folds each, writes the C2 summary
    CSV with per-seed and seed-averaged accuracy/kappa plus Holm-corrected paired comparisons
    against the existing PhysioNet-full baselines (EA+FgMDM, MEKT-lite, the full ensemble,
    EEGNetv4+EA at the same scale);
  - if infeasible (a Kaggle run times out, quota runs out, etc. before completion), this script
    says so explicitly (prints and writes a one-line disclosure file,
    paper/results/c2_infeasibility_notice.txt) rather than silently reporting a partial result as
    if it were the full population, per the task's own documented fallback.

    python -m paper.eval_c2_full_physionet_shallow_atcnet
"""
import csv
import os

import numpy as np

from paper import config
from paper.eval_c1_equal_budget_tuning import _load_final_done, SEEDS_BY_DATASET, set_data_subjects
from paper.stats_analysis import paired_comparison_from_dicts, holm_bonferroni, save_results

RESULTS_DIR = config.RESULTS_DIR
ARCHS = ["shallowfbcspnet", "atcnet"]
DATASET = "physionet_full"

BASELINE_PATHS = {
    "EA+FgMDM": os.path.join(RESULTS_DIR, "physionet_comprehensive_ea_fgmdm.csv"),
    "MEKT-lite": os.path.join(RESULTS_DIR, "physionet_comprehensive_mekt_default.csv"),
    "8-member ensemble": os.path.join(RESULTS_DIR, "physionet_full_pipeline_109.csv"),
    "EEGNetv4+EA": None,  # filled in below from eval_e1_eegnet_physionet_full.py's own output
}


def load_baseline_dict(path, restrict_to=None):
    if path is None or not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        subj_col = "held_out_subject" if "held_out_subject" in reader.fieldnames else "held_out"
        d = {int(r[subj_col]): float(r["accuracy"]) for r in reader}
    if restrict_to is not None:
        d = {s: v for s, v in d.items() if s in restrict_to}
    return d


def eegnetv4_physionet_full_dict(seed=42):
    path = os.path.join(RESULTS_DIR, f"e1_eegnetv4_ea_default_seed{seed}_physionet_full.csv")
    return load_baseline_dict(path)


def main():
    full_subjects = set_data_subjects(DATASET)
    n_full = len(full_subjects)
    required_seeds = SEEDS_BY_DATASET[DATASET]

    completeness = {}
    for arch in ARCHS:
        per_seed = {}
        for seed in required_seeds:
            done = _load_final_done(arch, DATASET, seed)
            per_seed[seed] = done
        completeness[arch] = per_seed

    all_complete = all(
        len(completeness[arch][seed]) >= n_full
        for arch in ARCHS for seed in required_seeds
    )

    if not all_complete:
        msg_lines = [f"C2 INFEASIBLE AT FULL n={n_full}: at least one (architecture, seed) cell did "
                      f"not complete. Per-cell fold counts (required {n_full} each):"]
        for arch in ARCHS:
            for seed in required_seeds:
                n_done = len(completeness[arch][seed])
                msg_lines.append(f"  {arch} seed={seed}: {n_done}/{n_full} folds")
        msg_lines.append("Per task C2's own documented fallback: every claim about ShallowFBCSPNet "
                          "and ATCNet at this scale must be softened to n=30 (the physionet30 "
                          "subset already covered by paper/eval_c1_equal_budget_tuning.py and "
                          "reported in the main E1 architecture-comparison section) until this "
                          "completes.")
        notice = "\n".join(msg_lines)
        print(notice, flush=True)
        with open(os.path.join(RESULTS_DIR, "c2_infeasibility_notice.txt"), "w") as f:
            f.write(notice + "\n")
        return

    summary_rows = []
    comparison_results = []
    for arch in ARCHS:
        seed_means = []
        seed42_dict = None
        for seed in required_seeds:
            done = completeness[arch][seed]
            accs = np.array([float(r["accuracy"]) for r in done.values()])
            seed_means.append(float(accs.mean()))
            if seed == 42:
                seed42_dict = {s: float(r["accuracy"]) for s, r in done.items()}
        mean_acc = float(np.mean(seed_means))
        std_acc = float(np.std(seed_means))
        summary_rows.append({
            "arch": arch, "dataset": DATASET, "n_subjects": n_full,
            "seed42_accuracy": seed_means[0], "mean_accuracy_across_seeds": mean_acc,
            "std_accuracy_across_seeds": std_acc, "n_seeds": len(required_seeds),
        })
        print(f"=== [{DATASET}/{arch}] seed42={seed_means[0]*100:.2f}% "
              f"mean({len(required_seeds)} seeds)={mean_acc*100:.2f}% +/- {std_acc*100:.2f}% ===",
              flush=True)

        baseline_paths = dict(BASELINE_PATHS)
        baseline_paths["EEGNetv4+EA"] = os.path.join(
            RESULTS_DIR, "e1_eegnetv4_ea_default_seed42_physionet_full.csv")
        for baseline_name, path in baseline_paths.items():
            baseline_dict = load_baseline_dict(path, restrict_to=set(full_subjects))
            if baseline_dict is None or seed42_dict is None:
                continue
            result = paired_comparison_from_dicts(
                f"physionet_full/{arch} vs {baseline_name}", baseline_dict, seed42_dict)
            if result is not None:
                result.update({"dataset": DATASET, "arch": arch, "baseline": baseline_name})
                comparison_results.append(result)

    summary_path = os.path.join(RESULTS_DIR, "c2_full_physionet_shallow_atcnet_summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Wrote {len(summary_rows)} summary rows to {summary_path}", flush=True)

    if comparison_results:
        comparison_results = holm_bonferroni(comparison_results)
        save_results(comparison_results, "c2_full_physionet_shallow_atcnet_comparisons.csv")
        n_sig = sum(1 for r in comparison_results if r.get("holm_significant"))
        print(f"Wrote {len(comparison_results)} comparisons ({n_sig} Holm-significant) to "
              f"{os.path.join(RESULTS_DIR, 'c2_full_physionet_shallow_atcnet_comparisons.csv')}",
              flush=True)


if __name__ == "__main__":
    main()
