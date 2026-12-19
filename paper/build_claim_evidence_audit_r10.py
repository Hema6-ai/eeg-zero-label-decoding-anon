"""Extends reports/claim_evidence_audit.csv to cover Table~\\ref{tab:b2-ablation}'s newly-recovered
R2 (tuned-only) and R3 (+best window) rows, and the corrected PhysioNet30 ddof=0 standard
deviations in that same table (R1/R4/R7 had previously been computed with ddof=1 in this table
specifically, inconsistent with Cho2017's rows in the same table and with the paper's dominant
ddof=0 convention already fixed for a different table, tab:b1-fair-nested, in
build_claim_evidence_audit_r9.py). Also verifies the step-wise paired-test deltas and
per-dataset Holm-corrected p-values (m=3: R1->R2, R2->R3, R3->R4) added to the surrounding prose.

This round was triggered by reconciling an externally-produced "items requiring final
verification" checklist (supplied by the user) against the live manuscript -- most of that
checklist's suspicions turned out to already be correct on inspection (e.g. Table 3's PhysioNet
Holm p=0.5234 for ensemble-vs-default-FgMDM was independently re-verified here against the
5-comparison-family Holm procedure already audited in build_claim_evidence_audit_r4.py, and found
correct; only the surrounding prose at "ensemble-vs-default comparisons survive Holm correction"
overclaimed for PhysioNet and was corrected directly in the .tex, no new audit row needed since no
new number was introduced). The two genuine additions below are the only new claims from this round
that introduce new numbers into the manuscript.

    python -m paper.build_claim_evidence_audit_r10
"""
import csv
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")

RESULTS_DIR = "paper/results"
OUT_PATH = "reports/claim_evidence_audit.csv"
FIELDNAMES = ["claim_id", "manuscript_claim", "section", "result_file", "script", "config",
              "prediction_artifact", "stats_script", "verification_status", "discrepancy_or_limitation"]

SECTION = "tab:b2-ablation (R2/R3 recovery + PhysioNet30 ddof=0 fix)"
B2_SCRIPT = "paper/eval_b2_ensemble_ablation.py"

ROWS = []


def check(claim_id, manuscript_claim, result_file, config, actual, claimed, tol=0.02):
    ok = abs(actual - claimed) < tol
    ROWS.append({
        "claim_id": claim_id,
        "manuscript_claim": manuscript_claim,
        "section": SECTION,
        "result_file": result_file,
        "script": B2_SCRIPT,
        "config": config,
        "prediction_artifact": result_file,
        "stats_script": "scipy.stats.wilcoxon + manual Holm step-down (m=3)",
        "verification_status": "VERIFIED" if ok else "MISMATCH",
        "discrepancy_or_limitation": "" if ok else f"recomputed={actual:.4f} vs claimed={claimed}",
    })


# (dataset, column, claimed_mean, claimed_std_ddof0)
POINT_CLAIMS = [
    ("bci2a", "r2_tuned_default_acc", 48.46, None),
    ("bci2a", "r3_tuned_bestwindow_acc", 50.83, None),
    ("cho2017", "r2_tuned_default_acc", 63.71, 9.49),
    ("cho2017", "r3_tuned_bestwindow_acc", 68.07, 10.46),
    ("physionet30", "r2_tuned_default_acc", 48.41, 13.22),
    ("physionet30", "r3_tuned_bestwindow_acc", 53.37, 15.20),
    # Corrected ddof=0 stds for the pre-existing R1/R4/R7 PhysioNet30 cells (previously ddof=1)
    ("physionet30", "r1_untuned_default_acc", 45.78, 11.32),
    ("physionet30", "r4_tuned_bestwindowest_acc", 55.03, 15.19),
    ("physionet30", "r7_mekt_ensemble_acc", 49.84, 16.45),
]

for dataset, col, claimed_mean, claimed_std in POINT_CLAIMS:
    df = pd.read_csv(os.path.join(RESULTS_DIR, f"b2_ensemble_ablation_{dataset}.csv"))
    a = df[col]
    actual_mean = a.mean() * 100
    check(f"b2_r10_{dataset}_{col}_mean", f"Table b2-ablation: {dataset}/{col} mean = {claimed_mean}%",
          f"paper/results/b2_ensemble_ablation_{dataset}.csv", f"n={len(a)}", actual_mean, claimed_mean, tol=0.02)
    if claimed_std is not None:
        actual_std = a.std(ddof=0) * 100
        check(f"b2_r10_{dataset}_{col}_std", f"Table b2-ablation: {dataset}/{col} std(ddof=0) = {claimed_std}%",
              f"paper/results/b2_ensemble_ablation_{dataset}.csv", f"n={len(a)}", actual_std, claimed_std, tol=0.02)

# Step-wise deltas and per-dataset Holm-corrected p-values (m=3: R1->R2, R2->R3, R3->R4)
STEP_CLAIMS = {
    "bci2a": {"R1->R2": (2.20, 0.0742), "R2->R3": (2.37, 0.0586), "R3->R4": (1.60, 0.0586)},
    "cho2017": {"R1->R2": (0.42, 0.1948), "R2->R3": (4.36, 0.0001), "R3->R4": (0.54, 0.0001)},
    "physionet30": {"R1->R2": (2.62, 0.0101), "R2->R3": (4.97, 0.0004), "R3->R4": (1.66, 0.0101)},
}
COLS = {"R1": "r1_untuned_default_acc", "R2": "r2_tuned_default_acc",
        "R3": "r3_tuned_bestwindow_acc", "R4": "r4_tuned_bestwindowest_acc"}

for dataset, steps in STEP_CLAIMS.items():
    df = pd.read_csv(os.path.join(RESULTS_DIR, f"b2_ensemble_ablation_{dataset}.csv"))
    names = list(steps.keys())
    raw_ps = []
    deltas = []
    for name in names:
        a_name, b_name = name.split("->")
        x = df[COLS[a_name]]
        y = df[COLS[b_name]]
        delta = (y - x).mean() * 100
        try:
            _, p = wilcoxon(y, x)
        except Exception:
            p = float("nan")
        raw_ps.append(p)
        deltas.append(delta)
    m = len(raw_ps)
    order = np.argsort(raw_ps)
    holm = [None] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, raw_ps[idx] * (m - rank))
        holm[idx] = min(running_max, 1.0)
    for i, name in enumerate(names):
        claimed_delta, claimed_holm = steps[name]
        check(f"b2_r10_{dataset}_{name}_delta", f"Table b2-ablation step {dataset} {name} delta = {claimed_delta}pp",
              f"paper/results/b2_ensemble_ablation_{dataset}.csv", f"n={len(df)}", deltas[i], claimed_delta, tol=0.02)
        check(f"b2_r10_{dataset}_{name}_holm", f"Table b2-ablation step {dataset} {name} Holm(m=3) p = {claimed_holm}",
              f"paper/results/b2_ensemble_ablation_{dataset}.csv", f"n={len(df)}", holm[i], claimed_holm, tol=0.002)


def main():
    if not os.path.exists(OUT_PATH):
        raise FileNotFoundError(
            f"{OUT_PATH} does not exist -- run the earlier build_claim_evidence_audit scripts "
            f"first; this script appends to that CSV, it does not replace it.")

    with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writerows(ROWS)
    n_total = len(ROWS)
    n_failed = sum(1 for r in ROWS if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"))
    print(f"Appended {n_total} r10 claim rows to {OUT_PATH}")
    print(f"{n_total - n_failed}/{n_total} not-failed; {n_failed} MISMATCH/FAIL")
    for r in ROWS:
        if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"):
            print(f"  - {r['claim_id']}: {r['verification_status']} :: {r['discrepancy_or_limitation']}")


if __name__ == "__main__":
    main()
