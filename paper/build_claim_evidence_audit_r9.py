"""Extends reports/claim_evidence_audit.csv after fixing a standard-deviation-convention bug in
Table~\\ref{tab:b1-fair-nested} (the "fair nested search" table): its BCI-IV 2a and PhysioNet30
rows had been computed with ddof=1 (sample std, pandas' .std() default) while Cho2017's rows, and
every other std reported elsewhere in this manuscript (Table~\\ref{tab:main-results},
Table~\\ref{tab:allmethods}), use ddof=0 (population std). Both are legitimate statistics, but
mixing them within one manuscript, and even within rows of the same table, is an internal
inconsistency -- not a genuine protocol difference -- so this fixes all 8 affected cells (BCI-IV
2a x 4 rows, PhysioNet30 x 4 rows) to ddof=0, matching the paper's dominant convention. Cho2017's 4
rows were already ddof=0 and are reverified here unchanged, for completeness.

    python -m paper.build_claim_evidence_audit_r9
"""
import csv
import os

import pandas as pd

RESULTS_DIR = "paper/results"
OUT_PATH = "reports/claim_evidence_audit.csv"
FIELDNAMES = ["claim_id", "manuscript_claim", "section", "result_file", "script", "config",
              "prediction_artifact", "stats_script", "verification_status", "discrepancy_or_limitation"]

SECTION = "tab:b1-fair-nested (std-convention correction, ddof=1 -> ddof=0)"

ROWS = []

# (dataset, column, claimed_mean, claimed_std_ddof0)
CLAIMS = [
    ("bci2a", "default_fgmdm_accuracy", 47.45, 13.42),
    ("bci2a", "nested_fgmdm_accuracy", 49.44, 14.63),
    ("bci2a", "nested_mekt_accuracy", 49.59, 14.43),
    ("bci2a", "ensemble_accuracy", 50.73, 14.60),
    ("cho2017", "default_fgmdm_accuracy", 63.00, 10.84),
    ("cho2017", "nested_fgmdm_accuracy", 66.72, 10.14),
    ("cho2017", "nested_mekt_accuracy", 65.98, 10.98),
    ("cho2017", "ensemble_accuracy", 66.38, 10.92),
    ("physionet30", "default_fgmdm_accuracy", 47.38, 10.21),
    ("physionet30", "nested_fgmdm_accuracy", 53.01, 12.92),
    ("physionet30", "nested_mekt_accuracy", 52.25, 16.53),
    ("physionet30", "ensemble_accuracy", 53.15, 16.97),
]


def main():
    if not os.path.exists(OUT_PATH):
        raise FileNotFoundError(
            f"{OUT_PATH} does not exist -- run the earlier build_claim_evidence_audit scripts "
            f"first; this script appends to that CSV, it does not replace it.")

    for dataset, col, claimed_mean, claimed_std in CLAIMS:
        df = pd.read_csv(os.path.join(RESULTS_DIR, f"b1_fair_nested_search_{dataset}.csv"))
        a = df[col]
        actual_mean = a.mean() * 100
        actual_std = a.std(ddof=0) * 100
        ok = abs(actual_mean - claimed_mean) < 0.02 and abs(actual_std - claimed_std) < 0.02
        ROWS.append({
            "claim_id": f"b1fair_ddof0_{dataset}_{col}",
            "manuscript_claim": f"Table~ref{{tab:b1-fair-nested}}: {dataset}/{col} = {claimed_mean}%+/-{claimed_std}% (ddof=0)",
            "section": SECTION,
            "result_file": f"paper/results/b1_fair_nested_search_{dataset}.csv",
            "script": f"pandas .mean()*100 and .std(ddof=0)*100 on column '{col}'",
            "config": f"n={len(a)}",
            "prediction_artifact": f"paper/results/b1_fair_nested_search_{dataset}.csv",
            "stats_script": "",
            "verification_status": "VERIFIED" if ok else "MISMATCH",
            "discrepancy_or_limitation": "" if ok else f"recomputed mean={actual_mean:.4f}% std={actual_std:.4f}% vs claimed mean={claimed_mean}% std={claimed_std}%",
        })

    with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writerows(ROWS)
    n_total = len(ROWS)
    n_failed = sum(1 for r in ROWS if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"))
    print(f"Appended {n_total} std-convention-fix claim rows to {OUT_PATH}")
    print(f"{n_total - n_failed}/{n_total} not-failed; {n_failed} MISMATCH/FAIL")
    for r in ROWS:
        if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"):
            print(f"  - {r['claim_id']}: {r['verification_status']} :: {r['discrepancy_or_limitation']}")


if __name__ == "__main__":
    main()
