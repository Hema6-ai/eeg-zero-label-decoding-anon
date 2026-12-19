"""Resolves the LIMITATION row logged in build_claim_evidence_audit_r11.py
(claim_id "cho2017_kappa_eegnetv4_ea_LIMITATION") for the EEGNetv4+EA row of
Table~\\ref{tab:cho2017}.

_r11 could only locate a 3-seed ({0,42,123}) equal-budget EEGNetv4 Cho2017 result set
(c1_final_eegnetv4_cho2017_seed{0,42,123}.csv), which seed-averaged to 68.94%, not the
manuscript's stated 68.68% -- so no kappa was added for that row and the gap was disclosed
as a limitation instead of fabricated.

On a closer search, the correct 5-seed file set was found under a different naming
convention: paper/results/e5_best_cnn_eegnetv4_ea_seed{42,0,123,21,7}.csv (52 rows each,
columns held_out_subject/accuracy/kappa). Averaging per-subject across all 5 seeds, then
across the 52 subjects, reproduces the manuscript's stated 68.68% +- 12.99% accuracy exactly,
and gives kappa = 0.374 +- 0.260 -- now added to the table. This script verifies that number
directly against those five CSVs (not against the _r11 limitation's incorrect 3-seed file set,
which remains a correct description of what _r11 itself found at the time).

    python -m paper.build_claim_evidence_audit_r12
"""
import csv
import os

import pandas as pd

RESULTS_DIR = "paper/results"
OUT_PATH = "reports/claim_evidence_audit.csv"
FIELDNAMES = ["claim_id", "manuscript_claim", "section", "result_file", "script", "config",
              "prediction_artifact", "stats_script", "verification_status", "discrepancy_or_limitation"]

SECTION = "tab:cho2017 (EEGNetv4+EA kappa, resolving r11's LIMITATION row)"
SEEDS = (42, 0, 123, 21, 7)

ROWS = []

dfs = []
for s in SEEDS:
    path = os.path.join(RESULTS_DIR, f"e5_best_cnn_eegnetv4_ea_seed{s}.csv")
    df = pd.read_csv(path).set_index("held_out_subject")
    dfs.append(df)

acc = pd.concat([d["accuracy"] for d in dfs], axis=1)
kap = pd.concat([d["kappa"] for d in dfs], axis=1)
per_subject_acc = acc.mean(axis=1)
per_subject_kappa = kap.mean(axis=1)

recomputed_acc = per_subject_acc.mean() * 100 if per_subject_acc.mean() <= 1 else per_subject_acc.mean()
recomputed_acc_std = per_subject_acc.std(ddof=0) * 100 if per_subject_acc.mean() <= 1 else per_subject_acc.std(ddof=0)
recomputed_kappa = per_subject_kappa.mean()
recomputed_kappa_std = per_subject_kappa.std(ddof=0)

claimed_acc, claimed_acc_std = 68.68, 12.99
claimed_kappa = 0.374

ok = (
    abs(recomputed_acc - claimed_acc) < 0.01
    and abs(recomputed_acc_std - claimed_acc_std) < 0.01
    and abs(recomputed_kappa - claimed_kappa) < 0.001
    and len(acc) == 52
)

ROWS.append({
    "claim_id": "cho2017_kappa_eegnetv4_ea_RESOLVED",
    "manuscript_claim": (
        f"Table cho2017: EEGNetv4+EA accuracy={claimed_acc}% +- {claimed_acc_std}%, "
        f"kappa={claimed_kappa} (5-seed per-subject-then-across-subject average)"
    ),
    "section": SECTION,
    "result_file": "paper/results/e5_best_cnn_eegnetv4_ea_seed{42,0,123,21,7}.csv",
    "script": "e5_best_cnn_push (Kaggle, 52-subject Cho2017 LOSO, EA on, 5 seeds)",
    "config": f"n=52 subjects, seeds={SEEDS}",
    "prediction_artifact": "paper/results/e5_best_cnn_eegnetv4_ea_seed{42,0,123,21,7}.csv",
    "stats_script": "",
    "verification_status": "VERIFIED" if ok else "MISMATCH",
    "discrepancy_or_limitation": (
        ""
        if ok
        else (
            f"recomputed acc={recomputed_acc:.4f}% +- {recomputed_acc_std:.4f}%, "
            f"kappa={recomputed_kappa:.4f} +- {recomputed_kappa_std:.4f} "
            f"vs claimed acc={claimed_acc}% +- {claimed_acc_std}%, kappa={claimed_kappa}; "
            f"n_subjects_found={len(acc)}"
        )
    ),
})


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
    print(f"Appended {n_total} r12 claim rows to {OUT_PATH}")
    print(f"{n_total - n_failed}/{n_total} not-failed/not-mismatch; {n_failed} MISMATCH/FAIL")
    for r in ROWS:
        print(f"  - {r['claim_id']}: {r['verification_status']}")


if __name__ == "__main__":
    main()
