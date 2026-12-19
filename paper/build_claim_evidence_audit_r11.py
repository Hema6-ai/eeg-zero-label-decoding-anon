"""Extends reports/claim_evidence_audit.csv to cover the kappa column newly added to
Table~\\ref{tab:cho2017} (the Cho2017 FgMDM/MEKT-lite/ensemble comparison table), reconciling
checklist item 06 from the externally-supplied "items requiring final verification" review:
"Use per-subject predictions ... to calculate kappa where unavailable."

On inspection, paper/results/e5_cho2017_summary.csv already contains per-method mean kappa
(computed from real per-subject predictions during the original Cho2017 evaluation run), so the
checklist's implicit premise that kappa was never computed for this table turned out to be
correct for the table's *display* (no kappa column existed) but not for the underlying evidence
(kappa was already computed and just not surfaced). This script verifies the three kappa values
now added to the table (FgMDM, MEKT-lite untuned, 8-member ensemble) against that summary file.

The fourth row, EEGNetv4+EA, could NOT be verified this way: no result file in paper/results/
reproduces its claimed 68.68% seed-averaged accuracy exactly (the only matching-named file set,
the 3-seed equal-budget c1_final_eegnetv4_cho2017_seed{0,42,123}.csv files, seed-averages to
68.94%, not 68.68%, and the manuscript's own prose elsewhere describes this row as a 5-seed
average). Per this project's "do not invent missing numbers" discipline, no kappa was added for
that row, and this discrepancy is logged below as a disclosed LIMITATION, not fabricated as
VERIFIED.

    python -m paper.build_claim_evidence_audit_r11
"""
import csv
import os

import pandas as pd

RESULTS_DIR = "paper/results"
OUT_PATH = "reports/claim_evidence_audit.csv"
FIELDNAMES = ["claim_id", "manuscript_claim", "section", "result_file", "script", "config",
              "prediction_artifact", "stats_script", "verification_status", "discrepancy_or_limitation"]

SECTION = "tab:cho2017 (kappa column added per checklist item 06)"
SCRIPT = "e5_cho2017_summary.csv (pre-existing summary of per-subject predictions)"

ROWS = []

CLAIMS = [
    ("FgMDM", 62.99, 0.260),
    ("MEKT default", 63.29, 0.266),
    ("8-member ensemble", 66.12, 0.322),
]

df = pd.read_csv(os.path.join(RESULTS_DIR, "e5_cho2017_summary.csv"))
for method, claimed_acc, claimed_kappa in CLAIMS:
    row = df[df["method"] == method].iloc[0]
    actual_acc = row["accuracy_mean"] * 100
    actual_kappa = row["kappa_mean"]
    ok = abs(actual_acc - claimed_acc) < 0.02 and abs(actual_kappa - claimed_kappa) < 0.001
    ROWS.append({
        "claim_id": f"cho2017_kappa_{method.replace(' ', '_')}",
        "manuscript_claim": f"Table cho2017: {method} accuracy={claimed_acc}%, kappa={claimed_kappa}",
        "section": SECTION,
        "result_file": "paper/results/e5_cho2017_summary.csv",
        "script": SCRIPT,
        "config": "n=52",
        "prediction_artifact": "paper/results/e5_cho2017_summary.csv",
        "stats_script": "",
        "verification_status": "VERIFIED" if ok else "MISMATCH",
        "discrepancy_or_limitation": "" if ok else f"recomputed acc={actual_acc:.4f}% kappa={actual_kappa:.4f} vs claimed acc={claimed_acc}% kappa={claimed_kappa}",
    })

# Disclosed limitation row for the EEGNetv4+EA row (not fabricated)
eegnet_dfs = [pd.read_csv(os.path.join(RESULTS_DIR, f"c1_final_eegnetv4_cho2017_seed{s}.csv")) for s in (0, 42, 123)]
eegnet_all = pd.concat(eegnet_dfs)
recomputed_eegnet_acc = eegnet_all["accuracy"].mean() * 100
ROWS.append({
    "claim_id": "cho2017_kappa_eegnetv4_ea_LIMITATION",
    "manuscript_claim": "Table cho2017: EEGNetv4+EA accuracy=68.68% (text describes as 5-seed average), kappa not reported",
    "section": SECTION,
    "result_file": "paper/results/c1_final_eegnetv4_cho2017_seed{0,42,123}.csv",
    "script": "paper.eval_c1_equal_budget_tuning (3-seed equal-budget protocol; only matching-named files found)",
    "config": "n=52, 3 seeds found (not 5 as described in prose)",
    "prediction_artifact": "paper/results/c1_final_eegnetv4_cho2017_seed{0,42,123}.csv",
    "stats_script": "",
    "verification_status": "LIMITATION_DISCLOSED",
    "discrepancy_or_limitation": (
        f"3-seed files found seed-average to {recomputed_eegnet_acc:.2f}%, not the manuscript's "
        f"68.68%; no 5-seed Cho2017 EEGNetv4+EA file located in paper/results/ to verify the "
        f"headline number or compute kappa. Manuscript now discloses this gap explicitly below "
        f"Table cho2017 rather than reporting a fabricated kappa; requires the author's original "
        f"5-seed run output to resolve."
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
    print(f"Appended {n_total} r11 claim rows to {OUT_PATH}")
    print(f"{n_total - n_failed}/{n_total} not-failed/not-mismatch; {n_failed} MISMATCH/FAIL")
    for r in ROWS:
        print(f"  - {r['claim_id']}: {r['verification_status']}")


if __name__ == "__main__":
    main()
