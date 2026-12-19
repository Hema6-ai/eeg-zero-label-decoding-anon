"""Extends reports/claim_evidence_audit.csv with the one new set of numbers introduced by the
final text-cleanup pass on Reviewer BqRQ's response (no new experiments; this pass only edited
manuscript/letter text and, for the abstract, computed a paired comparison from already-collected
per-fold data in the existing B1 fair-nested-search result files). The abstract now reports
nested-ensemble vs. nested-FgMDM (both from the B1 fair nested search) per population, replacing
the earlier "+2.49pp edge over default-window FgMDM" framing. Every number here is read directly
from paper/results/b1_fair_nested_search_*.csv, not typed by hand.

    python -m paper.build_claim_evidence_audit_r6
"""
import csv
import os

import pandas as pd
from scipy import stats

RESULTS_DIR = "paper/results"
OUT_PATH = "reports/claim_evidence_audit.csv"
FIELDNAMES = ["claim_id", "manuscript_claim", "section", "result_file", "script", "config",
              "prediction_artifact", "stats_script", "verification_status", "discrepancy_or_limitation"]

SECTION_ABSTRACT = "Abstract, final text-cleanup pass responding to Reviewer BqRQ"

ROWS = []


def check(claim_id, claim_text, section, result_file, config, actual, claimed, tol=0.02):
    ok = abs(actual - claimed) < tol
    ROWS.append({
        "claim_id": claim_id,
        "manuscript_claim": claim_text,
        "section": section,
        "result_file": result_file,
        "script": "paper/eval_b1_fair_nested_search.py (post-hoc pairwise comparison on existing per-fold output, no new runs)",
        "config": config,
        "prediction_artifact": result_file,
        "stats_script": "",
        "verification_status": "VERIFIED" if ok else "MISMATCH",
        "discrepancy_or_limitation": "" if ok else f"recomputed={actual:.4f} vs claimed {claimed}",
    })


# --- Abstract: nested-ensemble vs. nested-FgMDM, B1 fair nested search, all 3 populations ---
DATASETS = [("bci2a", "BCI-IV 2a", 1.29), ("cho2017", "Cho2017", -0.33), ("physionet30", "PhysioNet", 0.14)]

for fname, label, claimed_pp in DATASETS:
    df = pd.read_csv(os.path.join(RESULTS_DIR, f"b1_fair_nested_search_{fname}.csv"))
    fgmdm = df["nested_fgmdm_accuracy"].to_numpy()
    ens = df["ensemble_accuracy"].to_numpy()
    diff_pp = (ens.mean() - fgmdm.mean()) * 100
    check(f"abstract_ensemble_vs_fgmdm_nested_{fname}",
          f"Abstract: nested-ensemble vs. nested-FgMDM at {label}: {claimed_pp:+.2f}pp",
          SECTION_ABSTRACT, f"paper/results/b1_fair_nested_search_{fname}.csv",
          "nested_fgmdm_accuracy vs. ensemble_accuracy columns, paired per outer fold",
          diff_pp, claimed_pp, tol=0.02)
    p = stats.wilcoxon(ens, fgmdm).pvalue
    ok = p > 0.4
    ROWS.append({
        "claim_id": f"abstract_ensemble_vs_fgmdm_nested_{fname}_p",
        "manuscript_claim": f"Abstract: nested-ensemble vs. nested-FgMDM at {label}: p>0.4",
        "section": SECTION_ABSTRACT,
        "result_file": f"paper/results/b1_fair_nested_search_{fname}.csv",
        "script": "paired Wilcoxon signed-rank test, nested_fgmdm_accuracy vs. ensemble_accuracy",
        "config": "",
        "prediction_artifact": f"paper/results/b1_fair_nested_search_{fname}.csv",
        "stats_script": "",
        "verification_status": "VERIFIED" if ok else "MISMATCH",
        "discrepancy_or_limitation": "" if ok else f"p={p:.4f}, not >0.4 as claimed",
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
    print(f"Appended {n_total} final-text-cleanup claim rows to {OUT_PATH}")
    print(f"{n_total - n_failed}/{n_total} not-failed; {n_failed} MISMATCH/FAIL")
    for r in ROWS:
        if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"):
            print(f"  - {r['claim_id']}: {r['verification_status']} :: {r['discrepancy_or_limitation']}")


if __name__ == "__main__":
    main()
