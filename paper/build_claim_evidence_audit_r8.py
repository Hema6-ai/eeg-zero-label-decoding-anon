"""Extends reports/claim_evidence_audit.csv with the validation-split-size claims added to
Section 13.4 and RESPONSE_TO_REVIEWER_BqRQ.md, Weakness 3(a), after discovering the manuscript had
been describing the C1 equal-budget search's validation set incorrectly (as a single representative
held-out subject) when paper/eval_c1_equal_budget_tuning.py actually implements, and the task's own
docstring requires, a larger subject-level split (>=20% of source subjects, floor of 2). This
script verifies the manuscript's claimed validation-subject counts (2/8, 6/29, 22/108, 10/51)
against the actual search script's subject_level_val_split function, not against a result CSV (the
search script does not log validation-subject counts into its output CSVs).

    python -m paper.build_claim_evidence_audit_r8
"""
import csv
import os
import sys

sys.path.insert(0, os.getcwd())
from paper.eval_c1_equal_budget_tuning import subject_level_val_split  # noqa: E402

OUT_PATH = "reports/claim_evidence_audit.csv"
FIELDNAMES = ["claim_id", "manuscript_claim", "section", "result_file", "script", "config",
              "prediction_artifact", "stats_script", "verification_status", "discrepancy_or_limitation"]

SECTION = "sec:e1-architectures-equalbudget (validation-split-size correction)"
SCRIPT = "paper/eval_c1_equal_budget_tuning.py::subject_level_val_split"

ROWS = []

CLAIMS = [
    ("bci2a", 8, 2),
    ("physionet30", 29, 6),
    ("physionet_full", 108, 22),
    ("cho2017", 51, 10),
]


def main():
    if not os.path.exists(OUT_PATH):
        raise FileNotFoundError(
            f"{OUT_PATH} does not exist -- run the earlier build_claim_evidence_audit scripts "
            f"first; this script appends to that CSV, it does not replace it.")

    for dataset, n_source, claimed_n_val in CLAIMS:
        train, val = subject_level_val_split(list(range(n_source)))
        actual_n_val = len(val)
        actual_n_train = len(train)
        ok = actual_n_val == claimed_n_val and actual_n_train == n_source - claimed_n_val
        ROWS.append({
            "claim_id": f"equalbudget_valsplit_{dataset}",
            "manuscript_claim": f"Section 13.4 / letter W3(a): {dataset} equal-budget search validation split is {claimed_n_val}/{n_source} source subjects",
            "section": SECTION,
            "result_file": "-- (deterministic function call, not a result CSV)",
            "script": SCRIPT,
            "config": f"n_source={n_source}, VAL_FRACTION=0.2, VAL_MIN_SUBJECTS=2, seed=2026",
            "prediction_artifact": "-- (recomputed live from the search script's own function)",
            "stats_script": "",
            "verification_status": "VERIFIED" if ok else "MISMATCH",
            "discrepancy_or_limitation": "" if ok else f"recomputed n_val={actual_n_val}, n_train={actual_n_train} vs claimed n_val={claimed_n_val}",
        })

    with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writerows(ROWS)
    n_total = len(ROWS)
    n_failed = sum(1 for r in ROWS if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"))
    print(f"Appended {n_total} validation-split claim rows to {OUT_PATH}")
    print(f"{n_total - n_failed}/{n_total} not-failed; {n_failed} MISMATCH/FAIL")
    for r in ROWS:
        if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"):
            print(f"  - {r['claim_id']}: {r['verification_status']} :: {r['discrepancy_or_limitation']}")


if __name__ == "__main__":
    main()
