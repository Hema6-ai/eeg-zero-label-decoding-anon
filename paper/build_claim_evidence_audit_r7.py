"""Extends reports/claim_evidence_audit.csv with the new Table~\\ref{tab:equalbudgetsmall} numbers
added to sec:e1-architectures-equalbudget in response to the FINAL TMLR ROUND audit: the same
8-trial equal-budget search, already run and on disk in
paper/results/c1_equal_budget_tuning_summary_bci2a_physionet30.csv, applied at the original,
smaller BCI-IV 2a (n=9) and PhysioNet30 (n=30) scales. No new experiments were run for this
script; it only verifies manuscript numbers against that existing CSV.

    python -m paper.build_claim_evidence_audit_r7
"""
import csv
import os

import pandas as pd

RESULTS_DIR = "paper/results"
OUT_PATH = "reports/claim_evidence_audit.csv"
FIELDNAMES = ["claim_id", "manuscript_claim", "section", "result_file", "script", "config",
              "prediction_artifact", "stats_script", "verification_status", "discrepancy_or_limitation"]

SECTION = "sec:e1-architectures-equalbudget, Table~ref{tab:equalbudgetsmall} (n=9/n=30 equal-budget check)"
RESULT_FILE = "paper/results/c1_equal_budget_tuning_summary_bci2a_physionet30.csv"

ROWS = []


def check(claim_id, claim_text, actual_mean, claimed_mean, actual_std, claimed_std, tol=0.02):
    ok_mean = abs(actual_mean - claimed_mean) < tol
    ok_std = abs(actual_std - claimed_std) < tol
    ok = ok_mean and ok_std
    discrepancy = ""
    if not ok:
        discrepancy = f"recomputed mean={actual_mean:.4f}% std={actual_std:.4f}% vs claimed mean={claimed_mean}% std={claimed_std}%"
    ROWS.append({
        "claim_id": claim_id,
        "manuscript_claim": claim_text,
        "section": SECTION,
        "result_file": RESULT_FILE,
        "script": "paper/eval_c1_equal_budget_tuning.py (same 8-trial search as Table~ref{tab:equalbudget}, run at bci2a/physionet30 scale)",
        "config": "mean_test_accuracy / std_test_accuracy columns, 5 seeds",
        "prediction_artifact": RESULT_FILE,
        "stats_script": "",
        "verification_status": "VERIFIED" if ok else "MISMATCH",
        "discrepancy_or_limitation": discrepancy,
    })


def main():
    if not os.path.exists(OUT_PATH):
        raise FileNotFoundError(
            f"{OUT_PATH} does not exist -- run the earlier build_claim_evidence_audit scripts "
            f"first; this script appends to that CSV, it does not replace it.")

    df = pd.read_csv(RESULT_FILE)

    claims = [
        ("eegnetv4", "bci2a", 46.14, 0.66),
        ("eegnetv4", "physionet30", 43.58, 1.38),
        ("shallowfbcspnet", "bci2a", 46.09, 0.83),
        ("shallowfbcspnet", "physionet30", 44.41, 0.62),
        ("atcnet", "bci2a", 46.49, 0.37),
        ("atcnet", "physionet30", 39.45, 0.69),
        ("spdnet_matched", "bci2a", 47.11, 0.57),
        ("spdnet_matched", "physionet30", 45.80, 0.30),
    ]

    for arch, dataset, claimed_mean, claimed_std in claims:
        row = df[(df["arch"] == arch) & (df["dataset"] == dataset)]
        if len(row) != 1:
            ROWS.append({
                "claim_id": f"equalbudgetsmall_{arch}_{dataset}",
                "manuscript_claim": f"Table~ref{{tab:equalbudgetsmall}}: {arch} at {dataset}: {claimed_mean}%+/-{claimed_std}%",
                "section": SECTION,
                "result_file": RESULT_FILE,
                "script": "",
                "config": "",
                "prediction_artifact": RESULT_FILE,
                "stats_script": "",
                "verification_status": "ROW_NOT_FOUND",
                "discrepancy_or_limitation": f"expected exactly 1 row for arch={arch},dataset={dataset}, found {len(row)}",
            })
            continue
        actual_mean = float(row["mean_test_accuracy"].iloc[0]) * 100
        actual_std = float(row["std_test_accuracy"].iloc[0]) * 100
        check(f"equalbudgetsmall_{arch}_{dataset}",
              f"Table~ref{{tab:equalbudgetsmall}}: {arch} at {dataset}: {claimed_mean}%+/-{claimed_std}%",
              actual_mean, claimed_mean, actual_std, claimed_std)

    # Delta claims computed from the untuned baselines already in the manuscript
    # (Table~ref{tab:e1-architectures}: EEGNetv4/ShallowFBCSPNet/ATCNet seed-42 single run;
    # Table~ref{tab:spdnetmatched}: SPDNet (matched) seed-42 single run).
    untuned = {
        ("eegnetv4", "bci2a"): 46.78,
        ("eegnetv4", "physionet30"): 45.41,
        ("shallowfbcspnet", "bci2a"): 46.84,
        ("shallowfbcspnet", "physionet30"): 42.62,
        ("atcnet", "bci2a"): 46.22,
        ("atcnet", "physionet30"): 35.50,
        ("spdnet_matched", "bci2a"): 45.64,
        ("spdnet_matched", "physionet30"): 45.30,
    }
    claimed_deltas = {
        ("eegnetv4", "bci2a"): -0.64,
        ("eegnetv4", "physionet30"): -1.83,
        ("shallowfbcspnet", "bci2a"): -0.75,
        ("shallowfbcspnet", "physionet30"): 1.79,
        ("atcnet", "bci2a"): 0.27,
        ("atcnet", "physionet30"): 3.95,
        ("spdnet_matched", "bci2a"): 1.47,
        ("spdnet_matched", "physionet30"): 0.50,
    }
    for (arch, dataset), base in untuned.items():
        row = df[(df["arch"] == arch) & (df["dataset"] == dataset)]
        tuned_mean = float(row["mean_test_accuracy"].iloc[0]) * 100
        delta = tuned_mean - base
        claimed_delta = claimed_deltas[(arch, dataset)]
        ok = abs(delta - claimed_delta) < 0.02
        ROWS.append({
            "claim_id": f"equalbudgetsmall_delta_{arch}_{dataset}",
            "manuscript_claim": f"{arch} at {dataset}: tuned-vs-untuned delta {claimed_delta:+.2f}pp",
            "section": SECTION,
            "result_file": RESULT_FILE,
            "script": "tuned mean_test_accuracy minus untuned seed-42 accuracy already reported in Table~ref{tab:e1-architectures}/Table~ref{tab:spdnetmatched}",
            "config": "",
            "prediction_artifact": RESULT_FILE,
            "stats_script": "",
            "verification_status": "VERIFIED" if ok else "MISMATCH",
            "discrepancy_or_limitation": "" if ok else f"recomputed delta={delta:.4f}pp vs claimed {claimed_delta}pp",
        })

    with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writerows(ROWS)
    n_total = len(ROWS)
    n_failed = sum(1 for r in ROWS if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"))
    print(f"Appended {n_total} equal-budget-small claim rows to {OUT_PATH}")
    print(f"{n_total - n_failed}/{n_total} not-failed; {n_failed} MISMATCH/FAIL")
    for r in ROWS:
        if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"):
            print(f"  - {r['claim_id']}: {r['verification_status']} :: {r['discrepancy_or_limitation']}")


if __name__ == "__main__":
    main()
