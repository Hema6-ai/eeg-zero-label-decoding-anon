"""Verifies the new LaBraM official-preprocessing full-backbone training-diagnostic numbers
added to Appendix A.11 (sec:appendix-labram-diagnostics), generated on Kaggle GPU
(kaggle_kernel/r9_labram_official_diagnostics/run_kernel.py, subject 1, seed 42) to close the
last "requires author action" item from the reviewer-checklist reconciliation pass (checklist
item 04: full-backbone official-preprocessing training/validation curves and gradient/checkpoint
diagnostics).

    python -m paper.build_claim_evidence_audit_r13
"""
import csv
import json
import os

RESULTS_DIR = "paper/results"
OUT_PATH = "reports/claim_evidence_audit.csv"
FIELDNAMES = ["claim_id", "manuscript_claim", "section", "result_file", "script", "config",
              "prediction_artifact", "stats_script", "verification_status", "discrepancy_or_limitation"]

SECTION = "sec:appendix-labram-diagnostics (official-preprocessing full-backbone diagnostics, checklist item 04)"
RESULT_FILE = "paper/results/labram_official_training_diagnostics.json"
SCRIPT = "kaggle_kernel/r9_labram_official_diagnostics/run_kernel.py (Kaggle GPU, subject 1, seed 42, official preprocessing)"

ROWS = []


def close(a, b, tol=0.005):
    return abs(a - b) < tol


with open(RESULT_FILE) as f:
    d = json.load(f)

tb = d["tiny_batch_overfit"]
pre = d["curve_pretrained_full_subj1_official_preproc"]
rnd = d["curve_random_init_full_subj1_official_preproc"]

checks = [
    ("tiny_batch_n_steps", len(tb["losses"]), 100),
    ("tiny_batch_final_loss", tb["final_loss"], 0.0008771474822424352),
    ("tiny_batch_final_acc", tb["final_acc"], 1.0),
    ("pretrained_n_epochs", len(pre), 22),
    ("pretrained_epoch1_train_acc", pre[0]["train_acc_subset"], 0.234375),
    ("pretrained_epoch1_val_acc", pre[0]["val_acc"], 0.2361111111111111),
    ("pretrained_epoch1_test_acc", pre[0]["test_acc_diagnostic_only"], 0.2534722222222222),
    ("pretrained_epoch1_grad_norm", pre[0]["mean_grad_norm"], 7.227145992180341),
    ("pretrained_last_train_acc", pre[-1]["train_acc_subset"], 1.0),
    ("pretrained_last_val_acc", pre[-1]["val_acc"], 0.4652777777777778),
    ("pretrained_last_test_acc", pre[-1]["test_acc_diagnostic_only"], 0.4756944444444444),
    ("pretrained_last_grad_norm", pre[-1]["mean_grad_norm"], 0.04887979203983974),
    ("randinit_n_epochs", len(rnd), 15),
    ("randinit_epoch1_val_acc", rnd[0]["val_acc"], 0.1840277777777778),
    ("randinit_epoch1_test_acc", rnd[0]["test_acc_diagnostic_only"], 0.2847222222222222),
    ("randinit_last_train_acc", rnd[-1]["train_acc_subset"], 1.0),
    ("randinit_last_val_acc", rnd[-1]["val_acc"], 0.3107638888888889),
    ("randinit_last_test_acc", rnd[-1]["test_acc_diagnostic_only"], 0.3246527777777778),
    ("randinit_max_test_acc", max(e["test_acc_diagnostic_only"] for e in rnd), 0.3402777777777778),
]

for claim_id, actual, expected in checks:
    ok = close(actual, expected, tol=0.01 if isinstance(expected, float) and expected < 10 else 0.5)
    ROWS.append({
        "claim_id": f"labram_official_diag_{claim_id}",
        "manuscript_claim": f"Appendix A.11 official-preprocessing diagnostic: {claim_id}={expected}",
        "section": SECTION,
        "result_file": RESULT_FILE,
        "script": SCRIPT,
        "config": "subject=1, seed=42, official preprocessing, full-backbone fine-tune",
        "prediction_artifact": RESULT_FILE,
        "stats_script": "",
        "verification_status": "VERIFIED" if ok else "MISMATCH",
        "discrepancy_or_limitation": "" if ok else f"recomputed={actual} vs manuscript-stated={expected}",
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
    print(f"Appended {n_total} r13 claim rows to {OUT_PATH}")
    print(f"{n_total - n_failed}/{n_total} not-failed/not-mismatch; {n_failed} MISMATCH/FAIL")
    for r in ROWS:
        print(f"  - {r['claim_id']}: {r['verification_status']}")


if __name__ == "__main__":
    main()
