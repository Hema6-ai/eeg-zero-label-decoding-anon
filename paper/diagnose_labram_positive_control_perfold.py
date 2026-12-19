"""TMLR revision round 4, Task A1 claim-evidence closure: `diagnose_labram_positive_control.py`'s
`main()` only ever saved a per-variant SUMMARY (`e2_labram_positive_control.csv`), never the
per-subject accuracies behind its headline "raw_scale_final" (best) variant -- 28.36% +/- 2.53%,
the number this round's manuscript cites. `run_variant` already computes per-subject rows
internally; this script just saves them, closing the only LaBraM claim in the manuscript that was
not independently re-derivable from a per-subject CSV.

    python -m paper.diagnose_labram_positive_control_perfold
"""
import csv
import os

import torch

from paper import config
from paper.diagnose_labram_positive_control import run_variant

RESULTS_DIR = config.RESULTS_DIR


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subjects = config.EVAL_SUBJECTS
    rows, summary = run_variant("raw_scale_final", subjects, device, zscore=False, align=False, depth=None)
    print(f"cross-check vs. manuscript's 28.36%/2.53%: "
          f"{summary['accuracy_mean']*100:.2f}%/{summary['accuracy_std']*100:.2f}%")

    out_path = os.path.join(RESULTS_DIR, "a1_labram_positive_control_best_perfold.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "accuracy", "kappa"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"subject": r["subject"], "accuracy": r["accuracy"], "kappa": r["kappa"]})
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
