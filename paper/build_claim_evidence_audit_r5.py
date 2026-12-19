"""Extends reports/claim_evidence_audit.csv with every quantitative claim added to the manuscript
for Reviewer BqRQ's Group 3 (GPU) experiments: C1 equal-budget architecture tuning at full
population scale, C2 Shallow/ATCNet-at-n=109 paired comparisons, C3 SPDNet source-pool-size curve,
C4 ATCNet tuned-vs-untuned retraining diagnostics, C5 input-convention/z-scoring ablation, C6
LaBraM preprocessing one-factor-at-a-time decomposition, and C7 SupCon fix-attempt trajectory.
Appends to the existing CSV rather than replacing it. Every row's numbers are read directly from
the paper/results/*.csv files produced this round, not typed by hand.

    python -m paper.build_claim_evidence_audit_r5
"""
import csv
import os

import numpy as np
import pandas as pd

RESULTS_DIR = "paper/results"
OUT_PATH = "reports/claim_evidence_audit.csv"
FIELDNAMES = ["claim_id", "manuscript_claim", "section", "result_file", "script", "config",
              "prediction_artifact", "stats_script", "verification_status", "discrepancy_or_limitation"]

SECTION_C1C2C4 = ("Section \"A fairness check: equal-budget hyperparameter tuning at full "
                   "population scale\", response to Reviewer BqRQ")
SECTION_C3 = SECTION_C1C2C4
SECTION_C4_DIAG = "Appendix \"ShallowFBCSPNet/ATCNet PhysioNet non-generalization: train/val/test diagnostics\", response to Reviewer BqRQ"
SECTION_C5 = "Section \"Isolating representation quality from the transfer mechanism\", response to Reviewer BqRQ"
SECTION_C6 = "Section \"LaBraM: frozen zero-shot evaluation and source-only fine-tuning\", response to Reviewer BqRQ"
SECTION_C7 = "Appendix \"SupCon collapse: debugging detail and fix attempt\", response to Reviewer BqRQ"

ROWS = []


def check(claim_id, claim_text, section, result_file, script, config, actual, claimed, tol=0.05):
    ok = abs(actual - claimed) < tol
    ROWS.append({
        "claim_id": claim_id,
        "manuscript_claim": claim_text,
        "section": section,
        "result_file": result_file,
        "script": script,
        "config": config,
        "prediction_artifact": result_file,
        "stats_script": "",
        "verification_status": "VERIFIED" if ok else "MISMATCH",
        "discrepancy_or_limitation": "" if ok else f"recomputed={actual:.4f} vs claimed {claimed}",
    })


# --- C1: equal-budget tuning, physionet_full and cho2017, all 4 architectures ---
C1_SCRIPT = "paper/eval_c1_equal_budget_tuning.py"
C1_CLAIMS = {
    ("eegnetv4", "physionet_full"): 51.12, ("eegnetv4", "cho2017"): 68.94,
    ("shallowfbcspnet", "physionet_full"): 49.88, ("shallowfbcspnet", "cho2017"): 68.22,
    ("atcnet", "physionet_full"): 49.45, ("atcnet", "cho2017"): 68.36,
    ("spdnet_matched", "physionet_full"): 47.49, ("spdnet_matched", "cho2017"): 62.20,
}
summary = pd.read_csv(os.path.join(RESULTS_DIR, "c1_equal_budget_tuning_summary.csv"))
for (arch, dataset), claimed in C1_CLAIMS.items():
    row = summary[(summary["arch"] == arch) & (summary["dataset"] == dataset)]
    assert len(row) == 1, f"expected exactly 1 row for {arch}/{dataset}, got {len(row)}"
    actual = row.iloc[0]["mean_test_accuracy"] * 100
    check(f"c1_{arch}_{dataset}", f"C1 {arch} {dataset}: {claimed}%", SECTION_C1C2C4,
          "paper/results/c1_equal_budget_tuning_summary.csv", C1_SCRIPT,
          "3 seeds {0,42,123}, equal-budget 8-trial search", actual, claimed, tol=0.05)

# --- C2: Shallow/ATCNet vs classical baselines at n=109, paired stats ---
C2_SCRIPT = "paper/eval_c2_full_physionet_shallow_atcnet.py"
comparisons = pd.read_csv(os.path.join(RESULTS_DIR, "c2_full_physionet_shallow_atcnet_comparisons.csv"))
C2_CLAIMS = [
    ("shallowfbcspnet", "EA+FgMDM", -0.01, 0.695),
    ("shallowfbcspnet", "MEKT-lite", -2.11, 0.019),
    ("shallowfbcspnet", "8-member ensemble", -2.52, 0.0072),
    ("atcnet", "EA+FgMDM", 0.56, 0.205),
    ("atcnet", "MEKT-lite", -1.54, 0.328),
    ("atcnet", "8-member ensemble", -1.95, 0.204),
]
for arch, baseline, claimed_diff, claimed_p in C2_CLAIMS:
    row = comparisons[(comparisons["arch"] == arch) & (comparisons["baseline"] == baseline)]
    assert len(row) == 1, f"expected exactly 1 row for {arch} vs {baseline}, got {len(row)}"
    actual_diff = row.iloc[0]["mean_diff_pp"]
    actual_p = row.iloc[0]["wilcoxon_p"]
    ok = abs(actual_diff - claimed_diff) < 0.05 and abs(actual_p - claimed_p) < 0.005
    ROWS.append({
        "claim_id": f"c2_{arch}_vs_{baseline.replace(' ', '')}",
        "manuscript_claim": f"C2 {arch} vs {baseline}: {claimed_diff}pp, p={claimed_p}",
        "section": SECTION_C1C2C4,
        "result_file": "paper/results/c2_full_physionet_shallow_atcnet_comparisons.csv",
        "script": C2_SCRIPT,
        "config": "physionet_full n=109, seed 42, paired Wilcoxon",
        "prediction_artifact": "paper/results/c2_full_physionet_shallow_atcnet_comparisons.csv",
        "stats_script": "",
        "verification_status": "VERIFIED" if ok else "MISMATCH",
        "discrepancy_or_limitation": "" if ok else f"recomputed diff={actual_diff:.4f}pp, p={actual_p:.4f}",
    })

# --- C3: source-pool-size curve, EEGNetv4 vs matched-protocol SPDNet ---
C3_SCRIPT = "paper/eval_c3_spdnet_diagnostics.py"
pool_curve = pd.read_csv(os.path.join(RESULTS_DIR, "c3_source_pool_curve.csv"))
C3_CLAIMS = {
    ("eegnetv4", "8"): 34.22, ("eegnetv4", "16"): 43.29, ("eegnetv4", "32"): 44.67,
    ("eegnetv4", "64"): 54.44, ("eegnetv4", "all"): 56.90,
    ("spdnet_matched", "8"): 38.66, ("spdnet_matched", "16"): 43.89, ("spdnet_matched", "32"): 43.79,
    ("spdnet_matched", "64"): 46.55, ("spdnet_matched", "all"): 45.86,
}
pool_curve["pool_size"] = pool_curve["pool_size"].astype(str)
for (arch, pool_size), claimed in C3_CLAIMS.items():
    rows = pool_curve[(pool_curve["arch"] == arch) & (pool_curve["pool_size"] == pool_size)]
    assert len(rows) == 3, f"expected 3 seeds for {arch}/pool={pool_size}, got {len(rows)}"
    actual = rows["test_accuracy"].mean() * 100
    check(f"c3_{arch}_pool{pool_size}", f"C3 {arch} pool={pool_size}: {claimed}%", SECTION_C3,
          "paper/results/c3_source_pool_curve.csv", C3_SCRIPT,
          "fixed 5-subject target set, 3 seeds {42,0,123}", actual, claimed, tol=0.05)

# --- C4: ATCNet tuned retraining diagnostics, 3 PhysioNet30 folds ---
C4_SCRIPT = "paper/eval_c4_atcnet_retrain.py"
c4 = pd.read_csv(os.path.join(RESULTS_DIR, "c4_atcnet_retrain.csv"))
C4_CLAIMS = {
    4: {"tuned_train_accuracy": 96.79, "tuned_test_accuracy": 36.76},
    5: {"tuned_train_accuracy": 68.86, "tuned_test_accuracy": 28.36},
    12: {"tuned_train_accuracy": 99.67, "tuned_test_accuracy": 42.65},
}
for subj, claims in C4_CLAIMS.items():
    row = c4[c4["held_out_subject"] == subj]
    assert len(row) == 1, f"expected exactly 1 row for subject {subj}, got {len(row)}"
    for col, claimed in claims.items():
        actual = row.iloc[0][col] * 100
        check(f"c4_subject{subj}_{col}", f"C4 subject {subj} {col}: {claimed}%", SECTION_C4_DIAG,
              "paper/results/c4_atcnet_retrain.csv", C4_SCRIPT,
              "PhysioNet30, equal-budget tuned config from C1", actual, claimed, tol=0.05)

# --- C5: input-convention/z-scoring ablation ---
C5_SCRIPT = "paper/c5_input_scalings.py"
C5_MAE_CLAIMS = {
    ("crosssubject", "global_dataset_scale"): 26.56, ("crosssubject", "raw_div100"): 26.31,
    ("crosssubject", "zscore_per_trial"): 26.39,
    ("indistribution", "global_dataset_scale"): 27.55, ("indistribution", "raw_div100"): 27.12,
    ("indistribution", "zscore_per_trial"): 28.24,
}
for (regime, scaling), claimed in C5_MAE_CLAIMS.items():
    fn = os.path.join(RESULTS_DIR, f"c5_mae_{regime}_{scaling}.csv")
    df = pd.read_csv(fn)
    actual = df["accuracy"].mean() * 100
    check(f"c5_mae_{regime}_{scaling}", f"C5 MAE {regime} {scaling}: {claimed}%", SECTION_C5,
          fn, C5_SCRIPT, "BCI-IV 2a, MAE-only re-pretrained per scaling", actual, claimed, tol=0.05)

C5_EEGNET_CLAIMS = {
    ("zscore_per_trial", "narrow"): 39.89, ("zscore_per_trial", "wide"): 48.55,
    ("raw_div100", "narrow"): 44.48, ("raw_div100", "wide"): 47.63,
    ("global_dataset_scale", "narrow"): 43.90, ("global_dataset_scale", "wide"): 45.89,
}
for (scaling, band), claimed in C5_EEGNET_CLAIMS.items():
    fn = os.path.join(RESULTS_DIR, f"c5_eegnet_{scaling}_{band}.csv")
    df = pd.read_csv(fn)
    acc_col = [c for c in df.columns if "acc" in c.lower()][0]
    actual = df[acc_col].mean() * 100
    check(f"c5_eegnet_{scaling}_{band}", f"C5 EEGNetv4 {scaling}/{band}: {claimed}%", SECTION_C5,
          fn, C5_SCRIPT, "BCI-IV 2a LOSO", actual, claimed, tol=0.05)

# --- C6: LaBraM preprocessing one-factor-at-a-time decomposition ---
C6_SCRIPT = "paper/eval_c6_labram_preprocessing_decomposition.py"
C6_CLAIMS = {"window_only": 26.66, "scale_only": 32.65, "band_only": 42.67}
for cell, claimed in C6_CLAIMS.items():
    fn = os.path.join(RESULTS_DIR, f"c6_labram_preprocessing_decomposition_{cell}.csv")
    df = pd.read_csv(fn)
    assert len(df) == 27, f"expected 9 subjects x 3 seeds = 27 rows for {cell}, got {len(df)}"
    actual = df["accuracy"].mean() * 100
    check(f"c6_{cell}", f"C6 {cell}: {claimed}%", SECTION_C6, fn, C6_SCRIPT,
          "LaBraM full-backbone fine-tune, 9-fold LOSO, 3 seeds {42,0,123}", actual, claimed, tol=0.05)

# --- C7: SupCon fix-attempt collapse trajectory ---
C7_SCRIPT = "paper/eval_c7_supcon_fix_attempt.py"
c7 = pd.read_csv(os.path.join(RESULTS_DIR, "c7_supcon_fix_attempt.csv"))
C7_CLAIMS = [
    (5, "diag_proj_cosine", 0.95),
    (40, "diag_proj_cosine", 0.996),
]
for epoch, col, claimed in C7_CLAIMS:
    row = c7[c7["epoch"] == epoch]
    assert len(row) == 1, f"expected exactly 1 row for epoch {epoch}, got {len(row)}"
    actual = row.iloc[0][col]
    check(f"c7_epoch{epoch}_{col}", f"C7 epoch {epoch} {col}: {claimed}", SECTION_C7,
          "paper/results/c7_supcon_fix_attempt.csv", C7_SCRIPT,
          "reference SupCon recipe: temp=0.1, 2-layer MLP head, batch=128, AdamW",
          actual, claimed, tol=0.01)


def main():
    if not os.path.exists(OUT_PATH):
        raise FileNotFoundError(
            f"{OUT_PATH} does not exist -- run `python -m paper.build_claim_evidence_audit` and "
            f"`python -m paper.build_claim_evidence_audit_r4` first; this script appends to that "
            f"CSV, it does not replace it.")
    with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writerows(ROWS)
    n_total = len(ROWS)
    n_failed = sum(1 for r in ROWS if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"))
    print(f"Appended {n_total} Round-9 (Reviewer BqRQ, Group 3/GPU) claim rows to {OUT_PATH}")
    print(f"{n_total - n_failed}/{n_total} not-failed; {n_failed} MISMATCH/FAIL")
    for r in ROWS:
        if r["verification_status"] in ("MISMATCH", "ROW_NOT_FOUND", "FAIL"):
            print(f"  - {r['claim_id']}: {r['verification_status']} :: {r['discrepancy_or_limitation']}")


if __name__ == "__main__":
    main()
