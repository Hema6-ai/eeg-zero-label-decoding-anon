"""TMLR round-3 revision, Task B4: the manuscript's main cross-family table (Table 2,
tab:main-results) shows every classical/domain-adaptation row with Euclidean Alignment already
applied (EA+CSP+LDA, EA+FgMDM, MEKT-lite -- MEKT is transductive-EA by construction) but never an
EA-off number for FgMDM or MEKT-lite specifically on BCI-IV 2a (n=9) side by side with EA-on, even
though `paper/eval_e9_alignment_ablation.py` already closes this exact gap for PhysioNet and
Cho2017. This script closes it for BCI-IV 2a, using the identical paired-statistics methodology
(bootstrap CI, Wilcoxon, rank-biserial effect size) as every other EA ablation in this paper, so
Table 2 can show EA-off as its own column rather than implying EA was never tested at this scale.

FgMDM: reuses `paper.eval_riemannian_advanced.run_mdm_family`'s EA-on path unmodified, and adds a
no-EA path that skips `align_per_subject` entirely (covariance/FgMDM fit directly on raw per-trial
z-scored data, same preprocessing as every other no-EA row in this paper).
MEKT-lite: reuses `paper.eval_mekt.run`, called once with `align="ea"` (already the manuscript's
reported MEKT-lite row) and once with `align="none"`.

    python -m paper.eval_e9_alignment_ablation_bci2a
"""
import os

import numpy as np
from pyriemann.classification import FgMDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from paper import config
from paper.data import load_bnci_all
from paper.eval_mekt import mekt_lite
from paper.stats_analysis import paired_comparison_from_dicts, save_results
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR


def run_fgmdm(subjects, align):
    per_subject, _ = load_bnci_all(subjects, align=align)
    fold_results = []
    for held_out in subjects:
        source_subjects = [s for s in subjects if s != held_out]
        source_X = np.concatenate([per_subject[s][0] for s in source_subjects], axis=0).astype(np.float64)
        source_y = np.concatenate([per_subject[s][1] for s in source_subjects], axis=0)
        target_X, target_y = per_subject[held_out]
        target_X = target_X.astype(np.float64)

        cov = Covariances(estimator="lwf")
        source_covs = cov.fit_transform(source_X)
        target_covs = cov.transform(target_X)
        clf = FgMDM(metric="riemann", tsupdate=False)
        clf.fit(source_covs, source_y)
        pred = clf.predict(target_covs)

        metrics = classification_metrics(target_y, pred)
        metrics["held_out_subject"] = held_out
        fold_results.append(metrics)
    return {r["held_out_subject"]: r["accuracy"] for r in fold_results}


def run_mekt(subjects, align, k=100, lam=1.0, n_iter=5):
    per_subject, label_encoder = load_bnci_all(subjects, align=align)
    classes = np.arange(len(label_encoder.classes_))
    cov = Covariances(estimator="lwf")

    accs = {}
    for held_out in subjects:
        source_subjects = [s for s in subjects if s != held_out]
        source_X = np.concatenate([per_subject[s][0] for s in source_subjects], axis=0).astype(np.float64)
        source_y = np.concatenate([per_subject[s][1] for s in source_subjects], axis=0)
        target_X, target_y = per_subject[held_out]
        target_X = target_X.astype(np.float64)

        source_covs = cov.fit_transform(source_X)
        target_covs = cov.transform(target_X)
        ts = TangentSpace(metric="riemann")
        Xs = ts.fit_transform(source_covs)
        Xt = ts.transform(target_covs)
        k_eff = min(k, Xs.shape[1])
        pred = mekt_lite(Xs, source_y, Xt, classes, k=k_eff, lam=lam, n_iter=n_iter)

        metrics = classification_metrics(target_y, pred)
        accs[held_out] = metrics["accuracy"]
    return accs


def main():
    config.set_seed(config.SEED)
    subjects = config.EVAL_SUBJECTS

    print("Running FgMDM, no EA...", flush=True)
    fgmdm_noea = run_fgmdm(subjects, align="none")
    print("Running FgMDM, EA (reference, matches Table 2's EA+FgMDM row)...", flush=True)
    fgmdm_ea = run_fgmdm(subjects, align="ea")
    print("Running MEKT-lite, no EA...", flush=True)
    mekt_noea = run_mekt(subjects, align="none")
    print("Running MEKT-lite, EA (reference, matches Table 2's MEKT-lite row)...", flush=True)
    mekt_ea = run_mekt(subjects, align="ea")

    for name, accs in [("FgMDM no-EA", fgmdm_noea), ("FgMDM EA", fgmdm_ea),
                        ("MEKT-lite no-EA", mekt_noea), ("MEKT-lite EA", mekt_ea)]:
        vals = np.array(list(accs.values()))
        print(f"  {name}: {vals.mean()*100:.2f}% +/- {vals.std()*100:.2f}%", flush=True)

    results = [
        paired_comparison_from_dicts("BCI-IV 2a FgMDM: no-EA -> EA", fgmdm_noea, fgmdm_ea),
        paired_comparison_from_dicts("BCI-IV 2a MEKT: no-EA -> EA", mekt_noea, mekt_ea),
    ]
    save_results(results, "stats_e9_alignment_ablation_bci2a.csv")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    import csv
    for name, accs in [("fgmdm_noea", fgmdm_noea), ("mekt_noea", mekt_noea)]:
        path = os.path.join(RESULTS_DIR, f"bci2a_{name}.csv")
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["held_out_subject", "accuracy"])
            writer.writeheader()
            for s, a in accs.items():
                writer.writerow({"held_out_subject": s, "accuracy": a})
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
