"""Task B3 (Reviewer BqRQ, Round 9): unsupervised handcrafted probes and controls for the
"representation quality is the bottleneck" claim (Task T3). Compares, under the SAME linear-probe
classifier (LogisticRegression, max_iter=1000) and the SAME two protocols already used elsewhere
in this paper -- in-distribution (per-subject train/test, no cross-subject transfer) and
cross-subject (LOSO zero-shot: fit on the 8 source subjects, evaluate on the held-out subject) --
all on BCI-IV 2a (9 subjects, 4 classes, chance = 25%):

  (a) MAE-only trained encoder, 256-d CLS features (frozen, pretrained on PhysioNet).
  (b) MAE-only random-initialization encoder, 256-d CLS features (same architecture, untrained,
      frozen at its random init -- never sees any data during "training").
  (c) Unsupervised log band-power (mu 8-12Hz, beta 13-30Hz) per channel, 44-d (22 channels x 2
      bands). No label or fitting involved in extraction.
  (d) Unsupervised covariance tangent-space features (pyriemann TangentSpace, Riemannian metric),
      253-d (22*23/2) for 22 channels.
  (e) CSP, 6-d (supervised spatial filters, matches paper.eval_csp_baseline's existing recipe).
  (f) MAE features (both trained and random-init) projected with a supervised LDA. NOTE: standard
      LDA for a C-class problem yields at most C-1 discriminant components; with 4 classes here
      that is 3, not 6 as the task literally asked for -- this script documents that constraint
      rather than fabricating a 6th dimension, and uses n_components=3.
  (g) CSP-like unsupervised log-variance of 6 spatial PCA components (PCA fit on channels, not
      supervised; log-variance taken over time per component), 6-d.

Fisher ratio is reported as trace(between-class scatter) / trace(within-class scatter), computed
on the fitting fold's features+labels (train session for in-distribution; pooled 8 source subjects
for cross-subject) -- a classifier-independent separability measure in the same feature space the
probe sees.

    python -m paper.diagnose_b3_representation_probes
"""
import csv
import os

import numpy as np
import torch
from mne.decoding import CSP
from pyriemann.tangentspace import TangentSpace
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

from paper import config
from paper.align import _trial_covariances
from paper.data import load_bnci_all
from paper.eval_zero_shot import extract_cls_features, load_frozen_encoder
from paper.models.encoder import EEGTransformerEncoder
from paper.train_eegnet_baseline import load_subject_sessions
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR
BANDS = {"mu": (8.0, 12.0), "beta": (13.0, 30.0)}
FS = config.RESAMPLE_HZ


def fisher_ratio(feats: np.ndarray, labels: np.ndarray) -> float:
    classes = np.unique(labels)
    overall_mean = feats.mean(axis=0)
    sb = 0.0
    sw = 0.0
    for c in classes:
        fc = feats[labels == c]
        nc = len(fc)
        mc = fc.mean(axis=0)
        sb += nc * np.sum((mc - overall_mean) ** 2)
        sw += np.sum((fc - mc) ** 2)
    return float(sb / sw) if sw > 0 else float("nan")


def load_random_init_encoder(n_channels, n_times, device, seed=config.SEED):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    encoder = EEGTransformerEncoder(
        n_channels=n_channels, n_times=n_times, patch_size=config.PATCH_SIZE,
        embed_dim=config.EMBED_DIM, depth=config.ENCODER_DEPTH, heads=config.ENCODER_HEADS,
    ).to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def bandpower_features(X: np.ndarray) -> np.ndarray:
    """X: (n_trials, n_channels, n_times) -> (n_trials, n_channels*2) log band-power, mu+beta."""
    n_trials, n_channels, n_times = X.shape
    freqs = np.fft.rfftfreq(n_times, d=1.0 / FS)
    spec = np.abs(np.fft.rfft(X, axis=-1)) ** 2
    feats = []
    for lo, hi in BANDS.values():
        band_mask = (freqs >= lo) & (freqs <= hi)
        band_power = spec[:, :, band_mask].mean(axis=-1)
        feats.append(np.log(band_power + 1e-12))
    return np.concatenate(feats, axis=-1)


def tangent_space_features(X: np.ndarray, ts: TangentSpace = None, fit: bool = False):
    covs = _trial_covariances(X)
    if fit:
        ts = TangentSpace(metric="riemann")
        feats = ts.fit_transform(covs)
        return feats, ts
    return ts.transform(covs), ts


def pca_logvar_features(X: np.ndarray, pca: PCA = None, fit: bool = False, n_components: int = 6):
    """X: (n_trials, n_channels, n_times). Spatial PCA across channels (pooled over trials/time),
    then log-variance over time per component -> (n_trials, n_components)."""
    n_trials, n_channels, n_times = X.shape
    if fit:
        flat = X.transpose(0, 2, 1).reshape(-1, n_channels)  # (trials*time, channels)
        pca = PCA(n_components=n_components, random_state=config.SEED)
        pca.fit(flat)
    feats = np.zeros((n_trials, n_components))
    for i in range(n_trials):
        projected = pca.transform(X[i].T)  # (time, n_components)
        feats[i] = np.log(projected.var(axis=0) + 1e-12)
    return feats, pca


def probe_eval(train_feats, train_y, test_feats, test_y):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(train_feats, train_y)
    pred = clf.predict(test_feats)
    metrics = classification_metrics(test_y, pred)
    metrics["fisher_ratio"] = fisher_ratio(train_feats, train_y)
    return metrics


def run_in_distribution(subjects, device):
    print("\n=== B3: in-distribution protocol (per-subject train/test, no cross-subject data) ===")
    rows = []
    mae_encoder = None
    mae_random_encoder = None
    for subject in subjects:
        X_train, y_train, X_test, y_test, _ = load_subject_sessions(subject)
        n_channels, n_times = X_train.shape[1], X_train.shape[2]

        # (a) MAE-only trained
        if mae_encoder is None:
            mae_encoder = load_frozen_encoder("mae_only", n_channels, n_times, device)
        mae_train = extract_cls_features(mae_encoder, X_train, device).numpy()
        mae_test = extract_cls_features(mae_encoder, X_test, device).numpy()
        m = probe_eval(mae_train, y_train, mae_test, y_test)
        m.update(row="mae_only_trained", dim=256, subject=subject, protocol="in_distribution")
        rows.append(m)

        # (b) MAE-only random-init
        if mae_random_encoder is None:
            mae_random_encoder = load_random_init_encoder(n_channels, n_times, device)
        rnd_train = extract_cls_features(mae_random_encoder, X_train, device).numpy()
        rnd_test = extract_cls_features(mae_random_encoder, X_test, device).numpy()
        m = probe_eval(rnd_train, y_train, rnd_test, y_test)
        m.update(row="mae_only_random_init", dim=256, subject=subject, protocol="in_distribution")
        rows.append(m)

        # (c) log band-power
        bp_train = bandpower_features(X_train)
        bp_test = bandpower_features(X_test)
        m = probe_eval(bp_train, y_train, bp_test, y_test)
        m.update(row="log_bandpower", dim=bp_train.shape[1], subject=subject, protocol="in_distribution")
        rows.append(m)

        # (d) tangent-space covariance
        ts_train, ts = tangent_space_features(X_train, fit=True)
        ts_test, _ = tangent_space_features(X_test, ts=ts, fit=False)
        m = probe_eval(ts_train, y_train, ts_test, y_test)
        m.update(row="tangent_space_cov", dim=ts_train.shape[1], subject=subject, protocol="in_distribution")
        rows.append(m)

        # (e) CSP 6-d (supervised)
        csp = CSP(n_components=6, reg="ledoit_wolf", log=True)
        csp_train = csp.fit_transform(X_train.astype(np.float64), y_train)
        csp_test = csp.transform(X_test.astype(np.float64))
        m = probe_eval(csp_train, y_train, csp_test, y_test)
        m.update(row="csp_6d", dim=6, subject=subject, protocol="in_distribution")
        rows.append(m)

        # (f) MAE (trained) -> LDA (n_components = n_classes-1 = 3, documented constraint)
        n_lda = min(6, len(np.unique(y_train)) - 1)
        lda = LinearDiscriminantAnalysis(n_components=n_lda)
        lda_train = lda.fit_transform(mae_train, y_train)
        lda_test = lda.transform(mae_test)
        m = probe_eval(lda_train, y_train, lda_test, y_test)
        m.update(row="mae_trained_lda", dim=n_lda, subject=subject, protocol="in_distribution")
        rows.append(m)

        # (f) MAE (random-init) -> LDA
        lda_r = LinearDiscriminantAnalysis(n_components=n_lda)
        lda_r_train = lda_r.fit_transform(rnd_train, y_train)
        lda_r_test = lda_r.transform(rnd_test)
        m = probe_eval(lda_r_train, y_train, lda_r_test, y_test)
        m.update(row="mae_random_lda", dim=n_lda, subject=subject, protocol="in_distribution")
        rows.append(m)

        # (g) PCA log-variance, 6-d unsupervised
        pca_train, pca = pca_logvar_features(X_train, fit=True, n_components=6)
        pca_test, _ = pca_logvar_features(X_test, pca=pca, fit=False, n_components=6)
        m = probe_eval(pca_train, y_train, pca_test, y_test)
        m.update(row="pca_logvar_6d", dim=6, subject=subject, protocol="in_distribution")
        rows.append(m)

        print(f"  subject {subject} done (in-distribution).")
    return rows


def run_cross_subject(subjects, device):
    print("\n=== B3: cross-subject (LOSO zero-shot) protocol ===")
    per_subject, _ = load_bnci_all(subjects)
    n_channels, n_times = next(iter(per_subject.values()))[0].shape[1:]
    mae_encoder = load_frozen_encoder("mae_only", n_channels, n_times, device)
    mae_random_encoder = load_random_init_encoder(n_channels, n_times, device)

    rows = []
    for held_out in subjects:
        source_subjects = [s for s in subjects if s != held_out]
        source_X = np.concatenate([per_subject[s][0] for s in source_subjects], axis=0)
        source_y = np.concatenate([per_subject[s][1] for s in source_subjects], axis=0)
        target_X, target_y = per_subject[held_out]

        # (a)/(b) MAE trained / random-init
        mae_src = extract_cls_features(mae_encoder, source_X, device).numpy()
        mae_tgt = extract_cls_features(mae_encoder, target_X, device).numpy()
        m = probe_eval(mae_src, source_y, mae_tgt, target_y)
        m.update(row="mae_only_trained", dim=256, subject=held_out, protocol="cross_subject")
        rows.append(m)

        rnd_src = extract_cls_features(mae_random_encoder, source_X, device).numpy()
        rnd_tgt = extract_cls_features(mae_random_encoder, target_X, device).numpy()
        m = probe_eval(rnd_src, source_y, rnd_tgt, target_y)
        m.update(row="mae_only_random_init", dim=256, subject=held_out, protocol="cross_subject")
        rows.append(m)

        # (c) band-power
        bp_src = bandpower_features(source_X)
        bp_tgt = bandpower_features(target_X)
        m = probe_eval(bp_src, source_y, bp_tgt, target_y)
        m.update(row="log_bandpower", dim=bp_src.shape[1], subject=held_out, protocol="cross_subject")
        rows.append(m)

        # (d) tangent-space covariance
        ts_src, ts = tangent_space_features(source_X, fit=True)
        ts_tgt, _ = tangent_space_features(target_X, ts=ts, fit=False)
        m = probe_eval(ts_src, source_y, ts_tgt, target_y)
        m.update(row="tangent_space_cov", dim=ts_src.shape[1], subject=held_out, protocol="cross_subject")
        rows.append(m)

        # (e) CSP 6-d
        csp = CSP(n_components=6, reg="ledoit_wolf", log=True)
        csp_src = csp.fit_transform(source_X.astype(np.float64), source_y)
        csp_tgt = csp.transform(target_X.astype(np.float64))
        m = probe_eval(csp_src, source_y, csp_tgt, target_y)
        m.update(row="csp_6d", dim=6, subject=held_out, protocol="cross_subject")
        rows.append(m)

        # (f) MAE -> LDA
        n_lda = min(6, len(np.unique(source_y)) - 1)
        lda = LinearDiscriminantAnalysis(n_components=n_lda)
        lda_src = lda.fit_transform(mae_src, source_y)
        lda_tgt = lda.transform(mae_tgt)
        m = probe_eval(lda_src, source_y, lda_tgt, target_y)
        m.update(row="mae_trained_lda", dim=n_lda, subject=held_out, protocol="cross_subject")
        rows.append(m)

        lda_r = LinearDiscriminantAnalysis(n_components=n_lda)
        lda_r_src = lda_r.fit_transform(rnd_src, source_y)
        lda_r_tgt = lda_r.transform(rnd_tgt)
        m = probe_eval(lda_r_src, source_y, lda_r_tgt, target_y)
        m.update(row="mae_random_lda", dim=n_lda, subject=held_out, protocol="cross_subject")
        rows.append(m)

        # (g) PCA log-variance
        pca_src, pca = pca_logvar_features(source_X, fit=True, n_components=6)
        pca_tgt, _ = pca_logvar_features(target_X, pca=pca, fit=False, n_components=6)
        m = probe_eval(pca_src, source_y, pca_tgt, target_y)
        m.update(row="pca_logvar_6d", dim=6, subject=held_out, protocol="cross_subject")
        rows.append(m)

        print(f"  held-out subject {held_out} done (cross-subject).")
    return rows


def summarize(rows):
    import collections
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["protocol"], r["row"])].append(r)
    summary = []
    for (protocol, row), rs in groups.items():
        accs = np.array([r["accuracy"] for r in rs])
        kappas = np.array([r["kappa"] for r in rs])
        fishers = np.array([r["fisher_ratio"] for r in rs])
        summary.append({
            "protocol": protocol, "row": row, "dim": rs[0]["dim"],
            "accuracy_mean": accs.mean(), "accuracy_std": accs.std(),
            "kappa_mean": kappas.mean(), "kappa_std": kappas.std(),
            "fisher_ratio_mean": fishers.mean(), "fisher_ratio_std": fishers.std(),
            "n": len(rs),
        })
    return summary


def main():
    config.set_seed(config.SEED)
    device = "cpu"
    subjects = config.EVAL_SUBJECTS

    per_subject_rows = run_in_distribution(subjects, device) + run_cross_subject(subjects, device)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "b3_representation_probes_perfold.csv"), "w", newline="") as f:
        fieldnames = ["protocol", "row", "dim", "subject", "accuracy", "kappa", "fisher_ratio"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in per_subject_rows:
            writer.writerow({k: r[k] for k in fieldnames})

    summary = summarize(per_subject_rows)
    with open(os.path.join(RESULTS_DIR, "b3_representation_probes_summary.csv"), "w", newline="") as f:
        fieldnames = ["protocol", "row", "dim", "n", "accuracy_mean", "accuracy_std",
                      "kappa_mean", "kappa_std", "fisher_ratio_mean", "fisher_ratio_std"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in summary:
            writer.writerow(r)

    print("\n=== SUMMARY ===")
    for r in sorted(summary, key=lambda x: (x["protocol"], x["dim"], x["row"])):
        print(f"[{r['protocol']:14s}] {r['row']:22s} dim={r['dim']:>3} "
              f"acc={r['accuracy_mean']:.4f}+/-{r['accuracy_std']:.4f} "
              f"kappa={r['kappa_mean']:.4f}+/-{r['kappa_std']:.4f} "
              f"fisher={r['fisher_ratio_mean']:.4f}")


if __name__ == "__main__":
    main()
