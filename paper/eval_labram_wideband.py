"""TMLR revision round 4, Task A2: rebuilds the LaBraM input using the official repository's own
preprocessing instead of this project's inherited MOABB default, and reruns the frozen zero-shot
LOSO probe and the same-subject positive control at the full n=9, compared against the existing
8-32Hz input by a paired test.

Official preprocessing, verified against the officially cloned repository
(https://github.com/935963004/LaBraM, dataset_maker/make_TUAB.py lines 64-66 and
data_processor/data_preprocess.py line 11, this session):
  - raw.filter(l_freq=0.1, h_freq=75.0)
  - raw.notch_filter(50.0)
  - raw.resample(200)
  - raw.get_data(units='uV'), then divided by 100 at training/eval time (no z-scoring)
This project's MOABB paradigm instead applies MOABB's MotorImagery default (fmin=8, fmax=32), no
notch filter, and z-scores (or merely mean-centers) each trial rather than dividing by 100.
Verified empirically (this session) that MOABB's BNCI2014_001 data is already in microvolts (mean
abs amplitude ~4, std ~5, in a 8-32Hz-filtered trial), matching the official repo's own
`units='uV'` convention, so no additional unit conversion is needed beyond the /100 scaling.

MOABB's paradigm object has no notch-filter option, so this module bypasses it and builds epochs
directly from each session's raw continuous recording with MNE, applying the official filter order
(bandpass, then notch, then resample) on the continuous signal before epoching -- avoids the
edge-effect/boundary artifacts of filtering short, already-cut epochs.

    python -m paper.eval_labram_wideband
"""
import csv
import os

import moabb.datasets as _md
if not hasattr(_md, "BNCI2014001"):
    _md.BNCI2014001 = _md.BNCI2014_001

import mne
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from paper import config
from paper.eval_foundation_model_labram import (
    LABRAM_PATCH_SIZE, LABRAM_SFREQ, LABRAM_TMIN, LABRAM_TMAX,
    extract_features, get_labram_channels, load_frozen_labram, train_linear_head,
)
from paper.stats_analysis import holm_bonferroni, paired_comparison_from_dicts, save_results
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR
EVENT_ID = {"feet": 0, "left_hand": 1, "right_hand": 2, "tongue": 3}


def _load_subject_official_preproc(subject, channels):
    """Returns (X, y, is_train) for one subject: continuous-signal 0.1-75Hz bandpass + 50Hz notch
    + 200Hz resample (official order), epoched at this project's standard tmin=0/tmax=3s window,
    scaled by the official data_preprocess.py convention (microvolts / 100, no z-scoring)."""
    from moabb.datasets import BNCI2014_001

    dataset = BNCI2014_001()
    data = dataset.get_data(subjects=[subject])[subject]

    Xs, ys, trains = [], [], []
    for session_name, runs in data.items():
        is_train_session = "train" in session_name.lower()
        for run in runs.values():
            raw = run.copy()
            raw.pick(channels)
            raw.reorder_channels(channels)
            raw.filter(l_freq=0.1, h_freq=75.0, verbose=False)
            raw.notch_filter(50.0, verbose=False)
            raw.resample(LABRAM_SFREQ, verbose=False)

            events, _ = mne.events_from_annotations(raw, event_id=EVENT_ID, verbose=False)
            epochs = mne.Epochs(raw, events, event_id=EVENT_ID, tmin=LABRAM_TMIN, tmax=LABRAM_TMAX,
                                 baseline=None, preload=True, verbose=False)
            X = epochs.get_data(units="uV")
            y_codes = epochs.events[:, 2]
            inv_event_id = {v: k for k, v in EVENT_ID.items()}
            y = np.array([inv_event_id[c] for c in y_codes])

            Xs.append(X)
            ys.append(y)
            trains.append(np.full(len(y), is_train_session))

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    is_train = np.concatenate(trains, axis=0)

    n_times_exact = (X.shape[-1] // LABRAM_PATCH_SIZE) * LABRAM_PATCH_SIZE
    X = (X[..., :n_times_exact] / 100.0).astype(np.float32)  # official normalization, not z-score
    return X, y, is_train


def load_bnci_wideband(subjects=None, channels=None):
    """Mirrors eval_foundation_model_labram.load_bnci_200hz's signature/return shape (per_subject
    dict of (X, y) pooling both sessions, for the cross-subject zero-shot LOSO protocol), but with
    the official-preprocessing pipeline above."""
    subjects = subjects or config.EVAL_SUBJECTS
    if channels is None:
        channels, _ = get_labram_channels()
    per_subject = {}
    label_encoder = LabelEncoder()
    label_encoder.fit(list(EVENT_ID.keys()))
    for subject in subjects:
        X, y, _ = _load_subject_official_preproc(subject, channels)
        per_subject[subject] = (X, label_encoder.transform(y))
    return per_subject, label_encoder


def load_subject_sessions_wideband(subject, channels=None):
    """Mirrors diagnose_labram_positive_control.load_subject_sessions_labram's signature/return
    shape (same-subject native train/eval session split), with the official-preprocessing
    pipeline above."""
    if channels is None:
        channels, _ = get_labram_channels()
    X, y, is_train = _load_subject_official_preproc(subject, channels)
    label_encoder = LabelEncoder()
    label_encoder.fit(list(EVENT_ID.keys()))
    y_enc = label_encoder.transform(y)
    return X[is_train], y_enc[is_train], X[~is_train], y_enc[~is_train], label_encoder


def run_zero_shot(subjects, device):
    used_channels, dropped_channels = get_labram_channels()
    per_subject, label_encoder = load_bnci_wideband(subjects, channels=used_channels)
    n_classes = len(label_encoder.classes_)
    n_chans, n_times = next(iter(per_subject.values()))[0].shape[1:]
    print(f"[wideband zero-shot] n_chans={n_chans}, n_times={n_times} @ {LABRAM_SFREQ}Hz, "
          f"n_classes={n_classes}", flush=True)

    encoder = load_frozen_labram(n_chans, n_times, device, channels=used_channels)

    fold_results = []
    for held_out in subjects:
        source_subjects = [s for s in subjects if s != held_out]
        source_X = np.concatenate([per_subject[s][0] for s in source_subjects], axis=0)
        source_y = np.concatenate([per_subject[s][1] for s in source_subjects], axis=0)
        target_X, target_y = per_subject[held_out]

        source_feats = extract_features(encoder, source_X, device)
        target_feats = extract_features(encoder, target_X, device)

        head = train_linear_head(source_feats, torch.from_numpy(source_y).long(), n_classes, device)
        head.eval()
        with torch.no_grad():
            pred = head(target_feats.to(device)).argmax(-1).cpu().numpy()

        metrics = classification_metrics(target_y, pred)
        metrics["held_out_subject"] = held_out
        fold_results.append(metrics)
        print(f"[wideband zero-shot] held-out subject {held_out}: acc={metrics['accuracy']:.4f} "
              f"kappa={metrics['kappa']:.4f}", flush=True)

    accs = np.array([r["accuracy"] for r in fold_results])
    print(f"[wideband zero-shot] LOSO accuracy: {accs.mean()*100:.2f}% +/- {accs.std()*100:.2f}% "
          f"(chance=25%)", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "a2_labram_wideband_zeroshot.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["held_out_subject", "accuracy", "kappa"])
        writer.writeheader()
        for r in fold_results:
            writer.writerow({"held_out_subject": r["held_out_subject"],
                              "accuracy": r["accuracy"], "kappa": r["kappa"]})
    print(f"Wrote {out_path}", flush=True)
    return fold_results


def run_positive_control(subjects, device):
    used_channels, dropped_channels = get_labram_channels()
    rows = []
    encoder = None
    for subject in subjects:
        Xtr, ytr, Xte, yte, _ = load_subject_sessions_wideband(subject, channels=used_channels)
        n_chans, n_times = Xtr.shape[1], Xtr.shape[2]
        if encoder is None:
            encoder = load_frozen_labram(n_chans, n_times, device, channels=used_channels)

        train_feats = extract_features(encoder, Xtr, device)
        test_feats = extract_features(encoder, Xte, device)

        clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
        clf.fit(train_feats.numpy(), ytr)
        pred = clf.predict(test_feats.numpy())
        metrics = classification_metrics(yte, pred)
        metrics["subject"] = subject
        rows.append(metrics)
        print(f"[wideband positive-control] subject={subject} acc={metrics['accuracy']*100:.2f}% "
              f"kappa={metrics['kappa']:.3f}", flush=True)

    accs = np.array([r["accuracy"] for r in rows])
    kappas = np.array([r["kappa"] for r in rows])
    print(f"=== [wideband positive-control] in-distribution probe: {accs.mean()*100:.2f}% +/- "
          f"{accs.std()*100:.2f}% kappa={kappas.mean():.3f} (chance=25%) ===\n", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "a2_labram_wideband_positive_control_perfold.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "accuracy", "kappa"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"subject": r["subject"], "accuracy": r["accuracy"], "kappa": r["kappa"]})
    print(f"Wrote {out_path}", flush=True)
    return rows


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subjects = config.EVAL_SUBJECTS

    zs_rows = run_zero_shot(subjects, device)
    pc_rows = run_positive_control(subjects, device)

    # Paired comparison against the existing narrowband (8-32Hz) results already on disk.
    narrowband_zs = {r["held_out_subject"]: r["accuracy"] for r in
                      csv.DictReader(open(os.path.join(RESULTS_DIR, "zero_shot_labram.csv")))}
    narrowband_zs = {int(k): float(v) for k, v in narrowband_zs.items()}
    wideband_zs = {r["held_out_subject"]: r["accuracy"] for r in zs_rows}

    # Positive-control narrowband comparison point: the fixed raw_scale_final variant's per-fold
    # accuracies are not separately saved per-subject in e2_labram_positive_control.csv (summary
    # only), so the narrowband comparison point for the positive control uses the qknorm-fix
    # per-fold file's "fixed_accuracy" column, which IS the raw_scale_final-equivalent per-subject
    # in-distribution probe used as this paper's narrowband positive-control baseline.
    narrowband_pc_rows = list(csv.DictReader(open(os.path.join(RESULTS_DIR, "a1_labram_qknorm_fix_perfold.csv"))))
    narrowband_pc = {int(r["subject"]): float(r["fixed_accuracy"]) for r in narrowband_pc_rows}
    wideband_pc = {r["subject"]: r["accuracy"] for r in pc_rows}

    stats_zs = paired_comparison_from_dicts(
        "LaBraM zero-shot: narrowband (8-32Hz) vs wideband (0.1-75Hz+notch)", narrowband_zs, wideband_zs)
    stats_pc = paired_comparison_from_dicts(
        "LaBraM positive control: narrowband vs wideband (0.1-75Hz+notch)", narrowband_pc, wideband_pc)
    results = holm_bonferroni([stats_zs, stats_pc])

    save_results(results, "a2_labram_wideband_stats.csv")
    print("\n=== Wideband vs narrowband paired comparison ===")
    for s in results:
        print(f"{s['comparison']}: mean_diff={s['mean_diff_pp']:.2f}pp, "
              f"p={s['wilcoxon_p']:.4f}, holm_significant={s['holm_significant']}, n={s['n_subjects']}")


if __name__ == "__main__":
    main()
