"""Round 9 Task C5 (reviewer BqRQ), feeds T3's "representation quality is the bottleneck" claim.

Verbatim task: "Input conventions (for T3): ablate per-trial per-channel z-scoring. For MAE-only:
re-pretrain with (i) per-trial z-score, (ii) a global per-dataset scale that preserves channel
power, and (iii) the raw/100 scaling LaBraM expects; probe in-distribution and cross-subject. For
EEGNetv4: the same three scalings plus the band 8-32 Hz vs 4-40 Hz. Report results and scope the
SSL and CNN claims accordingly."

Self-contained: loads raw MOABB data directly (does not touch paper/data.py's existing, already
claim-audited loaders), so this task cannot regress any already-verified claim elsewhere.

Three input-scaling conventions (holding this project's own channel montage/window fixed):
  "zscore_per_trial"     -- this project's existing default (paper/data.py::zscore_per_trial):
                             each (trial, channel) time series independently mean/std-normalized.
                             Destroys both cross-trial and cross-channel magnitude information.
  "global_dataset_scale" -- a single per-channel scale factor (RMS over every trial/timepoint in
                             the fitting pool -- the pretraining pool for MAE, the fold's train
                             subjects only for EEGNetv4 -- never the held-out subject, so this
                             introduces no leakage), applied uniformly to every trial afterward.
                             Judgment call, disclosed: "a global per-dataset scale that preserves
                             channel power" has no single unambiguous textbook definition. A
                             single scalar for the whole array would NOT preserve *relative*
                             channel power (channels with very different natural amplitudes would
                             still end up all at the same magnitude after the dataset's average
                             variance is normalized away), so this script instead fits one scalar
                             *per channel*, which does preserve each channel's amplitude relative
                             to the others -- the one part of "channel power" a single global
                             scalar cannot preserve at all.
  "raw_div100"            -- the official LaBraM convention: microvolts / 100, no z-scoring.
                             MOABB's paradigm.get_data() output is already in microvolts (verified
                             empirically in paper/eval_labram_wideband.py's docstring: mean abs
                             amplitude ~4, std ~5 in an 8-32Hz-filtered trial), so no further unit
                             conversion is needed beyond the /100. This script does NOT rebuild
                             LaBraM's full official preprocessing (0.1-75Hz+notch+200Hz -- already
                             investigated separately for Task B6/T5); it isolates only the SCALING
                             step, holding this project's own band/window fixed, per C5's literal
                             wording ("the raw/100 scaling LaBraM expects"), not LaBraM's complete
                             preprocessing pipeline.

DISCLOSED COMPUTE-BUDGET REDUCTIONS (GPU-hours are a limited, shared Kaggle quota across this
round's C1-C7 tasks; see reports/round9/C5_INPUT_CONVENTIONS_PLAN.md for the full accounting):
  1. MAE re-pretraining uses the existing 30-subject PhysioNet subset (paper/run_dl_loso_sweep.py's
     PHYSIONET_SUBSET_SEED=42 / PHYSIONET_SUBSET_SIZE=30 precedent, already used throughout this
     project's Round 9 Group 2 CPU work) instead of the full 109-subject population, for all three
     scalings -- re-pretraining three full-size MAE encoders from scratch was judged infeasible
     within a GPU budget shared with C1-C4/C6/C7's concurrent needs this round. Scoped to the
     "mae_only" variant only (not "mae_grl"), matching T3's own already-established scoping to
     "the MAE recipes tested (one small, untuned MAE configuration...)".
  2. EEGNetv4's scaling x band ablation (3 scalings x 2 bands = 6 cells) is scoped to BCI-IV 2a
     (n=9) only, not also Cho2017/full PhysioNet -- consistent with this project's precedent of
     using the smaller, faster n=9 population for first-pass diagnostics (e.g. Task B1's MEKT grid
     feasibility probe ran on BCI-IV 2a first).
  3. Both MAE probes reuse this project's EXISTING probe protocols unchanged -- just re-run against
     each scaling's own checkpoint -- so no new probe methodology is introduced: cross-subject
     mirrors paper/eval_zero_shot.py's exact LOSO train/eval split; in-distribution mirrors
     paper/diagnose_in_distribution_probe.py's exact same-subject train/test split. This keeps C5
     directly comparable to Task B3's probes from Group 2.

Entry points:
    python -m paper.c5_input_scalings --task mae_pretrain --scaling zscore_per_trial
    python -m paper.c5_input_scalings --task mae_probe --scaling raw_div100
    python -m paper.c5_input_scalings --task eegnet --scaling global_dataset_scale --band wide
    python -m paper.c5_input_scalings --task all --device cuda
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from paper import config

RESULTS_DIR = config.RESULTS_DIR
SCALINGS = ("zscore_per_trial", "global_dataset_scale", "raw_div100")
BANDS = {"narrow": (8, 32), "wide": (4, 40)}  # narrow = this project's existing default


def _paradigm(band: str):
    from moabb.paradigms import MotorImagery
    fmin, fmax = BANDS[band]
    return MotorImagery(channels=config.COMMON_CHANNELS, resample=config.RESAMPLE_HZ,
                         fmin=fmin, fmax=fmax, tmin=config.TMIN, tmax=config.TMAX)


def scale_input(X: np.ndarray, mode: str, channel_scale: np.ndarray = None):
    """Returns (X_scaled, channel_scale). channel_scale is None except for
    "global_dataset_scale", where it is either fit (pass channel_scale=None) or applied
    (pass a previously-fit array) -- always fit on a fitting pool that excludes the held-out
    subject, never on the array being scaled for held-out/test evaluation."""
    X = X.astype(np.float32)
    if mode == "zscore_per_trial":
        mean = X.mean(axis=-1, keepdims=True)
        std = X.std(axis=-1, keepdims=True)
        return (X - mean) / (std + 1e-6), None
    if mode == "raw_div100":
        return (X / 100.0).astype(np.float32), None
    if mode == "global_dataset_scale":
        if channel_scale is None:
            channel_scale = X.std(axis=(0, 2), keepdims=True) + 1e-6  # (1, C, 1)
        return (X / channel_scale).astype(np.float32), channel_scale
    raise ValueError(mode)


def _append_csv(name: str, row: dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _done_keys(name: str, key: str):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {row[key] for row in csv.DictReader(f)}


# --- Data loading (raw, unscaled -- scale_input is applied by each caller) -----------------

def _physionet_subset_subjects():
    from paper.run_dl_loso_sweep import physionet_subset
    return physionet_subset()


def load_physionet_raw(band: str = "narrow"):
    from moabb.datasets import PhysionetMI
    subjects = _physionet_subset_subjects()
    paradigm = _paradigm(band)
    X, _, metadata = paradigm.get_data(dataset=PhysionetMI(), subjects=subjects)
    subject_encoder = LabelEncoder()
    subject_ids = subject_encoder.fit_transform(metadata["subject"].values)
    return X.astype(np.float32), subject_ids, subject_encoder


def load_bci2a_raw(band: str = "narrow", subjects=None):
    """Per-subject (X, y) dict, raw (unscaled), BCI-IV 2a, all sessions pooled."""
    from moabb.datasets import BNCI2014_001
    subjects = subjects or config.EVAL_SUBJECTS
    paradigm = _paradigm(band)
    X, y, metadata = paradigm.get_data(dataset=BNCI2014_001(), subjects=subjects)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)
    per_subject = {}
    for s in subjects:
        idx = metadata["subject"].values == s
        per_subject[s] = (X[idx].astype(np.float32), y[idx])
    return per_subject, label_encoder


def load_bci2a_subject_sessions_raw(subject: int, band: str = "narrow"):
    """Mirrors paper/train_eegnet_baseline.py::load_subject_sessions's train/test-session split,
    but WITHOUT that function's baked-in zscore_per_trial, so scale_input can be applied here
    instead."""
    from moabb.datasets import BNCI2014_001
    paradigm = _paradigm(band)
    X, y, metadata = paradigm.get_data(dataset=BNCI2014_001(), subjects=[subject])
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)
    is_train = metadata["session"].str.contains("train", case=False)
    return (X[is_train.values].astype(np.float32), y[is_train.values],
            X[~is_train.values].astype(np.float32), y[~is_train.values], label_encoder)


# --- MAE pretraining under a given scaling --------------------------------------------------

def _mae_run_name(scaling: str) -> str:
    return f"c5_mae_only_{scaling}"


def pretrain_mae(scaling: str, epochs: int = None, device: str = "cpu"):
    from torch.utils.data import DataLoader, TensorDataset, random_split

    from paper.models.mae import EEGMAE
    from paper.utils import EpochLogger, maybe_save_periodic_and_best

    config.set_seed(config.SEED)
    epochs = epochs or config.PRETRAIN_EPOCHS
    run_name = _mae_run_name(scaling)

    X_raw, subject_ids, subject_encoder = load_physionet_raw(band="narrow")
    X, channel_scale = scale_input(X_raw, scaling)
    n_subjects = len(subject_encoder.classes_)
    n_channels, n_times = X.shape[1], X.shape[2]

    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(subject_ids).long())
    n_val = max(1, int(0.1 * len(dataset)))
    train_set, val_set = random_split(
        dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(config.SEED),
    )
    train_loader = DataLoader(train_set, batch_size=config.PRETRAIN_BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=config.PRETRAIN_BATCH_SIZE, shuffle=False)

    model = EEGMAE(
        n_channels=n_channels, n_times=n_times, n_subjects=n_subjects,
        patch_size=config.PATCH_SIZE, embed_dim=config.EMBED_DIM,
        encoder_depth=config.ENCODER_DEPTH, encoder_heads=config.ENCODER_HEADS,
        decoder_dim=config.DECODER_DIM, decoder_depth=config.DECODER_DEPTH, decoder_heads=config.ENCODER_HEADS,
        mask_ratio=config.MASK_RATIO, use_grl=False, grl_lambda=0.0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.PRETRAIN_LR)
    logger = EpochLogger(os.path.join(RESULTS_DIR, f"{run_name}.csv"))

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        train_recon, train_n = 0.0, 0
        for x, _subj in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            losses = model(x, None)
            losses["loss"].backward()
            optimizer.step()
            train_recon += losses["recon_loss"].item() * x.size(0)
            train_n += x.size(0)

        model.eval()
        val_recon, val_n = 0.0, 0
        with torch.no_grad():
            for x, _subj in val_loader:
                x = x.to(device)
                losses = model(x, None)
                val_recon += losses["recon_loss"].item() * x.size(0)
                val_n += x.size(0)
        val_recon /= val_n

        logger.log(epoch=epoch, recon_loss=train_recon / train_n, val_recon_loss=val_recon)
        best_val_loss = maybe_save_periodic_and_best(
            model, optimizer, epoch, val_recon, best_val_loss,
            config.CHECKPOINT_DIR, run_name, config.CHECKPOINT_EVERY,
        )

    if channel_scale is not None:
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        np.save(os.path.join(config.CHECKPOINT_DIR, f"{run_name}_channel_scale.npy"), channel_scale)
    return model, subject_encoder


def _load_frozen_c5_encoder(scaling: str, n_channels: int, n_times: int, device: str):
    from paper.models.encoder import EEGTransformerEncoder

    run_name = _mae_run_name(scaling)
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"{run_name}_best.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    encoder = EEGTransformerEncoder(
        n_channels=n_channels, n_times=n_times, patch_size=config.PATCH_SIZE,
        embed_dim=config.EMBED_DIM, depth=config.ENCODER_DEPTH, heads=config.ENCODER_HEADS,
    ).to(device)
    encoder_state = {k[len("encoder."):]: v for k, v in ckpt["model"].items() if k.startswith("encoder.")}
    encoder.load_state_dict(encoder_state)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def _load_channel_scale(scaling: str):
    if scaling != "global_dataset_scale":
        return None
    path = os.path.join(config.CHECKPOINT_DIR, f"{_mae_run_name(scaling)}_channel_scale.npy")
    return np.load(path)


def probe_cross_subject(scaling: str, device: str = "cpu"):
    """Mirrors paper/eval_zero_shot.py's exact LOSO train/eval split on BCI-IV 2a, with the
    frozen scaling-specific encoder."""
    from paper.eval_zero_shot import extract_cls_features, train_linear_head
    from paper.utils import classification_metrics

    channel_scale = _load_channel_scale(scaling)
    per_subject_raw, label_encoder = load_bci2a_raw(band="narrow")
    n_channels, n_times = next(iter(per_subject_raw.values()))[0].shape[1:]
    n_classes = len(label_encoder.classes_)
    encoder = _load_frozen_c5_encoder(scaling, n_channels, n_times, device)

    subjects = config.EVAL_SUBJECTS
    name = f"c5_mae_crosssubject_{scaling}.csv"
    done = _done_keys(name, "held_out_subject")
    results = []
    for held_out in subjects:
        if str(held_out) in done:
            continue
        source_subjects = [s for s in subjects if s != held_out]
        source_X = np.concatenate([scale_input(per_subject_raw[s][0], scaling, channel_scale)[0]
                                    for s in source_subjects], axis=0)
        source_y = np.concatenate([per_subject_raw[s][1] for s in source_subjects], axis=0)
        target_X, _ = scale_input(per_subject_raw[held_out][0], scaling, channel_scale)
        target_y = per_subject_raw[held_out][1]

        source_feats = extract_cls_features(encoder, source_X, device)
        target_feats = extract_cls_features(encoder, target_X, device)
        head = train_linear_head(source_feats, torch.from_numpy(source_y).long(), n_classes, device)
        with torch.no_grad():
            pred = head(target_feats.to(device)).argmax(dim=1).cpu().numpy()
        metrics = classification_metrics(target_y, pred)
        row = {"held_out_subject": held_out, "scaling": scaling, **metrics}
        _append_csv(name, row)
        results.append(row)
    return results


def probe_in_distribution(scaling: str, device: str = "cpu"):
    """Mirrors paper/diagnose_in_distribution_probe.py's exact same-subject train/test split on
    BCI-IV 2a, with the frozen scaling-specific encoder."""
    from sklearn.linear_model import LogisticRegression

    from paper.eval_zero_shot import extract_cls_features
    from paper.utils import classification_metrics

    channel_scale = _load_channel_scale(scaling)
    name = f"c5_mae_indistribution_{scaling}.csv"
    done = _done_keys(name, "subject")
    encoder = None
    results = []
    for subject in config.EVAL_SUBJECTS:
        if str(subject) in done:
            continue
        X_train_raw, y_train, X_test_raw, y_test, _ = load_bci2a_subject_sessions_raw(subject, band="narrow")
        X_train, _ = scale_input(X_train_raw, scaling, channel_scale)
        X_test, _ = scale_input(X_test_raw, scaling, channel_scale)
        n_channels, n_times = X_train.shape[1], X_train.shape[2]
        if encoder is None:
            encoder = _load_frozen_c5_encoder(scaling, n_channels, n_times, device)

        train_feats = extract_cls_features(encoder, X_train, device).numpy()
        test_feats = extract_cls_features(encoder, X_test, device).numpy()
        clf = LogisticRegression(max_iter=1000).fit(train_feats, y_train)
        pred = clf.predict(test_feats)
        metrics = classification_metrics(y_test, pred)
        row = {"subject": subject, "scaling": scaling, **metrics}
        _append_csv(name, row)
        results.append(row)
    return results


# --- EEGNetv4 under scaling x band --------------------------------------------------------

def run_eegnet_ablation(scaling: str, band: str, subjects=None, device: str = "cpu", seed: int = 42):
    from paper.run_dl_loso_sweep import build_model, train_fold  # noqa: F401 (train_fold uses build_model)

    subjects = subjects or config.EVAL_SUBJECTS
    cell_key = f"c5_eegnet_{scaling}_{band}"
    name = f"{cell_key}.csv"
    done = _done_keys(name, "held_out_subject")

    per_subject_raw, label_encoder = load_bci2a_raw(band=band, subjects=subjects)
    n_classes = len(label_encoder.classes_)

    for held_out in subjects:
        if str(held_out) in done:
            continue
        source_subjects = [s for s in subjects if s != held_out]
        val_subject = max(source_subjects)
        train_subjects = [s for s in source_subjects if s != val_subject]

        Xtr_raw = np.concatenate([per_subject_raw[s][0] for s in train_subjects], axis=0)
        ytr = np.concatenate([per_subject_raw[s][1] for s in train_subjects], axis=0)
        Xtr, channel_scale = scale_input(Xtr_raw, scaling)  # fit on the gradient-training pool only
        Xval_raw, yval = per_subject_raw[val_subject]
        Xval, _ = scale_input(Xval_raw, scaling, channel_scale)
        Xtest_raw, ytest = per_subject_raw[held_out]
        Xtest, _ = scale_input(Xtest_raw, scaling, channel_scale)

        t0 = time.time()
        acc, kappa, n_epochs = train_fold("eegnetv4", Xtr, ytr, Xval, yval, Xtest, ytest, seed, n_classes, device)
        elapsed = time.time() - t0
        print(f"[{cell_key}] held_out={held_out} acc={acc*100:.2f}% kappa={kappa:.3f} "
              f"epochs={n_epochs} ({elapsed:.1f}s)", flush=True)
        _append_csv(name, {"held_out_subject": held_out, "accuracy": acc, "kappa": kappa, "n_epochs": n_epochs})
    return cell_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["mae_pretrain", "mae_probe", "eegnet", "all"], required=True)
    parser.add_argument("--scaling", choices=SCALINGS, default=None)
    parser.add_argument("--band", choices=list(BANDS), default="narrow")
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    scalings = [args.scaling] if args.scaling else list(SCALINGS)

    if args.task in ("mae_pretrain", "all"):
        for scaling in scalings:
            print(f"=== pretrain_mae({scaling}) ===", flush=True)
            pretrain_mae(scaling, epochs=args.epochs, device=device)

    if args.task in ("mae_probe", "all"):
        for scaling in scalings:
            print(f"=== probe_cross_subject({scaling}) ===", flush=True)
            probe_cross_subject(scaling, device=device)
            print(f"=== probe_in_distribution({scaling}) ===", flush=True)
            probe_in_distribution(scaling, device=device)

    if args.task in ("eegnet", "all"):
        bands = list(BANDS) if args.task == "all" else [args.band]
        for scaling in scalings:
            for band in bands:
                print(f"=== run_eegnet_ablation({scaling}, {band}) ===", flush=True)
                run_eegnet_ablation(scaling, band, device=device)


if __name__ == "__main__":
    main()
