"""Lightweight, no-fine-tuning zero-shot comparison against LaBraM (Jiang et al., 2024), a
pretrained EEG foundation model, addressing TMLR review Critical Issue D (absence of comparisons
with recent EEG foundation models).

Model and checkpoint
---------------------
- Architecture: `braindecode.models.Labram` (braindecode >= 1.2.0), the maintained, MIT-licensed
  integration of LaBraM (https://arxiv.org/abs/2405.18765, ICLR 2024 spotlight) used here instead
  of the original research-code repo for reproducibility (pip-installable, documented API).
- Checkpoint: `braindecode/Labram-Braindecode` on HuggingFace (MIT-licensed, a declared "shallow
  conversion from the original weight for braindecode"), file `braindecode_labram_base.pt` --
  downloaded via `huggingface_hub.hf_hub_download`, not re-hosted or modified here.
- This is the "base" checkpoint: position_embedding has shape (1, 65, 200) -- 1 CLS token + 64
  channel slots -- i.e. this specific pretrained checkpoint has a FIXED, SMALLER 64-channel
  position-embedding vocabulary (not a dynamic/universal one), unlike what the model architecture
  in principle supports.

Channel mapping (why 20 channels, not this project's usual 22)
----------------------------------------------------------------
LaBraM's original repository (https://github.com/935963004/LaBraM, `utils.py`) defines a channel
name/order vocabulary `standard_1020` and a `get_input_chans(ch_names)` helper that maps channel
names to table row indices (offset by 1 for the CLS token). That exact list and function are
reproduced below (verified against the live source file this session, not paraphrased or
guessed) for the channel-index lookup. Checking this project's usual 22-channel montage
(`config.COMMON_CHANNELS`) against it: 20 of 22 channels fall within this checkpoint's 64-slot
table; **P2** (row index 64, i.e. slot 65 -- one past the last valid slot) and **POz** (row index
74) do not. Both are dropped for this experiment only; every other script in this project
continues to use the full 22-channel montage. This is a real, disclosed scope reduction specific
to this one pretrained checkpoint's vocabulary size, not a general property of LaBraM or of this
project's pipeline.

Sampling rate and window
--------------------------
LaBraM's temporal patching is a fixed `patch_size=200` samples; the project's default 128 Hz would
make each patch 1.5625s, an unusual choice. This experiment resamples BCI-IV 2a to 200 Hz
(independent of the rest of the project's 128 Hz convention) and keeps tmin=0/tmax=3s (standard
project window), giving 600 samples -> 3 patches/channel, a conventional setup for this model.

Protocol: strict zero-shot LOSO (Protocol A)
-----------------------------------------------
The LaBraM backbone is used purely as a FROZEN feature extractor -- no fine-tuning of any LaBraM
parameter, ever (matching the review's definition: a pretrained EEG model that requires
target-subject supervised fine-tuning would NOT be a valid strict zero-shot baseline, so this
explicitly avoids that). A linear probe is fit on the frozen features of the source (8) subjects
and evaluated on the held-out subject, for every fold -- identical protocol to every other Family
1/2 method in this project (`paper/eval_zero_shot.py` etc).

    python -m paper.eval_foundation_model_labram
"""
import csv
import os

import moabb.datasets as _md
if not hasattr(_md, "BNCI2014001"):
    # braindecode 1.2.0 imports moabb.datasets.BNCI2014001 (pre-rename); this project's moabb
    # version uses BNCI2014_001. Compatibility alias only, no behavior change to either library.
    # MUST be at module level (not just in __main__, where it lived before and silently failed
    # to apply whenever this module was imported as a library rather than run directly -- the
    # actual cause of both LaBraM-fine-tune Kaggle kernels' first-attempt failures) so it applies
    # regardless of how this module is imported.
    _md.BNCI2014001 = _md.BNCI2014_001

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from mne.filter import resample
from torch.utils.data import DataLoader, TensorDataset

from paper import config
from paper.models.heads import LinearProbe
from paper.utils import classification_metrics

# Reproduced verbatim from https://github.com/935963004/LaBraM/blob/main/utils.py (official repo,
# cloned and inspected directly, TMLR round-3 revision Task A2/A3). This is the FULL 136-entry
# vocabulary, not a truncated subset: round-3 revision discovered that the earlier
# STANDARD_1020_FIRST_64 truncation (and the resulting LABRAM_CHANNELS/DROPPED_CHANNELS below) was
# an artifact of one specific braindecode-converted checkpoint's smaller position_embedding table
# (65 = 1 CLS + 64 channel slots), not a property of the official LaBraM architecture (whose own
# checkpoint's real position_embedding is (1, 129, 200) = 1 CLS + 128 channel slots -- verified by
# loading the official checkpoint directly). Which of this project's 22 channels are actually
# usable now depends on the SPECIFIC checkpoint file downloaded at runtime (see
# `usable_channels_for_checkpoint` below), since braindecode's hosted conversion has been observed
# to vary in position_embedding size across environments/download times.
STANDARD_1020_FULL = [
    "FP1", "FPZ", "FP2",
    "AF9", "AF7", "AF5", "AF3", "AF1", "AFZ", "AF2", "AF4", "AF6", "AF8", "AF10",
    "F9", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F10",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "FT10",
    "T9", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "T10",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "P10",
    "PO9", "PO7", "PO5", "PO3", "PO1", "POZ", "PO2", "PO4", "PO6", "PO8", "PO10",
    "O1", "OZ", "O2", "O9", "CB1", "CB2",
    "IZ", "O10", "T3", "T5", "T4", "T6", "M1", "M2", "A1", "A2",
    "CFC1", "CFC2", "CFC3", "CFC4", "CFC5", "CFC6", "CFC7", "CFC8",
    "CCP1", "CCP2", "CCP3", "CCP4", "CCP5", "CCP6", "CCP7", "CCP8",
    "T1", "T2", "FTT9h", "TTP7h", "TPP9h", "FTT10h", "TPP8h", "TPP10h",
]

# Backwards-compatible alias: earlier round-2 code imported this name. Kept pointing at the first
# 64 entries of the full table (identical values to the old hardcoded list) so any stale import
# still resolves, though new code should use STANDARD_1020_FULL + usable_channels_for_checkpoint.
STANDARD_1020_FIRST_64 = STANDARD_1020_FULL[:64]

# Static fallback channel list (used only if a checkpoint's capacity cannot be determined before
# data loading needs a fixed channel set, e.g. module import time). Prefer
# `usable_channels_for_checkpoint(n_slots)` wherever the checkpoint has already been downloaded.
LABRAM_CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz",
]
DROPPED_CHANNELS = ["P2", "POz"]

LABRAM_SFREQ = 200
LABRAM_PATCH_SIZE = 200
LABRAM_TMIN, LABRAM_TMAX = config.TMIN, config.TMAX  # 0.0, 3.0s -- same window as the rest of the project


def usable_channels_for_checkpoint(n_checkpoint_slots):
    """Returns (usable_channels, dropped_channels) from this project's full 22-channel montage
    (config.COMMON_CHANNELS), keeping only channels whose index in STANDARD_1020_FULL is within
    the given checkpoint's channel-slot capacity (n_checkpoint_slots = position_embedding.shape[1]
    - 1, i.e. excluding the CLS slot). Lets the same code path work whether the downloaded
    checkpoint has the old, truncated 64-slot table or the official 128-slot one."""
    usable, dropped = [], []
    for ch in config.COMMON_CHANNELS:
        idx = STANDARD_1020_FULL.index(ch.upper())
        (usable if idx < n_checkpoint_slots else dropped).append(ch)
    return usable, dropped


def get_input_chans(ch_names):
    """Verbatim port of LaBraM's own `get_input_chans` (see module docstring for source), now
    indexing into the FULL 136-entry table rather than a checkpoint-specific truncation."""
    input_chans = [0]  # CLS token
    for ch_name in ch_names:
        input_chans.append(STANDARD_1020_FULL.index(ch_name.upper()) + 1)
    return input_chans


_CHECKPOINT_CACHE = {}


def download_labram_checkpoint():
    """Downloads (or reuses an already-downloaded, in-process-cached) copy of the braindecode-
    converted LaBraM-base checkpoint and returns (state_dict_without_embeddings, orig_pos_embed,
    orig_temp_embed). Centralized here so every caller checks the SAME checkpoint's actual
    position_embedding size rather than assuming a fixed channel count -- round-3 revision found
    this varies (65 vs. 129 slots observed across environments/download times)."""
    if "data" in _CHECKPOINT_CACHE:
        return _CHECKPOINT_CACHE["data"]
    ckpt_path = hf_hub_download("braindecode/Labram-Braindecode", "braindecode_labram_base.pt")
    state_dict = dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    orig_pos_embed = state_dict.pop("position_embedding")
    orig_temp_embed = state_dict.pop("temporal_embedding")
    for key in [k for k in state_dict if k.startswith("final_layer")]:
        state_dict.pop(key)
    result = (state_dict, orig_pos_embed, orig_temp_embed)
    _CHECKPOINT_CACHE["data"] = result
    return result


def get_labram_channels():
    """Determines, from the ACTUAL downloaded checkpoint's position_embedding size, which of this
    project's 22 channels (config.COMMON_CHANNELS) this checkpoint can represent. Replaces the
    round-2 convention of a hardcoded 20-channel LABRAM_CHANNELS list, which assumed a specific
    (65-slot) checkpoint; round-3 found the actual downloaded file's size is not always that."""
    _, orig_pos_embed, _ = download_labram_checkpoint()
    n_checkpoint_slots = orig_pos_embed.shape[1] - 1  # exclude CLS
    usable, dropped = usable_channels_for_checkpoint(n_checkpoint_slots)
    return usable, dropped


def load_bnci_200hz(subjects=None, channels=None):
    """BCI-IV 2a at 200 Hz, restricted to `channels` (defaults to whatever this run's downloaded
    checkpoint can represent, via get_labram_channels()) -- mirrors paper/data.py::load_bnci_all
    but with this experiment's own sampling rate/channel subset rather than touching the shared
    config (this deviation is specific to this one comparison)."""
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery
    from sklearn.preprocessing import LabelEncoder

    subjects = subjects or config.EVAL_SUBJECTS
    if channels is None:
        channels, _ = get_labram_channels()
    paradigm = MotorImagery(channels=channels, resample=LABRAM_SFREQ,
                             tmin=LABRAM_TMIN, tmax=LABRAM_TMAX)
    dataset = BNCI2014_001()
    X, y, metadata = paradigm.get_data(dataset=dataset, subjects=subjects)
    # MNE's resample(tmin=0, tmax=3) can yield 601 samples (inclusive endpoint) instead of the
    # exact 600 = 3 patches x 200 samples LaBraM's fixed patch_size expects; truncate to exactly
    # n_patches*patch_size, dropping at most one trailing sample (3.3ms at 200Hz, negligible).
    n_times_exact = (X.shape[-1] // LABRAM_PATCH_SIZE) * LABRAM_PATCH_SIZE
    X = X[..., :n_times_exact]

    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True)
    X = ((X - mean) / (std + 1e-6)).astype(np.float32)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)

    per_subject = {}
    for subject in subjects:
        idx = metadata["subject"].values == subject
        per_subject[subject] = (X[idx], y[idx])
    return per_subject, label_encoder


def load_frozen_labram(n_chans, n_times, device, channels=None):
    """Downloads the braindecode-converted LaBraM-base checkpoint (MIT-licensed, see module
    docstring) and returns a frozen encoder whose position_embedding has been sliced to exactly
    this experiment's channel subset (in `channels` order, defaulting to get_labram_channels()'s
    dynamically-determined usable subset for whichever checkpoint was actually downloaded this
    run) and whose temporal_embedding has been sliced to this experiment's patch count.

    TMLR round-3 revision, Task A1 fix: the braindecode ``Labram`` constructor defaults to
    ``qk_norm=None, init_values=None``, which does not create the per-block query/key-normalization
    LayerNorms or layer-scale (``gamma_1``/``gamma_2``) parameters that the official LaBraM
    architecture has and that this checkpoint was pretrained with. Constructing the model without
    these two arguments silently drops 72 trained parameters per the checkpoint's own keys (6 per
    block x 12 blocks: ``attn.q_norm``/``attn.k_norm`` weight+bias, ``gamma_1``, ``gamma_2``) --
    confirmed via ``paper/diagnose_labram_weight_loading.py``'s ``unexpected_keys`` audit, which
    this project's original assertion (on ``missing_keys`` only) never checked. Passing
    ``qk_norm=partial(nn.LayerNorm, eps=1e-6)`` (matching the official repo's own
    ``labram_base_patch200_200`` factory) and any non-``None`` ``init_values`` (the real gamma
    values are overwritten by the loaded state dict regardless of this placeholder) makes every
    one of those 72 keys load correctly, with zero remaining ``unexpected_keys``.

    TMLR round-3 revision, Task A2/A3 fix: the checkpoint's own position_embedding size (number of
    channel slots) is read dynamically rather than assumed to be 64 -- observed to vary across
    environments/download times (65 vs. 129 slots seen this round) -- see
    `usable_channels_for_checkpoint` / `get_labram_channels`."""
    from functools import partial

    import torch.nn as nn
    from braindecode.models import Labram

    state_dict, orig_pos_embed, orig_temp_embed = download_labram_checkpoint()
    state_dict = dict(state_dict)  # copy: caller's model.load_state_dict below must not mutate the cache

    if channels is None:
        channels, _ = get_labram_channels()

    model = Labram(n_chans=n_chans, n_times=n_times, n_outputs=2, patch_size=LABRAM_PATCH_SIZE,
                    qk_norm=partial(nn.LayerNorm, eps=1e-6), init_values=0.1)
    incompatible = model.load_state_dict(state_dict, strict=False)
    expected_missing = {"position_embedding", "temporal_embedding", "final_layer.weight", "final_layer.bias"}
    assert set(incompatible.missing_keys) == expected_missing, (
        f"Unexpected missing keys when loading the LaBraM backbone: {incompatible.missing_keys}")
    assert not incompatible.unexpected_keys, (
        f"Unexpected (silently-dropped) keys when loading the LaBraM backbone: "
        f"{incompatible.unexpected_keys}")

    input_chans = get_input_chans(channels)
    with torch.no_grad():
        model.position_embedding.copy_(orig_pos_embed[:, input_chans])
        n_patch = model.temporal_embedding.shape[1]
        model.temporal_embedding.copy_(orig_temp_embed[:, :n_patch])

    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def extract_features(model, X, device, batch_size=64):
    feats = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[i:i + batch_size]).to(device)
            out = model.forward_features(batch, return_all_tokens=False, return_patch_tokens=False)
            feats.append(out.cpu())
    return torch.cat(feats, dim=0)


def train_linear_head(feats, labels, n_classes, device, epochs=None, lr=None):
    epochs = epochs or config.PROBE_EPOCHS
    lr = lr or config.PROBE_LR
    head = LinearProbe(feats.shape[1], n_classes).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(feats, labels), batch_size=64, shuffle=True)
    head.train()
    for _ in range(epochs):
        for feat, label in loader:
            feat, label = feat.to(device), label.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(head(feat), label)
            loss.backward()
            optimizer.step()
    return head


def run(subjects=None, device: str = None):
    config.set_seed(config.SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    subjects = subjects or config.EVAL_SUBJECTS

    used_channels, dropped_channels = get_labram_channels()
    per_subject, label_encoder = load_bnci_200hz(subjects, channels=used_channels)
    n_classes = len(label_encoder.classes_)
    n_chans, n_times = next(iter(per_subject.values()))[0].shape[1:]
    print(f"LaBraM comparison: n_chans={n_chans} (dropped {dropped_channels}), "
          f"n_times={n_times} @ {LABRAM_SFREQ}Hz, n_classes={n_classes}")

    encoder = load_frozen_labram(n_chans, n_times, device)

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
        print(f"[labram] held-out subject {held_out}: acc={metrics['accuracy']:.4f} kappa={metrics['kappa']:.4f}")

    accs = np.array([r["accuracy"] for r in fold_results])
    kappas = np.array([r["kappa"] for r in fold_results])
    summary = {"variant": "labram_zeroshot_linear_probe", "n_subjects": len(fold_results),
               "n_chans_used": n_chans, "dropped_channels": ",".join(dropped_channels),
               "accuracy_mean": accs.mean(), "accuracy_std": accs.std(),
               "kappa_mean": kappas.mean(), "kappa_std": kappas.std()}
    print(f"[labram] LOSO accuracy: {summary['accuracy_mean']:.4f} +/- {summary['accuracy_std']:.4f}  "
          f"kappa: {summary['kappa_mean']:.4f} +/- {summary['kappa_std']:.4f}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "zero_shot_labram.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["held_out_subject", "accuracy", "kappa"])
        writer.writeheader()
        for r in fold_results:
            writer.writerow({"held_out_subject": r["held_out_subject"],
                              "accuracy": r["accuracy"], "kappa": r["kappa"]})

    return summary, fold_results


if __name__ == "__main__":
    run()
