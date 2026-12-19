"""Feeds identical EEG inputs to (a) the fixed braindecode LaBraM
this project's pipeline uses, and (b) the official LaBraM repository implementation
(https://github.com/935963004/LaBraM, cloned to a local temp directory this session) loaded with
its own released checkpoint (`checkpoints/labram-base.pth`, bundled in that clone), and compares
the resulting embeddings numerically (max/mean absolute difference, cosine similarity).

Finding (this script's reason for existing): comparing the two architectures' source directly
(braindecode's `labram.py` vs the official `modeling_finetune.py`) shows braindecode's patch
embedding has an extra, braindecode-specific trained component the official architecture does not
have at all. The official model patchifies its input by a plain reshape (no parameters); braindecode's
default (`learned_patcher=True`, hardcoded internally -- not exposed as a constructor argument on
`braindecode.models.Labram`) instead routes the raw signal through an extra trained `nn.Conv1d`
("segment_patch.patcher") before the shared, officially-pretrained TemporalConv stage. This
project's existing pipeline (`eval_foundation_model_labram.py::load_frozen_labram`) builds the
model with this default, so every zero-shot/positive-control number reported so far included this
extra layer. braindecode's own `_SegmentPatch.forward` stores `learned_patcher` as a plain instance
attribute (not a buffer baked into the checkpoint's architecture), so it can be overridden after
construction (`model.patch_embed.segment_patch.learned_patcher = False`) to force the same plain
reshape the official architecture uses, with no other change to the (correctly loaded, Task-A1-fixed)
pretrained weights. This script compares three configurations against the official reference:
  (1) braindecode, current pipeline default (learned_patcher=True, the extra trained conv active)
  (2) braindecode, patcher bypassed (learned_patcher=False, plain reshape -- official-equivalent)
  (3) the official repository's own NeuralTransformer + its own checkpoint (the reference)
A large mismatch between (1) and (3), closing substantially in (2), would mean the extra trained
conv is itself degrading the frozen representation independent of the qk-norm weight-loading bug
fixed elsewhere in this project (see diagnose_labram_qknorm_fix.py) -- a mismatch here is a finding
to fix, not to explain away.

    python -m paper.diagnose_labram_embedding_crosscheck
"""
import json
import os
import sys
from functools import partial

import moabb.datasets as _md
if not hasattr(_md, "BNCI2014001"):
    _md.BNCI2014001 = _md.BNCI2014_001

import numpy as np
import torch
import torch.nn as nn

from paper import config
from paper.eval_foundation_model_labram import get_labram_channels, get_input_chans, load_frozen_labram
from paper.eval_labram_wideband import _load_subject_official_preproc

OFFICIAL_REPO = os.environ.get("LABRAM_OFFICIAL_REPO", "/tmp/labram_official")
OFFICIAL_CKPT = os.path.join(OFFICIAL_REPO, "checkpoints", "labram-base.pth")
RESULTS_DIR = config.RESULTS_DIR


def _load_official_model(channels, device):
    sys.path.insert(0, OFFICIAL_REPO)
    from modeling_finetune import labram_base_patch200_200  # noqa: E402

    model = labram_base_patch200_200(pretrained=False, num_classes=0, init_values=0.1)
    ckpt = torch.load(OFFICIAL_CKPT, map_location="cpu", weights_only=False)
    checkpoint_model = ckpt["model"] if "model" in ckpt else ckpt
    new_dict = {k[len("student."):]: v for k, v in checkpoint_model.items() if k.startswith("student.")}
    for k in list(new_dict.keys()):
        if "relative_position_index" in k:
            new_dict.pop(k)
    state_dict = model.state_dict()
    for k in ["head.weight", "head.bias"]:
        if k in new_dict and (k not in state_dict or new_dict[k].shape != state_dict[k].shape):
            new_dict.pop(k)
    incompatible = model.load_state_dict(new_dict, strict=False)
    print(f"[official model] missing_keys={incompatible.missing_keys}")
    print(f"[official model] unexpected_keys={incompatible.unexpected_keys}")
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _official_forward(model, X, channels, device):
    """X: (batch, chans, 600) -> reshape to (batch, chans, 3, 200), matching the official
    architecture's required pre-patchified input shape, exactly (no learned transform)."""
    batch, chans, times = X.shape
    x = torch.from_numpy(X).to(device).view(batch, chans, times // 200, 200)
    input_chans = get_input_chans(channels)
    with torch.no_grad():
        feats = model.forward_features(x, input_chans=input_chans,
                                         return_patch_tokens=False, return_all_tokens=False)
    return feats.cpu().numpy()


def _braindecode_forward(model, X, device):
    with torch.no_grad():
        feats = model.forward_features(torch.from_numpy(X).to(device),
                                         return_patch_tokens=False, return_all_tokens=False)
    return feats.cpu().numpy()


def _prenorm_forward(model, forward_fn, *args):
    """Temporarily swaps fc_norm for Identity so the comparison isolates the actually-pretrained
    transformer trunk from fc_norm -- a layer neither checkpoint's "student" pretraining state
    provides in a directly comparable form (see module docstring addendum below)."""
    orig_fc_norm = model.fc_norm
    model.fc_norm = nn.Identity()
    try:
        return forward_fn(model, *args)
    finally:
        model.fc_norm = orig_fc_norm


def _compare(name, a, b):
    diff = np.abs(a - b)
    max_abs = diff.max()
    mean_abs = diff.mean()
    cos = np.array([
        np.dot(a[i], b[i]) / (np.linalg.norm(a[i]) * np.linalg.norm(b[i]) + 1e-12)
        for i in range(len(a))
    ])
    print(f"[{name}] max_abs_diff={max_abs:.4f} mean_abs_diff={mean_abs:.4f} "
          f"mean_cosine_sim={cos.mean():.4f} (+/-{cos.std():.4f})")
    return {"comparison": name, "max_abs_diff": float(max_abs), "mean_abs_diff": float(mean_abs),
            "mean_cosine_sim": float(cos.mean()), "std_cosine_sim": float(cos.std())}


def main():
    device = torch.device("cpu")  # small batch, inference-only, no need for GPU
    channels, dropped = get_labram_channels()
    print(f"Using {len(channels)} channels (dropped {dropped})")

    X, y, is_train = _load_subject_official_preproc(1, channels)
    X = X[:32]  # a representative batch is sufficient for an embedding cross-check, not a LOSO eval
    n_chans, n_times = X.shape[1], X.shape[2]

    official_model = _load_official_model(channels, device)
    official_feats = _official_forward(official_model, X, channels, device)

    bd_default = load_frozen_labram(n_chans, n_times, device, channels=channels)
    bd_default_feats = _braindecode_forward(bd_default, X, device)

    bd_nolearn = load_frozen_labram(n_chans, n_times, device, channels=channels)
    bd_nolearn.patch_embed.segment_patch.learned_patcher = False
    bd_nolearn_feats = _braindecode_forward(bd_nolearn, X, device)

    # Pre-fc_norm comparison: isolates the actually-pretrained transformer trunk (shared by both
    # implementations) from fc_norm, a layer the raw official pretraining checkpoint does not
    # provide at all (see module docstring) -- braindecode's checkpoint supplies a substitute value
    # for it of undocumented provenance, so comparing WITH fc_norm included conflates "does the
    # pretrained trunk agree" with "do two different, non-comparable fc_norm layers agree."
    official_prenorm = _prenorm_forward(official_model, _official_forward, X, channels, device)
    bd_default_prenorm = _prenorm_forward(bd_default, _braindecode_forward, X, device)
    bd_nolearn_prenorm = _prenorm_forward(bd_nolearn, _braindecode_forward, X, device)

    results = [
        _compare("[final output, incl. fc_norm] official vs braindecode-default(learned_patcher=True, current pipeline)",
                  official_feats, bd_default_feats),
        _compare("[final output, incl. fc_norm] official vs braindecode-no_learned_patcher(official-equivalent reshape)",
                  official_feats, bd_nolearn_feats),
        _compare("[final output, incl. fc_norm] braindecode-default vs braindecode-no_learned_patcher",
                  bd_default_feats, bd_nolearn_feats),
        _compare("[pre-fc_norm trunk only] official vs braindecode-default(learned_patcher=True, current pipeline)",
                  official_prenorm, bd_default_prenorm),
        _compare("[pre-fc_norm trunk only] official vs braindecode-no_learned_patcher(official-equivalent reshape)",
                  official_prenorm, bd_nolearn_prenorm),
        _compare("[pre-fc_norm trunk only] braindecode-default vs braindecode-no_learned_patcher",
                  bd_default_prenorm, bd_nolearn_prenorm),
    ]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "a4_labram_embedding_crosscheck.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
