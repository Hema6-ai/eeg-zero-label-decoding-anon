"""TMLR round-3 revision, Task A1: pretrained-weight loading diagnostic for the LaBraM checkpoint
used throughout this project (paper/eval_foundation_model_labram.py).

Two checks, both addressing the reviewer's concern that near-chance LaBraM performance could be
an artifact of a broken or partial weight load rather than a genuine property of the checkpoint:

1. State-dict key audit. Reports exactly which keys matched between the downloaded checkpoint and
   the braindecode `Labram` module, which were missing (present in the module, absent in the
   checkpoint) and which were unexpected (present in the checkpoint, absent/unused by the module).
   `eval_foundation_model_labram.py::load_frozen_labram` loads with `strict=False` and asserts the
   missing-key set equals exactly {position_embedding, temporal_embedding, final_layer.weight,
   final_layer.bias} -- this script makes that check a permanent, logged artifact instead of an
   assertion that silently passes, and additionally reports `unexpected_keys` (never checked
   before) and the number of parameters covered by matched keys vs. total.

2. Random-init control. braindecode's `Labram` does not expose the original LaBraM pretraining
   objective (masked-patch reconstruction against a VQ-NSP codebook) -- that head lives only in
   the official repository's own pretraining code (github.com/935963004/LaBraM), not in the
   downstream encoder braindecode ports. A literal "masked-token prediction loss, pretrained vs.
   random init" therefore is not computable from this integration alone; see
   reports/round3/A3_official_repo_crosscheck.md for an attempt to use the official repo directly.
   As the best available substitute using only the braindecode integration, this script compares
   PRETRAINED vs. RANDOMLY-INITIALIZED (same architecture, no checkpoint loaded) frozen encoders on
   the identical in-distribution (same-subject train/test, no cross-subject transfer) linear-probe
   task used in paper/diagnose_labram_positive_control.py's control (i). If the pretrained
   checkpoint carries useful structure at all, its frozen features should support a meaningfully
   higher in-distribution linear-probe accuracy than random features of the same architecture; if
   the two are statistically indistinguishable, that is reported as-is, not papered over.

    python -m paper.diagnose_labram_weight_loading
"""
import csv
import json
import os

import numpy as np
import torch

import moabb.datasets as _moabb_datasets
if not hasattr(_moabb_datasets, "BNCI2014001"):
    _moabb_datasets.BNCI2014001 = _moabb_datasets.BNCI2014_001
from sklearn.linear_model import LogisticRegression

from paper import config
from paper.diagnose_labram_positive_control import load_subject_sessions_labram, extract_cls_at_depth
from paper.eval_foundation_model_labram import LABRAM_PATCH_SIZE, get_input_chans, get_labram_channels
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR


def audit_state_dict(n_chans, n_times, device="cpu"):
    """Loads the checkpoint exactly as load_frozen_labram does, but reports the full key
    reconciliation instead of only asserting on missing_keys."""
    from braindecode.models import Labram
    from huggingface_hub import hf_hub_download

    ckpt_path = hf_hub_download("braindecode/Labram-Braindecode", "braindecode_labram_base.pt")
    state_dict = dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    checkpoint_keys = set(state_dict.keys())
    checkpoint_param_count = sum(v.numel() for v in state_dict.values() if hasattr(v, "numel"))

    orig_pos_embed = state_dict.pop("position_embedding")
    orig_temp_embed = state_dict.pop("temporal_embedding")
    for key in [k for k in state_dict if k.startswith("final_layer")]:
        state_dict.pop(key)

    model = Labram(n_chans=n_chans, n_times=n_times, n_outputs=2, patch_size=LABRAM_PATCH_SIZE)
    model_keys = set(model.state_dict().keys())
    model_param_count = sum(p.numel() for p in model.parameters())

    incompatible = model.load_state_dict(state_dict, strict=False)
    missing_keys = sorted(incompatible.missing_keys)
    unexpected_keys = sorted(incompatible.unexpected_keys)
    matched_keys = sorted((checkpoint_keys - {"position_embedding", "temporal_embedding"}
                            - {k for k in checkpoint_keys if k.startswith("final_layer")})
                          & model_keys)
    matched_param_count = sum(model.state_dict()[k].numel() for k in matched_keys)

    # position_embedding / temporal_embedding are handled manually (sliced to this experiment's
    # channel subset / patch count), not via load_state_dict -- apply them the same way
    # load_frozen_labram does, and verify shapes are compatible before copying.
    used_channels, _ = get_labram_channels()
    input_chans = get_input_chans(used_channels)
    pos_slice = orig_pos_embed[:, input_chans]
    pos_ok = pos_slice.shape == model.position_embedding.shape
    n_patch = model.temporal_embedding.shape[1]
    temp_slice = orig_temp_embed[:, :n_patch]
    temp_ok = temp_slice.shape == model.temporal_embedding.shape
    if pos_ok:
        with torch.no_grad():
            model.position_embedding.copy_(pos_slice)
    if temp_ok:
        with torch.no_grad():
            model.temporal_embedding.copy_(temp_slice)

    report = {
        "checkpoint_total_keys": len(checkpoint_keys),
        "checkpoint_total_params": int(checkpoint_param_count),
        "model_total_keys": len(model_keys),
        "model_total_params": int(model_param_count),
        "matched_keys": len(matched_keys),
        "matched_params": int(matched_param_count),
        "matched_param_fraction": round(matched_param_count / model_param_count, 6),
        "missing_keys": missing_keys,
        "missing_keys_count": len(missing_keys),
        "unexpected_keys": unexpected_keys,
        "unexpected_keys_count": len(unexpected_keys),
        "expected_missing_set": sorted(["position_embedding", "temporal_embedding",
                                         "final_layer.weight", "final_layer.bias"]),
        "missing_keys_match_expected": missing_keys == sorted(
            ["position_embedding", "temporal_embedding", "final_layer.weight", "final_layer.bias"]),
        "position_embedding_slice_shape_ok": pos_ok,
        "position_embedding_checkpoint_shape": list(orig_pos_embed.shape),
        "position_embedding_model_shape": list(model.position_embedding.shape),
        "temporal_embedding_slice_shape_ok": temp_ok,
        "temporal_embedding_checkpoint_shape": list(orig_temp_embed.shape),
        "temporal_embedding_model_shape": list(model.temporal_embedding.shape),
    }
    return report, model


def run_probe(model, subjects, device):
    rows = []
    for subject in subjects:
        Xtr, ytr, Xte, yte, _ = load_subject_sessions_labram(subject, zscore=True)
        train_feats = extract_cls_at_depth(model, Xtr, device, depth=None)
        test_feats = extract_cls_at_depth(model, Xte, device, depth=None)
        clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
        clf.fit(train_feats, ytr)
        pred = clf.predict(test_feats)
        metrics = classification_metrics(yte, pred)
        metrics["subject"] = subject
        rows.append(metrics)
        print(f"  subject={subject} acc={metrics['accuracy']*100:.2f}% kappa={metrics['kappa']:.3f}", flush=True)
    accs = np.array([r["accuracy"] for r in rows])
    return rows, accs


def main():
    device = "cpu"
    subjects = config.EVAL_SUBJECTS
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Use one subject's data just to get the right (n_chans, n_times) shape for model construction.
    Xtr, _, _, _, _ = load_subject_sessions_labram(subjects[0], zscore=True)
    n_chans, n_times = Xtr.shape[1], Xtr.shape[2]

    print("=== A1(a): state-dict key audit ===", flush=True)
    report, pretrained_model = audit_state_dict(n_chans, n_times, device)
    for k, v in report.items():
        print(f"  {k}: {v}")
    with open(os.path.join(RESULTS_DIR, "a1_labram_statedict_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {os.path.join(RESULTS_DIR, 'a1_labram_statedict_audit.json')}", flush=True)

    print("\n=== A1(b): pretrained vs. random-init in-distribution probe ===", flush=True)
    from braindecode.models import Labram
    torch.manual_seed(config.SEED)
    random_model = Labram(n_chans=n_chans, n_times=n_times, n_outputs=2, patch_size=LABRAM_PATCH_SIZE)
    random_model.eval()
    for p in random_model.parameters():
        p.requires_grad_(False)

    print("-- pretrained --", flush=True)
    pretrained_rows, pretrained_accs = run_probe(pretrained_model, subjects, device)
    print("-- random init (same architecture, same channel/patch count, no checkpoint) --", flush=True)
    random_rows, random_accs = run_probe(random_model, subjects, device)

    from scipy.stats import wilcoxon
    diffs = pretrained_accs - random_accs
    if np.any(diffs != 0):
        stat, p_value = wilcoxon(pretrained_accs, random_accs)
    else:
        p_value = 1.0

    summary = {
        "pretrained_accuracy_mean": float(pretrained_accs.mean()),
        "pretrained_accuracy_std": float(pretrained_accs.std()),
        "random_init_accuracy_mean": float(random_accs.mean()),
        "random_init_accuracy_std": float(random_accs.std()),
        "mean_paired_diff": float(diffs.mean()),
        "wilcoxon_p": float(p_value),
        "n_subjects": len(subjects),
        "chance_level": 0.25,
    }
    print(f"\nPretrained:  {summary['pretrained_accuracy_mean']*100:.2f}% +/- "
          f"{summary['pretrained_accuracy_std']*100:.2f}%")
    print(f"Random init: {summary['random_init_accuracy_mean']*100:.2f}% +/- "
          f"{summary['random_init_accuracy_std']*100:.2f}%")
    print(f"Paired diff: {summary['mean_paired_diff']*100:+.2f}pp, Wilcoxon p={summary['wilcoxon_p']:.4f}")

    with open(os.path.join(RESULTS_DIR, "a1_labram_pretrained_vs_random.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "a1_labram_pretrained_vs_random_perfold.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "pretrained_accuracy", "random_accuracy"])
        writer.writeheader()
        for p_row, r_row in zip(pretrained_rows, random_rows):
            writer.writerow({"subject": p_row["subject"], "pretrained_accuracy": p_row["accuracy"],
                              "random_accuracy": r_row["accuracy"]})
    print(f"Wrote {os.path.join(RESULTS_DIR, 'a1_labram_pretrained_vs_random.json')}")
    return report, summary


if __name__ == "__main__":
    main()
