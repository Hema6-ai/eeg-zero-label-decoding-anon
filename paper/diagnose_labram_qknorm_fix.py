"""TMLR round-3 revision, Task A1/A6: tests whether the qk_norm/init_values weight-loading fix
in `paper/eval_foundation_model_labram.py::load_frozen_labram` (see that function's docstring)
changes the near-chance in-distribution linear-probe result from
`paper/diagnose_labram_positive_control.py`'s "zscore_final" variant (26.31% +/- 3.51%, the
best-performing positive-control variant found in the prior revision round). Runs the identical
same-subject train/test protocol (BCI-IV 2a native train/eval sessions, z-scored input, no
alignment, CLS token at full depth) with the FIXED model (qk_norm + layer-scale now loaded) side
by side with a BUGGY model constructed the old way (qk_norm=None, init_values=None, silently
dropping those 72 keys) for a direct, paired, same-script comparison.

    python -m paper.diagnose_labram_qknorm_fix
"""
import csv
import os
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from paper import config
from paper.diagnose_labram_positive_control import load_subject_sessions_labram, extract_cls_at_depth
from paper.eval_foundation_model_labram import (
    LABRAM_PATCH_SIZE, get_input_chans, get_labram_channels, download_labram_checkpoint,
)
from paper.stats_analysis import paired_comparison_from_dicts, save_results
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR


def build_model(n_chans, n_times, fixed: bool, channels=None):
    from braindecode.models import Labram

    state_dict, orig_pos_embed, orig_temp_embed = download_labram_checkpoint()
    state_dict = dict(state_dict)
    if channels is None:
        channels, _ = get_labram_channels()

    kwargs = dict(qk_norm=partial(nn.LayerNorm, eps=1e-6), init_values=0.1) if fixed else {}
    model = Labram(n_chans=n_chans, n_times=n_times, n_outputs=2, patch_size=LABRAM_PATCH_SIZE, **kwargs)
    model.load_state_dict(state_dict, strict=False)

    input_chans = get_input_chans(channels)
    print(f"  [DEBUG] n_chans arg={n_chans}, len(channels)={len(channels)}, "
          f"len(input_chans)={len(input_chans)}, model.position_embedding.shape="
          f"{tuple(model.position_embedding.shape)}, orig_pos_embed.shape="
          f"{tuple(orig_pos_embed.shape)}", flush=True)
    with torch.no_grad():
        model.position_embedding.copy_(orig_pos_embed[:, input_chans])
        n_patch = model.temporal_embedding.shape[1]
        model.temporal_embedding.copy_(orig_temp_embed[:, :n_patch])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def run_variant(fixed, subjects, device="cpu"):
    accs = {}
    model = None
    channels, dropped = get_labram_channels()
    print(f"  LaBraM channels this run: {len(channels)} used, {len(dropped)} dropped ({dropped})",
          flush=True)
    for subject in subjects:
        Xtr, ytr, Xte, yte, _ = load_subject_sessions_labram(subject, zscore=True, channels=channels)
        n_chans, n_times = Xtr.shape[1], Xtr.shape[2]
        assert n_chans == len(channels), (
            f"Data loading returned {n_chans} channels but {len(channels)} were requested "
            f"({channels}) -- channel-name mismatch between this project's montage and the "
            f"paradigm's actual channel list.")
        if model is None:
            model = build_model(n_chans, n_times, fixed=fixed, channels=channels)
        train_feats = extract_cls_at_depth(model, Xtr, device, depth=None)
        test_feats = extract_cls_at_depth(model, Xte, device, depth=None)
        clf = LogisticRegression(max_iter=2000)
        clf.fit(train_feats, ytr)
        pred = clf.predict(test_feats)
        metrics = classification_metrics(yte, pred)
        accs[subject] = metrics["accuracy"]
        print(f"  [{'fixed' if fixed else 'buggy'}] subject={subject} acc={metrics['accuracy']*100:.2f}% "
              f"kappa={metrics['kappa']:.3f}", flush=True)
    return accs


def main():
    subjects = config.EVAL_SUBJECTS
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=== Buggy (qk_norm=None, init_values=None -- the pre-fix, round-2 convention) ===", flush=True)
    buggy_accs = run_variant(fixed=False, subjects=subjects)
    print("\n=== Fixed (qk_norm + layer-scale loaded, Task A1 fix) ===", flush=True)
    fixed_accs = run_variant(fixed=True, subjects=subjects)

    buggy_vals = np.array(list(buggy_accs.values()))
    fixed_vals = np.array(list(fixed_accs.values()))
    print(f"\nBuggy: {buggy_vals.mean()*100:.2f}% +/- {buggy_vals.std()*100:.2f}%")
    print(f"Fixed: {fixed_vals.mean()*100:.2f}% +/- {fixed_vals.std()*100:.2f}%")

    result = paired_comparison_from_dicts("LaBraM in-distribution probe: buggy -> qk_norm/layer-scale fixed",
                                           buggy_accs, fixed_accs)
    save_results([result], "a1_labram_qknorm_fix_stats.csv")

    with open(os.path.join(RESULTS_DIR, "a1_labram_qknorm_fix_perfold.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "buggy_accuracy", "fixed_accuracy"])
        writer.writeheader()
        for s in subjects:
            writer.writerow({"subject": s, "buggy_accuracy": buggy_accs[s], "fixed_accuracy": fixed_accs[s]})
    print(f"Wrote {os.path.join(RESULTS_DIR, 'a1_labram_qknorm_fix_perfold.csv')}")
    return result


if __name__ == "__main__":
    main()
