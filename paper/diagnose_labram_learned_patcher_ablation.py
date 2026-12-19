"""TMLR revision round 4, Task A4 follow-up: the embedding cross-check
(`paper/diagnose_labram_embedding_crosscheck.py`) found that braindecode's LaBraM integration adds
an extra trained convolutional "patcher" layer (`learned_patcher=True`, hardcoded, not exposed on
`braindecode.models.Labram`'s constructor) that the official architecture does not have at all
(official patchifies via a plain reshape). Embedding-level agreement with the official reference
trunk was not clearly better with this layer bypassed (cosine similarity 0.8476 with it active vs.
0.8113 bypassed, pre-fc_norm comparison, n=32 trials) -- ambiguous on its own. This script settles
the practically relevant question directly: does bypassing it change the same-subject
in-distribution positive-control accuracy this paper already reports (raw_scale_final,
28.36% +/- 2.53%, n=9)?

    python -m paper.diagnose_labram_learned_patcher_ablation
"""
import os

import moabb.datasets as _md
if not hasattr(_md, "BNCI2014001"):
    _md.BNCI2014001 = _md.BNCI2014_001

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from paper import config
from paper.diagnose_labram_positive_control import load_subject_sessions_labram
from paper.eval_foundation_model_labram import extract_features, get_labram_channels, load_frozen_labram
from paper.stats_analysis import holm_bonferroni, paired_comparison_from_dicts, save_results
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR


def run_variant(subjects, device, bypass_patcher: bool):
    channels, _ = get_labram_channels()
    rows = {}
    encoder = None
    for subject in subjects:
        Xtr, ytr, Xte, yte, _ = load_subject_sessions_labram(subject, zscore=False, channels=channels)
        if encoder is None:
            encoder = load_frozen_labram(Xtr.shape[1], Xtr.shape[2], device, channels=channels)
            if bypass_patcher:
                encoder.patch_embed.segment_patch.learned_patcher = False

        train_feats = extract_features(encoder, Xtr, device)
        test_feats = extract_features(encoder, Xte, device)
        clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
        clf.fit(train_feats.numpy(), ytr)
        pred = clf.predict(test_feats.numpy())
        metrics = classification_metrics(yte, pred)
        rows[subject] = metrics["accuracy"]
        print(f"[{'no_learned_patcher' if bypass_patcher else 'default'}] subject={subject} "
              f"acc={metrics['accuracy']*100:.2f}%", flush=True)
    return rows


def main():
    device = torch.device("cpu")
    subjects = config.EVAL_SUBJECTS

    default_rows = run_variant(subjects, device, bypass_patcher=False)
    nolearn_rows = run_variant(subjects, device, bypass_patcher=True)

    accs_default = np.array(list(default_rows.values()))
    accs_nolearn = np.array(list(nolearn_rows.values()))
    print(f"\ndefault (learned_patcher=True): {accs_default.mean()*100:.2f}% +/- {accs_default.std()*100:.2f}%")
    print(f"no_learned_patcher (official-equivalent reshape): "
          f"{accs_nolearn.mean()*100:.2f}% +/- {accs_nolearn.std()*100:.2f}%")

    stats = paired_comparison_from_dicts(
        "LaBraM positive control: default(learned_patcher) vs official-equivalent reshape",
        default_rows, nolearn_rows)
    results = holm_bonferroni([stats])
    save_results(results, "a4_labram_learned_patcher_ablation_stats.csv")


if __name__ == "__main__":
    main()
