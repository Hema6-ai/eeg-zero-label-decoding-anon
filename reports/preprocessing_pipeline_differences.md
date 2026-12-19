# Every difference between the fixed-split benchmark pipeline and our LOSO pipeline

Both pipelines use the official LaBraM repository code, the same released checkpoint, and the
same 20-of-22-channel subset (`get_labram_channels()`); those are identical. Everything else below
was checked directly against the two loader functions: `paper/eval_labram_benchmark_reproduction.py
::_load_subject_pooled` (the fixed-split pipeline, "P1") and `paper/eval_foundation_model_labram.py
::load_bnci_200hz` (our LOSO pipeline's loader, "P2", called from
`paper/eval_labram_official.py::run_finetune`).

| Factor | Fixed-split pipeline (P1) | Our LOSO pipeline (P2) | Evidence |
|---|---|---|---|
| Epoch window | 4 s post-cue (`tmin=0, tmax=4`) | 3 s post-cue (`tmin=0, tmax=3`) | `eval_labram_benchmark_reproduction.py`: `BENCH_TMIN, BENCH_TMAX = 0.0, 4.0`; `eval_foundation_model_labram.py`: `LABRAM_TMIN, LABRAM_TMAX = config.TMIN, config.TMAX` = `(0.0, 3.0)` |
| Band-pass filter | 0.1-75 Hz | 8-32 Hz (moabb `MotorImagery` default) | `_load_subject_pooled`: `raw.filter(l_freq=0.1, h_freq=75.0, ...)`; `load_bnci_200hz` builds `MotorImagery(channels=channels, resample=200, tmin=.., tmax=..)` with no `fmin`/`fmax` override -- confirmed from the installed `moabb.paradigms.MotorImagery.__init__` signature: `fmin=8, fmax=32` |
| Notch filter | 50 Hz | None | `_load_subject_pooled`: `raw.notch_filter(50.0, ...)`; `MotorImagery` has no notch-filter parameter at all |
| Sampling rate | 200 Hz (resampled) | 200 Hz (resampled) | Both pass `resample=200`/`LABRAM_SFREQ=200` -- identical |
| Channel set and order | `get_labram_channels()` | `get_labram_channels()` | Both call the same function the same way -- identical |
| Amplitude scaling | Raw microvolts / 100, no z-scoring (LaBraM's own official convention) | Per-trial z-score (mean 0, std 1) | `_load_subject_pooled`: `X = (X[..., :n] / 100.0)`; `load_bnci_200hz`: `X = (X - mean) / (std + 1e-6)` |
| Sessions used | Both of BCI-IV 2a's native sessions, pooled per subject | Both of BCI-IV 2a's native sessions, pooled per subject (moabb's `MotorImagery.get_data` pools all sessions by default) | Verified empirically: both loaders return 576 trials/subject (2 sessions x 288) |
| Trials per subject | 576 (verified) | 576 (verified) | Direct shape check: `load_bnci_200hz([1])` returns `(576, 20, 600)` |
| Training subjects | 5 (fixed: 1,2,3,4,5) | 8 (every subject but the held-out target, per fold) | `TRAIN_SUBJECTS = [1,2,3,4,5]` vs. LOSO's `source_subjects = [s for s in subjects if s != held_out]` (8 subjects) -- **confirmed not the explanation**: P2 has MORE training subjects than P1, yet scores lower |
| Validation scheme | 2 fixed subjects (6, 7), never rotated | 1 subject per fold, `val_subject = max(source_subjects)` (rotates with the fold) | `VAL_SUBJECTS = [6, 7]` vs. `eval_labram_official.py::run_finetune`'s `val_subject = max(source_subjects)` |
| Early-stopping criterion | Patience-based on validation accuracy, same `PATIENCE`/`MAX_EPOCHS` constants | Identical mechanism, same constants | Both call the same `MAX_EPOCHS`, `PATIENCE`, `WARMUP_EPOCHS` etc. imported from `eval_labram_official.py` -- identical |
| Learning rate / optimizer / recipe | Official recipe (AdamW, `lr=5e-4`, layer-decay 0.9, label smoothing 0.1, warmup 5 epochs) | Identical official recipe | Both call `build_param_groups_official`/`load_official_model` from the same module with the same constants -- identical |
| Balanced accuracy vs. accuracy | Both computed; identical in practice (classes are trial-balanced) | Only plain accuracy reported previously (classes are also trial-balanced per held-out subject) | `eval_labram_benchmark_reproduction.py` computes `balanced_accuracy_score` alongside `classification_metrics`; the two matched to within rounding in the already-reported 41.98%/41.98% result |
| Split mechanics | One fixed train/val/test assignment, trained and evaluated once per seed | 9 independent folds per seed (each subject held out exactly once), averaged across folds | Structural difference, not a preprocessing difference; isolated cell by cell in `paper/eval_labram_factorial.py` |

## Summary: confirmed vs. ruled-out factors

**Ruled out directly by the problem statement's own evidence (training-set size):** P1 has *fewer*
training subjects (5) than P2 (8 per fold), yet scores higher. More training data is not available
to explain the gap in P1's favor.

**Confirmed real differences, in order of suspected importance:** (1) band-pass + notch filter
(8-32 Hz, no notch vs. 0.1-75 Hz + 50 Hz notch -- a large change in what spectral content reaches
a checkpoint pretrained on the official band), (2) amplitude scaling (z-scored vs. raw
microvolt/100 -- a large change in input distribution for a checkpoint pretrained on the official
scale), (3) epoch window (3 s vs. 4 s), (4) validation-subject scheme (fixed pair vs. rotating
single subject). `paper/eval_labram_factorial.py`'s factorial isolates which of these actually
drives the gap, rather than assuming it is any one of them.
