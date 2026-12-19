# Zero-Label Cross-Subject Motor Imagery Decoding

Code and results for **"What Generalizes in Zero-Label Cross-Subject Motor Imagery Decoding? A
Comparison of Alignment, Preprocessing and Architecture"**, Anonymous Authors, under
double-blind review at *Transactions on Machine Learning Research (TMLR)*.

*This repository is anonymized for double-blind peer review. Author names and contact information
will be restored after the review process concludes.*

This repository contains code, scripts, and result CSVs only; the manuscript itself (including
its full Limitations section) is submitted separately through the TMLR venue and is not included
here.

The reproduction-guide table below maps every numbered claim, table, and figure in the manuscript
to the script and result file that produced it.

## Research problem

Motor-imagery brain-computer interfaces (BCIs) typically require subject-specific calibration
before a decoder is usable. This project studies **zero-label cross-subject** decoding: no
labeled target-subject data is used to fit any model. We compare four method families under one
shared zero-label evaluation framework, across three independent populations, and find that
Euclidean Alignment (domain adaptation) is the lever that generalizes most consistently, not
preprocessing choices or architectural complexity in general.

## Terminology

- **Zero-label**: no *labeled* target-subject data is used to fit any model.
- **Transductive**: a method (Euclidean/Riemannian Alignment, MEKT's pseudo-labeling) additionally
  uses the held-out subject's own *unlabeled* trials, accessed collectively, for alignment or
  adaptation.
- **Zero-shot**: reserved for the strictly inductive setting with no batch access to the target
  subject at all (the LaBraM comparison) and for quoting other papers' own terminology.

## Datasets

All three are public and loaded through [MOABB](https://github.com/NeuroTechX/moabb), which
downloads and caches them automatically on first use:

- **BCI Competition IV Dataset 2a** (`BNCI2014_001`, 9 subjects, 4-class motor imagery) — the
  primary evaluation dataset.
- **PhysioNet EEG Motor Movement/Imagery Database** (up to 109 subjects) — used both as a
  pretraining source for the self-supervised methods and as a second, larger-population dataset
  for the full method-family comparison and factorial replication.
- **Cho2017** (52 subjects, 2-class, different hardware/protocol) — a third, independent
  population.

## Preprocessing / common protocol

PhysioNet (64 ch, 160 Hz), BCI-IV 2a (22 ch, 250 Hz), and Cho2017 are loaded through the same
MOABB `MotorImagery` paradigm, restricted to BCI-IV 2a's 22-channel montage and resampled to a
shared 128 Hz, giving every method the same input contract regardless of source dataset
(`paper/data.py::get_paradigm`). All trials are z-scored per-channel, per-trial. Unless a method
explicitly sweeps it, the analysis window is `t ∈ [0, 3]`s post-cue. Every zero-label evaluation
uses leave-one-subject-out (LOSO): for each held-out subject, all models/classifiers are fit only
on the source subjects, with seed 42 throughout unless a seed sweep is explicit. Methods using
Euclidean Alignment or MEKT's pseudo-labeling additionally access the held-out subject's
*unlabeled* trials collectively (never its true labels) — see the manuscript's Section 3.1 for the
precise zero-label/transductive/zero-shot distinction.

## Methods (four families)

1. **Self-supervised representation learning on raw EEG** (`paper/models/mae*.py`,
   `paper/train_pretrain.py`, `paper/train_club_scin.py`, `paper/train_supcon.py`) — masked
   autoencoding, plus subject-disentanglement variants (gradient-reversal, and a CLUB+SCIN+VIB
   combination).
2. **Geometric deep learning on covariance features** (`paper/models/riemannian_transformer.py`,
   `paper/models/spdnet.py`) — a Riemannian tangent-space transformer and SPDNet.
3. **Classical Riemannian geometry and domain adaptation** (`paper/eval_csp_lda_svm.py`,
   `paper/eval_riemannian_advanced.py`, `paper/eval_mekt.py`, `paper/eval_rpa.py`) — CSP, MDM,
   FgMDM, Manifold Embedded Knowledge Transfer (MEKT-lite), Riemannian Procrustes Analysis.
4. **Supervised deep architectures, trained directly on each dataset's own subjects**
   (`paper/run_dl_loso_sweep.py`, `paper/eval_e1_eegnet_physionet_full.py`) — EEGNetv4,
   ShallowFBCSPNet, ATCNet (braindecode), trained from scratch, source-subjects-only, not via
   population-swapped pretraining.

## Main experiments and results

| Result | Accuracy | Script | Status |
|---|---|---|---|
| Strongest classical baseline (EA+FgMDM), BCI-IV 2a | 47.45% | `paper/eval_riemannian_advanced.py` | reproducible |
| MEKT-lite, default window/estimator | 48.48% | `paper/eval_mekt.py` | reproducible |
| 8-member MEKT ensemble (4 windows × 2 estimators), BCI-IV 2a, **in-sample selection** | 52.39% ± 14.92% (κ=0.365) | `paper/eval_mekt_ensemble.py` | reproducible, verified below |
| **Fully nested re-search (primary generalization estimate)**, BCI-IV 2a | **49.94% ± 14.41%** (κ=0.333) | `paper/eval_e4_nested_selection.py` | reproducible |
| 8-member ensemble + confidence-weighted fusion | 52.53% ± 14.95% | `paper/eval_e7_confidence_weighted_fusion.py` | reproducible |
| Full method-family comparison, PhysioNet (109 subjects) | see manuscript Tables 11 and 25 (Section 13.2) | `paper/eval_physionet_comprehensive.py`, `paper/run_physionet_deep_sweep.py` (Kaggle GPU) | reproducible given GPU for the deep-learning rows |
| Time-window/covariance-estimator factorial, replicated on PhysioNet at n=30 and n=109 | see manuscript Table 8 | `paper/eval_e3_physionet_factorial.py`, `paper/stats_e3_physionet_factorial.py` | reproducible, resumable per-cell |
| Supervised architectures (EEGNetv4, ShallowFBCSPNet, ATCNet) directly on BCI-IV 2a and PhysioNet30 (Table 26); EEGNetv4 additionally on full PhysioNet (n=109, Section 13.3) and the equal-budget-tuned follow-up extending to full PhysioNet/Cho2017 (Table 13) | see manuscript Tables 13 and 26 | `paper/run_dl_loso_sweep.py`, `paper/eval_e1_eegnet_physionet_full.py` (Kaggle GPU) | reproducible given GPU |
| Third population, Cho2017 (52 subjects): classical methods, ensemble, EEGNetv4 | see manuscript Table 18 | `paper/eval_e5_third_dataset.py`, `paper/eval_e5_best_cnn.py`, `paper/eval_e5_best_cnn_noea.py` | reproducible |
| LaBraM foundation model, `braindecode` integration: frozen zero-shot, positive control, source-only fine-tuning (2 regimes), narrowband convention | near chance (25.8-28.4%) | `paper/eval_foundation_model_labram.py`, `paper/eval_labram_source_finetune_v2.py` | reproducible, CPU-feasible for the frozen probe; GPU for fine-tuning |
| LaBraM, official repository implementation: same configurations, narrowband convention | near chance (26.9-29.8%), matches `braindecode` on 4/5 configs | `paper/eval_labram_official.py` | reproducible; needs the official LaBraM repo + checkpoint (see script docstring) |
| LaBraM, official implementation, re-run under the official repository's own input preprocessing (0.1-75Hz+notch, raw-scale, 4s window) instead of this project's narrowband convention | full-backbone fine-tune reaches 44.17% ± 5.56%, **not significantly different from EEGNetv4+EA** under a matched window (p=0.57); zero-shot/positive-control/last-2 remain near chance | `paper/eval_labram_benchmark_reproduction.py`, `paper/eval_labram_factorial.py` | reproducible; GPU required; see manuscript Section 13.4 for the full preprocessing-isolation factorial that identifies preprocessing (not split structure or training-pool size) as the cause |
| CBraMod attempt (documented upstream loading bug); BIOT exclusion (channel-scheme incompatibility) | not available | `paper/eval_foundation_model_cbramod.py` | fails reproducibly with the exact traceback described in the manuscript's Limitations; not a result to reproduce |
| Euclidean Alignment ablation (EA on/off), PhysioNet + Cho2017, FgMDM/MEKT | see manuscript Section 13 | `paper/eval_e9_alignment_ablation.py`, `paper/stats_e9_alignment_ablation.py` | reproducible |
| Statistical analysis (all populations, Holm-Bonferroni corrected) | see `paper/results/stats_*.csv`, `paper/results/statistical_tests_*.csv` | `paper/stats_analysis.py` and the per-experiment `stats_*.py` scripts | reproducible, deterministic |
| Independent claim verification (every aggregate number vs. raw per-subject CSVs) | 41/41 verified | `paper/verify_all_claims.py` | reproducible, deterministic |
| Machine-readable claim-to-evidence audit (every manuscript number mapped to script+data, full history) | 228/230 fully verified, 1 partially verified (disclosed), 1 disclosed limitation | `paper/build_claim_evidence_audit.py` through `_r14.py` → `reports/claim_evidence_audit.csv` | reproducible; see **Verification counts** below |

**On the two headline accuracy figures:** 52.39% is the in-sample, optimistically selected
8-member ensemble result (the window/estimator/ensemble configuration was chosen by comparing
accuracy on the same 9 subjects used to report it). 49.94% is this paper's primary generalization
estimate, from "reduced nested search A": the window/estimator/method selection is rebuilt from
scratch per outer fold using only source subjects, over a grid reduced from 120 to 32
configurations after the literal full grid proved computationally infeasible (disclosed directly
in Section 5.1, not left implicit). A second check, "reduced nested search B", additionally
re-tunes MEKT-lite's own hyperparameters per fold (50.73% ensemble vs. 49.44% nested FgMDM). Both
52.39% and 49.94% are reported throughout the manuscript, each explicitly labeled; see Section 5.1
for the full derivation, including a separate, restricted-candidate nested check (selecting only
among the 8 individual configurations plus the pre-built ensemble) that reproduces 52.39% and
rules out leakage in that narrower sense without being the primary estimate.

**Provenance of `paper/eval_mekt_ensemble.py`:** this script's configuration (4 analysis windows,
2 covariance estimators, MEKT hyperparameters) was recovered from a historical deployment run and
independently verified against that run's saved per-fold output
(`paper/results/mekt_ensemble_verified_reference.csv`) before being added here — see the script's
docstring for details. Nothing in it was tuned or reverse-engineered to hit the reported number.

**PhysioNet download reliability:** PhysioNet downloads go through MOABB/`pooch`; `physionet.org`
occasionally times out on individual subjects. Affected subjects were retried individually and
recovered; every reported PhysioNet result uses the full declared subject count. If downloads are
flaky in your environment, mirror the dataset (ODC-By licensed) locally first and point MOABB's
`pooch`-backed cache (`~/mne_data` by default) at the mirror rather than retrying indefinitely.

## Repository structure

```
paper/
├── models/                # Architecture definitions (MAE, GRL, CLUB, SCIN, VIB, SPDNet,
│                           # Riemannian Transformer; EEGNetv4/ShallowFBCSPNet/ATCNet via braindecode)
├── data.py, align.py, augment*.py, config.py, utils.py   # Shared data loading / preprocessing
├── train_*.py              # Training entry points for each method
├── eval_*.py                # Zero-label LOSO evaluation entry points for each method/experiment
├── eval_mekt_ensemble.py    # In-sample 8-member ensemble (52.39%) -- see table above
├── eval_e4_nested_selection.py  # Primary generalization estimate (49.94%) -- see table above
├── run_*.py                 # Kaggle/experiment orchestration scripts
├── stats_*.py                # Paired Wilcoxon / Holm-Bonferroni statistical analysis per experiment
├── verify_all_claims.py, build_claim_evidence_audit*.py   # Independent numerical verification
├── representational_analysis.py, diagnose_in_distribution_probe.py, visualize_latent.py
│                           # Representation-quality diagnostics (t-SNE, linear probing, feature stats)
├── results/                 # Per-experiment CSV outputs (accuracy, std, kappa per method/fold)
└── writeup/
    ├── references.bib        # Bibliography (all DOIs verified live against Crossref/arXiv)
    ├── figures/               # All manuscript figures
    └── generate_manuscript_figures.py, make_pipeline_overview.py   # Regenerate figures from results/
```

Trained model checkpoints and the raw datasets are not included in this repository (checkpoints
are large binaries re-derivable via the `train_*.py` scripts; the datasets are public and
MOABB-downloaded — see **Datasets** above).

## Setup

```bash
pip install torch numpy scipy scikit-learn moabb mne pyriemann matplotlib seaborn braindecode huggingface_hub pandas einops
```

(Exact pinned versions were not preserved from the original run; any reasonably recent release of
each package should reproduce the reported results within the reported variance. Pretraining and
the supervised-architecture training in Family 4 ran on a single Kaggle GPU; all classical and
domain-adaptation methods, including both headline ensemble numbers, run on CPU only.)

**Official LaBraM implementation scripts** (`eval_labram_official.py`, `eval_labram_factorial.py`,
`eval_labram_benchmark_reproduction.py`, `diagnose_labram_embedding_crosscheck.py`) additionally
require: `pip install timm`, a local clone of the official LaBraM repository
(https://github.com/935963004/LaBraM) with its own released checkpoint
(`checkpoints/labram-base.pth`, obtained per that repository's own instructions), and the
`LABRAM_OFFICIAL_REPO` environment variable set to that clone's path (defaults to
`/tmp/labram_official` if unset). These scripts were run on a GPU (Kaggle T4); the frozen-probe
and positive-control variants are CPU-feasible but slow.

## Reproducing results

```bash
python paper/eval_riemannian_advanced.py   # classical baselines, incl. EA+FgMDM (47.45%)
python paper/eval_mekt.py                  # MEKT-lite, single default window/estimator (48.48%)
python paper/eval_mekt_ensemble.py         # in-sample 8-member ensemble (52.39%, see table above)
python paper/eval_e4_nested_selection.py   # primary generalization estimate (49.94%, see table above)
python paper/eval_e7_confidence_weighted_fusion.py  # confidence-weighted refinement (52.53%)
python paper/eval_spdnet_matched_protocol.py        # SPDNet matched-protocol fairness check (Table 12)
python paper/tune_spdnet_matched_protocol.py        # SPDNet hyperparameter search, PhysioNet30 source-val only
python paper/eval_spdnet_matched_protocol_tuned.py  # SPDNet matched-protocol, tuned config (Table 12)
python -m paper.eval_labram_official --task finetune --mode full --seeds 42 0 123  # official-impl. LaBraM fine-tune, narrowband
python -m paper.eval_labram_factorial --cell p1s2 --seeds 42 0 123  # LaBraM official preprocessing, 9-fold LOSO (44.17%)
python -m paper.eval_labram_benchmark_reproduction --seeds 42 0 123  # published-benchmark split reproduction (41.98%)
```

Methods requiring pretraining (Families 1/2) are trained first via the corresponding `train_*.py`
/ `run_*.py` script, then evaluated zero-label with the encoder frozen via the matching `eval_*.py`.
Family 4's supervised architectures are trained end-to-end via `run_dl_loso_sweep.py`. Every run is
seeded at 42 unless a seed sweep is explicitly being performed.

### Script-to-table mapping

| Manuscript row | Script | Output |
|---|---|---|
| In-sample 8-member ensemble (52.39%, Table 1/2) | `eval_mekt_ensemble.py` | per-fold CSV under `paper/results/` |
| Primary nested generalization estimate (49.94%, Table 1) | `eval_e4_nested_selection.py` | per-fold CSV under `paper/results/` |
| Confidence-weighted refinement (52.53%, Section "negative-result sweep") | `eval_e7_confidence_weighted_fusion.py` | per-fold CSV under `paper/results/` |
| SPDNet matched-protocol fairness check, untuned (Table 12) | `eval_spdnet_matched_protocol.py` + `stats_spdnet_matched_protocol.py` | per-fold CSVs under `paper/results/` (`e1_dlloso_spdnet_matched_*`) |
| SPDNet matched-protocol hyperparameter search (Table 12, "Robustness to hyperparameter tuning") | `tune_spdnet_matched_protocol.py` | `paper/results/spdnet_hparam_search_physionet30.csv` |
| SPDNet matched-protocol fairness check, tuned config (Table 12, "Robustness to hyperparameter tuning") | `eval_spdnet_matched_protocol_tuned.py` + `stats_spdnet_tuned_protocol.py` | per-fold CSVs under `paper/results/` (`e1_dlloso_spdnet_tuned_*`) |
| LaBraM weight-loading audit (state-dict key reconciliation) | `diagnose_labram_weight_loading.py` | `paper/results/a1_labram_statedict_audit.json` |
| LaBraM qk-norm/layer-scale fix, buggy-vs-fixed comparison | `diagnose_labram_qknorm_fix.py` | `paper/results/a1_labram_qknorm_fix_stats.csv`, `a1_labram_qknorm_fix_perfold.csv` |
| LaBraM official-bandwidth preprocessing check (Section 13.4) | `eval_labram_wideband.py` | `paper/results/a2_labram_wideband_*.csv` |
| LaBraM `braindecode` vs. official-repository embedding cross-check | `diagnose_labram_embedding_crosscheck.py` | `paper/results/a4_labram_embedding_crosscheck.json` |
| LaBraM "learned patcher" ablation (official vs. `braindecode` architecture difference) | `diagnose_labram_learned_patcher_ablation.py` | `paper/results/a4_labram_learned_patcher_ablation_stats.csv` |
| LaBraM fine-tuning, official recipe, `braindecode` integration (3 seeds, both regimes) | `eval_labram_source_finetune_v2.py` | `paper/results/a3_labram_finetune_v2_*.csv` |
| LaBraM training diagnostics (tiny-batch overfit, curves, random-init control, within-subject binary) | `diagnose_labram_training_diagnostics.py` | `paper/results/a5_labram_training_diagnostics.json` |
| LaBraM, official repository implementation: zero-shot, positive control, fine-tuning (both regimes), vs. `braindecode`/EEGNetv4+EA/chance | `eval_labram_official.py` | `paper/results/labram_official_*.csv` |
| Published-LaBraM-benchmark reproduction (CBraMod/EEG-FM-Bench shared split, Table "benchmarkrepro") | `eval_labram_benchmark_reproduction.py` | `paper/results/a6_labram_benchmark_reproduction.csv` |
| Preprocessing-by-split-structure factorial isolating the cause of the narrowband-vs-official-preprocessing gap (Section 13.4) | `eval_labram_factorial.py` | `paper/results/a7_labram_*.csv` |
| EEGNetv4+EA re-run under the matched 4s window (LaBraM's official preprocessing) | `run_dl_loso_sweep.py` (`window_name="bench4s"`) | `paper/results/e1_dlloso_eegnetv4_ea_bench4s_seed*_bci2a.csv` |
| BCI-IV 2a FgMDM/MEKT no-EA vs. EA ablation | `eval_e9_alignment_ablation_bci2a.py` | `paper/results/stats_e9_alignment_ablation_bci2a.csv`, `bci2a_fgmdm_noea.csv`, `bci2a_mekt_noea.csv` |
| Target-data-budget curve (Figure 8, Section 13.6) | `eval_e6_transductive_inductive.py` (pre-existing) + `stats_analysis.py`-based paired tests | `paper/results/e6_transductive_inductive_summary.csv`, `e6_transductive_inductive_stats.csv` |
| Ensemble-member diversity (pairwise disagreement, gain over best member) | `diagnose_ensemble_diversity.py` | `paper/results/e1_ensemble_diversity.csv` |
| Fair nested search, FgMDM/MEKT-lite each re-tuned per outer fold (Table 3) | `eval_b1_fair_nested_search.py` | `paper/results/b1_fair_nested_search_{bci2a,cho2017,physionet30}.csv` |
| Ensemble-gain ablation, including the intermediate tuned-only/+window rows (Table 4) | `eval_b2_ensemble_ablation.py` | `paper/results/b2_ensemble_ablation_*.csv` |
| Random-init/handcrafted representation controls (Table 5) | `diagnose_b3_representation_probes.py` + `stats_b3_representation_probes.py` | `paper/results/b3_representation_probes_*.csv`, `b3_family{1,2}_*.csv` |
| Per-subject binomial chance tests, replacing the "<30%" illiteracy cutoff (Appendix "Per-subject binomial chance tests") | `diagnose_b4_chance_tests.py` | `paper/results/b4_chance_tests_*.csv` |
| Real, measured single-fold compute cost, same hardware for every method (Table 28) | `measure_compute_cost.py` | `paper/results/b8_compute_cost.csv` |
| Equal-budget hyperparameter search, all 4 architectures, 2 scales (Tables 13-14) | `eval_c1_equal_budget_tuning.py` | `paper/results/c1_equal_budget_tuning_summary*.csv`, `c1_search_trials_*.csv`, `c1_final_*.csv` |
| ShallowFBCSPNet/ATCNet at the full PhysioNet population, reusing the equal-budget tuned config (Section 13.4) | `eval_c2_full_physionet_shallow_atcnet.py` | `paper/results/c2_full_physionet_shallow_atcnet_*.csv` |
| Matched-protocol SPDNet anomaly, source-pool-size curve (Table 15) | `eval_c3_spdnet_diagnostics.py` | `paper/results/c3_source_pool_curve.csv` |
| ATCNet retrained with the equal-budget tuned config, same 3 folds -- underfitting check (Table 33) | `eval_c4_atcnet_retrain.py` | `paper/results/c4_atcnet_retrain.csv` |
| Input-scaling/z-scoring ablation, MAE-only and EEGNetv4 (Section 8.1) | `c5_input_scalings.py` | `paper/results/c5_*.csv` |
| LaBraM official-preprocessing decomposition, scale/band/window one factor at a time (Table 17) | `eval_c6_labram_preprocessing_decomposition.py` | `paper/results/c6_labram_preprocessing_decomposition_*.csv` |
| SupCon collapse, one time-boxed reference-recipe fix attempt (Appendix A.1) | `eval_c7_supcon_fix_attempt.py` | `paper/results/c7_supcon_fix_attempt.csv` |

Each script writes one per-fold CSV; every reported mean/std/kappa is independently recomputed
from those CSVs by `paper/verify_all_claims.py` and by the `build_claim_evidence_audit*.py` script
chain (`reports/claim_evidence_audit.csv`, tracked in this repository for inspection without
re-running anything) -- see **Verification counts** below for exactly what each of these covers.

### Verification counts

This repository reports two different verification numbers, because they check different things,
not because one supersedes the other:

- **41/41 (`paper/verify_all_claims.py`)**: a single, from-scratch, independent recomputation --
  every aggregate (mean/std/kappa/n) in the manuscript is recomputed directly from the raw
  per-subject result CSVs in one script run and cross-checked against the exact numbers written
  into `tmlr_2026.tex`. Re-running it reproduces 41/41 as of this repository's current state.
- **230 rows in `reports/claim_evidence_audit.csv`**: an append-only audit trail, not a single
  check -- every time a new number was added or changed across this project's revision history, a
  new `build_claim_evidence_audit_rN.py` script appended a row verifying it against its source
  CSV/script, without modifying or removing earlier rows. Of the current 230 rows: 228 are fully
  verified, 1 is partially verified (documented inline: the arithmetic was checked but one
  underlying bootstrap computation has no standalone script to rerun), and 1 is an earlier,
  explicitly disclosed limitation that a later row in the same file independently resolved (both
  are kept, since the file is append-only and both are accurate records of what was true when each
  was written).

An earlier version of this README cited the audit file's row count as "98/98", from a point when
only the first two scripts in the chain (`build_claim_evidence_audit.py`, `_r2.py`) had been run;
that count is now stale, since 11 further scripts have since appended to the same file. The
current, reproducible total is 230 (run `paper/build_claim_evidence_audit.py` through `_r14.py` in
order to regenerate it from scratch, or inspect the already-tracked CSV directly).

## Citation

Citation details are withheld during anonymous review and will be added once the review process
concludes.

```bibtex
@article{anonymous2026zerolabel,
  title   = {What Generalizes in Zero-Label Cross-Subject Motor Imagery Decoding? A Comparison
             of Alignment, Preprocessing and Architecture},
  author  = {Anonymous},
  note    = {Under double-blind review at Transactions on Machine Learning Research (TMLR)},
  year    = {2026}
}
```

## License

MIT (code). See `LICENSE`.

## Contact

Withheld during double-blind review.
