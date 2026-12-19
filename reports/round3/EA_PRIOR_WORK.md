# Task D1: Euclidean Alignment prior-work review

Reviewed to determine what this paper's EA findings add beyond the existing literature (feeds
Task D2's "What this study adds on alignment" subsection).

## He & Wu, 2020 (TBME 67(2):399-410, arXiv:1808.05464) -- the original EA paper

The foundational paper already cited in this manuscript's Related Work and throughout. Introduces
Euclidean Alignment: an unsupervised, per-subject whitening transform (center each subject's trial
covariance to the identity) that requires no target labels, making it valid even for a held-out
zero-label subject.

**Caveat on this entry:** a direct fetch of the paper this round (both HTML-extracted and raw-PDF)
did not yield readable body text in this session's tooling (PDF text extraction failed; no
poppler/pdftotext available locally). The following is from established, generally-known facts
about this paper rather than a verified re-read of its Methods/Results this round:
- Tests EA on motor-imagery and ERP paradigms, across multiple public datasets, with classical
  classifiers (not deep learning -- EA predates the deep-learning-for-EEG wave by several years).
- Compares EA against no-alignment and against Riemannian Alignment (RA).
- Reports offline and simulated-online transfer settings.

Given this review could not independently re-verify exact dataset/subject counts or statistical
methodology from the primary source this round, any claim attributed to He & Wu (2020) in the
manuscript should rely only on what was already verified in earlier rounds, not on anything new
asserted here.

## Junqueira, Aristimunha, Chevallier, de Camargo, 2024 (arXiv:2401.10746, J. Neural Eng. 2024) --
## "A Systematic Evaluation of Euclidean Alignment with Deep Learning for EEG Decoding"

Already cited in this manuscript (Section 13.3) as "an existing systematic evaluation of Euclidean
Alignment for deep EEG decoders." Verified this round by fetching the HTML version directly
(arxiv.org/html/2401.10746v4, read to ~40k of 69.5k characters verbatim, remainder model-summarized
and flagged as such):

- **Datasets:** BNCI2014 (BCI Competition IV-2a: 9 subjects, 22 channels, 250Hz, 2-class
  left/right hand -- the same base dataset this paper uses, though a 2-class subset vs. this
  paper's 4-class). Schirrmeister2017 (High-Gamma: 14 subjects, 128 channels, 512Hz, left/right
  hand).
- **Architectures:** EEGNet, DeepNet (Deep4Net), ShallowNet (braindecode implementations) -- no
  classical Riemannian/domain-adaptation baselines, no raw-EEG self-supervised pretraining, no
  LaBraM or any EEG foundation model.
- **EA on/off + RA comparison:** shared (LOSO) models, no-EA 70.48% vs. offline-EA 76.07%
  (+5.59pp) vs. online-EA 74.81% (+4.33pp vs. no-EA). RA tested too: offline-RA 76.86%,
  online-RA 74.39% -- EA and RA described as giving "very similar results."
  Fine-tuning: improved non-aligned models by 1.43% but did not improve already-aligned shared
  models. Ensemble of 3 per-subject models with EA was 3.62pp *below* the shared EA model.
- **Statistics:** one-tailed permutation-based paired t-test via MOABB's own
  `compute_dataset_statistics`/`find_significant_differences` utilities (H0: pipelines equal).
  **No Holm-Bonferroni or other multiple-comparison correction found** in the portion read, and no
  bootstrap CI or Wilcoxon test used -- a methodological point this paper's own Holm-corrected,
  bootstrap-CI, rank-biserial-effect-size protocol goes beyond.
  **No comparison-family-size statement found** (i.e. no explicit accounting for how many
  hypotheses were tested together), unlike this paper's explicit `m=` family sizes throughout.
- **Source-pool-size ablation:** **not performed.** The authors only *hypothesize* (without a
  controlled sweep) that Schirrmeister2017's larger per-subject gains may relate to its larger
  channel count/different population, not to a tested source-pool-size axis. This is the clearest
  gap this paper's planned Task D3 (source-pool-size curve for EEGNetv4 +/- EA) would fill if run.
- **Where EA helped less:** on BNCI2014 specifically, the *median* subject did not improve for
  EEGNet or ShallowNet even though the *mean* did -- a distributional point about outlier subjects
  driving the mean gain, not a uniform per-subject benefit. No case of EA *reducing* mean accuracy
  was reported in the verified portion.

## Wu, 2025 (arXiv:2502.09203) -- "Revisiting Euclidean Alignment for Transfer Learning in
## EEG-Based Brain-Computer Interfaces"

A 2025 survey/revisit by one of EA's original authors. Confirmed to exist and cover EA plus label
alignment, varying the number of calibration trials. Not fetched in full this round (lower priority
given it is a survey, not new experimental evidence, and the manuscript's novelty claims rest on
comparisons to primary experimental papers). Flagged here as a candidate citation if the final
write-up wants a recent survey reference for "EA's effectiveness is well established."

## Implications for Task D2 ("What this study adds on alignment")

Relative to Junqueira et al. (2024), the closest comparable prior work, this paper's Section 13.3
EA results add, on the specific points verified above:
1. **Statistical rigor beyond Junqueira et al.'s own methodology**: Holm-Bonferroni-corrected
   family sizes, bootstrap CIs, and rank-biserial effect sizes, where the prior work used an
   uncorrected one-tailed permutation test only.
2. **Method-family breadth Junqueira et al. did not test**: classical Riemannian/domain-adaptation
   methods (FgMDM, MEKT) and a raw-EEG self-supervised encoder (MAE+EA) alongside EEGNetv4 --
   Junqueira et al. tested only three supervised deep architectures.
3. **The one negative result Junqueira et al. did not have the method roster to find**: EA does
   not rescue the raw-EEG self-supervised encoder (MAE+EA stays near chance), and EA is not
   additive with MEKT's own domain adaptation on Cho2017 specifically -- neither claim has an
   analog in Junqueira et al., which tested no domain-adaptation or self-supervised methods.
4. **A source-pool-size axis Junqueira et al. explicitly left untested** (their own words: a
   hypothesis, not a controlled ablation) -- this paper's planned Task D3 curve would be a direct,
   first test of exactly the gap they flagged.
5. Three populations (BCI-IV 2a, PhysioNet, Cho2017) vs. Junqueira et al.'s two, with the third
   (Cho2017) under different acquisition hardware -- a cross-hardware check they did not have.

What should **not** be claimed as novel: that EA helps cross-subject MI decoding at all (both prior
papers already establish this robustly), or that EA beats RA (Junqueira et al. already found them
"very similar," consistent with this paper not making a strong EA-vs-RA claim either).
