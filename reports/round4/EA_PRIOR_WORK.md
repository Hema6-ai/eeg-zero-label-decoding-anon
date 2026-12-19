# Task C3: Euclidean Alignment prior-work verification (round 4)

Round-3's version of this document (`reports/round3/EA_PRIOR_WORK.md`) could not independently
re-verify He & Wu (2020) from primary text (PDF extraction failed locally that round). This round,
both papers were fetched and read directly (arXiv HTML/text, not inferred from memory or secondary
citations), and every claim below is a verbatim quote with its source location. Anything not
directly quotable below is marked NOT FOUND rather than inferred.

## Junqueira, Aristimunha, Chevallier, de Camargo (2024), arXiv:2401.10746v4,
## "A Systematic Evaluation of Euclidean Alignment with Deep Learning for EEG Decoding"

Fetched directly from `arxiv.org/html/2401.10746` (LaTeXML conversion; the page itself warns
"Experimental support, please view the build logs," and some digits render doubled, e.g. "6464" for
what is almost certainly "64" -- flagged per-instance below, verify against the PDF before using
any such number as a hard citation).

1. **Architectures (3, not more):** Section 2.7: *"We used EEGNet [23], ShallowNet, and DeepNet
   [38] for the evaluations since they are the standard benchmarks in BCI tasks."* No classical
   Riemannian/domain-adaptation method, no self-supervised/contrastive method, no EEG foundation
   model is evaluated.
2. **Datasets and subject counts (2 populations, 9 and 14 subjects):** Section 2.6: *"It consists
   of data from 9 healthy individuals, where each individual can perform four different motor
   imagery tasks"* (BNCI2014/BCI-IV 2a) and *"containing data from 14 healthy individuals
   performing motor execution tasks: left hand, right hand, both feet, and rest"* (Schirrmeister2017/
   High-Gamma). Both datasets are restricted to left-/right-hand trials only for this paper's own
   evaluation. **Largest population tested anywhere in the paper: 14 subjects.**
3. **Statistical test (one-tailed, uncorrected):** Section 3: *"We tested the significance of the
   results using a one-tailed permutation-based t-test using MOABB's [1] functions
   compute_dataset_statistics and find_significant_differences."* Section 3.2 repeats: *"we
   executed a one-tailed permutation-based paired t-test."* **No Holm-Bonferroni, Bonferroni, FDR,
   or any other multiple-comparisons correction is named anywhere in the text read.**
4. **Target-data-budget / batch-size ablation: not performed.** Section 2.7 states the EA reference
   matrix uses a fixed amount of target data only: *"we used only the first group of 24 trials from
   the target to compute the reference matrix"* and *"We selected 24 trials to match the length of
   a single run in the BNCI2014 dataset."* No sweep over this quantity is reported; Section 3.2 only
   speculates about needing more target data for the larger-channel-count dataset, without a
   controlled ablation: *"it would need more target data."* This is a hypothesis stated in the
   Discussion, not a tested result.
5. **No self-supervised/contrastive/foundation-model encoder with EA.** Confirmed: the only models
   tested are the three supervised CNNs in point 1; SPDNet is mentioned once, as prior work the
   paper does not itself evaluate (*"There have been efforts to apply DL networks that work on
   covariance matrices, such as SPDNets [17] to EEG decoding"*).
6. **He & Wu (2020) citation inside this paper:** the Discussion attributes a specific finding to
   He & Wu: *"[He and Wu [16]] evaluated the pseudo-online scenarios for the LDA algorithm and
   showed that 12% of the target data is sufficient for a good estimation."* This is Junqueira et
   al.'s own characterization of He & Wu (2020), not something this round verified directly in He &
   Wu's own text (see next section) -- cited here as Junqueira et al.'s claim about that paper, not
   independently confirmed.

## He & Wu (2020), arXiv:1808.05464v2 (TBME 67(2):399-410, DOI 10.1109/TBME.2019.2913914)

Fetched directly from `arxiv.org/html/1808.05464v2` (the arXiv preprint; title and authors verified
to match the published TBME paper, but this is the April-2019 preprint text, not the publisher's
typeset version -- flagged as a caveat on every quote below, since the published version could
differ in wording or numbers).

1. **Datasets and subject counts (3 datasets, 27 subjects total, none matching "14" or a single
   large population):** Section IV-A: *"The first dataset (Dataset 1 [5]) was recorded from seven
   healthy subjects"* and *"The second MI dataset (Dataset 2a) consisted of EEG data from nine
   heathy subjects"* [sic, source spelling]. Section IV-B: *"It contained EEG data from 11 healthy
   subjects upon rapid presentation of images at 5, 6, and 10 Hz"* (an ERP/RSVP dataset, not motor
   imagery). **Largest population tested anywhere in the paper: 11 subjects** (the ERP dataset).
2. **The "12% of target data" claim does not appear in this text as read.** No percentage-of-target-
   data-needed finding was found in Sections I-VII. The paper's own term for this kind of experiment
   is "simulated online," e.g. Section VI-A: *"We simulated the online supervised classification
   scenario using the offline datasets presented in Section IV,"* using a fixed small number of
   trials per iteration (Section VI-B: *"We used m=40 and r=4 for both MI datasets"*; Section VI-C:
   *"We used m=80 and r=10, and started with 20 trials in the first iteration"*) rather than a
   percentage-of-total-data framing. **We could not verify Junqueira et al.'s "12%" attribution
   against He & Wu's own arXiv text directly**; it may come from a part of the paper not fetched,
   the published (vs. preprint) version, or be Junqueira et al.'s own derived/rounded summary rather
   than a verbatim figure. We do not repeat the "12%" number as a fact about He & Wu (2020)
   anywhere in this paper's own manuscript text (checked: `tmlr_2026.tex` cites `he2020ea` only
   once, for the general, uncontroversial claim that EA's basic effectiveness is already
   established -- no specific percentage or dataset-count claim is attributed to it).
3. **Statistical test (paired, with a normality check; no multiple-comparisons correction
   mentioned):** Section V-B: *"we performed paired-sample t-test on the accuracies in Table I using
   MATLAB function ttest"* [sic, rendering artifact], with *"The null hypothesis for each pairwise
   comparison was that the difference between the paired samples has mean zero, and it was rejected
   if p<=alpha, where alpha=0.05 was used,"* preceded by *"we also performed a Lilliefors test [18]
   to verify that the null hypothesis that the data come from a normal distribution cannot be
   rejected."* No Holm-Bonferroni or other multiple-comparisons correction is mentioned.
4. **Classical/Riemannian methods only, no deep learning:** Section V-B: *"In the Euclidean space,
   after EA, we used CSP ... for spatial filtering and LDA for classification"* against MDRM,
   RA-MDRM, CSP-LDA, EA-CSP-LDA. Section V-C (ERP): *"All approaches used SVM classifiers, which
   cannot be associated with RA because RA only outputs covariance matrices"* (SVM, EA-SVM,
   xDAWN-SVM, EA-xDAWN-SVM, with *"LibSVM [6] with a linear kernel"*). No deep-learning architecture
   is tested with EA anywhere in this paper.

## Implications for Section 13.6 ("What this study adds on alignment")

Checked every claim the manuscript's Section 13.6 makes about these two papers against the quotes
above:
- "Three architectures on two populations with an uncorrected one-tailed permutation test and no
  family-size accounting" (re: Junqueira et al.) -- **matches exactly** (point 1-3 above).
- "The closest prior systematic evaluation's largest population is 14 subjects" -- **matches
  exactly** (point 2 above).
- "It hypothesizes a source-population-size effect without a controlled ablation, but does not vary
  target-side data access at all" -- **matches** (point 4 above: the Discussion speculates about
  needing more target data for the larger dataset, with no controlled sweep; no batch-size/target-
  data-budget ablation is reported anywhere).
- "Euclidean Alignment's basic effectiveness is already well established \citep{he2020ea}" -- a
  general claim not resting on any specific number from He & Wu (2020); left as-is, since nothing
  more specific is asserted about that paper in the manuscript.

No change to `tmlr_2026.tex` was needed: every claim already in Section 13.6 about these two prior
works is independently verified above, word-for-word, against the primary sources this round. No
"12%" or any other unverified He & Wu (2020) statistic appears anywhere in the manuscript text.
