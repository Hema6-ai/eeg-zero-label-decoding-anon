# Published LaBraM numbers on BCI Competition IV 2a (4-class motor imagery)

Five papers were checked (full text read via arXiv HTML, not abstracts only): the original LaBraM
paper, CBraMod (explicitly named in the task), EEG-FM-Bench (already cited in this manuscript as
`xiong2025eegfmbench`), and two papers already cited for other reasons (`zhou2026eegfmaudit`,
`liu2025mirepnet`) that turned out to also report LaBraM-on-BCI-IV-2a numbers. No number below is
assumed; each was read directly from the paper's own text/tables.

## 1. Jiang et al. 2024, the original LaBraM paper (arXiv 2405.18765)

**Does not evaluate BCI-IV 2a at all.** Its four downstream tasks are TUAB (abnormal detection),
TUEV (event-type classification), SEED-V (emotion), and MoBI (gait regression). BCI Competition
IV-1 (a *different*, 2-class-plus-idle dataset) appears only as a *pretraining* corpus, never as
an evaluation set. Not usable as a benchmark source.

## 2. CBraMod (arXiv 2412.07236, ICLR 2025)

Reports LaBraM-Base on BCIC-IV-2a in Appendix E.9/Table 15, added "at a reviewer's request" (not
one of its 12 main benchmark datasets).

- **Reported number:** balanced accuracy $48.69\%\pm0.85\%$, $\kappa=0.3159\pm0.0154$ (CBraMod
  itself: $51.38\%$, $\kappa=0.3518$).
- **Protocol:** 9 subjects, 22 channels, 250\,Hz native; trial window $[2,6]$s (4s) resampled to
  200\,Hz; band-pass 0.3--40\,Hz, no notch filter mentioned; **fixed subject split** -- subjects
  1--5 train, 6--7 validation, 8--9 test (the paper calls this "subject-independent"; it is not
  LOSO); 5 random seeds, mean$\pm$std.
- **Reproducibility gap:** the paper gives CBraMod's own fine-tuning recipe (AdamW, LR 1e-4,
  cosine schedule, 50 epochs, batch 64, label smoothing 0.1) but states LaBraM was fine-tuned only
  "based on their public code," with no LaBraM-specific learning rate, epoch count, or layer-decay
  setting given. The 22-channel list and whether seeds vary the split or only initialization are
  also not stated.

## 3. EEG-FM-Bench (arXiv 2508.17742, already cited as `xiong2025eegfmbench`)

Evaluates LaBraM on the same dataset, called "BCIC-2a," across four configurations.

- **Reported numbers:** full-parameter single-task B-Acc $32.37\%\pm0.21$, $\kappa=0.098\pm0.003$;
  full-parameter multi-task B-Acc $34.58\%\pm1.64$, $\kappa=0.126\pm0.020$; LoRA multi-task B-Acc
  $28.40\%\pm0.24$, $\kappa=0.046\pm0.003$; random-init multi-task B-Acc $28.30\%\pm0.73$.
- **Protocol:** the *same* fixed subject split as CBraMod (1--5/6--7/8--9, "subject-independent"),
  22 channels, 4-second windows; band-pass 0.1--100\,Hz plus a 50 or 60\,Hz notch (which of the two
  notch frequencies applies to BCIC-2a specifically is not stated); LaBraM recipe: AdamW,
  two-phase LR schedule, batch 128, weight decay 0.01, gradient clip 1.0, 30 epochs (3 warmup), a
  frozen warm-up epoch, 5 seeds.
- **Reproducibility gap:** the paper states the peak learning rate is "following the corresponding
  open-source implementation" and then grid-searched, without giving the value or the grid; exact
  channel names, LaBraM's resampling rate, and the dataset-specific notch frequency are also
  missing from the text.
- **Critically: this number disagrees sharply with CBraMod's, on what the two papers describe as
  the same split.** $32$--$35\%$ (EEG-FM-Bench) vs.\ $48.69\%$ (CBraMod) is an $\sim$15pp gap
  between two independently published numbers for the same model, same dataset, same stated
  subject split.

## 4. Zhou \& Roy, "Matched-Input Estimates Differ in Sign..." (arXiv 2609.23924, already cited as
`zhou2026eegfmaudit`)

- **Reported number:** LaBraM, frozen: accuracy $33.22\%$, Brier score $0.7323$, ECE $0.0874$. No
  fine-tuned LaBraM number and no kappa reported.
- **Protocol:** *within-subject* split (not cross-subject at all) -- per subject, fit/selection/
  held-out trial counts of 230/58/288 (subjects 1--8) or 221/56/264 (subject 9), an 80/20 split of
  the training session. Preprocessing matches LaBraM's own official convention exactly (0.1--75\,Hz,
  200\,Hz resample, 50\,Hz notch, microvolt scaling) -- the same preprocessing this project already
  uses for its own official-implementation checks (`paper/eval_labram_official.py`).
- **Reproducibility gap:** epoch window (tmin/tmax) is not stated; nor is how the 80/20 split was
  drawn, which of a stated 26-configuration grid produced the reported row, or the frozen-probe's
  optimizer/schedule. Also a different *kind* of split (within-subject) from the other papers, so
  not comparable to a cross-subject claim regardless.

## 5. MIRepNet (arXiv 2507.20254, already cited as `liu2025mirepnet`)

- **Reported numbers:** LaBraM fine-tuned on 30% of each target subject's own trials: $31.78\%\pm
  0.41$; on 80%: $39.02\%\pm1.41$ (MIRepNet's own number at 30%: $64.14\%\pm0.31$). No kappa.
- **Protocol:** per-subject semi-supervised adaptation -- 30% or 80% of the *target* subject's own
  trials are used for fine-tuning, the rest held out. This is not a zero-label or cross-subject
  protocol at all; it assumes exactly the kind of target-subject labeled data this paper's whole
  study is designed to avoid, so it answers a different question than ours even where the number
  is well-specified.
- **Reproducibility gap:** which trials make up the 30%/80% training subset is not stated;
  LaBraM's own optimizer, learning rate, epoch count, and channel/window details are absent from
  the text read.

## Conclusion: no protocol is fully reproducible from the published text alone

Every one of the four papers that evaluate LaBraM on BCI-IV 2a leaves out at least one detail
essential to an exact reproduction (LaBraM's own learning rate in two cases, the epoch window in
two cases, exact channel names in all four, and in CBraMod's and EEG-FM-Bench's case, the two
papers' *own* numbers for the same stated split disagree by about 15 percentage points with each
other). Given this, `paper/eval_labram_benchmark_reproduction.py` does not attempt an exact,
literal reproduction of any single paper's number (none is fully specified); it instead reproduces
the one protocol *element* shared, identically, by the two best-specified papers (CBraMod and
EEG-FM-Bench) -- the fixed subject split (1--5 train / 6--7 validation / 8--9 test) and the
4-second post-cue window -- combined with LaBraM's own official fine-tuning recipe (already
verified directly against the official repository, since neither paper gives a usable
LaBraM-specific recipe) and LaBraM's own official preprocessing convention (0.1--75\,Hz, 50\,Hz
notch, 200\,Hz, microvolt/100 scaling --
also the convention `zhou2026eegfmaudit` uses, and this project's own official-implementation
checks already use). This is reported explicitly as a best-effort, partially-specified-protocol
attempt, not a literal reproduction of any one paper's exact number, with results compared against
both the CBraMod and EEG-FM-Bench published figures.
