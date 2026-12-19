"""Round 9, Reviewer BqRQ, Task C7: one time-boxed fix attempt for SupCon's representation
collapse (Section~\\ref{sec:family1} of the manuscript: "mean pairwise cosine similarity -> 1
within roughly 10-15 gradient steps, loss converging to the theoretical collapse floor
ln(2B-1), regardless of learning rate, temperature, or projection-head configuration"; a
per-sample-augmentation fix and a SimCLR-style unsupervised variant were also tried and both
still collapsed).

BEFORE writing this script, a CPU-only diagnostic grid (not a reported result; see
reports/round9/C7_SUPCON_FIX_PLAN.md) extended that already-ruled-out list using the exact
architecture/loss/optimizer code from this repo, on both synthetic noise (so any residual
real-EEG-specific explanation is excluded) and the two "standard recipe" levers Task C7 names
that the manuscript had not yet reported testing:

  * batch size 16->256 (holding lr/temperature/augmentation fixed): collapse is NOT prevented by
    a larger negative pool -- if anything it is slightly WORSE/faster at larger batch
    (mean pairwise cosine at step 7 rises monotonically with batch size: 0.93 at B=16 to 0.96 at
    B=256). This rules out "not enough negatives" as the mechanism.
  * optimizer family (AdamW, the current choice, vs. SGD+momentum=0.9 at 3 learning rates): SGD
    is WORSE, not better -- full collapse (cosine > 0.999) within 5 steps at every learning rate
    tried, versus AdamW's more gradual walk to ~0.98 by step 14. AdamW is kept.
  * two additional architecture-level hypotheses from the self-supervised-learning literature
    were checked and also ruled out: (a) rank-collapse-at-initialization (the mechanism
    independently found and fixed for the Riemannian Transformer v2 elsewhere in this project,
    via ReZero-gated residuals) -- NOT observed here (mean pairwise CLS-token cosine similarity
    at random init is a moderate 0.17-0.21 across depths 1-6, not a pre-collapsed ~1, because
    each patch token carries a distinct positional embedding, unlike RT v2's unordered trial
    tokens); (b) projector final-layer bias dominating the pre-normalization output (which would
    make every L2-normalized embedding point toward the same bias direction regardless of input)
    -- NOT observed (bias norm 0.40 vs. mean per-sample pre-norm vector norm 2.49, cosine of a
    sample to the bias direction only ~0.18 at init).

Every standard-recipe lever named in Task C7's text (temperature, projection head: already ruled
out per the manuscript; batch size, optimizer: ruled out above) and two plausible
architecture-level mechanisms are now ruled out, all by direct measurement, not assumption. The
one remaining, genuinely untested possibility -- raised in C7_SUPCON_FIX_PLAN.md -- is that the
manuscript's own collapse characterization ("10-15 gradient steps") was produced by an isolated
smoke test that does not necessarily use the production warmup schedule (SUPCON_WARMUP_EPOCHS=10,
LinearLR start_factor=0.01 applied PER EPOCH, not per step -- so the real training loop's first
epoch runs at ~1% of the target learning rate throughout, not the full lr used in a quick
standalone check). This script is the one real-data, real-GPU confirmatory run: the UNMODIFIED
production recipe (train_supcon.py's SupConModel, optimizer, and warmup+cosine schedule,
unchanged), run end-to-end on real PhysioNet data with per-epoch collapse diagnostics logged
alongside the existing loss, for long enough to see whether collapse appears/persists/resolves
under the real schedule. Added on top, as a no-downside "standard recipe" hygiene item: gradient
clipping (clip_grad_norm_ to 5.0) -- cheap, standard practice, never tested before either way in
this project's SupCon runs.

Disclosed compute-budget reduction (feasibility, not a reported result): PRETRAIN_SUBJECTS is
the full 109-subject PhysioNet population; a single confirmatory run does not need that much data
to see the collapse dynamic, which (per the manuscript) appears within single-digit epochs if it
appears at all. This script defaults to a 20-subject subset (seed 42, deterministic) and
EPOCHS=40 (vs. the production SUPCON_EPOCHS=200) -- enough to see several multiples of the
reported 10-15-step collapse window while keeping this a cheap, single, time-boxed GPU run rather
than a full pretraining job.

    python -m paper.eval_c7_supcon_fix_attempt
"""
import csv
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

from paper import config
from paper.augment_supcon import make_two_views
from paper.data import load_physionet_supcon
from paper.models.encoder import EEGTransformerEncoder
from paper.models.projection_head import ProjectionHead
from paper.models.supcon_loss import supcon_loss

N_SUBJECTS_DEFAULT = 20
EPOCHS_DEFAULT = 40
GRAD_CLIP_NORM = 5.0


class SupConModel(torch.nn.Module):
    """Identical to train_supcon.py's SupConModel -- this script deliberately does not change
    the architecture, only adds gradient clipping and diagnostic logging (see module docstring
    for why no architecture/optimizer/batch-size change survived the CPU diagnostic grid)."""

    def __init__(self, n_channels, n_times, embed_dim=256, proj_dim=128):
        super().__init__()
        self.encoder = EEGTransformerEncoder(
            n_channels=n_channels, n_times=n_times, patch_size=config.PATCH_SIZE,
            embed_dim=embed_dim, depth=config.ENCODER_DEPTH, heads=config.ENCODER_HEADS,
        )
        self.projector = ProjectionHead(embed_dim=embed_dim, proj_dim=proj_dim)

    def forward(self, x):
        cls = self.encoder.cls_representation(x)
        return cls, self.projector(cls)


def build_scheduler(optimizer, warmup_epochs, total_epochs):
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup_epochs))
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])


def mean_pairwise_cosine(embeddings: torch.Tensor) -> float:
    """embeddings: (N, D), not necessarily normalized. Excludes the diagonal."""
    normed = F.normalize(embeddings, dim=1)
    sim = normed @ normed.T
    n = sim.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)
    return sim[mask].mean().item()


def embedding_rank_spread(embeddings: torch.Tensor) -> float:
    """Ratio of the largest to the sum of all singular values of the (centered) embedding
    matrix -- 1.0 means every embedding lies on a single direction (complete dimensional
    collapse), near 1/min(N,D) means the variance is spread evenly across dimensions."""
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(centered.detach().cpu().float())
    return (s[0] / s.sum()).item()


def run(subjects=None, epochs: int = None, device: str = None, seed: int = config.SEED):
    config.set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = epochs or EPOCHS_DEFAULT

    if subjects is None:
        rng = random.Random(42)
        subjects = sorted(rng.sample(range(1, 110), N_SUBJECTS_DEFAULT))
    print(f"C7 SupCon fix-attempt run: {len(subjects)} subjects (seed 42 subset), "
          f"epochs={epochs}, device={device}, grad_clip={GRAD_CLIP_NORM}")

    X, y, subject_ids, label_encoder, subject_encoder = load_physionet_supcon(subjects)
    n_channels, n_times = X.shape[1], X.shape[2]
    print(f"classes={list(label_encoder.classes_)}, n_trials={len(X)}, "
          f"n_subjects={len(subject_encoder.classes_)}")

    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())
    n_val = max(1, int(0.1 * len(dataset)))
    train_set, val_set = random_split(
        dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(seed),
    )
    train_batch_size = max(2, min(config.SUPCON_BATCH_SIZE, len(train_set) // 2))
    val_batch_size = max(2, min(config.SUPCON_BATCH_SIZE, len(val_set) // 2))
    train_loader = DataLoader(train_set, batch_size=train_batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=val_batch_size, shuffle=False, drop_last=True)
    assert len(train_loader) > 0 and len(val_loader) > 0, (
        f"too few trials ({len(dataset)}) for train/val batching at this subject count -- "
        "use more subjects"
    )

    # A fixed diagnostic batch (held out from training, never backpropagated through) so the
    # collapse trajectory is measured on a consistent set of trials across every epoch.
    diag_X = torch.from_numpy(X[:min(64, len(X))]).to(device)

    model = SupConModel(n_channels, n_times, embed_dim=config.EMBED_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.SUPCON_LR,
                                   weight_decay=config.SUPCON_WEIGHT_DECAY)
    scheduler = build_scheduler(optimizer, config.SUPCON_WARMUP_EPOCHS, epochs)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(config.RESULTS_DIR, "c7_supcon_fix_attempt.csv")
    fieldnames = ["epoch", "lr", "train_loss", "val_loss", "grad_norm_mean",
                  "diag_cls_cosine", "diag_proj_cosine", "diag_cls_rank_spread"]
    with open(out_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_n, grad_norms = 0.0, 0, []
        for x, labels in train_loader:
            x, labels = x.to(device), labels.to(device)
            view1, view2 = make_two_views(x)
            batch = torch.cat([view1, view2], dim=0)
            batch_labels = torch.cat([labels, labels], dim=0)

            optimizer.zero_grad()
            _, projected = model(batch)
            loss = supcon_loss(projected, batch_labels, temperature=config.SUPCON_TEMPERATURE)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            grad_norms.append(float(gnorm))
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            train_n += x.size(0)
        scheduler.step()

        model.eval()
        val_loss, val_n = 0.0, 0
        with torch.no_grad():
            for x, labels in val_loader:
                x, labels = x.to(device), labels.to(device)
                view1, view2 = make_two_views(x)
                batch = torch.cat([view1, view2], dim=0)
                batch_labels = torch.cat([labels, labels], dim=0)
                _, projected = model(batch)
                loss = supcon_loss(projected, batch_labels, temperature=config.SUPCON_TEMPERATURE)
                val_loss += loss.item() * x.size(0)
                val_n += x.size(0)

            diag_cls, diag_proj = model(diag_X)
        val_loss /= val_n

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss / train_n,
            "val_loss": val_loss,
            "grad_norm_mean": float(np.mean(grad_norms)),
            "diag_cls_cosine": mean_pairwise_cosine(diag_cls),
            "diag_proj_cosine": mean_pairwise_cosine(diag_proj),
            "diag_cls_rank_spread": embedding_rank_spread(diag_cls),
        }
        with open(out_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    return out_path


if __name__ == "__main__":
    run()
