"""Generates manuscript figures from experiment results (progression chart, full method
comparison, per-subject heatmap). Reuses the existing 6 representational-analysis figures
already in paper/writeup/figures/ as-is.

    python -m paper.writeup.generate_manuscript_figures
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

SUBJECTS = list(range(1, 10))

# ---------------------------------------------------------------------------
# Figure: accuracy progression across the session's key milestones
# ---------------------------------------------------------------------------
stages = [
    "FgMDM\n(default window)",
    "MEKT-lite\n(default window)",
    "MEKT-lite\n(tuned window)",
    "Multi-window\nMEKT ensemble",
    "8-member\n(in-sample,\noptimistic)",
    "8-member\n(nested,\nreported)",
]
stage_acc = [47.45, 48.48, 50.41, 51.16, 52.39, 49.94]
stage_std = [13.42, 13.49, 14.41, 14.74, 14.92, 14.41]
# The last bar (nested) is the primary generalization estimate reported throughout the paper; the
# one before it (in-sample) is shown for transparency but was selected on the same subjects it is
# evaluated on. Hatching the nested bar keeps that distinction visible in the image itself, not
# only in the caption.
hatches = ["", "", "", "", "", "//"]

fig, ax = plt.subplots(figsize=(8.5, 4.5))
colors = list(plt.cm.viridis(np.linspace(0.15, 0.85, len(stages) - 1))) + ["#444444"]
bars = ax.bar(stages, stage_acc, yerr=stage_std, capsize=4, color=colors, edgecolor="black", linewidth=0.6)
for bar, hatch in zip(bars, hatches):
    bar.set_hatch(hatch)
ax.axhline(25, color="gray", linestyle=":", linewidth=1, label="4-class chance (25%)")
ax.axhline(58.68, color="firebrick", linestyle="--", linewidth=1.2, label="Calibrated EEGNet reference (58.68%)")
for bar, acc in zip(bars, stage_acc):
    ax.text(bar.get_x() + bar.get_width() / 2, acc + 1.5, f"{acc:.2f}%", ha="center", fontsize=9, fontweight="bold")
ax.set_ylabel("Zero-label LOSO accuracy (%)")
ax.set_ylim(0, 75)
ax.set_title("Accuracy of FgMDM, MEKT-lite variants and the ensemble (BCI-IV 2a)")
ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
plt.xticks(fontsize=8.5)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "progression_chart.png"), dpi=200)
plt.close()

# ---------------------------------------------------------------------------
# Figure: per-subject accuracy heatmap across representative methods
# ---------------------------------------------------------------------------
methods = [
    "EEGNet\n(calibrated)",
    "Riemannian\nTransformer v2",
    "SPDNet",
    "FgMDM\n(default window)",
    "MEKT-lite\n(tuned window)",
    "8-member\nensemble (best)",
]
data = np.array([
    [70.83, 43.06, 83.68, 38.19, 37.50, 43.75, 69.10, 73.61, 68.40],  # EEGNet
    [51.04, 29.34, 54.86, 35.94, 33.16, 35.07, 34.72, 55.90, 51.39],  # RT v2
    [53.47, 24.13, 64.41, 39.93, 30.21, 35.07, 44.97, 54.69, 50.17],  # SPDNet
    [56.94, 26.04, 67.71, 44.97, 35.42, 37.33, 39.76, 64.93, 53.99],  # FgMDM default window
    [60.59, 32.29, 76.04, 43.92, 35.42, 41.84, 38.89, 65.62, 59.03],  # MEKT tuned window
    [63.02, 31.25, 77.60, 47.40, 36.11, 42.01, 44.44, 69.10, 60.59],  # 8-member ensemble
])

fig, ax = plt.subplots(figsize=(8, 4.8))
im = ax.imshow(data, cmap="RdYlGn", vmin=20, vmax=85, aspect="auto")
ax.set_xticks(range(len(SUBJECTS)))
ax.set_xticklabels([f"S{s}" for s in SUBJECTS])
ax.set_yticks(range(len(methods)))
ax.set_yticklabels(methods, fontsize=8.5)
for i in range(len(methods)):
    for j in range(len(SUBJECTS)):
        ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                 color="black" if 35 < data[i, j] < 70 else "white")
ax.set_xlabel("Held-out subject (BCI-IV 2a)")
cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Accuracy (%)", fontsize=8)
ax.set_title("Subject 2 never crosses ~32% under any zero-label method")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "per_subject_heatmap.png"), dpi=200)
plt.close()

# ---------------------------------------------------------------------------
# Figure: full method comparison, all zero-label results, sorted
# ---------------------------------------------------------------------------
all_methods = [
    ("LaBraM (frozen, narrowband)", 25.98, 2.15, "Learned (raw EEG)"),
    ("LaBraM (last-2, narrowband)", 25.78, 0.92, "Learned (raw EEG)"),
    ("LaBraM (full-backbone, narrowband)", 26.38, 1.11, "Learned (raw EEG)"),
    ("LaBraM (frozen, official preproc.)", 28.36, 2.56, "Learned (raw EEG)"),
    ("LaBraM (last-2, official preproc.)", 31.33, 2.80, "Learned (raw EEG)"),
    ("LaBraM (full-backbone, official preproc.)", 44.17, 5.56, "Learned (raw EEG)"),
    ("MAE-only", 27.84, 2.29, "Learned (raw EEG)"),
    ("MAE+GRL", 27.47, 2.76, "Learned (raw EEG)"),
    ("MAE+CLUB+SCIN+VIB", 26.68, 2.35, "Learned (raw EEG)"),
    ("MAE+EA", 25.87, 1.78, "Learned (raw EEG)"),
    ("Per-class EA+TS+LDA", 25.41, 3.37, "Classical Riemannian"),
    ("RPA (tangent-space Procrustes)", 42.48, 14.82, "Domain adaptation"),
    ("EA+FBCSP+SVM", 39.47, 11.13, "Classical Riemannian"),
    ("Riemannian Transformer v2", 42.38, 10.02, "Learned (geometric)"),
    ("Riemannian Transformer v1", 43.40, 10.33, "Learned (geometric)"),
    ("SPDNet", 44.12, 12.21, "Learned (geometric)"),
    ("EA+MDM", 43.81, 10.97, "Classical Riemannian"),
    ("Band-ensemble TS+LR+EA", 45.37, 12.04, "Classical Riemannian"),
    ("EA+CSP+SVM", 44.62, 10.26, "Classical Riemannian"),
    ("EA+CSP+LDA", 45.18, 11.93, "Classical Riemannian"),
    ("MEKT-lite (untuned)", 46.26, 11.24, "Domain adaptation"),
    ("EA+FgMDM", 47.45, 13.42, "Classical Riemannian"),
    ("MEKT-lite (tuned, k=50)", 48.48, 13.49, "Domain adaptation"),
    ("MEKT-lite (tuned window)", 50.41, 14.41, "Domain adaptation"),
    ("Multi-window MEKT ensemble", 51.16, 14.74, "Ensemble"),
    ("8-member ensemble (best)", 52.39, 14.92, "Ensemble"),
]
all_methods.sort(key=lambda x: x[1])
names = [m[0] for m in all_methods]
accs = [m[1] for m in all_methods]
stds = [m[2] for m in all_methods]
cats = [m[3] for m in all_methods]
cat_colors = {"Learned (raw EEG)": "#d62728", "Learned (geometric)": "#ff7f0e",
              "Classical Riemannian": "#1f77b4", "Domain adaptation": "#2ca02c", "Ensemble": "#9467bd"}
bar_colors = [cat_colors[c] for c in cats]

fig, ax = plt.subplots(figsize=(8, 8))
y_pos = np.arange(len(names))
ax.barh(y_pos, accs, xerr=stds, color=bar_colors, edgecolor="black", linewidth=0.4, capsize=2)
ax.set_yticks(y_pos)
ax.set_yticklabels(names, fontsize=8)
ax.axvline(25, color="gray", linestyle=":", linewidth=1)
ax.axvline(58.68, color="firebrick", linestyle="--", linewidth=1.2)
ax.set_xlabel("Zero-label LOSO accuracy (%)")
ax.set_xlim(0, 75)
ax.set_title("Representative zero-label methods tried, sorted by accuracy")
from matplotlib.patches import Patch
legend_elems = [Patch(facecolor=c, label=l) for l, c in cat_colors.items()]
ax.legend(handles=legend_elems, loc="lower right", fontsize=7.5, framealpha=0.9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "all_methods_comparison.png"), dpi=200)
plt.close()


# ---------------------------------------------------------------------------
# Figure: forest plot of paired statistical tests across the progression
# ---------------------------------------------------------------------------
comparisons = [
    "FgMDM $\\to$ MEKT-lite (untuned)",
    "MEKT-lite (untuned) $\\to$ +window",
    "+window $\\to$ +corr estimator",
    "+corr $\\to$ 8-member ensemble",
    "FgMDM (baseline) $\\to$ ensemble (final)",
]
mean_diff = [1.02, 1.93, 0.81, 1.18, 4.94]
ci_lo = [-0.17, 0.41, -0.79, -0.15, 3.38]
ci_hi = [2.26, 3.59, 3.05, 2.30, 6.58]
pvals = [0.250, 0.055, 1.000, 0.129, 0.0039]
significant = [p < 0.05 for p in pvals]

fig, ax = plt.subplots(figsize=(7.5, 4))
y_pos = np.arange(len(comparisons))[::-1]
colors = ["#2ca02c" if s else "#7f7f7f" for s in significant]
for y, lo, hi, m, c in zip(y_pos, ci_lo, ci_hi, mean_diff, colors):
    ax.plot([lo, hi], [y, y], color=c, linewidth=2, solid_capstyle="round")
    ax.plot(m, y, "o", color=c, markersize=8, markeredgecolor="black", markeredgewidth=0.6)
ax.axvline(0, color="black", linestyle=":", linewidth=1)
ax.set_yticks(y_pos)
ax.set_yticklabels(comparisons, fontsize=9)
for y, m, p in zip(y_pos, mean_diff, pvals):
    ax.text(6.9, y, f"+{m:.2f}pp, p={p:.3f}", va="center", fontsize=8)
ax.set_xlabel("Mean paired accuracy difference (percentage points)")
ax.set_xlim(-1.5, 10)
ax.set_title("At $n{=}9$, only the in-sample cumulative gain reaches $p{<}0.05$ (not the nested estimate)")
from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], color="#2ca02c", marker="o", linestyle="-", markersize=7, label="$p<0.05$"),
    Line2D([0], [0], color="#7f7f7f", marker="o", linestyle="-", markersize=7, label="not significant"),
]
ax.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, framealpha=0.9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "statistical_tests_forest.png"), dpi=200, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure: PhysioNet comprehensive comparison (Section 10.1, Table tab:physionet-comprehensive)
# ---------------------------------------------------------------------------
pn_methods = [
    ("SupCon", 33.04, 4.53, "Learned (raw EEG)"),
    ("MAE-only", 33.99, 4.75, "Learned (raw EEG)"),
    ("MAE+GRL", 36.80, 7.71, "Learned (raw EEG)"),
    ("RPA", 40.26, 10.76, "Classical Riemannian"),
    ("MDM", 42.23, 8.55, "Classical Riemannian"),
    ("Riemannian Transformer v2", 42.60, 10.45, "Learned (geometric)"),
    ("CSP+SVM", 48.67, 14.40, "Classical Riemannian"),
    ("FBCSP+SVM", 48.79, 13.60, "Classical Riemannian"),
    ("CSP+LDA", 49.40, 14.31, "Classical Riemannian"),
    ("SPDNet", 49.40, 14.25, "Learned (geometric)"),
    ("FgMDM", 49.44, 13.46, "Classical Riemannian"),
    ("MEKT-lite (tuned)", 50.95, 14.34, "Domain adaptation"),
    ("MEKT-lite (untuned)", 51.54, 14.35, "Domain adaptation"),
]
pn_methods.sort(key=lambda x: x[1])
pn_names = [m[0] for m in pn_methods]
pn_accs = [m[1] for m in pn_methods]
pn_stds = [m[2] for m in pn_methods]
pn_cats = [m[3] for m in pn_methods]
pn_bar_colors = [cat_colors[c] for c in pn_cats]

fig, ax = plt.subplots(figsize=(8, 5.5))
y_pos = np.arange(len(pn_names))
ax.barh(y_pos, pn_accs, xerr=pn_stds, color=pn_bar_colors, edgecolor="black", linewidth=0.4, capsize=2)
ax.set_yticks(y_pos)
ax.set_yticklabels(pn_names, fontsize=8)
ax.axvline(33.3, color="gray", linestyle=":", linewidth=1, label="3-class chance (33.3%)")
ax.set_xlabel("Zero-label LOSO accuracy on PhysioNet (%, up to n=109)")
ax.set_xlim(0, 75)
ax.set_title("Every method with a BCI-IV 2a number, re-evaluated on PhysioNet", fontsize=11)
legend_elems = [Patch(facecolor=c, label=l) for l, c in cat_colors.items()]
ax.legend(handles=legend_elems, loc="lower right", fontsize=7.5, framealpha=0.9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "physionet_comprehensive_comparison.png"), dpi=200, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure: forest plot of paired statistical tests on PhysioNet (n=109, Holm-corrected)
# ---------------------------------------------------------------------------
pn_comparisons = [
    "CSP+LDA $\\to$ FgMDM",
    "CSP+SVM $\\to$ FBCSP+SVM",
    "MEKT-lite (untuned) $\\to$ MEKT-lite (tuned)",
    "MDM $\\to$ FgMDM",
    "FgMDM $\\to$ MEKT-lite (untuned)",
    "RPA $\\to$ MEKT-lite (untuned)",
    "MAE+GRL $\\to$ SPDNet",
    "SPDNet $\\to$ MEKT-lite (untuned)",
]
pn_mean_diff = [0.03, 0.13, -0.59, 7.21, 2.10, 11.28, 12.60, 2.14]
pn_pvals = [0.8455, 0.7793, 0.4497, 6.62e-10, 7.06e-05, 1.24e-14, 1.50e-14, 2.45e-04]
pn_holm_sig = [False, False, False, True, True, True, True, True]

fig, ax = plt.subplots(figsize=(7.5, 4.5))
y_pos = np.arange(len(pn_comparisons))[::-1]
colors = ["#2ca02c" if s else "#7f7f7f" for s in pn_holm_sig]
for y, m, c in zip(y_pos, pn_mean_diff, colors):
    ax.plot([0, m], [y, y], color=c, linewidth=2, solid_capstyle="round")
    ax.plot(m, y, "o", color=c, markersize=8, markeredgecolor="black", markeredgewidth=0.6)
ax.axvline(0, color="black", linestyle=":", linewidth=1)
ax.set_yticks(y_pos)
ax.set_yticklabels(pn_comparisons, fontsize=8.5)
for y, m, p in zip(y_pos, pn_mean_diff, pn_pvals):
    label = f"{m:+.2f}pp, p<0.0001" if p < 0.0001 else f"{m:+.2f}pp, p={p:.4f}"
    ax.text(13.3, y, label, va="center", fontsize=7.5)
ax.set_xlabel("Mean paired accuracy difference (percentage points)")
ax.set_xlim(-2, 20)
ax.set_title("PhysioNet ($n{=}109$): 5/8 comparisons survive Holm-Bonferroni correction")
legend_elems = [
    Line2D([0], [0], color="#2ca02c", marker="o", linestyle="-", markersize=7, label="Holm-significant"),
    Line2D([0], [0], color="#7f7f7f", marker="o", linestyle="-", markersize=7, label="not significant"),
]
ax.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8, framealpha=0.9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "physionet_statistical_tests_forest.png"), dpi=200, bbox_inches="tight")
plt.close()

print("Figures written to", FIG_DIR)
print(" - progression_chart.png")
print(" - per_subject_heatmap.png")
print(" - all_methods_comparison.png")
print(" - physionet_comprehensive_comparison.png")
print(" - physionet_statistical_tests_forest.png")
print(" - statistical_tests_forest.png")

# ---------------------------------------------------------------------------
# Figure: target-data access budget (TMLR round 3, Task D2) -- how much of EA's
# benefit is captured with how little of the held-out subject's own unlabeled data
# ---------------------------------------------------------------------------
budget_labels = ["None\n(0 trials)", "Online-causal\nEA (streaming)", "Partial EA\n(first 8)",
                  "Partial EA\n(first 16)", "Partial EA\n(first 32)", "Partial EA\n(first 64)",
                  "Batch EA\n(all trials)", "MEKT-lite\n(transductive)"]
fgmdm_acc = [37.64, 43.46, 41.09, 41.47, 41.84, 42.84, 42.48, 44.00]
mdm_acc = [36.81, 39.81, 39.26, 39.41, 39.02, 39.53, 40.28, 44.00]

fig, ax = plt.subplots(figsize=(8.5, 4.5))
x = np.arange(len(budget_labels))
ax.plot(x, fgmdm_acc, "o-", color="#1f77b4", label="FgMDM", linewidth=2, markersize=6)
ax.plot(x, mdm_acc, "s-", color="#ff7f0e", label="MDM", linewidth=2, markersize=6)
ax.axhline(25, color="gray", linestyle=":", linewidth=1, label="4-class chance (25%)")
ax.set_xticks(x)
ax.set_xticklabels(budget_labels, fontsize=7.5)
ax.set_ylabel("Zero-label LOSO accuracy (%, BCI-IV 2a)")
ax.set_title("Most of alignment's benefit needs only a few of the target subject's trials")
ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "target_data_budget.png"), dpi=200, bbox_inches="tight")
plt.close()
print(" - target_data_budget.png")
