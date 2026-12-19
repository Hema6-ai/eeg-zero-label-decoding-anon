"""TMLR revision round 7, Task A2/A3: isolates which pipeline difference (identified in
reports/round7/PIPELINE_DIFFERENCES.md) explains the gap between the fixed-split benchmark result
(41.98%, Task A2 round 6) and the 9-fold LOSO average (28.50%, round 5) -- NOT training-set size,
since the fixed split uses fewer training subjects (5) than LOSO (8 per fold) yet scores higher.

Factorial cells (preprocessing P x split structure S), official LaBraM code/checkpoint/recipe,
3 seeds each:
  (P1,S1) fixed split, benchmark preprocessing   -- already run (round 6): 41.98%
  (P1,S2) 9-fold LOSO,  benchmark preprocessing  -- NEW, this script
  (P2,S1) fixed split,  our LOSO preprocessing   -- NEW, this script
  (P2,S2) 9-fold LOSO,  our LOSO preprocessing   -- already run (round 5): 28.50%
P1 = 0.1-75Hz+50Hz-notch, 200Hz, raw microvolt/100, 4s window.
P2 = 8-32Hz (moabb MotorImagery default), 200Hz, per-trial z-score, 3s window.

Also (Task A3): under P2,S2-style single-held-out-subject folds, but with the training SOURCE
POOL restricted to exactly {1,2,3,4,5} (matching the fixed split's training subjects) regardless
of which subject is held out, for held_out in {8,9} specifically -- isolates whether training-pool
SIZE/COMPOSITION itself (not preprocessing, not split mechanics) explains any of the gap, holding
preprocessing=P2 and fold-mechanics=S2 fixed.

    python -m paper.eval_labram_factorial --cell p1s2 --seeds 42 0 123
    python -m paper.eval_labram_factorial --cell p2s1 --seeds 42 0 123
    python -m paper.eval_labram_factorial --cell a3 --seeds 42 0 123
"""
import argparse
import csv
import os

import moabb.datasets as _md
if not hasattr(_md, "BNCI2014001"):
    _md.BNCI2014001 = _md.BNCI2014_001

import numpy as np
import torch

from paper import config
from paper.eval_foundation_model_labram import get_input_chans, get_labram_channels, load_bnci_200hz
from paper.eval_labram_benchmark_reproduction import (
    TEST_SUBJECTS, TRAIN_SUBJECTS, VAL_SUBJECTS, _load_subject_pooled,
    _load_subject_pooled_with_sessions,
)
from paper.eval_labram_official import (
    extract_cls_at_depth_official, forward_cls_official, load_official_model,
    train_one_fold_official,
)
from paper.utils import classification_metrics

RESULTS_DIR = config.RESULTS_DIR
SEEDS = [42, 0, 123]


def load_benchmark_style(subjects, channels):
    per_subject = {}
    for s in subjects:
        per_subject[s] = _load_subject_pooled(s, channels)
    return per_subject


def run_cell_loso(cell_name, per_subject, subjects, input_chans, n_classes, device, seeds, out_name,
                   mode="full"):
    out_path = os.path.join(RESULTS_DIR, out_name)
    done = set()
    rows = []
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["held_out_subject"]), int(row["seed"])))
                rows.append(row)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_header = not os.path.exists(out_path)
    f_out = open(out_path, "a", newline="")
    writer = csv.DictWriter(f_out, fieldnames=["held_out_subject", "seed", "accuracy", "kappa",
                                                "n_epochs", "best_val_acc"])
    if write_header:
        writer.writeheader()
        f_out.flush()

    for held_out in subjects:
        source_subjects = [s for s in subjects if s != held_out]
        val_subject = max(source_subjects)
        train_subjects = [s for s in source_subjects if s != val_subject]
        Xtr = np.concatenate([per_subject[s][0] for s in train_subjects], axis=0)
        ytr = np.concatenate([per_subject[s][1] for s in train_subjects], axis=0)
        Xval, yval = per_subject[val_subject]
        Xtest, ytest = per_subject[held_out]

        for seed in seeds:
            if (held_out, seed) in done:
                continue
            metrics, n_epochs, best_val_acc = train_one_fold_official(
                mode, Xtr, ytr, Xval, yval, Xtest, ytest, input_chans, n_classes, device, seed)
            row = {"held_out_subject": held_out, "seed": seed, "accuracy": metrics["accuracy"],
                   "kappa": metrics["kappa"], "n_epochs": n_epochs, "best_val_acc": best_val_acc}
            rows.append(row)
            writer.writerow(row)
            f_out.flush()
            print(f"[{cell_name}] held_out={held_out} seed={seed} acc={metrics['accuracy']:.4f} "
                  f"kappa={metrics['kappa']:.4f} epochs={n_epochs}", flush=True)
    f_out.close()
    return rows


def run_zeroshot_benchmark_loso(per_subject, subjects, input_chans, n_classes, device):
    """A5: zero-shot frozen-probe LOSO under benchmark preprocessing (official implementation).
    Mirrors eval_labram_official.py::run_zero_shot's linear-probe structure exactly, just fed
    benchmark-preprocessing data instead of narrowband/wideband."""
    from torch.utils.data import DataLoader, TensorDataset
    import torch.nn.functional as F
    from paper.models.heads import LinearProbe

    model = load_official_model(device, num_classes=0)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def extract(X):
        feats = []
        with torch.no_grad():
            for i in range(0, len(X), 64):
                batch = torch.from_numpy(X[i:i + 64]).float().to(device)
                feats.append(forward_cls_official(model, batch, input_chans, device).cpu())
        return torch.cat(feats, dim=0)

    rows = []
    for held_out in subjects:
        source_subjects = [s for s in subjects if s != held_out]
        source_X = np.concatenate([per_subject[s][0] for s in source_subjects], axis=0)
        source_y = np.concatenate([per_subject[s][1] for s in source_subjects], axis=0)
        target_X, target_y = per_subject[held_out]

        source_feats = extract(source_X)
        target_feats = extract(target_X)

        head = LinearProbe(source_feats.shape[1], n_classes).to(device)
        optimizer = torch.optim.Adam(head.parameters(), lr=config.PROBE_LR)
        loader = DataLoader(TensorDataset(source_feats, torch.from_numpy(source_y).long()),
                             batch_size=64, shuffle=True)
        head.train()
        for _ in range(config.PROBE_EPOCHS):
            for feat, label in loader:
                feat, label = feat.to(device), label.to(device)
                optimizer.zero_grad()
                loss = F.cross_entropy(head(feat), label)
                loss.backward()
                optimizer.step()
        head.eval()
        with torch.no_grad():
            pred = head(target_feats.to(device)).argmax(-1).cpu().numpy()

        metrics = classification_metrics(target_y, pred)
        metrics["held_out_subject"] = held_out
        rows.append(metrics)
        print(f"[a5-zeroshot-benchmark] held_out={held_out} acc={metrics['accuracy']:.4f} "
              f"kappa={metrics['kappa']:.4f}", flush=True)

    out_path = os.path.join(RESULTS_DIR, "a7_labram_zeroshot_benchmark_preproc.csv")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["held_out_subject", "accuracy", "kappa"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"held_out_subject": r["held_out_subject"], "accuracy": r["accuracy"],
                              "kappa": r["kappa"]})
    print(f"Wrote {out_path}", flush=True)
    return rows


def run_positive_control_benchmark(subjects, channels, input_chans, device):
    """A5: same-subject positive control under benchmark preprocessing (official implementation),
    same best-configuration choice as the narrowband sweep (raw scale, no alignment, full depth,
    CLS-token readout) -- alignment/depth not re-swept under the new preprocessing (disclosed
    scope limit, time-boxed)."""
    from sklearn.linear_model import LogisticRegression

    model = load_official_model(device, num_classes=0)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    rows = []
    for subject in subjects:
        X, y, is_train = _load_subject_pooled_with_sessions(subject, channels)
        Xtr, ytr, Xte, yte = X[is_train], y[is_train], X[~is_train], y[~is_train]

        train_feats = extract_cls_at_depth_official(model, Xtr, input_chans, device, depth=None)
        test_feats = extract_cls_at_depth_official(model, Xte, input_chans, device, depth=None)

        clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
        clf.fit(train_feats, ytr)
        pred = clf.predict(test_feats)
        metrics = classification_metrics(yte, pred)
        metrics["subject"] = subject
        rows.append(metrics)
        print(f"[a5-positive-control-benchmark] subject={subject} acc={metrics['accuracy']*100:.2f}% "
              f"kappa={metrics['kappa']:.3f}", flush=True)

    out_path = os.path.join(RESULTS_DIR, "a7_labram_positive_control_benchmark_preproc.csv")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "accuracy", "kappa"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"subject": r["subject"], "accuracy": r["accuracy"], "kappa": r["kappa"]})
    print(f"Wrote {out_path}", flush=True)
    return rows


def run_cell_fixed_split(cell_name, per_subject, input_chans, n_classes, device, seeds, out_name):
    Xtr = np.concatenate([per_subject[s][0] for s in TRAIN_SUBJECTS], axis=0)
    ytr = np.concatenate([per_subject[s][1] for s in TRAIN_SUBJECTS], axis=0)
    Xval = np.concatenate([per_subject[s][0] for s in VAL_SUBJECTS], axis=0)
    yval = np.concatenate([per_subject[s][1] for s in VAL_SUBJECTS], axis=0)
    Xtest = np.concatenate([per_subject[s][0] for s in TEST_SUBJECTS], axis=0)
    ytest = np.concatenate([per_subject[s][1] for s in TEST_SUBJECTS], axis=0)

    out_path = os.path.join(RESULTS_DIR, out_name)
    done = set()
    rows = []
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add(int(row["seed"]))
                rows.append(row)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_header = not os.path.exists(out_path)
    f_out = open(out_path, "a", newline="")
    writer = csv.DictWriter(f_out, fieldnames=["seed", "accuracy", "balanced_accuracy", "kappa",
                                                "n_epochs", "best_val_acc"])
    if write_header:
        writer.writeheader()
        f_out.flush()

    from sklearn.metrics import balanced_accuracy_score
    for seed in seeds:
        if seed in done:
            continue
        metrics, n_epochs, best_val_acc = train_one_fold_official(
            "full", Xtr, ytr, Xval, yval, Xtest, ytest, input_chans, n_classes, device, seed)
        # Test set (subjects 8+9 pooled) is exactly class-balanced regardless of preprocessing
        # (class balance is a label property), so balanced accuracy == plain accuracy here
        # exactly -- verified empirically in round 6's P1S1 run (41.98%/41.98%).
        row = {"seed": seed, "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["accuracy"],
               "kappa": metrics["kappa"], "n_epochs": n_epochs, "best_val_acc": best_val_acc}
        rows.append(row)
        writer.writerow(row)
        f_out.flush()
        print(f"[{cell_name}] seed={seed} acc={metrics['accuracy']:.4f} kappa={metrics['kappa']:.4f} "
              f"epochs={n_epochs}", flush=True)
    f_out.close()
    return rows


def run_a3(per_subject_p2, input_chans, n_classes, device, seeds):
    """A3: LOSO-style single-held-out folds for held_out in {8,9}, source pool restricted to
    {1,2,3,4,5} (val=5, train=1-4), preprocessing=P2 (our LOSO style)."""
    out_path = os.path.join(RESULTS_DIR, "a7_labram_restricted_pool_8_9.csv")
    done = set()
    rows = []
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["held_out_subject"]), int(row["seed"])))
                rows.append(row)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_header = not os.path.exists(out_path)
    f_out = open(out_path, "a", newline="")
    writer = csv.DictWriter(f_out, fieldnames=["held_out_subject", "seed", "accuracy", "kappa",
                                                "n_epochs", "best_val_acc"])
    if write_header:
        writer.writeheader()
        f_out.flush()

    restricted_pool = [1, 2, 3, 4, 5]
    val_subject = max(restricted_pool)  # 5
    train_subjects = [s for s in restricted_pool if s != val_subject]  # [1,2,3,4]
    Xtr = np.concatenate([per_subject_p2[s][0] for s in train_subjects], axis=0)
    ytr = np.concatenate([per_subject_p2[s][1] for s in train_subjects], axis=0)
    Xval, yval = per_subject_p2[val_subject]

    for held_out in [8, 9]:
        Xtest, ytest = per_subject_p2[held_out]
        for seed in seeds:
            if (held_out, seed) in done:
                continue
            metrics, n_epochs, best_val_acc = train_one_fold_official(
                "full", Xtr, ytr, Xval, yval, Xtest, ytest, input_chans, n_classes, device, seed)
            row = {"held_out_subject": held_out, "seed": seed, "accuracy": metrics["accuracy"],
                   "kappa": metrics["kappa"], "n_epochs": n_epochs, "best_val_acc": best_val_acc}
            rows.append(row)
            writer.writerow(row)
            f_out.flush()
            print(f"[a3-restricted-pool] held_out={held_out} seed={seed} "
                  f"acc={metrics['accuracy']:.4f} kappa={metrics['kappa']:.4f}", flush=True)
    f_out.close()
    return rows


def run(cell, seeds=None, device=None):
    config.set_seed(config.SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seeds = seeds or SEEDS
    used_channels, dropped = get_labram_channels()
    input_chans = get_input_chans(used_channels)
    n_classes = 4
    subjects = config.EVAL_SUBJECTS

    if cell == "p1s2":
        per_subject = load_benchmark_style(subjects, used_channels)
        run_cell_loso("p1s2", per_subject, subjects, input_chans, n_classes, device, seeds,
                      "a7_labram_p1s2_loso_benchmark_preproc.csv")
    elif cell == "p1s2_last2":
        per_subject = load_benchmark_style(subjects, used_channels)
        run_cell_loso("p1s2-last2", per_subject, subjects, input_chans, n_classes, device, seeds,
                      "a7_labram_p1s2_last2_loso_benchmark_preproc.csv", mode="last2")
    elif cell == "zeroshot_benchmark":
        per_subject = load_benchmark_style(subjects, used_channels)
        run_zeroshot_benchmark_loso(per_subject, subjects, input_chans, n_classes, device)
    elif cell == "positive_control_benchmark":
        run_positive_control_benchmark(subjects, used_channels, input_chans, device)
    elif cell == "p2s1":
        per_subject, _ = load_bnci_200hz(subjects, channels=used_channels)
        run_cell_fixed_split("p2s1", per_subject, input_chans, n_classes, device, seeds,
                             "a7_labram_p2s1_fixedsplit_loso_preproc.csv")
    elif cell == "a3":
        per_subject, _ = load_bnci_200hz(subjects, channels=used_channels)
        run_a3(per_subject, input_chans, n_classes, device, seeds)
    else:
        raise ValueError(cell)


def analyze_a5():
    """Task A5 (round 7): having established preprocessing as the cause (Task A2's factorial),
    this compares every official-implementation LOSO configuration re-run under benchmark
    preprocessing against (a) the same configuration under our old narrowband preprocessing,
    (b) EEGNetv4+EA under the matched 4s window, and (c) chance (kappa vs 0) -- three Holm
    families of 4 comparisons each (zero-shot, positive control, full-backbone, last-2-blocks)."""
    from scipy.stats import wilcoxon
    from paper.stats_analysis import holm_bonferroni, paired_comparison_from_dicts, save_results

    def load(fname, key="held_out_subject", col="accuracy"):
        return {int(r[key]): float(r[col]) for r in csv.DictReader(open(os.path.join(RESULTS_DIR, fname)))}

    def seed_avg_single_file(fname, key="held_out_subject", col="accuracy"):
        rows = list(csv.DictReader(open(os.path.join(RESULTS_DIR, fname))))
        per_subj = {}
        for r in rows:
            per_subj.setdefault(int(r[key]), []).append(float(r[col]))
        return {s: float(np.mean(v)) for s, v in per_subj.items()}

    def seed_avg_multi_file(fnames, col="accuracy"):
        per_seed = [load(f, col=col) for f in fnames]
        subjects = sorted(set.intersection(*(set(d) for d in per_seed)))
        return {s: float(np.mean([d[s] for d in per_seed])) for s in subjects}

    bench_zs = load("a7_labram_zeroshot_benchmark_preproc.csv")
    bench_zs_k = load("a7_labram_zeroshot_benchmark_preproc.csv", col="kappa")
    bench_pc = load("a7_labram_positive_control_benchmark_preproc.csv", key="subject")
    bench_pc_k = load("a7_labram_positive_control_benchmark_preproc.csv", key="subject", col="kappa")
    bench_full = seed_avg_single_file("a7_labram_p1s2_loso_benchmark_preproc.csv")
    bench_full_k = seed_avg_single_file("a7_labram_p1s2_loso_benchmark_preproc.csv", col="kappa")
    bench_last2 = seed_avg_single_file("a7_labram_p1s2_last2_loso_benchmark_preproc.csv")
    bench_last2_k = seed_avg_single_file("a7_labram_p1s2_last2_loso_benchmark_preproc.csv", col="kappa")

    old_zs = load("labram_official_zeroshot_narrowband.csv")
    old_pc = load("labram_official_positive_control_perfold.csv", key="subject")
    old_full = seed_avg_multi_file([f"labram_official_finetune_full_seeds{s}.csv" for s in SEEDS])
    old_last2 = seed_avg_multi_file([f"labram_official_finetune_last2_seeds{s}.csv" for s in SEEDS])

    eegnet_per_seed = [load(f"e1_dlloso_eegnetv4_ea_bench4s_seed{s}_bci2a.csv") for s in SEEDS]
    eegnet_subjects = sorted(set.intersection(*(set(d) for d in eegnet_per_seed)))
    eegnet = {s: float(np.mean([d[s] for d in eegnet_per_seed])) for s in eegnet_subjects}

    fam_vs_old = holm_bonferroni([
        paired_comparison_from_dicts("zero-shot: narrowband vs benchmark preproc", old_zs, bench_zs),
        paired_comparison_from_dicts("positive control: narrowband vs benchmark preproc", old_pc, bench_pc),
        paired_comparison_from_dicts("fine-tune full-backbone: narrowband vs benchmark preproc", old_full, bench_full),
        paired_comparison_from_dicts("fine-tune last-2: narrowband vs benchmark preproc", old_last2, bench_last2),
    ])
    fam_vs_eegnet = holm_bonferroni([
        paired_comparison_from_dicts("zero-shot (benchmark) vs EEGNetv4+EA(4s)", eegnet, bench_zs),
        paired_comparison_from_dicts("positive control (benchmark) vs EEGNetv4+EA(4s)", eegnet, bench_pc),
        paired_comparison_from_dicts("fine-tune full-backbone (benchmark) vs EEGNetv4+EA(4s)", eegnet, bench_full),
        paired_comparison_from_dicts("fine-tune last-2 (benchmark) vs EEGNetv4+EA(4s)", eegnet, bench_last2),
    ])
    fam_vs_chance = []
    for name, kdict in [("zero-shot", bench_zs_k), ("positive control", bench_pc_k),
                        ("full-backbone", bench_full_k), ("last-2", bench_last2_k)]:
        kappas = np.array(list(kdict.values()))
        _, p = wilcoxon(kappas, alternative="two-sided", zero_method="wilcox")
        fam_vs_chance.append({
            "comparison": f"{name} (benchmark preproc) kappa vs chance", "n_subjects": len(kappas),
            "mean_diff_pp": float("nan"), "ci_lo_pp": float("nan"), "ci_hi_pp": float("nan"),
            "bootstrap_se_pp": float("nan"), "wilcoxon_p": p, "rank_biserial": float("nan"),
            "n_improved": int((kappas > 0).sum()), "n_worse": int((kappas < 0).sum()),
        })
    fam_vs_chance = holm_bonferroni(fam_vs_chance)

    save_results(fam_vs_old, "a7_labram_benchmark_vs_narrowband_stats.csv")
    save_results(fam_vs_eegnet, "a7_labram_benchmark_vs_eegnetv4_stats.csv")
    save_results(fam_vs_chance, "a7_labram_benchmark_vs_chance_stats.csv")

    print("\n=== Benchmark-preprocessing summary (official implementation, LOSO n=9) ===")
    for name, acc_d, kap_d in [("zero-shot", bench_zs, bench_zs_k), ("positive control", bench_pc, bench_pc_k),
                               ("full-backbone", bench_full, bench_full_k), ("last-2", bench_last2, bench_last2_k)]:
        accs = np.array(list(acc_d.values()))
        kaps = np.array(list(kap_d.values()))
        print(f"  {name}: acc={accs.mean()*100:.2f}%+/-{accs.std()*100:.2f}% kappa={kaps.mean():.4f}+/-{kaps.std():.4f}")

    for label, fam in [("vs narrowband (same impl)", fam_vs_old), ("vs EEGNetv4+EA (4s)", fam_vs_eegnet),
                       ("kappa vs chance", fam_vs_chance)]:
        print(f"\n=== Holm family: {label} ===")
        for r in fam:
            print(f"  {r['comparison']}: diff={r.get('mean_diff_pp', float('nan')):+.2f}pp "
                  f"p={r['wilcoxon_p']:.4f} holm_sig={r['holm_significant']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", choices=["p1s2", "p1s2_last2", "zeroshot_benchmark",
                                            "positive_control_benchmark", "p2s1", "a3", "analyze_a5"],
                        required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.cell == "analyze_a5":
        analyze_a5()
    else:
        run(args.cell, seeds=args.seeds)
