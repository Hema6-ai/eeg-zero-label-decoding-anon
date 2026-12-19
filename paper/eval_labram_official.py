"""Repeats every LaBraM comparison (zero-shot LOSO at narrowband
8-32Hz and official-bandwidth 0.1-75Hz+notch, same-subject positive control, and source-only
fine-tuning) using the OFFICIAL LaBraM repository's own model code
(https://github.com/935963004/LaBraM, cloned to a local temp directory, same clone used for the
embedding cross-check in paper/diagnose_labram_embedding_crosscheck.py) and its own released checkpoint
(`checkpoints/labram-base.pth`), instead of the `braindecode` integration every other LaBraM script
in this project uses. Same probe, folds, metrics, and (for fine-tuning) the same official recipe
and layer-decay scheme as `eval_labram_source_finetune_v2.py`, but applied to the official model
directly, using a verbatim copy of the official repo's own `optim_factory.get_num_layer_for_vit`/
`LayerDecayValueAssigner`/`get_parameter_groups` (copied rather than imported because that
module's top-level imports pull in a `timm.optim` symbol this environment's installed timm version
no longer exports; the three functions actually used are otherwise unmodified) -- matching the
official model's own parameter names directly, not a hand-ported name adaptation like the
braindecode version needed.

Model construction mirrors `diagnose_labram_embedding_crosscheck.py::_load_official_model`: the
official factory's `pos_embed`/`time_embed` buffers are global, fixed-size tables sliced dynamically
at forward time by `input_chans`/`input_time_window` (see `modeling_finetune.NeuralTransformer.
forward_features`), so -- unlike braindecode's `Labram`, whose embeddings must be pre-sliced to a
fixed channel/patch count at construction time -- a single official-model instance can be reused
across narrowband/wideband inputs with no re-construction.

    python -m paper.eval_labram_official --task zeroshot
    python -m paper.eval_labram_official --task positive_control
    python -m paper.eval_labram_official --task finetune --mode full --seeds 42 0 123
"""
import argparse
import csv
import math
import os
import sys

import moabb.datasets as _md
if not hasattr(_md, "BNCI2014001"):
    _md.BNCI2014001 = _md.BNCI2014_001

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from paper import config
from paper.diagnose_labram_positive_control import load_subject_sessions_labram
from paper.eval_foundation_model_labram import get_input_chans, get_labram_channels, load_bnci_200hz
from paper.eval_labram_wideband import load_bnci_wideband
from paper.models.heads import LinearProbe
from paper.utils import classification_metrics

OFFICIAL_REPO = os.environ.get("LABRAM_OFFICIAL_REPO", "/tmp/labram_official")
OFFICIAL_CKPT = os.path.join(OFFICIAL_REPO, "checkpoints", "labram-base.pth")
RESULTS_DIR = config.RESULTS_DIR
PATCH_SIZE = 200

MAX_EPOCHS = 30
WARMUP_EPOCHS = 5
PATIENCE = 6
BATCH_SIZE = 64
BASE_LR = 5e-4
WARMUP_LR = 1e-6
MIN_LR = 1e-6
WEIGHT_DECAY = 0.05
LAYER_DECAY = 0.9
LABEL_SMOOTHING = 0.1
N_LAST_BLOCKS = 2
SEEDS = [42, 0, 123]


def load_official_model(device, num_classes=0):
    sys.path.insert(0, OFFICIAL_REPO)
    from modeling_finetune import labram_base_patch200_200  # noqa: E402

    model = labram_base_patch200_200(pretrained=False, num_classes=num_classes, init_values=0.1)
    ckpt = torch.load(OFFICIAL_CKPT, map_location="cpu", weights_only=False)
    checkpoint_model = ckpt["model"] if "model" in ckpt else ckpt
    new_dict = {k[len("student."):]: v for k, v in checkpoint_model.items() if k.startswith("student.")}
    for k in list(new_dict.keys()):
        if "relative_position_index" in k:
            new_dict.pop(k)
    state_dict = model.state_dict()
    for k in ["head.weight", "head.bias"]:
        if k in new_dict and (k not in state_dict or new_dict[k].shape != state_dict[k].shape):
            new_dict.pop(k)
    incompatible = model.load_state_dict(new_dict, strict=False)
    print(f"[official model] missing_keys={incompatible.missing_keys}", flush=True)
    print(f"[official model] unexpected_keys={incompatible.unexpected_keys}", flush=True)
    model = model.to(device)
    return model


def forward_cls_official(model, x_flat, input_chans, device):
    """x_flat: (batch, chans, n_patches*200) -> official's own forward_features pooling
    (fc_norm(mean-pooled patch tokens)), matching eval_labram_source_finetune_v2.py::forward_cls's
    pooling convention for the braindecode model exactly, for direct comparability."""
    b, c, t = x_flat.shape
    x = x_flat.view(b, c, t // PATCH_SIZE, PATCH_SIZE)
    return model.forward_features(x, input_chans=input_chans, return_all_tokens=False,
                                   return_patch_tokens=False)


def extract_cls_at_depth_official(model, X, input_chans, device, depth, batch_size=64):
    """Official-model equivalent of diagnose_labram_positive_control.py::extract_cls_at_depth:
    manually unrolls forward_features up through exactly `depth` blocks (depth=None = all 12),
    skips fc_norm (whose value is not part of either checkpoint's genuine pretraining, per the
    embedding cross-check in paper/diagnose_labram_embedding_crosscheck.py), and returns the CLS token -- not the mean-pooled patch tokens
    forward_cls_official uses, matching the positive control's own best-variant convention."""
    n_blocks = len(model.blocks) if depth is None else depth
    feats = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch_np = X[i:i + batch_size]
            b, c, t = batch_np.shape
            x_in = torch.from_numpy(batch_np).to(device).view(b, c, t // PATCH_SIZE, PATCH_SIZE)
            batch_size_, n, a, tt = x_in.shape
            input_time_window = a if tt == model.patch_size else tt
            x = model.patch_embed(x_in)
            cls_tokens = model.cls_token.expand(batch_size_, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
            pos_embed_used = model.pos_embed[:, input_chans] if input_chans is not None else model.pos_embed
            if model.pos_embed is not None:
                pos_embed = pos_embed_used[:, 1:, :].unsqueeze(2).expand(
                    batch_size_, -1, input_time_window, -1).flatten(1, 2)
                pos_embed = torch.cat(
                    (pos_embed_used[:, 0:1, :].expand(batch_size_, -1, -1), pos_embed), dim=1)
                x = x + pos_embed
            if model.time_embed is not None:
                nc = n if tt == model.patch_size else a
                time_embed = model.time_embed[:, 0:input_time_window, :].unsqueeze(1).expand(
                    batch_size_, nc, -1, -1).flatten(1, 2)
                x[:, 1:, :] = x[:, 1:, :] + time_embed
            x = model.pos_drop(x)
            for blk in model.blocks[:n_blocks]:
                x = blk(x, rel_pos_bias=None)
            x = model.norm(x)
            feats.append(x[:, 0].cpu())
    return torch.cat(feats, dim=0).numpy()


# ---------------------------------------------------------------------------
# A1: zero-shot LOSO (narrowband and wideband) and same-subject positive control
# ---------------------------------------------------------------------------

def run_zero_shot(subjects, device, band):
    used_channels, dropped_channels = get_labram_channels()
    input_chans = get_input_chans(used_channels)
    if band == "narrowband":
        per_subject, label_encoder = load_bnci_200hz(subjects, channels=used_channels)
    elif band == "wideband":
        per_subject, label_encoder = load_bnci_wideband(subjects, channels=used_channels)
    else:
        raise ValueError(band)
    n_classes = len(label_encoder.classes_)
    print(f"[official zero-shot, {band}] n_chans={len(used_channels)} (dropped {dropped_channels}), "
          f"n_classes={n_classes}", flush=True)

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

    fold_results = []
    for held_out in subjects:
        source_subjects = [s for s in subjects if s != held_out]
        source_X = np.concatenate([per_subject[s][0] for s in source_subjects], axis=0)
        source_y = np.concatenate([per_subject[s][1] for s in source_subjects], axis=0)
        target_X, target_y = per_subject[held_out]

        source_feats = extract(source_X)
        target_feats = extract(target_X)

        head = LinearProbe(source_feats.shape[1], n_classes).to(device)
        optimizer = torch.optim.Adam(head.parameters(), lr=config.PROBE_LR)
        from torch.utils.data import DataLoader, TensorDataset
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
        fold_results.append(metrics)
        print(f"[official zero-shot, {band}] held_out={held_out} acc={metrics['accuracy']:.4f} "
              f"kappa={metrics['kappa']:.4f}", flush=True)

    accs = np.array([r["accuracy"] for r in fold_results])
    print(f"[official zero-shot, {band}] LOSO accuracy: {accs.mean()*100:.2f}% +/- "
          f"{accs.std()*100:.2f}%", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"labram_official_zeroshot_{band}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["held_out_subject", "accuracy", "kappa"])
        writer.writeheader()
        for r in fold_results:
            writer.writerow({"held_out_subject": r["held_out_subject"], "accuracy": r["accuracy"],
                              "kappa": r["kappa"]})
    print(f"Wrote {out_path}", flush=True)
    return fold_results


def run_positive_control(subjects, device):
    """Best configuration from the braindecode sweep: raw scale (no z-score), no alignment, full
    depth (all 12 blocks), CLS-token readout -- see diagnose_labram_positive_control.py."""
    used_channels, dropped_channels = get_labram_channels()
    input_chans = get_input_chans(used_channels)
    model = load_official_model(device, num_classes=0)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    rows = []
    for subject in subjects:
        Xtr, ytr, Xte, yte, _ = load_subject_sessions_labram(subject, zscore=False, channels=used_channels)

        train_feats = extract_cls_at_depth_official(model, Xtr, input_chans, device, depth=None)
        test_feats = extract_cls_at_depth_official(model, Xte, input_chans, device, depth=None)

        clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
        clf.fit(train_feats, ytr)
        pred = clf.predict(test_feats)
        metrics = classification_metrics(yte, pred)
        metrics["subject"] = subject
        rows.append(metrics)
        print(f"[official positive-control] subject={subject} acc={metrics['accuracy']*100:.2f}% "
              f"kappa={metrics['kappa']:.3f}", flush=True)

    accs = np.array([r["accuracy"] for r in rows])
    kappas = np.array([r["kappa"] for r in rows])
    print(f"=== [official positive-control] in-distribution probe: {accs.mean()*100:.2f}% +/- "
          f"{accs.std()*100:.2f}% kappa={kappas.mean():.3f} (chance=25%) ===", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "labram_official_positive_control_perfold.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "accuracy", "kappa"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"subject": r["subject"], "accuracy": r["accuracy"], "kappa": r["kappa"]})
    print(f"Wrote {out_path}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# A2: source-only fine-tuning, official recipe, official model
# ---------------------------------------------------------------------------

def set_trainable_official(model, mode):
    for p in model.parameters():
        p.requires_grad_(mode == "full")
    if mode == "last2":
        for blk in model.blocks[-N_LAST_BLOCKS:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in model.norm.parameters():
            p.requires_grad_(True)
        if model.fc_norm is not None:
            for p in model.fc_norm.parameters():
                p.requires_grad_(True)


def _get_num_layer_for_vit(var_name, num_max_layer):
    """Verbatim port of the official repo's optim_factory.get_num_layer_for_vit -- copied rather
    than imported because that module's top-level imports (Nadam etc.) fail against this
    environment's installed timm version; the logic itself is unmodified."""
    if var_name in ("cls_token", "mask_token", "pos_embed"):
        return 0
    elif var_name.startswith("patch_embed"):
        return 0
    elif var_name.startswith("rel_pos_bias"):
        return num_max_layer - 1
    elif var_name.startswith("blocks"):
        layer_id = int(var_name.split('.')[1])
        return layer_id + 1
    else:
        return num_max_layer - 1


class _LayerDecayValueAssigner:
    """Verbatim port of optim_factory.LayerDecayValueAssigner (see _get_num_layer_for_vit note)."""

    def __init__(self, values):
        self.values = values

    def get_scale(self, layer_id):
        return self.values[layer_id]

    def get_layer_id(self, var_name):
        return _get_num_layer_for_vit(var_name, len(self.values))


def _get_parameter_groups(model, weight_decay, get_num_layer, get_layer_scale):
    """Verbatim port of optim_factory.get_parameter_groups (see _get_num_layer_for_vit note)."""
    parameter_group_names = {}
    parameter_group_vars = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias"):
            group_name = "no_decay"
            this_weight_decay = 0.
        else:
            group_name = "decay"
            this_weight_decay = weight_decay
        layer_id = get_num_layer(name)
        group_name = "layer_%d_%s" % (layer_id, group_name)
        if group_name not in parameter_group_names:
            scale = get_layer_scale(layer_id)
            parameter_group_names[group_name] = {"weight_decay": this_weight_decay, "params": [], "lr_scale": scale}
            parameter_group_vars[group_name] = {"weight_decay": this_weight_decay, "params": [], "lr_scale": scale}
        parameter_group_vars[group_name]["params"].append(param)
        parameter_group_names[group_name]["params"].append(name)
    return list(parameter_group_vars.values())


def build_param_groups_official(model, head):
    num_layers = len(model.blocks)
    values = [LAYER_DECAY ** (num_layers + 1 - i) for i in range(num_layers + 2)]
    assigner = _LayerDecayValueAssigner(values)
    groups = _get_parameter_groups(model, weight_decay=WEIGHT_DECAY,
                                    get_num_layer=assigner.get_layer_id, get_layer_scale=assigner.get_scale)
    groups.append({"params": [p for n, p in head.named_parameters() if p.ndim > 1],
                    "lr_scale": 1.0, "weight_decay": WEIGHT_DECAY})
    groups.append({"params": [p for n, p in head.named_parameters() if p.ndim <= 1],
                    "lr_scale": 1.0, "weight_decay": 0.0})
    return [g for g in groups if g["params"]]


def lr_at_epoch(epoch):
    if epoch < WARMUP_EPOCHS:
        return WARMUP_LR + (BASE_LR - WARMUP_LR) * (epoch / max(1, WARMUP_EPOCHS))
    progress = (epoch - WARMUP_EPOCHS) / max(1, MAX_EPOCHS - WARMUP_EPOCHS)
    return MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1 + math.cos(math.pi * progress))


def train_one_fold_official(mode, Xtr, ytr, Xval, yval, Xtest, ytest, input_chans, n_classes, device, seed):
    torch.manual_seed(seed)
    model = load_official_model(device, num_classes=0)
    set_trainable_official(model, mode)

    with torch.no_grad():
        sample_feat = forward_cls_official(model, torch.from_numpy(Xtr[:1]).float().to(device),
                                            input_chans, device)
    head = torch.nn.Linear(sample_feat.shape[1], n_classes).to(device)
    torch.nn.init.trunc_normal_(head.weight, std=0.02)
    torch.nn.init.zeros_(head.bias)

    param_groups = build_param_groups_official(model, head)
    optimizer = torch.optim.AdamW(param_groups, lr=BASE_LR, weight_decay=WEIGHT_DECAY)

    Xtr_t = torch.from_numpy(Xtr).float()
    ytr_t = torch.from_numpy(ytr).long()
    Xval_t = torch.from_numpy(Xval).float().to(device)
    Xtest_t = torch.from_numpy(Xtest).float().to(device)
    n = len(Xtr_t)

    best_val_acc, best_state, bad_epochs = -1.0, None, 0
    final_epoch = 0
    for epoch in range(MAX_EPOCHS):
        lr = lr_at_epoch(epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_scale"]

        model.train()
        head.train()
        perm = torch.randperm(n)
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            xb = Xtr_t[idx].to(device)
            yb = ytr_t[idx].to(device)
            optimizer.zero_grad()
            feat = forward_cls_official(model, xb, input_chans, device)
            loss = F.cross_entropy(head(feat), yb, label_smoothing=LABEL_SMOOTHING)
            loss.backward()
            optimizer.step()

        model.eval()
        head.eval()
        with torch.no_grad():
            val_feat = forward_cls_official(model, Xval_t, input_chans, device)
            val_pred = head(val_feat).argmax(dim=1).cpu().numpy()
        val_acc = (val_pred == yval).mean()
        final_epoch = epoch + 1
        print(f"    epoch={final_epoch} lr={lr:.2e} val_acc={val_acc:.4f} "
              f"best={max(best_val_acc, val_acc):.4f}", flush=True)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = ({k: v.detach().clone() for k, v in model.state_dict().items()},
                           {k: v.detach().clone() for k, v in head.state_dict().items()})
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    model.load_state_dict(best_state[0])
    head.load_state_dict(best_state[1])
    model.eval()
    head.eval()
    with torch.no_grad():
        test_feat = forward_cls_official(model, Xtest_t, input_chans, device)
        test_pred = head(test_feat).argmax(dim=1).cpu().numpy()
    metrics = classification_metrics(ytest, test_pred)
    return metrics, final_epoch, best_val_acc


def run_finetune(mode, subjects=None, device=None, seeds=None):
    config.set_seed(config.SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    subjects = subjects or config.EVAL_SUBJECTS
    seeds = seeds or SEEDS

    used_channels, dropped_channels = get_labram_channels()
    input_chans = get_input_chans(used_channels)
    per_subject, label_encoder = load_bnci_200hz(subjects, channels=used_channels)
    n_classes = len(label_encoder.classes_)
    print(f"[official fine-tune] mode={mode} n_chans={len(used_channels)} (dropped {dropped_channels}), "
          f"n_classes={n_classes}, seeds={seeds}", flush=True)

    seed_tag = "-".join(str(s) for s in seeds)
    out_path = os.path.join(RESULTS_DIR, f"labram_official_finetune_{mode}_seeds{seed_tag}.csv")
    done = set()
    fold_results = []
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["held_out_subject"]), int(row["seed"])))
                fold_results.append(row)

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
            fold_results.append(row)
            writer.writerow(row)
            f_out.flush()
            print(f"[official-finetune-{mode}] held_out={held_out} seed={seed} "
                  f"acc={metrics['accuracy']:.4f} kappa={metrics['kappa']:.4f} "
                  f"epochs={n_epochs} val_acc={best_val_acc:.4f}", flush=True)

    f_out.close()
    return out_path


def analyze():
    """Official vs braindecode paired comparisons, kappa vs 0, and vs EEGNetv4+EA, all
    under one Holm family. Reuses paper.stats_analysis's shared paired-test/bootstrap machinery."""
    import json
    from scipy.stats import wilcoxon
    from paper.stats_analysis import holm_bonferroni, paired_comparison_from_dicts, save_results

    def load(fname, key="held_out_subject", col="accuracy"):
        return {int(r[key]): float(r[col]) for r in csv.DictReader(open(os.path.join(RESULTS_DIR, fname)))}

    def load_kappa(fname, key="held_out_subject"):
        return load(fname, key=key, col="kappa")

    def seed_avg(mode, col):
        per_seed = [load(f"labram_official_finetune_{mode}_seeds{seed}.csv", col=col) for seed in SEEDS]
        subjects = sorted(set.intersection(*(set(d) for d in per_seed)))
        return {s: float(np.mean([d[s] for d in per_seed])) for s in subjects}

    official_zs_narrow = load("labram_official_zeroshot_narrowband.csv")
    official_zs_narrow_kappa = load_kappa("labram_official_zeroshot_narrowband.csv")
    official_zs_wide = load("labram_official_zeroshot_wideband.csv")
    official_zs_wide_kappa = load_kappa("labram_official_zeroshot_wideband.csv")
    official_pc = load("labram_official_positive_control_perfold.csv", key="subject")
    official_pc_kappa = load_kappa("labram_official_positive_control_perfold.csv", key="subject")
    official_ft_full = seed_avg("full", "accuracy")
    official_ft_full_kappa = seed_avg("full", "kappa")
    official_ft_last2 = seed_avg("last2", "accuracy")
    official_ft_last2_kappa = seed_avg("last2", "kappa")

    bd_zs_narrow = load("zero_shot_labram.csv")
    bd_zs_wide = load("a2_labram_wideband_zeroshot.csv")
    bd_pc_rows = list(csv.DictReader(open(os.path.join(RESULTS_DIR, "a1_labram_qknorm_fix_perfold.csv"))))
    bd_pc = {int(r["subject"]): float(r["fixed_accuracy"]) for r in bd_pc_rows}

    def seed_avg_bd(mode, col):
        per_seed = [load(f"a3_labram_finetune_v2_{mode}_seeds{seed}.csv", col=col) for seed in SEEDS]
        subjects = sorted(set.intersection(*(set(d) for d in per_seed)))
        return {s: float(np.mean([d[s] for d in per_seed])) for s in subjects}

    bd_ft_full = seed_avg_bd("full", "accuracy")
    bd_ft_last2 = seed_avg_bd("last2", "accuracy")

    eegnet_per_seed = [load(f"e1_dlloso_eegnetv4_ea_default_seed{seed}_bci2a.csv") for seed in SEEDS]
    eegnet_subjects = sorted(set.intersection(*(set(d) for d in eegnet_per_seed)))
    eegnet = {s: float(np.mean([d[s] for d in eegnet_per_seed])) for s in eegnet_subjects}

    comparisons = [
        paired_comparison_from_dicts("official vs braindecode: zero-shot narrowband", bd_zs_narrow, official_zs_narrow),
        paired_comparison_from_dicts("official vs braindecode: zero-shot wideband", bd_zs_wide, official_zs_wide),
        paired_comparison_from_dicts("official vs braindecode: positive control", bd_pc, official_pc),
        paired_comparison_from_dicts("official vs braindecode: fine-tune full-backbone", bd_ft_full, official_ft_full),
        paired_comparison_from_dicts("official vs braindecode: fine-tune last-2-blocks", bd_ft_last2, official_ft_last2),
        paired_comparison_from_dicts("official zero-shot narrowband vs EEGNetv4+EA", eegnet, official_zs_narrow),
        paired_comparison_from_dicts("official zero-shot wideband vs EEGNetv4+EA", eegnet, official_zs_wide),
        paired_comparison_from_dicts("official positive control vs EEGNetv4+EA", eegnet, official_pc),
        paired_comparison_from_dicts("official fine-tune full-backbone vs EEGNetv4+EA", eegnet, official_ft_full),
        paired_comparison_from_dicts("official fine-tune last-2-blocks vs EEGNetv4+EA", eegnet, official_ft_last2),
    ]

    bd_zs_narrow_kappa = load_kappa("zero_shot_labram.csv")
    bd_zs_wide_kappa = load_kappa("a2_labram_wideband_zeroshot.csv")
    bd_pc_kappa = load_kappa("a1_labram_positive_control_best_perfold.csv", key="subject")

    chance_results = []
    bd_chance_results = []
    for name, kappa_dict, bucket in [
        ("official zero-shot narrowband", official_zs_narrow_kappa, chance_results),
        ("official zero-shot wideband", official_zs_wide_kappa, chance_results),
        ("official positive control", official_pc_kappa, chance_results),
        ("official fine-tune full-backbone", official_ft_full_kappa, chance_results),
        ("official fine-tune last-2-blocks", official_ft_last2_kappa, chance_results),
        ("braindecode zero-shot narrowband", bd_zs_narrow_kappa, bd_chance_results),
        ("braindecode zero-shot wideband", bd_zs_wide_kappa, bd_chance_results),
        ("braindecode positive control", bd_pc_kappa, bd_chance_results),
    ]:
        kappas = np.array(list(kappa_dict.values()))
        _, p = wilcoxon(kappas, alternative="two-sided", zero_method="wilcox")
        print(f"[{name} vs chance] kappa mean={kappas.mean():.3f} n={len(kappas)} wilcoxon_p={p:.4f}", flush=True)
        bucket.append({
            "comparison": f"{name} kappa vs chance (kappa=0)", "n_subjects": len(kappas),
            "mean_diff_pp": float("nan"), "ci_lo_pp": float("nan"), "ci_hi_pp": float("nan"),
            "bootstrap_se_pp": float("nan"), "wilcoxon_p": p, "rank_biserial": float("nan"),
            "n_improved": int((kappas > 0).sum()), "n_worse": int((kappas < 0).sum()),
        })

    # Four separate Holm families (NOT one pooled family): "official vs braindecode" (same metric,
    # different implementation), "official vs EEGNetv4+EA" (same metric, different method),
    # "official kappa vs chance", and "braindecode kappa vs chance" (the last two are the same
    # test type but applied to each implementation's own 3 non-fine-tuned variants, so they are
    # kept as separate families rather than compared against each other's correction threshold) --
    # each is a distinct question tested across the same handful of official-model variants;
    # pooling everything into one family would let an unrelated family's comparisons inflate
    # everyone's correction threshold, which is not standard practice and is not done elsewhere in
    # this project (e.g. the function above groups only directly related tests into each family).
    impl_family = holm_bonferroni(comparisons[:5])
    eegnet_family = holm_bonferroni(comparisons[5:])
    chance_family = holm_bonferroni(chance_results)
    bd_chance_family = holm_bonferroni(bd_chance_results)
    for fam, fname in [(impl_family, "labram_official_vs_braindecode_stats.csv"),
                       (eegnet_family, "labram_official_vs_eegnetv4_stats.csv"),
                       (chance_family, "labram_official_vs_chance_stats.csv"),
                       (bd_chance_family, "labram_braindecode_vs_chance_stats.csv")]:
        save_results(fam, fname)

    print("\n=== Official-implementation summary (seed-avg over 42/0/123 for fine-tune) ===")
    for name, acc_d, kap_d in [
        ("zero-shot narrowband", official_zs_narrow, official_zs_narrow_kappa),
        ("zero-shot wideband", official_zs_wide, official_zs_wide_kappa),
        ("positive control", official_pc, official_pc_kappa),
        ("fine-tune full-backbone", official_ft_full, official_ft_full_kappa),
        ("fine-tune last-2-blocks", official_ft_last2, official_ft_last2_kappa),
    ]:
        accs = np.array(list(acc_d.values()))
        kaps = np.array(list(kap_d.values()))
        print(f"  {name}: acc={accs.mean()*100:.2f}%+/-{accs.std()*100:.2f}% "
              f"kappa={kaps.mean():.3f}+/-{kaps.std():.3f} (n={len(accs)})")

    for label, fam in [("official vs braindecode (5-comparison family)", impl_family),
                       ("official vs EEGNetv4+EA (5-comparison family)", eegnet_family),
                       ("official kappa vs chance (5-comparison family)", chance_family),
                       ("braindecode kappa vs chance, non-fine-tuned variants (3-comparison family)", bd_chance_family)]:
        print(f"\n=== Holm family: {label} ===")
        for r in fam:
            print(f"  {r['comparison']}: p={r['wilcoxon_p']:.4f} holm_significant={r['holm_significant']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["zeroshot", "positive_control", "finetune", "analyze"], required=True)
    parser.add_argument("--band", choices=["narrowband", "wideband", "both"], default="both")
    parser.add_argument("--mode", choices=["full", "last2"], default="full")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if args.task == "zeroshot":
        bands = ["narrowband", "wideband"] if args.band == "both" else [args.band]
        for b in bands:
            run_zero_shot(config.EVAL_SUBJECTS, dev, b)
    elif args.task == "positive_control":
        run_positive_control(config.EVAL_SUBJECTS, dev)
    elif args.task == "finetune":
        run_finetune(args.mode, seeds=args.seeds, device=dev)
    elif args.task == "analyze":
        analyze()
