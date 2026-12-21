#!/usr/bin/env python3
"""
QCS-FL experiment runner (Option B, revision for the IEEE Access submission).

Data protocol (no test leakage)
-------------------------------
  MedMNIST official TRAIN split -> Dirichlet-partitioned client training only
  MedMNIST official VAL split   -> QCS-FL candidate-utility estimation and
                                   best-checkpoint selection (all methods)
  MedMNIST official TEST split  -> reporting only; never feeds back

Methods
-------
  fedavg   : sample-size-weighted averaging of all candidate updates
  fedprox  : FedAvg + proximal term (mu/2)||w - w_t||^2 in local training
  fednova  : normalized averaging with tau_i = number of LOCAL STEPS
             (E * ceil(n_i / B)); differs from FedAvg when shard sizes differ
  scaffold : control-variate correction (c - c_i) added to local gradients.
             Client control variates are the MEAN RAW STOCHASTIC GRADIENT seen
             during local training; for plain SGD this equals SCAFFOLD option II
             ((x - y_i)/(K*lr)), and unlike option II it stays correctly scaled
             under AdamW (option II diverges with adaptive optimizers).
  qcs_fl   : proposed method (see QCS-FL section below)
  fedavg_ft: FedAvg + server-side fine-tuning each round on a labeled server
             split. The official validation split is divided in half (seeded):
             one half for fine-tuning, the other for checkpoint selection, so
             the model is never selected on data it was trained on.

  fltrust  : FLTrust (Cao et al., NDSS 2021). The server trains the global model
             on a small root dataset (--root_size images drawn from the
             validation split, seeded) for the mean number of local steps of
             the clients; trust TS_i = ReLU(cos(g_i, g_0)); client updates are
             rescaled to ||g_0|| and averaged with weights TS_i / sum TS.
  trimmed_mean: coordinate-wise trimmed mean (Yin et al., ICML 2018): per
             parameter, drop the floor(beta*n) largest and smallest client
             values (--trim_beta, default 0.2) and average the rest.

Server-data sensitivity (--utility_val_fraction f)
--------------------------------------------------
  QCS-FL candidate utility is computed on a random fraction f of the
  validation split (seeded); checkpoint selection still uses the full split.

QCS-FL ablations (--ablation)
-----------------------------
  full            : complete method
  no_utility      : omega_U = 0 (remaining QCI weights renormalized)
  no_reliability  : omega_R = 0 (remaining QCI weights renormalized)
  no_diversity    : omega_D = 0 (remaining QCI weights renormalized)
  no_smoothing    : reward state = normalized QCI (no clip, no EMA)
  no_fairness     : lambda_f = 0 (no participation compensation)
  no_exploration  : xi = 0 (pure softmax sampling)
  topk            : deterministic Top-K on adjusted score (no sampling)
  size_agg        : gamma_a = 0 (selected updates weighted by n_i only)
  random_select   : CONTROL - K candidates chosen uniformly at random,
                    sample-size weights; tests whether quality matters beyond
                    simply dropping one update per round

Example
-------
  python qcs_fl_experiments.py --dataset pathmnist --method qcs_fl --seed 0 \
      --output_dir /content/drive/MyDrive/QCS_FL_OptionB

Low-quality-client scenario (--noisy_clients k --label_noise p)
---------------------------------------------------------------
  k clients (chosen at random per seed, logged) have a fraction p of their
  TRAINING labels replaced by a uniformly drawn different class (symmetric
  noise). Validation and test labels are never corrupted.

Dataset presets (applied unless overridden explicitly)
------------------------------------------------------
  pathmnist   : dirichlet_beta 0.5, local_epochs 1, label_smoothing 0.0
  bloodmnist  : dirichlet_beta 1.0, local_epochs 3, label_smoothing 0.1
  organamnist : dirichlet_beta 1.0, local_epochs 3, label_smoothing 0.1
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

try:
    import medmnist
    from medmnist import INFO
except Exception:  # pragma: no cover
    medmnist = None
    INFO = {}

try:
    from torchvision import transforms
except Exception:  # pragma: no cover
    transforms = None

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x


METHODS = ["fedavg", "fedprox", "fednova", "scaffold", "qcs_fl", "fedavg_ft", "fltrust", "trimmed_mean", "zeno"]
ABLATIONS = ["full", "no_utility", "no_reliability", "no_diversity",
             "no_smoothing", "no_fairness", "no_exploration", "topk",
             "size_agg", "random_select"]
DATASET_PRESETS = {
    "pathmnist": {"dirichlet_beta": 0.5, "local_epochs": 1, "label_smoothing": 0.0},
    "bloodmnist": {"dirichlet_beta": 1.0, "local_epochs": 3, "label_smoothing": 0.1},
    "organamnist": {"dirichlet_beta": 1.0, "local_epochs": 3, "label_smoothing": 0.1},
}


# ---------------------------------------------------------------------
# Reproducibility and timing
# ---------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Timer:
    """Wall-clock timer that synchronizes CUDA so GPU work is counted."""

    def __init__(self, device):
        self.cuda = device.type == "cuda"

    def now(self):
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()


# ---------------------------------------------------------------------
# Model: ResNet18 with GroupNorm (CIFAR-style stem for 32x32 inputs)
# ---------------------------------------------------------------------

def gn(channels: int) -> nn.GroupNorm:
    groups = max(1, channels // 16)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class BasicBlockGN(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.gn1 = gn(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.gn2 = gn(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False), gn(planes))

    def forward(self, x):
        out = F.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18GN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False)
        self.gn1 = gn(64)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, blocks, stride):
        layers = []
        for s in [stride] + [1] * (blocks - 1):
            layers.append(BasicBlockGN(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.gn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))


def build_model(in_channels, num_classes, device):
    return ResNet18GN(in_channels, num_classes).to(device)


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------

class TensorDatasetWithTransform(Dataset):
    def __init__(self, x, y, transform=None):
        self.x = x.float()
        self.y = y.long().view(-1)
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.x[idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.y[idx]


def pad_to_32(x):
    if tuple(x.shape[-2:]) == (28, 28):
        return F.pad(x, (2, 2, 2, 2))
    return x


def medmnist_to_tensor(ds):
    x = torch.tensor(ds.imgs)
    y = torch.tensor(ds.labels).view(-1)
    if x.ndim == 3:
        x = x.unsqueeze(-1)
    x = x.permute(0, 3, 1, 2).float().div(255.0)
    return pad_to_32(x), y


def load_dataset(name, data_root, max_train=0):
    """Official MedMNIST train/val/test splits (28x28, padded to 32x32)."""
    if medmnist is None:
        raise ImportError("Install MedMNIST first: pip install medmnist")
    if name not in DATASET_PRESETS:
        raise ValueError(f"Unsupported dataset: {name}")
    info = INFO[name]
    DataClass = getattr(medmnist, info["python_class"])
    root = os.path.abspath(data_root)
    os.makedirs(root, exist_ok=True)
    splits = {s: medmnist_to_tensor(DataClass(split=s, root=root, download=True))
              for s in ["train", "val", "test"]}
    x_train, y_train = splits["train"]
    if max_train and max_train < len(y_train):  # smoke tests only
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(y_train), generator=g)[:max_train]
        x_train, y_train = x_train[idx], y_train[idx]
    mean = x_train.mean(dim=(0, 2, 3), keepdim=True)  # train statistics only
    std = x_train.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    norm = lambda t: (t - mean) / std

    aug = None
    if transforms is not None:
        if name == "pathmnist":
            aug = transforms.Compose([transforms.RandomHorizontalFlip(),
                                      transforms.RandomVerticalFlip(),
                                      transforms.RandomRotation(10)])
        elif name == "bloodmnist":
            aug = transforms.Compose([transforms.RandomHorizontalFlip(),
                                      transforms.RandomVerticalFlip(),
                                      transforms.RandomRotation(15)])
        else:
            aug = transforms.Compose([transforms.RandomRotation(10)])

    xt = norm(x_train)  # one normalized copy shared by both training views
    train_ds = TensorDatasetWithTransform(xt, y_train, aug)
    train_eval_ds = TensorDatasetWithTransform(xt, y_train, None)
    val_ds = TensorDatasetWithTransform(norm(splits["val"][0]), splits["val"][1], None)
    test_ds = TensorDatasetWithTransform(norm(splits["test"][0]), splits["test"][1], None)
    return train_ds, train_eval_ds, val_ds, test_ds, x_train.shape[1], len(info["label"])


def dirichlet_partition(targets, n_clients, beta, min_size=10, seed=0):
    """Label-skew Dirichlet partition with a soft cap of N/n_clients per client."""
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    num_classes = int(targets.max()) + 1
    for _ in range(10000):
        idx_batch = [[] for _ in range(n_clients)]
        for c in range(num_classes):
            idx_c = np.where(targets == c)[0]
            rng.shuffle(idx_c)
            p = rng.dirichlet(np.repeat(beta, n_clients))
            mask = np.array([len(b) < len(targets) / n_clients for b in idx_batch], dtype=float)
            p = p * mask
            p = np.ones(n_clients) / n_clients if p.sum() <= 0 else p / p.sum()
            cuts = (np.cumsum(p)[:-1] * len(idx_c)).astype(int)
            for j, part in enumerate(np.split(idx_c, cuts)):
                idx_batch[j].extend(part.tolist())
        if min(len(b) for b in idx_batch) >= min_size:
            for b in idx_batch:
                rng.shuffle(b)
            return {j: np.asarray(idx_batch[j], dtype=np.int64) for j in range(n_clients)}
    raise RuntimeError("Could not build a Dirichlet partition with min_size.")


def class_entropy(indices, targets, num_classes):
    """D_i = -sum_c p_ic log p_ic (0 log 0 := 0)."""
    counts = np.bincount(np.asarray(targets)[indices], minlength=num_classes).astype(float)
    p = counts / max(1.0, counts.sum())
    nz = p[p > 0]
    return float(-np.sum(nz * np.log(nz)))


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

@torch.no_grad()
def evaluate_full(model, loader, loss_fn, device, num_classes):
    model.eval()
    loss_sum, total = 0.0, 0
    conf = torch.zeros(num_classes * num_classes, dtype=torch.long)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += loss_fn(logits, y).item() * y.size(0)
        total += y.size(0)
        pred = logits.argmax(1)
        conf += torch.bincount((y * num_classes + pred).cpu(),
                               minlength=num_classes * num_classes)
    conf = conf.view(num_classes, num_classes).float()
    tp = conf.diag()
    support = conf.sum(1)
    precision = tp / conf.sum(0).clamp_min(1.0)
    recall = tp / support.clamp_min(1.0)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    valid = support > 0
    return {
        "loss": loss_sum / max(1, total),
        "acc": float(tp.sum() / max(1.0, float(conf.sum()))),
        "macro_f1": float(f1[valid].mean()) if bool(valid.any()) else 0.0,
        "weighted_f1": float((f1 * support).sum() / support.sum().clamp_min(1.0)),
    }


def jain_index(values):
    x = np.asarray(values, dtype=np.float64)
    if len(x) == 0 or np.allclose(x.sum(), 0.0):
        return 0.0
    return float(x.sum() ** 2 / (len(x) * np.sum(x ** 2) + 1e-12))


# ---------------------------------------------------------------------
# Local training
# ---------------------------------------------------------------------

def get_round_lr(args, rnd):
    """Cosine annealing across rounds (rnd = 1..T)."""
    if args.lr_schedule == "cosine":
        progress = min(1.0, max(0.0, (rnd - 1) / max(1, args.rounds - 1)))
        return float(args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress)))
    return float(args.lr)


def train_one_client(model, loader, loss_fn, lr, args, device,
                     prox_ref=None, scaffold_c=None, scaffold_ci=None):
    """Returns (mean training loss, local steps, mean raw gradient or None)."""
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    elif args.optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    params = dict(model.named_parameters())
    if prox_ref is not None:
        prox_ref = {k: v.detach().to(device) for k, v in prox_ref.items() if k in params}
    grad_sum = None
    if scaffold_c is not None:
        corr = {k: (scaffold_c[k] - scaffold_ci[k]).to(device) for k in params}
        grad_sum = {k: torch.zeros_like(p) for k, p in params.items()}
    model.train()
    loss_sum, n, steps = 0.0, 0, 0
    for _ in range(args.local_epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            if prox_ref is not None and args.prox_mu > 0:
                prox = sum(torch.sum((p - prox_ref[k]) ** 2) for k, p in params.items())
                loss = loss + 0.5 * args.prox_mu * prox
            loss.backward()
            if scaffold_c is not None:
                for k, p in params.items():
                    if p.grad is not None:
                        grad_sum[k] += p.grad.detach()   # raw gradient, before correction
                        p.grad.add_(corr[k])
            opt.step()
            loss_sum += loss.item() * y.size(0)
            n += y.size(0)
            steps += 1
    grad_mean = None
    if grad_sum is not None:
        grad_mean = {k: (v / max(1, steps)).cpu() for k, v in grad_sum.items()}
    return loss_sum / max(1, n), steps, grad_mean


def train_steps(model, loader, loss_fn, lr, args, device, n_steps):
    """Train for exactly n_steps optimizer steps, cycling through the loader (FLTrust server)."""
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    elif args.optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    model.train()
    done = 0
    while done < n_steps:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
            done += 1
            if done >= n_steps:
                break
    return done


def delta_dot(a, b):
    return sum(float(torch.sum(a[k].float() * b[k].float())) for k in a if torch.is_floating_point(a[k]))


def delta_norm(a):
    return math.sqrt(max(0.0, delta_dot(a, a)))


def trimmed_mean_delta(deltas, active, beta):
    """Coordinate-wise trimmed mean over the active clients' deltas."""
    n = len(active)
    k = int(math.floor(beta * n))
    if n - 2 * k < 1:
        k = (n - 1) // 2
    out = {}
    for key in deltas[active[0]]:
        if not torch.is_floating_point(deltas[active[0]][key]):
            out[key] = torch.zeros_like(deltas[active[0]][key])
            continue
        stack = torch.stack([deltas[i][key] for i in active], dim=0)
        if k > 0:
            stack, _ = torch.sort(stack, dim=0)
            stack = stack[k:n - k]
        out[key] = stack.mean(dim=0)
    return out


def state_delta(before, after):
    return {k: (after[k].detach() - before[k].detach()) if torch.is_floating_point(before[k])
            else torch.zeros_like(before[k]) for k in before}


def apply_delta(model, deltas, weights):
    with torch.no_grad():
        sd = model.state_dict()
        for k in sd:
            if not torch.is_floating_point(sd[k]):
                continue
            upd = torch.zeros_like(sd[k])
            for w, d in zip(weights, deltas):
                if float(w) != 0.0:
                    upd += float(w) * d[k].to(sd[k].device)
            sd[k].add_(upd)
        model.load_state_dict(sd)


# ---------------------------------------------------------------------
# QCS-FL (numpy only)
# ---------------------------------------------------------------------

def normalize01(values, active, flat_value=1.0):
    """Min-max over active entries; a flat vector maps to flat_value."""
    v = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(v)
    active = np.asarray(active, dtype=int)
    if len(active) == 0:
        return out
    a = v[active]
    if np.allclose(a.max(), a.min()):
        out[active] = flat_value
    else:
        out[active] = (a - a.min()) / (a.max() - a.min() + 1e-12)
    return out


def inverse_loss_share(losses, active):
    """Lhat_i = (L_i + eps)^-1 / sum_j (L_j + eps)^-1 over the candidate pool."""
    losses = np.asarray(losses, dtype=np.float64)
    out = np.zeros_like(losses)
    active = np.asarray(active, dtype=int)
    if len(active):
        inv = 1.0 / (losses[active] + 1e-12)
        out[active] = inv / (inv.sum() + 1e-12)
    return out


def qci_weights(args):
    """(omega_U, omega_R, omega_D) after ablation, renormalized to sum 1."""
    w = np.array([args.omega_u, args.omega_r, args.omega_d], dtype=np.float64)
    drop = {"no_utility": 0, "no_reliability": 1, "no_diversity": 2}.get(args.ablation)
    if drop is not None:
        w[drop] = 0.0
    return w / w.sum()


def qcs_round(state, marginal_gains, candidate_losses, diversity, sizes, active, args, rng):
    """One QCS-FL server round. Returns (weights, selected, log dict); updates state in place.

    state: dict with 'reliability', 'reward', 'counts' (numpy arrays of length N).
    """
    n = len(sizes)
    active = np.asarray(active, dtype=int)
    k = min(len(active), max(args.min_selected_clients, int(math.ceil(args.selection_fraction * len(active)))))

    # Phase II: predictive utility, reliability, QCI
    ghat = normalize01(marginal_gains, active)
    lhat = inverse_loss_share(candidate_losses, active)
    utility = np.zeros(n)
    utility[active] = args.lambda_g * ghat[active] + (1 - args.lambda_g) * lhat[active]
    rel = state["reliability"]
    rel[active] = args.beta_R * rel[active] + (1 - args.beta_R) * utility[active]
    wu, wr, wd = qci_weights(args)
    uhat = normalize01(utility, active)
    rhat = normalize01(rel, active)
    dhat = normalize01(diversity, active)
    qci = np.zeros(n)
    qci[active] = wu * uhat[active] + wr * rhat[active] + wd * dhat[active]

    # Phase III: bounded, smoothed reward state
    qnorm = normalize01(qci, active)
    prev = state["reward"].copy()
    new = prev.copy()
    if args.ablation == "no_smoothing" or args.smoothing == "off":
        new[active] = qnorm[active]
    else:
        for i in active:
            clipped = np.clip(qnorm[i], prev[i] - args.reward_clip, prev[i] + args.reward_clip)
            new[i] = args.reward_momentum * prev[i] + (1 - args.reward_momentum) * clipped
    new = np.clip(new, 1e-8, None)
    new /= new.max() + 1e-12
    state["reward"] = new

    # Phase IV: participation-aware admission
    lam_f = 0.0 if args.ablation == "no_fairness" else args.qcs_fairness_boost
    xi = 0.0 if args.ablation == "no_exploration" else args.qcs_exploration
    counts = state["counts"].astype(np.float64)
    rho = counts[active] / counts.max() if counts.max() > 0 else np.zeros(len(active))
    comp = np.zeros(n)
    comp[active] = 1.0 / (1.0 + rho)
    adjusted = new.copy()
    adjusted[active] = np.clip(new[active] + lam_f * comp[active], 0.0, 1.0)
    probs = np.zeros(n)
    if args.ablation == "random_select":
        selected = np.sort(rng.choice(active, size=k, replace=False))
        probs[active] = k / len(active)
    elif args.ablation == "topk" or args.selection_mode == "topk":
        selected = np.sort(active[np.argsort(adjusted[active])[::-1][:k]])
        probs[selected] = 1.0
    elif args.selection_mode == "adaptive":
        # Adaptive admission: exclude a candidate only if its (optionally smoothed) raw validation
        # gain is more than adapt_delta below the median candidate; at most floor((|P|-1)/2)
        # exclusions and at least K_min admissions. With no exclusion this is FedAvg (gamma_a=0).
        g = np.asarray(marginal_gains, dtype=np.float64)
        ema = state.setdefault("gain_ema", np.zeros(n))
        seen = state.setdefault("gain_seen", np.zeros(n, dtype=bool))
        for i in active:
            ema[i] = g[i] if not seen[i] else args.adapt_beta * ema[i] + (1 - args.adapt_beta) * g[i]
            seen[i] = True
        med = float(np.median(ema[active]))
        cand = [int(i) for i in active if ema[i] < med - args.adapt_delta]
        max_ex = max(0, min((len(active) - 1) // 2, len(active) - args.min_selected_clients))
        cand = sorted(cand, key=lambda i: ema[i])[:max_ex]
        selected = np.array(sorted(set(int(i) for i in active) - set(cand)), dtype=int)
        probs[selected] = 1.0
    else:
        logits = adjusted[active] / max(1e-6, args.selection_temperature)
        pq = np.exp(logits - logits.max())
        pq /= pq.sum()
        p = (1 - xi) * pq + xi / len(active)
        p /= p.sum()
        probs[active] = p
        selected = np.sort(rng.choice(active, size=k, replace=False, p=p))

    # Phase V: aggregation weights (use the unadjusted reward state)
    gamma = 0.0 if args.ablation in ("size_agg", "random_select") else args.gamma_a
    raw = np.asarray(sizes, dtype=np.float64)[selected] * np.power(np.clip(new[selected], 1e-8, None), gamma)
    weights = np.zeros(n)
    weights[selected] = raw / raw.sum()
    state["counts"][selected] += 1

    log = {"gain": np.asarray(marginal_gains, float), "cand_loss": np.asarray(candidate_losses, float),
           "gain_hat": ghat, "loss_share": lhat, "utility": utility, "reliability": rel.copy(),
           "qci": qci, "qci_norm": qnorm, "reward": new.copy(), "adjusted": adjusted,
           "prob": probs, "weight": weights,
           "adapt_score": state["gain_ema"].copy() if "gain_ema" in state else np.zeros(n)}
    return weights, selected, log


def fednova_weights(sizes, steps, active):
    """Effective weights on raw deltas: p_i * tau_eff / tau_i (tau_i = local steps)."""
    sizes = np.asarray(sizes, dtype=np.float64)
    steps = np.asarray(steps, dtype=np.float64)
    active = np.asarray(active, dtype=int)
    p = np.zeros_like(sizes)
    p[active] = sizes[active] / sizes[active].sum()
    tau_eff = float(np.sum(p[active] * steps[active]))
    w = np.zeros_like(sizes)
    w[active] = p[active] * tau_eff / np.maximum(steps[active], 1.0)
    return w, tau_eff


# ---------------------------------------------------------------------
# Post-hoc diagnostics (never used for training)
# ---------------------------------------------------------------------

def gradient_alignment(deltas, weights, active):
    """Cosine similarity of each candidate update with the aggregate update."""
    keys = [k for k in deltas[0] if torch.is_floating_point(deltas[0][k])]
    ref = {k: sum(float(w) * deltas[i][k].float().cpu() for i, w in enumerate(weights) if w != 0)
           for k in keys}
    ref_norm = math.sqrt(sum(float(torch.sum(v * v)) for v in ref.values() if torch.is_tensor(v)))
    out = np.zeros(len(deltas))
    if ref_norm <= 1e-12:
        return out
    for i in active:
        dot, nsq = 0.0, 0.0
        for k in keys:
            v = deltas[i][k].float().cpu()
            if torch.is_tensor(ref[k]):
                dot += float(torch.sum(v * ref[k]))
            nsq += float(torch.sum(v * v))
        out[i] = 0.0 if nsq <= 1e-24 else dot / (math.sqrt(nsq) * ref_norm + 1e-12)
    return out


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")

    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            r[order[i:j + 1]] = 0.5 * (i + j) + 1
            i = j + 1
        return r

    rx, ry = rank(x), rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    d = math.sqrt(float(np.sum(rx ** 2) * np.sum(ry ** 2)))
    return float("nan") if d <= 1e-12 else float(np.sum(rx * ry) / d)


def topk_overlap(a, b, k):
    k = min(k, len(a))
    if k <= 0:
        return float("nan")
    sa = set(np.argsort(np.asarray(a))[::-1][:k].tolist())
    sb = set(np.argsort(np.asarray(b))[::-1][:k].tolist())
    return len(sa & sb) / k


# ---------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------

def shifted_subset(labels, num_classes, size, alpha, seed):
    """Class-skewed server set: class proportions ~ Dir(alpha), sampled without replacement."""
    r = np.random.default_rng(seed)
    p = r.dirichlet(alpha * np.ones(num_classes))
    want = r.multinomial(size, p)
    pools = [np.where(labels == c)[0] for c in range(num_classes)]
    idx = []
    for c in range(num_classes):
        k = min(int(want[c]), len(pools[c]))
        if k:
            idx += r.choice(pools[c], k, replace=False).tolist()
    short = size - len(idx)
    if short > 0:   # tiny classes: top up from the remaining images, following the same proportions
        rest = np.setdiff1d(np.arange(len(labels)), np.asarray(idx, dtype=int))
        w = p[labels[rest]]
        idx += r.choice(rest, short, replace=False, p=w / w.sum()).tolist()
    return np.asarray(idx, dtype=int)


def admission_budget(n_active, args):
    return int(min(n_active, max(args.min_selected_clients, math.ceil(args.selection_fraction * n_active))))


def run_tag(args):
    if getattr(args, "tag", ""):
        return args.tag
    if args.method == "qcs_fl" and args.ablation != "full":
        return f"qcs_fl__{args.ablation}"
    return args.method


def run(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    timer = Timer(device)
    outdir = Path(args.output_dir) / args.dataset / run_tag(args) / f"seed_{args.seed}"
    if (outdir / "summary.json").exists() and not args.overwrite:
        print(f"[skip] {outdir} already complete (use --overwrite to rerun)")
        return
    outdir.mkdir(parents=True, exist_ok=True)

    train_ds, train_eval_ds, val_ds, test_ds, in_ch, num_classes = load_dataset(
        args.dataset, args.data_root, args.max_train)
    targets = train_ds.y.cpu().numpy()
    parts = dirichlet_partition(targets, args.n_clients, args.dirichlet_beta,
                                min_size=args.min_client_size, seed=args.seed)
    noisy_clients, noise_flips = [], {}
    if args.noisy_clients > 0 and args.label_noise > 0:
        nrng = np.random.default_rng(10_000 + args.seed)
        noisy_clients = sorted(nrng.choice(args.n_clients, size=args.noisy_clients, replace=False).tolist())
        train_ds.y = train_ds.y.clone()          # clean labels stay in train_eval_ds
        for c in noisy_clients:
            idx = parts[c]
            flip = idx[nrng.random(len(idx)) < args.label_noise]
            old = train_ds.y[flip].numpy()
            new = (old + nrng.integers(1, num_classes, size=len(flip))) % num_classes
            train_ds.y[flip] = torch.as_tensor(new, dtype=train_ds.y.dtype)
            noise_flips[int(c)] = int(len(flip))
        targets = train_ds.y.cpu().numpy()       # clients only know their (noisy) labels
    sizes = np.array([len(parts[i]) for i in range(args.n_clients)], dtype=np.int64)
    diversity = np.array([class_entropy(parts[i], targets, num_classes) for i in range(args.n_clients)])
    class_counts = [np.bincount(targets[parts[i]], minlength=num_classes).tolist()
                    for i in range(args.n_clients)]
    with open(outdir / "partition.json", "w") as f:
        json.dump({"sizes": sizes.tolist(), "entropy": diversity.tolist(),
                   "class_counts": class_counts, "noisy_clients": noisy_clients,
                   "flipped_labels": noise_flips}, f, indent=1)

    g = torch.Generator().manual_seed(args.seed)
    train_loaders = [DataLoader(Subset(train_ds, parts[i]), batch_size=args.batch_size, shuffle=True,
                                num_workers=args.num_workers, generator=g)
                     for i in range(args.n_clients)]
    vrng = np.random.default_rng(20_000 + args.seed)
    ft_loader = None
    if args.method == "fedavg_ft":
        perm = vrng.permutation(len(val_ds))
        n_ft = int(round(args.server_ft_fraction * len(val_ds)))
        ft_idx, sel_idx = perm[:n_ft], perm[n_ft:]
        ft_loader = DataLoader(Subset(val_ds, ft_idx.tolist()), batch_size=args.batch_size, shuffle=True,
                               generator=torch.Generator().manual_seed(args.seed))
        val_loader = DataLoader(Subset(val_ds, sel_idx.tolist()), batch_size=args.eval_batch_size, shuffle=False)
    else:
        val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False)
    # ---- server data used for scoring/trust (checkpoint selection always uses val_loader)
    val_labels = val_ds.y.cpu().numpy().reshape(-1)
    server_idx = None
    if args.server_set == "random":      # same first vrng draw as the FLTrust root set -> identical images
        server_idx = vrng.choice(len(val_ds), size=min(args.server_size, len(val_ds)), replace=False)
    elif args.server_set == "shifted":   # identical skewed set for every method with the same seed
        server_idx = shifted_subset(val_labels, num_classes, min(args.server_size, len(val_ds)),
                                    args.server_shift_alpha, 30_000 + args.seed)
    root_loader = None
    if args.method in ("fltrust", "zeno"):
        root_idx = server_idx if server_idx is not None else \
            vrng.choice(len(val_ds), size=min(args.root_size, len(val_ds)), replace=False)
        server_idx = root_idx
        if args.method == "fltrust":
            root_loader = DataLoader(Subset(val_ds, root_idx.tolist()), batch_size=args.batch_size, shuffle=True,
                                     generator=torch.Generator().manual_seed(args.seed + 7))
        else:
            root_loader = DataLoader(Subset(val_ds, root_idx.tolist()), batch_size=args.eval_batch_size,
                                     shuffle=False)
    util_loader, util_size = val_loader, len(val_ds)
    if args.method == "qcs_fl" and server_idx is not None:
        util_size = len(server_idx)
        util_loader = DataLoader(Subset(val_ds, server_idx.tolist()), batch_size=args.eval_batch_size, shuffle=False)
    elif args.method == "qcs_fl" and args.utility_val_fraction < 1.0:
        util_size = max(1, int(round(args.utility_val_fraction * len(val_ds))))
        util_idx = vrng.choice(len(val_ds), size=util_size, replace=False)
        util_loader = DataLoader(Subset(val_ds, util_idx.tolist()), batch_size=args.eval_batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    server = build_model(in_ch, num_classes, device)
    rng = np.random.default_rng(args.seed)

    qstate = {"reliability": np.full(args.n_clients, args.R0),
              "reward": np.ones(args.n_clients),
              "counts": np.zeros(args.n_clients, dtype=np.int64)}
    param_names = [k for k, _ in server.named_parameters()]
    if args.method == "scaffold":
        zeros = {k: torch.zeros_like(p, device="cpu") for k, p in server.named_parameters()}
        c_global = copy.deepcopy(zeros)
        c_local = [copy.deepcopy(zeros) for _ in range(args.n_clients)]

    round_fields = ["round", "lr", "val_loss", "val_acc", "val_macro_f1", "val_weighted_f1",
                    "test_loss", "test_acc", "test_macro_f1", "test_weighted_f1",
                    "selected", "selection_jain", "reward_variance", "mean_gac_active",
                    "mean_gac_selected", "spearman_reward_gac", "spearman_qci_gac",
                    "top3_reward_gac", "t_local", "t_candidate_eval", "t_aggregate",
                    "t_eval", "t_round"]
    client_fields = ["round", "client", "active", "selected", "shard_size", "entropy",
                     "local_steps", "local_loss", "gain", "cand_loss", "gain_hat", "loss_share",
                     "utility", "reliability", "qci", "qci_norm", "reward", "adjusted",
                     "prob", "weight", "selection_count", "gac", "trust", "adapt_score",
                     "zeno_score", "delta_sq"]
    rf = open(outdir / "round_metrics.csv", "w", newline="")
    cf = open(outdir / "client_round_metrics.csv", "w", newline="")
    rw = csv.DictWriter(rf, fieldnames=round_fields)
    cw = csv.DictWriter(cf, fieldnames=client_fields)
    rw.writeheader()
    cw.writeheader()

    base_val = evaluate_full(server, val_loader, loss_fn, device, num_classes)
    base_util = base_val if util_loader is val_loader else evaluate_full(server, util_loader, loss_fn,
                                                                          device, num_classes)
    best = {"val_acc": -1.0, "round": 0, "state": None}
    no_improve, completed = 0, 0

    for rnd in tqdm(range(1, args.rounds + 1), desc=f"{args.dataset}:{run_tag(args)}:s{args.seed}"):
        t0 = timer.now()
        completed = rnd
        lr = get_round_lr(args, rnd)
        joined = (rng.random(args.n_clients) < args.join_rate).astype(int)
        if joined.sum() == 0:
            joined[rng.integers(args.n_clients)] = 1
        active = np.where(joined == 1)[0]
        old_state = copy.deepcopy(server.state_dict())

        # ---- local training (every candidate starts from the same global model)
        deltas, steps, local_losses = [], np.zeros(args.n_clients), np.zeros(args.n_clients)
        new_c_local = {}
        for i in range(args.n_clients):
            if joined[i] == 0:
                deltas.append({k: torch.zeros_like(v) for k, v in old_state.items()})
                continue
            local = build_model(in_ch, num_classes, device)
            local.load_state_dict(old_state)
            kw = {}
            if args.method == "fedprox":
                kw["prox_ref"] = old_state
            if args.method == "scaffold":
                kw["scaffold_c"], kw["scaffold_ci"] = c_global, c_local[i]
            local_losses[i], steps[i], grad_mean = train_one_client(local, train_loaders[i], loss_fn,
                                                                    lr, args, device, **kw)
            after = local.state_dict()
            deltas.append(state_delta(old_state, after))
            if args.method == "scaffold":
                # c_i+ = mean raw local gradient (== option II under plain SGD)
                new_c_local[i] = grad_mean
            del local
        t1 = timer.now()

        # ---- server aggregation
        log = None
        fl_trust = None
        zeno_score, delta_sq = None, None
        selected = active.copy()
        t_cand = 0.0
        if args.method == "qcs_fl":
            gains = np.zeros(args.n_clients)
            closs = np.zeros(args.n_clients)
            if args.ablation != "random_select":
                for i in active:  # candidate utility on the VALIDATION split only
                    tmp = build_model(in_ch, num_classes, device)
                    tmp.load_state_dict(old_state)
                    apply_delta(tmp, [deltas[i]], [1.0])
                    m = evaluate_full(tmp, util_loader, loss_fn, device, num_classes)
                    gains[i] = m["acc"] - base_util["acc"]
                    closs[i] = m["loss"]
                    del tmp
            t_cand = timer.now() - t1
            weights, selected, log = qcs_round(qstate, gains, closs, diversity, sizes, active, args, rng)
        elif args.method == "fednova":
            weights, _ = fednova_weights(sizes, steps, active)
        elif args.method == "fltrust":
            srv = build_model(in_ch, num_classes, device)
            srv.load_state_dict(old_state)
            n_steps = max(1, int(round(float(np.mean(steps[active])))))
            train_steps(srv, root_loader, loss_fn, lr, args, device, n_steps)
            g0 = state_delta(old_state, srv.state_dict())
            del srv
            n0 = delta_norm(g0)
            weights = np.zeros(args.n_clients)
            trust = np.zeros(args.n_clients)
            for i in active:
                ni = delta_norm(deltas[i])
                if ni > 1e-12 and n0 > 1e-12:
                    trust[i] = max(0.0, delta_dot(deltas[i], g0) / (ni * n0))
                    weights[i] = trust[i] * n0 / ni
            if trust.sum() > 0:
                weights = weights / trust.sum()
            fl_trust = trust
        elif args.method == "zeno":
            # Zeno (Xie et al., 2019) for model updates: score = L(w) - L(w + d_i) - rho * ||d_i||^2 on the
            # server set; keep the K_t best (same budget as QCS-FL), aggregate them by sample size.
            base_loss = evaluate_full(server, root_loader, loss_fn, device, num_classes)["loss"]
            zeno_score = np.full(args.n_clients, -np.inf)
            delta_sq = np.zeros(args.n_clients)
            for i in active:
                tmp = build_model(in_ch, num_classes, device)
                tmp.load_state_dict(old_state)
                apply_delta(tmp, [deltas[i]], [1.0])
                cand_loss = evaluate_full(tmp, root_loader, loss_fn, device, num_classes)["loss"]
                del tmp
                delta_sq[i] = delta_dot(deltas[i], deltas[i])
                zeno_score[i] = base_loss - cand_loss - args.zeno_rho * delta_sq[i]
            t_cand = timer.now() - t1
            k = admission_budget(len(active), args)
            order = sorted(active.tolist(), key=lambda i: -zeno_score[i])
            selected = np.array(sorted(order[:k]), dtype=int)
            weights = np.zeros(args.n_clients)
            weights[selected] = sizes[selected] / sizes[selected].sum()
        elif args.method == "trimmed_mean":
            tm_delta = trimmed_mean_delta(deltas, list(active), args.trim_beta)
            weights = np.zeros(args.n_clients)
            weights[active] = 1.0 / len(active)   # logging only; aggregate applied below
        else:  # fedavg, fedprox, scaffold, fedavg_ft
            weights = np.zeros(args.n_clients)
            weights[active] = sizes[active] / sizes[active].sum()
        t2 = timer.now()
        if args.method == "trimmed_mean":
            apply_delta(server, [tm_delta], [1.0])
        else:
            apply_delta(server, deltas, weights)
        if args.method == "fedavg_ft":
            ft_args = copy.copy(args)
            ft_args.local_epochs = args.server_ft_epochs
            train_one_client(server, ft_loader, loss_fn, lr, ft_args, device)
        if args.method == "scaffold" and len(new_c_local):
            dc = {k: sum(new_c_local[i][k] - c_local[i][k] for i in new_c_local) / args.n_clients
                  for k in param_names}
            for i in new_c_local:
                c_local[i] = new_c_local[i]
            for k in param_names:
                c_global[k] += dc[k]
        t3 = timer.now()

        # ---- evaluation: VAL for checkpointing, TEST for reporting only
        val_m = evaluate_full(server, val_loader, loss_fn, device, num_classes)
        test_m = evaluate_full(server, test_loader, loss_fn, device, num_classes)
        base_val = val_m
        base_util = val_m if util_loader is val_loader else evaluate_full(server, util_loader, loss_fn,
                                                                          device, num_classes)
        t4 = timer.now()

        gac = gradient_alignment(deltas, weights, active)
        sel_mask = np.isin(np.arange(args.n_clients), selected)
        row = {"round": rnd, "lr": lr,
               **{f"val_{k}": v for k, v in val_m.items()},
               **{f"test_{k}": v for k, v in test_m.items()},
               "selected": ";".join(map(str, np.asarray(selected).tolist())),
               "selection_jain": jain_index(qstate["counts"]) if args.method == "qcs_fl" else "",
               "reward_variance": float(np.var(log["reward"])) if log else "",
               "mean_gac_active": float(np.mean(gac[active])),
               "mean_gac_selected": float(np.mean(gac[sel_mask])) if sel_mask.any() else "",
               "spearman_reward_gac": spearman(log["reward"][active], gac[active]) if log else "",
               "spearman_qci_gac": spearman(log["qci"][active], gac[active]) if log else "",
               "top3_reward_gac": topk_overlap(log["reward"][active], gac[active], 3) if log else "",
               "t_local": t1 - t0, "t_candidate_eval": t_cand, "t_aggregate": t3 - t2,
               "t_eval": t4 - t3, "t_round": t4 - t0}
        rw.writerow(row)
        rf.flush()
        for i in range(args.n_clients):
            crow = {"round": rnd, "client": i, "active": int(joined[i]), "selected": int(sel_mask[i]),
                    "shard_size": int(sizes[i]), "entropy": float(diversity[i]),
                    "local_steps": int(steps[i]), "local_loss": float(local_losses[i]),
                    "weight": float(weights[i]), "gac": float(gac[i]),
                    "selection_count": int(qstate["counts"][i]) if args.method == "qcs_fl" else "",
                    "trust": float(fl_trust[i]) if args.method == "fltrust" else "",
                    "zeno_score": float(zeno_score[i]) if zeno_score is not None and joined[i] else "",
                    "delta_sq": float(delta_sq[i]) if delta_sq is not None and joined[i] else ""}
            if log:
                for key, name in [("gain", "gain"), ("cand_loss", "cand_loss"), ("gain_hat", "gain_hat"),
                                  ("loss_share", "loss_share"), ("utility", "utility"),
                                  ("reliability", "reliability"), ("qci", "qci"), ("qci_norm", "qci_norm"),
                                  ("reward", "reward"), ("adjusted", "adjusted"), ("prob", "prob"),
                                  ("adapt_score", "adapt_score")]:
                    crow[name] = float(log[key][i])
            cw.writerow(crow)
        cf.flush()

        if val_m["acc"] > best["val_acc"] + args.early_stop_min_delta:
            best = {"val_acc": val_m["acc"], "round": rnd, "state": copy.deepcopy(server.state_dict())}
            no_improve = 0
        else:
            no_improve += 1
        if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
            print(f"Early stopping at round {rnd} (best val round {best['round']}).")
            break
    rf.close()
    cf.close()

    # ---- final: validation-selected checkpoint evaluated once on TEST
    if best["state"] is None:
        best = {"val_acc": float("nan"), "round": completed, "state": copy.deepcopy(server.state_dict())}
    best_model = build_model(in_ch, num_classes, device)
    best_model.load_state_dict(best["state"])
    fv = evaluate_full(best_model, val_loader, loss_fn, device, num_classes)
    ft = evaluate_full(best_model, test_loader, loss_fn, device, num_classes)
    # client-level accuracy of the selected global model on each client's own (un-augmented) shard
    local_acc = []
    for i in range(args.n_clients):
        ld = DataLoader(Subset(train_eval_ds, parts[i]), batch_size=args.eval_batch_size, shuffle=False)
        local_acc.append(evaluate_full(best_model, ld, loss_fn, device, num_classes)["acc"])
    if args.save_checkpoint:
        torch.save(best["state"], outdir / "best_server_model.pt")

    summary = {
        "dataset": args.dataset, "method": args.method, "ablation": args.ablation, "tag": run_tag(args),
        "seed": args.seed, "requested_rounds": args.rounds, "completed_rounds": completed,
        "best_round_by_val": best["round"],
        "val_acc": fv["acc"], "val_loss": fv["loss"],
        "test_acc": ft["acc"], "test_loss": ft["loss"],
        "test_macro_f1": ft["macro_f1"], "test_weighted_f1": ft["weighted_f1"],
        "client_local_acc": local_acc, "client_local_acc_jain": jain_index(local_acc),
        "shard_sizes": sizes.tolist(), "entropy": diversity.tolist(),
        "noisy_clients": noisy_clients, "label_noise": args.label_noise if noisy_clients else 0.0,
        "selection_counts": qstate["counts"].tolist() if args.method == "qcs_fl" else None,
        "selection_jain_final": jain_index(qstate["counts"]) if args.method == "qcs_fl" else None,
        "final_reward": qstate["reward"].tolist() if args.method == "qcs_fl" else None,
        "train_size": len(train_ds), "val_size": len(val_ds), "test_size": len(test_ds),
        "utility_val_size": util_size if args.method == "qcs_fl" else None,
        "server_ft_size": len(ft_loader.dataset) if ft_loader is not None else None,
        "checkpoint_val_size": len(val_loader.dataset),
        "server_set": args.server_set,
        "server_set_size": int(len(server_idx)) if server_idx is not None else None,
        "server_class_counts": np.bincount(val_labels[server_idx], minlength=num_classes).tolist()
        if server_idx is not None else None,
        "device": str(device), "torch_version": torch.__version__,
        "hyperparameters": vars(args),
    }
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[done] {outdir}  test_acc={ft['acc']:.4f}  best_val_round={best['round']}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(DATASET_PRESETS))
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--ablation", default="full", choices=ABLATIONS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_clients", type=int, default=5)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local_epochs", type=int, default=None, help="default: dataset preset")
    p.add_argument("--dirichlet_beta", type=float, default=None, help="default: dataset preset")
    p.add_argument("--label_smoothing", type=float, default=None, help="default: dataset preset")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "adam", "sgd"])
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--lr_schedule", default="cosine", choices=["cosine", "constant"])
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--min_client_size", type=int, default=10)
    p.add_argument("--join_rate", type=float, default=1.0)
    p.add_argument("--prox_mu", type=float, default=0.01, help="FedProx mu")
    p.add_argument("--noisy_clients", type=int, default=0, help="number of low-quality clients")
    p.add_argument("--label_noise", type=float, default=0.0, help="symmetric label-noise rate on them")
    # QCS-FL
    p.add_argument("--omega_u", type=float, default=0.50)
    p.add_argument("--omega_r", type=float, default=0.30)
    p.add_argument("--omega_d", type=float, default=0.20)
    p.add_argument("--lambda_g", type=float, default=0.70)
    p.add_argument("--beta_R", type=float, default=0.80)
    p.add_argument("--R0", type=float, default=0.50)
    p.add_argument("--reward_momentum", type=float, default=0.80)
    p.add_argument("--reward_clip", type=float, default=0.15)
    p.add_argument("--selection_fraction", type=float, default=0.80)
    p.add_argument("--min_selected_clients", type=int, default=2)
    p.add_argument("--selection_temperature", type=float, default=0.50)
    p.add_argument("--qcs_exploration", type=float, default=0.15)
    p.add_argument("--qcs_fairness_boost", type=float, default=0.10)
    p.add_argument("--gamma_a", type=float, default=0.50)
    p.add_argument("--selection_mode", default="softmax", choices=["softmax", "topk", "adaptive"],
                   help="combinable with other settings (the 'topk' ablation is equivalent)")
    p.add_argument("--smoothing", default="on", choices=["on", "off"])
    p.add_argument("--adapt_delta", type=float, default=0.01,
                   help="adaptive admission: exclusion margin below the median validation gain")
    p.add_argument("--adapt_beta", type=float, default=0.0,
                   help="adaptive admission: smoothing of the raw validation gain (0 = current round only)")
    p.add_argument("--tag", default="", help="custom result-folder name (variants, tuning runs)")
    p.add_argument("--utility_val_fraction", type=float, default=1.0,
                   help="QCS-FL: fraction of the validation split used for candidate utility")
    p.add_argument("--server_ft_epochs", type=int, default=1, help="fedavg_ft: server epochs per round")
    p.add_argument("--root_size", type=int, default=100, help="fltrust: root dataset size (validation images)")
    p.add_argument("--trim_beta", type=float, default=0.2, help="trimmed_mean: fraction trimmed at each end")
    p.add_argument("--zeno_rho", type=float, default=5e-4, help="zeno: weight of the ||update||^2 penalty")
    p.add_argument("--server_set", default="default", choices=["default", "random", "shifted"],
                   help="server data for QCS-FL scoring / FLTrust root / Zeno: default = method's usual set; "
                        "random = server_size random validation images; shifted = class-skewed subset")
    p.add_argument("--server_size", type=int, default=100)
    p.add_argument("--server_shift_alpha", type=float, default=0.5, help="Dirichlet alpha of the skewed server set")
    p.add_argument("--server_ft_fraction", type=float, default=0.5,
                   help="fedavg_ft: share of the validation split used for fine-tuning")
    # run control
    p.add_argument("--early_stop_patience", type=int, default=0, help="0 = fixed number of rounds")
    p.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_train", type=int, default=0, help="subsample train set (smoke tests only)")
    p.add_argument("--save_checkpoint", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--data_root", default="./medmnist_data")
    p.add_argument("--output_dir", default="./results_optionB")
    return p


def finalize_args(args):
    for k, v in DATASET_PRESETS[args.dataset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if not (0 < args.utility_val_fraction <= 1 and 0 < args.server_ft_fraction < 1):
        raise ValueError("--utility_val_fraction in (0,1]; --server_ft_fraction in (0,1)")
    s = args.omega_u + args.omega_r + args.omega_d
    if not np.isclose(s, 1.0):
        raise ValueError(f"omega_u + omega_r + omega_d must be 1 (got {s})")
    if args.method != "qcs_fl" and args.ablation != "full":
        raise ValueError("--ablation applies to --method qcs_fl only")
    if not (0 <= args.lambda_g <= 1 and 0 <= args.beta_R < 1 and 0 <= args.reward_momentum < 1):
        raise ValueError("lambda_g in [0,1]; beta_R and reward_momentum in [0,1)")
    return args


if __name__ == "__main__":
    run(finalize_args(build_parser().parse_args()))
