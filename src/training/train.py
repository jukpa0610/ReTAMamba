# -*- coding: utf-8 -*-
from __future__ import annotations

import os

import argparse
import time
import random
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config.configs import PathsConfig, ModelConfig
from src.registry import get_model_class
from src.data.benchmark_dataset import BenchmarkDataset, BenchmarkDatasetConfig
from src.training.metrics import compute_binary_metrics

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _tqdm_enabled() -> bool:
    v = os.environ.get("TQDM", "1").strip().lower()
    return v in ("1", "true", "yes", "on")


def set_global_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_perf_and_repro(deterministic: bool):
    """
    deterministic=True:
      - maximum reproducibility (may reduce speed)
    deterministic=False:
      - fast mode (TF32 + cudnn benchmark)
    """
    if not torch.cuda.is_available():
        return

    torch.set_float32_matmul_precision("high")

    if deterministic:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)


def seed_worker(worker_id: int):
    """
    DataLoader worker seed fixed.
    """
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# -----------------------------------------------------------------------------
# Loss Functions
# -----------------------------------------------------------------------------
def forecasting_loss(y_hat: torch.Tensor, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    x_out = batch["x_out"].to(y_hat.device, non_blocking=True)
    m_out = batch["m_out"].to(y_hat.device, non_blocking=True)
    diff = (y_hat - x_out) * m_out
    return (diff ** 2).sum() / (m_out.sum() + 1e-8)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-bce_loss)
        return (self.alpha * (1 - pt) ** self.gamma * bce_loss).mean()


def classification_loss(logits, batch, pos_weight=None, loss_type="bce", focal_params=None):
    logits = logits.view(-1)
    y = batch["y"].to(logits.device, non_blocking=True).view(-1).float()
    if loss_type == "focal":
        focal_params = focal_params or {}
        return FocalLoss(alpha=focal_params.get("alpha", 0.25), gamma=focal_params.get("gamma", 2.0))(logits, y)
    return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)


# -----------------------------------------------------------------------------
# Loops
# -----------------------------------------------------------------------------
def train_epoch(model, loader, optimizer, device, task, epoch=0, pos_weight=None, amp=False, grad_accum_steps=1, grad_clip_norm=0.5):
    model.train()
    total_loss, n_batches = 0.0, 0

    use_cuda = ("cuda" in str(device)) and torch.cuda.is_available()
    autocast_dtype = torch.bfloat16 if use_cuda else None

    it = tqdm(loader, desc="Train", leave=False, dynamic_ncols=True) if _tqdm_enabled() else loader

    for i, batch in enumerate(it):
        x = batch["x_in"].to(device, non_blocking=True)
        m = batch["m_in"].to(device, non_blocking=True)
        t = batch["t_in"].to(device, non_blocking=True)
        dt = batch["dt_in"].to(device, non_blocking=True)

        if epoch == 0 and i == 0:
            print(f"\n[Runtime] Epoch:{epoch} Batch:{i}")
            print(f" - Model Device: {next(model.parameters()).device}")
            print(f" - x.shape/device/dtype: {tuple(x.shape)} / {x.device} / {x.dtype}")
            print(f" - AMP Requested: {bool(amp)} | Using bf16 autocast: {bool(amp and use_cuda)}")
            if use_cuda:
                print(f" - allow_tf32(matmul): {torch.backends.cuda.matmul.allow_tf32}")
                print(f" - allow_tf32(cudnn):  {torch.backends.cudnn.allow_tf32}")
                print(f" - cudnn.benchmark:    {torch.backends.cudnn.benchmark}")
                print(f" - cudnn.deterministic:{torch.backends.cudnn.deterministic}")

        if amp and use_cuda:
            with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
                out = model(
                    x, m, t, dt=dt,
                    t_out=batch["t_out"].to(device, non_blocking=True) if task == "forecasting" else None
                )
                logits = out["logits"] if isinstance(out, dict) else out
                loss = forecasting_loss(logits, batch) if task == "forecasting" else classification_loss(
                    logits, batch, pos_weight, getattr(model, "loss_type", "bce"), getattr(model, "focal_params", {})
                )
                if isinstance(out, dict) and out.get("x_hat") is not None and epoch < 2:
                    loss = loss + getattr(model.cfg, "aux_weight", 0.1) * ((out["x_hat"] - x) ** 2 * m).sum() / (m.sum() + 1e-8)
        else:
            out = model(
                x, m, t, dt=dt,
                t_out=batch["t_out"].to(device, non_blocking=True) if task == "forecasting" else None
            )
            logits = out["logits"] if isinstance(out, dict) else out
            loss = forecasting_loss(logits, batch) if task == "forecasting" else classification_loss(
                logits, batch, pos_weight, getattr(model, "loss_type", "bce"), getattr(model, "focal_params", {})
            )
            if isinstance(out, dict) and out.get("x_hat") is not None and epoch < 2:
                loss = loss + getattr(model.cfg, "aux_weight", 0.1) * ((out["x_hat"] - x) ** 2 * m).sum() / (m.sum() + 1e-8)

        # stop NaN/Inf from poisoning the run
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            if _tqdm_enabled():
                it.set_postfix({"loss": "nonfinite(skip)"})
            continue
        if isinstance(logits, torch.Tensor) and (not torch.isfinite(logits).all()):
            optimizer.zero_grad(set_to_none=True)
            if _tqdm_enabled():
                it.set_postfix({"logits": "nonfinite(skip)"})
            continue

        loss.backward()
        if (i + 1) % grad_accum_steps == 0 or (i + 1) == len(loader):
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device, task):
    model.eval()

    if task == "forecasting":
        err, count = 0.0, 1e-8
        for b in loader:
            out = model(
                b["x_in"].to(device, non_blocking=True),
                b["m_in"].to(device, non_blocking=True),
                b["t_in"].to(device, non_blocking=True),
                dt=b["dt_in"].to(device, non_blocking=True),
                t_out=b["t_out"].to(device, non_blocking=True),
            )
            x_out = b["x_out"].to(device, non_blocking=True)
            m_out = b["m_out"].to(device, non_blocking=True)
            err += ((out - x_out) * m_out).pow(2).sum().item()
            count += m_out.sum().item()
        return {"mse": err / count}

    ys, probs = [], []
    for b in loader:
        x_in = b["x_in"].to(device, non_blocking=True)
        m_in = b["m_in"].to(device, non_blocking=True)
        t_in = b["t_in"].to(device, non_blocking=True)
        dt_in = b["dt_in"].to(device, non_blocking=True)

        out = model(x_in, m_in, t_in, dt=dt_in)

        logit = out["logits"] if isinstance(out, dict) else out
        p = torch.sigmoid(logit).detach().cpu().numpy()
        y = b["y"].cpu().numpy()
        ys.append(y)
        probs.append(p)

    y_all = np.concatenate(ys).reshape(-1)
    p_all = np.concatenate(probs).reshape(-1)
    m = compute_binary_metrics(y_all, p_all)
    return {
        "auroc": float(m["auroc"]),
        "auprc": float(m["auprc"]),
        "brier": float(m["brier"]),
        "ece": float(m["ece"]),
    }


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--task_name", type=str, default="mimiciv_mortality_W48")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--save_name", type=str, default=None, help="Custom name for saving best model checkpoint")
    p.add_argument("--metrics_out", type=str, default=None, help="Path to save final test metrics JSON")
    p.add_argument("--output_dir", type=str, default="results", help="Directory for checkpoints and run outputs")
    
    # Optimizer / Trainer
    p.add_argument("--lr", type=float, default=0.0005904216215113579)
    p.add_argument("--weight_decay", type=float, default=1.7094126280509886e-06)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--grad_clip_norm", type=float, default=0.5)
    p.add_argument("--early_stop_patience", type=int, default=10)
    p.add_argument("--deterministic", type=int, default=1, help="1 = deterministic/reproducible, 0 = fast")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--workers", type=int, default=0, help="Number of DataLoader workers")
    p.add_argument("--in_len", type=int, default=48)

    # General Model Config
    p.add_argument("--hidden_dim", type=int, default=96)
    p.add_argument("--hidden_size", type=int, default=None, help="Alias for hidden_dim")
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--n_layers", type=int, default=None, help="Alias for layers")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.03160558136833838)
    p.add_argument("--mlp_ratio", type=float, default=4.0)
    p.add_argument("--head_hidden", type=int, default=None)
    p.add_argument("--attn_dropout", type=float, default=0.1)
    p.add_argument("--ffn_dropout", type=float, default=0.1)
    p.add_argument("--pos_emb", type=str, default="none")
    p.add_argument("--pool_type", type=str, default="last")
    p.add_argument("--dt_phi_clamp", type=float, default=24.0)
    p.add_argument("--var_attn_every", type=int, default=1)

    # Mamba backbone
    p.add_argument("--mamba_d_state", type=int, default=96)
    p.add_argument("--mamba_d_conv", type=int, default=2)
    p.add_argument("--mamba_expand", type=int, default=3)

    # ReTAMamba specific
    p.add_argument("--temporal_scales", type=str, default="60,120,240")
    p.add_argument("--scale_drop", type=float, default=0.0)
    p.add_argument("--token_budget", type=int, default=32) # 0 means None
    p.add_argument("--max_hour", type=float, default=48.0)
    p.add_argument("--dt_min_decay", type=float, default=0.000428894112472012)
    p.add_argument("--dt_init_logit", type=float, default=-2.717467486710301)
    p.add_argument("--decay_mode", type=str, default="variable", choices=["variable", "shared", "fixed"])
    p.add_argument("--fixed_decay", type=float, default=0.1)
    
    # ReTAMamba Ablation Switches
    p.add_argument("--use_rel_gate", type=int, default=1)
    p.add_argument("--use_dt_emb", type=int, default=1)
    p.add_argument("--use_stats_augment", type=int, default=1)
    p.add_argument("--use_weaving", type=int, default=1)
    p.add_argument("--use_router", type=int, default=1)
    p.add_argument("--router_temperature", type=float, default=1.0)
    p.add_argument("--keep_first_last", type=int, default=0)
    p.add_argument("--weaving_mode", type=str, default="chrono", choices=["chrono", "random", "none"])
    p.add_argument("--tokenization_mode", type=str, default="dense", choices=["dense", "observed_only"])

    return p


def _make_loader(
    task_dir: str,
    split: str,
    batch_size: int,
    task: str,
    in_len: int,
    num_workers: int,
    seed: int,
) -> DataLoader:
    ds = BenchmarkDataset(
        BenchmarkDatasetConfig(
            shard_dir=os.path.join(task_dir, "shards"),
            split=split,
            stats_path=os.path.join(task_dir, "stats_train.npz"),
            task=task,
            in_len=in_len,
        )
    )

    g = torch.Generator()
    g.manual_seed(seed)

    kwargs = dict(
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
    )
    if num_workers > 0:
        kwargs.update(dict(
            prefetch_factor=2,
            worker_init_fn=seed_worker,
            generator=g,
        ))

    return DataLoader(ds, **kwargs)


def _compute_pos_weight_from_dataset(train_dataset: BenchmarkDataset, device: str):
    inner = train_dataset.inner
    pos = 0.0
    neg = 0.0

    for p in inner.shard_paths:
        try:
            with np.load(p, allow_pickle=False) as z:
                y_arr = z["y"]
                pos += float(np.sum(y_arr))
                neg += float(len(y_arr) - np.sum(y_arr))
        except Exception:
            pass

    if pos + neg == 0:
        n = len(train_dataset)
        pos = n / 5.0
        neg = float(n) - pos

    w = neg / (pos + 1e-8)
    return torch.tensor([w], dtype=torch.float32, device=device), pos, neg


def run_experiment(
    args,
):
    set_perf_and_repro(bool(args.deterministic))
    set_global_seeds(args.seed)

    paths = PathsConfig()
    task_dir = paths.artifacts_task_dir(args.task_name)

    stats = np.load(os.path.join(task_dir, "stats_train.npz"))
    task = "classification"

    loaders = {
        s: _make_loader(
            task_dir, s, args.batch_size,
            task=task, in_len=args.in_len,
            num_workers=args.workers,
            seed=args.seed,
        )
        for s in ["train", "val", "test"]
    }

    ModelCls = get_model_class(args.model)
    cfg = ModelConfig(
        input_dim=stats["mean"].shape[0],
        hidden_dim=args.hidden_dim if args.hidden_size is None else args.hidden_size,
        n_layers=args.layers if args.n_layers is None else args.n_layers,
        n_heads=args.heads,
        dropout=args.dropout,
        mlp_ratio=getattr(args, "mlp_ratio", 4.0),
        head_hidden=getattr(args, "head_hidden", None),
        attn_dropout=getattr(args, "attn_dropout", 0.1),
        ffn_dropout=getattr(args, "ffn_dropout", 0.1),
        var_attn_every=getattr(args, "var_attn_every", 1),
        mamba_d_state=getattr(args, "mamba_d_state", 96),
        mamba_d_conv=getattr(args, "mamba_d_conv", 2),
        mamba_expand=getattr(args, "mamba_expand", 3),
        pos_emb=getattr(args, "pos_emb", "none"),
        pool_type=args.pool_type,
        dt_phi_clamp=getattr(args, "dt_phi_clamp", 24.0),
        temporal_scales=getattr(args, "temporal_scales", "60,120,240"),
        scale_drop=getattr(args, "scale_drop", 0.0),
        token_budget=getattr(args, "token_budget", 0) if getattr(args, "token_budget", 0) > 0 else None,
        max_hour=getattr(args, "max_hour", 48.0),
        dt_min_decay=getattr(args, "dt_min_decay", 0.000428894112472012),
        dt_init_logit=getattr(args, "dt_init_logit", -2.717467486710301),
        use_rel_gate=bool(getattr(args, "use_rel_gate", 1)),
        use_dt_emb=bool(getattr(args, "use_dt_emb", 1)),
        use_stats_augment=bool(getattr(args, "use_stats_augment", 1)),
        use_weaving=bool(getattr(args, "use_weaving", 1)),
        use_router=bool(getattr(args, "use_router", 1)),
        router_temperature=float(getattr(args, "router_temperature", 1.0)),
        keep_first_last=bool(getattr(args, "keep_first_last", 0)),
    )
    setattr(cfg, "decay_mode", getattr(args, "decay_mode", "variable"))
    setattr(cfg, "fixed_decay", getattr(args, "fixed_decay", 0.1))
    setattr(cfg, "weaving_mode", getattr(args, "weaving_mode", "chrono"))
    setattr(cfg, "tokenization_mode", getattr(args, "tokenization_mode", "dense"))
    setattr(cfg, "seed", int(args.seed))
    print(f"[Config] pool_type={cfg.pool_type} temporal_scales={cfg.temporal_scales}")
    print(f"[Runtime] deterministic={bool(args.deterministic)} workers={args.workers} amp={bool(args.amp)}")

    if args.model.lower() != "retamamba":
        raise ValueError("This submission package only registers and trains ReTAMamba.")
    setattr(cfg, "x_mean", None)
    model = ModelCls(cfg)

    device = args.device
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; falling back to CPU.")
        device = "cpu"
    model.to(device)
    wd = getattr(args, "weight_decay", 1e-2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=wd)

    save_name = args.save_name if args.save_name else args.model
    os.makedirs(args.output_dir, exist_ok=True)
    best_auprc, best_path = -1.0, os.path.join(args.output_dir, f"{save_name}_best.pt")
    patience = int(getattr(args, "early_stop_patience", 10))
    bad_epochs = 0

    pos_weight, pos_cnt, neg_cnt = _compute_pos_weight_from_dataset(loaders["train"].dataset, device)
    print(f"Detected class distribution: Pos={pos_cnt:.1f}, Neg={neg_cnt:.1f}, pos_weight={pos_weight.item():.2f}")
    print(f"[Dataset] task={task} | in_len={args.in_len}")

    history = []

    print(f"Starting training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        t0 = time.time()
        loss = train_epoch(
            model, loaders["train"], optimizer, device, task,
            epoch=epoch, pos_weight=pos_weight, amp=bool(args.amp),
            grad_accum_steps=getattr(args, "grad_accum_steps", 1),
            grad_clip_norm=getattr(args, "grad_clip_norm", 0.5)
        )
        met = evaluate(model, loaders["val"], device, task)

        history.append({
            "epoch": epoch + 1,
            "loss": float(loss),
            "auroc": float(met.get("auroc", float("nan"))),
            "auprc": float(met.get("auprc", float("nan"))),
            "brier": float(met.get("brier", float("nan"))),
            "ece": float(met.get("ece", float("nan"))),
        })

        # Save best
        if met["auprc"] > best_auprc:
            best_auprc = met["auprc"]
            torch.save(model.state_dict(), best_path)
            bad_epochs = 0
        else:
            bad_epochs += 1

        print(
            f"Epoch {epoch+1} | Loss {loss:.4f} | Val {met} | "
            f"BestAUPRC={best_auprc:.4f} | bad_epochs={bad_epochs}/{patience} | "
            f"T={time.time()-t0:.1f}s"
        )

        if bad_epochs >= patience:
            print(f"Early stopping at epoch {epoch + 1} with best val AUPRC={best_auprc:.4f}")
            break

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_met = evaluate(model, loaders["test"], device, task)
    print(f"TEST Results: {test_met}")

    if getattr(args, "metrics_out", None):
        with open(args.metrics_out, "w") as f:
            import json
            json.dump(
                {
                    "auroc": float(test_met.get("auroc", 0.0)),
                    "auprc": float(test_met.get("auprc", 0.0)),
                    "brier": float(test_met.get("brier", 0.0)),
                    "ece": float(test_met.get("ece", 0.0)),
                },
                f,
            )

    return {
        "auprc": float(best_auprc),
        "auroc": float(test_met["auroc"]),
        "brier": float(test_met["brier"]),
        "ece": float(test_met["ece"]),
        "test_auprc": float(test_met["auprc"]),
        "history": history,
    }


if __name__ == "__main__":
    import sys
    import json

    parser = get_parser()
    parser.add_argument("--config_json", type=str, default=None, help="Path to JSON file with hyperparameters")
    args = parser.parse_args()

    # Load config from JSON if provided
    if args.config_json and os.path.exists(args.config_json):
        print(f"Loading hyperparameters from {args.config_json}...")
        with open(args.config_json, "r") as f:
            t_params = json.load(f)

        deprecated = [
            "lambda_max", "drift_max", "use_drift", "use_impute", "compute_x_last", "use_time_decay",
            "reliability_alpha", "reliability_beta", "use_masked_pool", "film_hidden", "dt_bar_mode",
            "use_stale_bias", "use_gate", "use_rel_var_pool", "use_masked_value", "use_learnable_x0",
            "pool_masked_only", "time_pool_observed_reliability"
        ]
        for key in deprecated:
            if key in t_params:
                t_params.pop(key)

        alias_map = {
            "hidden_size": "hidden_dim",
            "n_layers": "layers",
        }

        for k, v in t_params.items():
            flag_underscore = f"--{k}"
            flag_hyphen = f"--{k.replace('_', '-')}"
            target_k = alias_map.get(k, k)
            target_flag_underscore = f"--{target_k}"
            target_flag_hyphen = f"--{target_k.replace('_', '-')}"
            if (
                flag_underscore not in sys.argv
                and flag_hyphen not in sys.argv
                and target_flag_underscore not in sys.argv
                and target_flag_hyphen not in sys.argv
            ):
                if hasattr(args, target_k):
                    if target_k != k:
                        print(f"  -> Setting {target_k} = {v} (from JSON alias {k})")
                    else:
                        print(f"  -> Setting {k} = {v} (from JSON)")
                    setattr(args, target_k, v)
                else:
                    print(f"  -> Warning: Unknown parameter {k} in JSON, ignoring.")
            else:
                print(f"  -> Keeping CLI override for {target_k}")

    set_global_seeds(args.seed)
    run_experiment(args)
