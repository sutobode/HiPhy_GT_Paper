"""Scale-Bucketed Clipped GRPO + Warm-up Consistent PBRS-GAE trainer with checkpoint/resume."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import signal
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AblationConfig, CraneParams, ModelConfig, TrainConfig, seed_everything
from .env import BatchedCRPEnv, generate_random_yards, load_crp_instance, sample_layout
from .features import extract_features
from .model import HiPhyGT


def _get_amp_config(device: torch.device) -> tuple[torch.dtype | None, torch.amp.GradScaler | None]:
    if device.type != "cuda":
        return None, None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda")


def build_heldout_val_suite(
    val_seed: int,
    device: torch.device,
    crane: CraneParams,
) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray]]:
    """Deterministic, strictly held-out synthetic validation suite (zero test-set leakage).

    Uses a dedicated local torch.Generator so global training/eval RNG is never touched.
    """
    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    specs = [
        (10, 2, 8, 6, 70),
        (10, 4, 10, 8, 220),
        (10, 6, 16, 8, 540),
    ]
    batches: list[tuple[torch.Tensor, np.ndarray, np.ndarray]] = []
    for n_inst, B, R, T, n_cont in specs:
        n_stacks = B * R
        total_slots = n_stacks * T
        chosen = torch.rand((n_inst, total_slots), generator=gen).argsort(dim=-1)[:, :n_cont]
        occ = torch.zeros((n_inst, total_slots), dtype=torch.int32)
        occ.scatter_(1, chosen, 1)
        sorted_occ, _ = occ.view(n_inst, n_stacks, T).sort(dim=-1, descending=True)
        flat_occ = sorted_occ.view(n_inst, total_slots)
        slot_idx = (flat_occ.cumsum(dim=-1) * flat_occ).long()
        perms = torch.zeros((n_inst, n_cont + 1), dtype=torch.int32)
        perms[:, 1:] = torch.rand((n_inst, n_cont), generator=gen).argsort(dim=-1).to(torch.int32) + 1
        yards = torch.gather(perms, 1, slot_idx).view(n_inst, B, R, T).to(device=device)
        env_tmp = BatchedCRPEnv(yards, crane=crane, auto_clear=False)
        lb_v, lb_s, _, _ = env_tmp.compute_lb_components()
        batches.append((yards, lb_v.cpu().numpy(), lb_s.cpu().numpy()))
    return batches


@torch.no_grad()
def evaluate_heldout_val(
    model: HiPhyGT,
    val_batches: list[tuple[torch.Tensor, np.ndarray, np.ndarray]],
    crane: CraneParams,
    online_H: int | None = None,
    ablation: AblationConfig | None = None,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Evaluate model greedily on precomputed held-out synthetic validation batches."""
    device = next(model.parameters()).device
    model.eval()
    abl = ablation or model.ablation
    gaps_shin: list[float] = []
    gaps_valid: list[float] = []
    for yards, lb_v_arr, lb_s_arr in val_batches:
        env = BatchedCRPEnv(yards, crane=crane, auto_clear=True)
        max_steps = env.B * env.R * env.T * env.T
        for _ in range(max_steps):
            if env.done.all():
                break
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                feat = extract_features(env, online_H=online_H, ablation=abl)
                out = model(feat)
            act = out["logits"].argmax(dim=-1)
            env.step(act, track_metrics=False)
        ws = env.total_time.cpu().numpy()
        for i in range(yards.shape[0]):
            w = float(ws[i])
            gaps_shin.append(100.0 * (w - float(lb_s_arr[i])) / float(lb_s_arr[i]))
            gaps_valid.append(100.0 * (w - float(lb_v_arr[i])) / float(lb_v_arr[i]))
    return {
        "gap_shin": float(np.mean(gaps_shin)) if gaps_shin else 0.0,
        "gap_valid": float(np.mean(gaps_valid)) if gaps_valid else 0.0,
    }


@torch.no_grad()
def evaluate_greedy(
    model: HiPhyGT,
    instance_paths: list[Path],
    crane: CraneParams,
    online_H: int | None = None,
    ablation: AblationConfig | None = None,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Evaluate model greedily on a list of .txt instances grouped by (B, R, T)."""
    device = next(model.parameters()).device
    model.eval()
    abl = ablation or model.ablation

    groups: dict[tuple[int, int, int], list[tuple[torch.Tensor, float, float]]] = {}
    for p in instance_paths:
        yt, _, meta = load_crp_instance(p, device=device)
        key = (meta["B"], meta["R"], meta["T"])
        env_tmp = BatchedCRPEnv(yt, crane=crane, auto_clear=False)
        lb_v, lb_s, _, _ = env_tmp.compute_lb_components()
        groups.setdefault(key, []).append((yt, float(lb_v[0].item()), float(lb_s[0].item())))

    gaps_shin: list[float] = []
    gaps_valid: list[float] = []
    for _, items in groups.items():
        batch_y = torch.cat([it[0] for it in items], dim=0)
        env = BatchedCRPEnv(batch_y, crane=crane, auto_clear=True)
        max_steps = env.B * env.R * env.T * env.T
        for _ in range(max_steps):
            if env.done.all():
                break
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                feat = extract_features(env, online_H=online_H, ablation=abl)
                out = model(feat)
            act = out["logits"].argmax(dim=-1)
            env.step(act)
        ws = env.total_time.cpu().numpy()
        for i, (_, lb_v, lb_s) in enumerate(items):
            w = float(ws[i])
            gaps_shin.append(100.0 * (w - lb_s) / lb_s)
            gaps_valid.append(100.0 * (w - lb_v) / lb_v)

    return {
        "gap_shin": float(np.mean(gaps_shin)) if gaps_shin else 0.0,
        "gap_valid": float(np.mean(gaps_valid)) if gaps_valid else 0.0,
    }


def _eta_schedule(epoch: int, cfg: TrainConfig) -> float:
    if cfg.eta_max <= 0.0:
        return 0.0
    if epoch <= cfg.E_warm:
        return 0.0
    if cfg.E_ramp <= 0:
        return cfg.eta_max
    frac = min(1.0, max(0.0, float(epoch - cfg.E_warm) / float(cfg.E_ramp)))
    return cfg.eta_max * frac


def _cent_schedule(epoch: int, cfg: TrainConfig, total_epochs: int | None = None) -> float:
    tot = total_epochs or cfg.epochs
    if tot <= 1:
        return cfg.c_ent_start
    frac = float(epoch - 1) / float(tot - 1)
    return cfg.c_ent_start + frac * (cfg.c_ent_end - cfg.c_ent_start)


def _rollout_bucket(
    model: HiPhyGT,
    cfg: TrainConfig,
    rng: random.Random,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    eta: float,
    profile: bool = False,
) -> dict[str, Any]:
    """Phase 1: Parallel rollout (no_grad) for 1 scale bucket, returning compact GPU transition tensors."""
    sync_prof = profile and (device.type == "cuda")
    t_feat_s = 0.0
    t_model_s = 0.0
    t_step_s = 0.0
    t_post_s = 0.0

    n_cont, B, R, T = sample_layout(rng, scale_mode=cfg.scale_mode)
    if cfg.horizon_diverse:
        online_H: int | None = rng.choice([1, 5, 10, 20])
    else:
        online_H = cfg.online_H

    base_yards = generate_random_yards(cfg.D, n_cont, B, R, T, device=device, inst_type="random")
    # Replicate M times: shape (D*M, B, R, T)
    yards = base_yards.unsqueeze(1).expand(cfg.D, cfg.M, B, R, T).reshape(cfg.D * cfg.M, B, R, T)
    env = BatchedCRPEnv(yards, crane=cfg.crane, auto_clear=True)
    E = env.E
    tau0 = cfg.crane.tau0

    # Buffers across decision steps
    feat_lists: dict[str, list[torch.Tensor]] = {
        "C": [], "F": [], "E_bay": [], "E_act": [],
        "tier_mask": [], "heights": [], "target_idx": [], "target_bay": [],
        "valid_mask": [], "n_rem": [],
    }
    E_tier_const: torch.Tensor | None = None
    E_row_const: torch.Tensor | None = None

    act_list: list[torch.Tensor] = []
    logp_list: list[torch.Tensor] = []
    rew_list: list[torch.Tensor] = []
    vhat_list: list[torch.Tensor] = []
    active_list: list[torch.Tensor] = []
    done_next_list: list[torch.Tensor] = []

    model.eval()
    max_steps = min(B * R * T * T, 4 * n_cont)
    use_cached_rho = (online_H is None) and (not cfg.ablation.no_coupling)
    with torch.no_grad():
        for step_t in range(max_steps):
            if step_t == 0 or (step_t >= 8 and step_t % 4 == 0):
                if env.done.all():
                    break
            active_t = ~env.done
            if sync_prof:
                torch.cuda.synchronize(device)
                _t0 = time.perf_counter()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                feat = extract_features(env, online_H=online_H, ablation=cfg.ablation)
                if sync_prof:
                    torch.cuda.synchronize(device)
                    _t1 = time.perf_counter()
                    t_feat_s += _t1 - _t0
                else:
                    _t1 = 0.0
                out = model(feat)
            if sync_prof:
                torch.cuda.synchronize(device)
                t_model_s += time.perf_counter() - _t1
            logits = out["logits"]
            log_probs = F.log_softmax(logits, dim=-1)
            # Exact Gumbel-Max sampling (avoids torch.multinomial CUDA sync/cumsum overhead)
            gumbel_noise = -torch.empty_like(log_probs).exponential_().clamp(min=1e-9).log()
            actions = (log_probs + gumbel_noise).argmax(dim=-1)
            old_logp = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
            v_hat_t = out["v_hat"]

            if E_tier_const is None:
                E_tier_const = feat["E_tier"]
                E_row_const = feat["E_row"]

            # Store compact tensors (cast floats to amp_dtype or float16 to save memory)
            store_dtype = amp_dtype if amp_dtype is not None else torch.float32
            for k in feat_lists:
                t_val = feat[k]
                if t_val.is_floating_point():
                    t_val = t_val.to(store_dtype)
                feat_lists[k].append(t_val)

            if use_cached_rho:
                rho_step = feat["rho_1step"].gather(1, actions.unsqueeze(-1)).squeeze(-1)
            else:
                rho_priv = env.compute_rho_1step(online_H=None, no_coupling=False, dtype=torch.float32)["rho_1step"].view(E, env.S)
                rho_step = rho_priv.gather(1, actions.unsqueeze(-1)).squeeze(-1)

            if sync_prof:
                torch.cuda.synchronize(device)
                _ts = time.perf_counter()
            _, done_next, _ = env.step(actions, track_metrics=False)
            if sync_prof:
                torch.cuda.synchronize(device)
                t_step_s += time.perf_counter() - _ts
            r_t = torch.where(active_t, -rho_step, 0.0)

            act_list.append(actions)
            logp_list.append(old_logp)
            rew_list.append(r_t)
            vhat_list.append(v_hat_t)
            active_list.append(active_t)
            done_next_list.append(done_next)

        # Bootstrap remaining return if any env hit max_steps truncation
        bootstrap_v = torch.zeros(E, dtype=torch.float32, device=device)
        if not env.done.all():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                feat_last = extract_features(env, online_H=online_H, ablation=cfg.ablation)
                out_last = model(feat_last)
            bootstrap_v = torch.where(~env.done, out_last["v_hat"], 0.0)

    if not act_list:
        return {"count": 0}

    if sync_prof:
        torch.cuda.synchronize(device)
        _tp0 = time.perf_counter()

    T_steps = len(act_list)
    rewards = torch.stack(rew_list, dim=0)  # (T_steps, E)
    v_hats = torch.stack(vhat_list, dim=0)  # (T_steps, E)
    active_m = torch.stack(active_list, dim=0)  # (T_steps, E)
    done_next_m = torch.stack(done_next_list, dim=0)  # (T_steps, E)

    # Return-to-go G_t (bootstrap with -V_hat if truncated at max_steps)
    returns = torch.zeros_like(rewards)
    running = -bootstrap_v
    for t in range(T_steps - 1, -1, -1):
        running = torch.where(active_m[t], rewards[t] + running, 0.0)
        returns[t] = running

    # Episode-level group advantage (D, M)
    g0 = returns[0].view(cfg.D, cfg.M)
    mu = g0.mean(dim=1, keepdim=True)
    sigma = g0.std(dim=1, keepdim=True, unbiased=False)
    a_grp_ep = ((g0 - mu) / (sigma + 1e-8)).view(E)
    a_grp = a_grp_ep.unsqueeze(0).expand(T_steps, E)

    # Consistent PBRS-GAE with fixed TD error sign: delta = r_t - V(S_{t+1}) + V(S_t)
    v_next = torch.zeros_like(v_hats)
    if T_steps > 1:
        v_next[:-1] = torch.where(done_next_m[:-1], 0.0, v_hats[1:])
    v_next[-1] = torch.where(done_next_m[-1], 0.0, bootstrap_v)
    delta_td = torch.where(active_m, rewards - v_next + v_hats, 0.0)
    a_gae = torch.zeros_like(delta_td)
    gae_run = torch.zeros(E, dtype=torch.float32, device=device)
    for t in range(T_steps - 1, -1, -1):
        cont = (~done_next_m[t]).to(torch.float32)
        gae_run = torch.where(active_m[t], delta_td[t] + cfg.gae_lambda * cont * gae_run, 0.0)
        a_gae[t] = gae_run

    # Flatten active transitions using ONE nonzero index vector (eliminates 15 extra syncs)
    act_idx = active_m.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    n_active = int(act_idx.numel())
    if n_active == 0:
        return {"count": 0}

    a_grp_flat = a_grp.reshape(-1).index_select(0, act_idx)
    a_gae_flat = a_gae.reshape(-1).index_select(0, act_idx)
    if n_active > 1:
        a_gae_norm = (a_gae_flat - a_gae_flat.mean()) / (a_gae_flat.std(unbiased=False) + 1e-8)
    else:
        a_gae_norm = torch.zeros_like(a_gae_flat)
    adv_hyb = (1.0 - eta) * a_grp_flat + eta * a_gae_norm
    if n_active > 1:
        adv_hyb = (adv_hyb - adv_hyb.mean()) / (adv_hyb.std(unbiased=False) + 1e-8)

    n_rem_all = torch.stack(feat_lists["n_rem"], dim=0).reshape(-1).index_select(0, act_idx).float().clamp(min=1.0)
    y_target = (-returns.reshape(-1).index_select(0, act_idx)) / n_rem_all

    bucket: dict[str, Any] = {
        "count": n_active,
        "t_steps": T_steps,
        "ep_reward_mean": float(g0.mean().item()),
        "E_tier": E_tier_const,
        "E_row": E_row_const,
        "actions": torch.stack(act_list, dim=0).reshape(-1).index_select(0, act_idx),
        "old_logp": torch.stack(logp_list, dim=0).reshape(-1).index_select(0, act_idx),
        "adv": adv_hyb,
        "y_target": y_target,
    }
    for k, lst in feat_lists.items():
        stacked = torch.stack(lst, dim=0)
        bucket[k] = stacked.reshape(-1, *stacked.shape[2:]).index_select(0, act_idx)
    if sync_prof:
        torch.cuda.synchronize(device)
        t_post_s = time.perf_counter() - _tp0
    if profile:
        bucket["prof"] = {"feat": t_feat_s, "model": t_model_s, "step": t_step_s, "post": t_post_s}
    return bucket


def _atomic_torch_save(obj: dict[str, Any], path: Path) -> None:
    """Write checkpoint atomically via temp file + os.replace so preemption never corrupts files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _is_drive_ready(drive_dir: Path | None) -> bool:
    """Return True only when Google Drive is actually mounted (or target parent exists for non-Colab dirs)."""
    if drive_dir is None:
        return False
    norm = str(drive_dir).replace("\\", "/")
    if norm.startswith("/content/drive"):
        return Path("/content/drive/MyDrive").is_dir()
    return drive_dir.parent.is_dir()


def _mirror_file_atomic(src: Path, drive_dir: Path | None) -> None:
    """Atomically mirror src to Google Drive when mounted without interrupting training on Drive errors."""
    if not _is_drive_ready(drive_dir) or not src.is_file():
        return
    assert drive_dir is not None
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        tmp = drive_dir / f"{src.name}.tmp"
        shutil.copy2(src, tmp)
        os.replace(tmp, drive_dir / src.name)
    except Exception as exc:
        print(f"[DriveMirror] warning mirroring {src.name}: {exc}", flush=True)


def _peek_ckpt_epoch(path: Path | None) -> int:
    """Safely inspect epoch stored in a checkpoint file (0 if missing/unreadable)."""
    if path is None or not path.is_file():
        return 0
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        return int(ckpt.get("epoch", 0))
    except Exception:
        return 0


def train_loop(
    cfg: TrainConfig,
    out_dir: Path,
    resume_path: Path | None = None,
    lr_t_max: int | None = None,
    profile: bool = False,
    max_wall_min: float = 0.0,
    drive_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed)
    rng = random.Random(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype, scaler = _get_amp_config(device)

    model = HiPhyGT(cfg.model, cfg.ablation).to(device)
    param_info = model.parameter_breakdown()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=lr_t_max or cfg.epochs, eta_min=cfg.min_lr)

    start_epoch = 1
    best_val = float("inf")
    best_epoch = 0
    no_improve_checks = 0
    early_stopped = False

    if _is_drive_ready(drive_dir):
        assert drive_dir is not None
        drive_latest = drive_dir / "latest.pt"
        if drive_latest.is_file():
            drive_ep = _peek_ckpt_epoch(drive_latest)
            local_ep = _peek_ckpt_epoch(resume_path)
            if drive_ep > local_ep:
                print(
                    f"[DriveResume] Using newer Drive checkpoint {drive_latest} (ep {drive_ep} > local {local_ep})",
                    flush=True,
                )
                resume_path = drive_latest
        drive_best = drive_dir / "best.pt"
        if drive_best.is_file() and not (out_dir / "best.pt").is_file():
            try:
                shutil.copy2(drive_best, out_dir / "best.pt")
            except Exception as exc:
                print(f"[DriveResume] warning copying best.pt from Drive: {exc}", flush=True)

    if resume_path is not None and not resume_path.exists() and str(resume_path).startswith("/kaggle/input/"):
        slug_hint = resume_path.parent.name
        kaggle_root = Path("/kaggle/input")
        if kaggle_root.is_dir():
            candidates = sorted(kaggle_root.rglob(resume_path.name))
            matched = [p for p in candidates if slug_hint and slug_hint in str(p)]
            chosen = matched[0] if matched else (candidates[0] if candidates else None)
            if chosen is not None and chosen.is_file():
                print(f"[Resume] Resolved Kaggle input checkpoint: {resume_path} -> {chosen}", flush=True)
                resume_path = chosen

    if resume_path is not None and not resume_path.exists():
        raise FileNotFoundError(f"Requested --resume checkpoint not found: {resume_path}")

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "py_rng" in ckpt:
            rng.setstate(ckpt["py_rng"])
        if "np_rng" in ckpt:
            np.random.set_state(ckpt["np_rng"])
        if "torch_rng" in ckpt:
            torch.random.set_rng_state(ckpt["torch_rng"].cpu())
        if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"].cpu(), device)
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt.get("best_val", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        no_improve_checks = int(ckpt.get("no_improve_checks", 0))
        print(
            f"[Resume] Loaded {resume_path} at epoch {start_epoch - 1} "
            f"(best_val={best_val:.3f}% @ ep {best_epoch}, no_improve={no_improve_checks})",
            flush=True,
        )

    # Strictly disjoint held-out synthetic validation suite (never touches Benchmark Test Suites)
    val_batches = build_heldout_val_suite(cfg.val_seed, device, cfg.crane)

    csv_path = out_dir / "metrics.csv"
    write_header = not (csv_path.exists() and resume_path is not None)
    if write_header:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "epoch", "sec_per_epoch", "eta", "c_ent", "lr",
                "ep_reward", "loss_actor", "loss_critic", "entropy", "approx_kl", "clip_frac",
                "val_gap_shin", "val_gap_valid", "best_val_gap_shin", "peak_vram_gb",
            ])

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    last_val_metrics: dict[str, float] = {}
    epoch_times: list[float] = []
    last_completed_epoch = start_epoch - 1
    run_t0 = time.perf_counter()
    stop_requested = [False]

    def _on_signal(signum: int, _frame: Any) -> None:
        stop_requested[0] = True
        print(f"\n[Signal {signum}] Graceful stop requested — flushing checkpoint...", flush=True)

    prev_handlers: dict[int, Any] = {}
    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass

    def _time_limit_hit() -> bool:
        return stop_requested[0] or (max_wall_min > 0.0 and (time.perf_counter() - run_t0) >= max_wall_min * 60.0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        for epoch in range(start_epoch, cfg.epochs + 1):
            if _time_limit_hit():
                break
            ep_t0 = time.perf_counter()
            eta = _eta_schedule(epoch, cfg)
            c_ent = _cent_schedule(epoch, cfg, total_epochs=lr_t_max)

            ep_rew: list[float] = []
            ep_actor_l: list[float] = []
            ep_critic_l: list[float] = []
            ep_ent: list[float] = []
            ep_kl: list[float] = []
            ep_clip: list[float] = []
            interrupted_mid = False

            for step_idx in range(1, cfg.steps_per_epoch + 1):
                if _time_limit_hit():
                    interrupted_mid = True
                    break
                t_roll0 = time.perf_counter()
                # Phase 1: Parallel Rollouts across K homogeneous scale buckets
                buckets = []
                prof_sums = {"feat": 0.0, "model": 0.0, "step": 0.0, "post": 0.0}
                for _ in range(cfg.K):
                    b = _rollout_bucket(model, cfg, rng, device, amp_dtype, eta, profile=profile)
                    if b["count"] > 0:
                        buckets.append(b)
                        ep_rew.append(b["ep_reward_mean"])
                        if profile and "prof" in b:
                            for pk, pv in b["prof"].items():
                                prof_sums[pk] += pv
                t_roll = time.perf_counter() - t_roll0
                if not buckets:
                    continue

                # Phase 2: Scale-Bucketed Clipped GRPO + Detached Critic Update
                t_ppo0 = time.perf_counter()
                model.train()
                step_mbs = 0
                kl_exceeded = False
                for _ in range(cfg.K_ppo):
                    order = list(range(len(buckets)))
                    rng.shuffle(order)
                    for b_idx in order:
                        bkt = buckets[b_idx]
                        n_tot = bkt["count"]
                        perm = torch.randperm(n_tot, device=device)
                        for start in range(0, n_tot, cfg.B_mb):
                            mb_idx = perm[start : start + cfg.B_mb]
                            if mb_idx.numel() < 2:
                                continue
                            step_mbs += 1
                            feat_mb = {
                                "C": bkt["C"][mb_idx],
                                "F": bkt["F"][mb_idx],
                                "E_tier": bkt["E_tier"],
                                "E_row": bkt["E_row"],
                                "E_bay": bkt["E_bay"][mb_idx],
                                "E_act": bkt["E_act"][mb_idx],
                                "tier_mask": bkt["tier_mask"][mb_idx],
                                "heights": bkt["heights"][mb_idx],
                                "target_idx": bkt["target_idx"][mb_idx],
                                "target_bay": bkt["target_bay"][mb_idx],
                                "valid_mask": bkt["valid_mask"][mb_idx],
                                "n_rem": bkt["n_rem"][mb_idx],
                            }
                            act_mb = bkt["actions"][mb_idx]
                            old_logp_mb = bkt["old_logp"][mb_idx]
                            adv_mb = bkt["adv"][mb_idx]
                            y_mb = bkt["y_target"][mb_idx]

                            optimizer.zero_grad(set_to_none=True)
                            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                                out = model(feat_mb)
                                logits = out["logits"]
                                log_probs = F.log_softmax(logits, dim=-1)
                                probs = log_probs.exp()
                                new_logp = log_probs.gather(1, act_mb.unsqueeze(-1)).squeeze(-1)
                                entropy = -(probs * log_probs).sum(dim=-1).mean()

                                ratio = torch.exp(new_logp - old_logp_mb)
                                surr1 = ratio * adv_mb
                                surr2 = torch.clamp(ratio, 1.0 - cfg.eps_clip, 1.0 + cfg.eps_clip) * adv_mb
                                loss_actor = -torch.min(surr1, surr2).mean() - c_ent * entropy
                                loss_critic = F.smooth_l1_loss(out["v_rate"], y_mb)
                                loss = loss_actor + cfg.c_val * loss_critic

                            if scaler is not None:
                                scaler.scale(loss).backward()
                                scaler.unscale_(optimizer)
                                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                loss.backward()
                                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                                optimizer.step()

                            with torch.no_grad():
                                log_ratio = new_logp - old_logp_mb
                                approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                                clip_frac_t = ((ratio - 1.0).abs() > cfg.eps_clip).float().mean()
                                la_v, lc_v, ent_v, approx_kl, clip_frac = torch.stack([
                                    loss_actor.detach().float(),
                                    loss_critic.detach().float(),
                                    entropy.detach().float(),
                                    approx_kl_t.float(),
                                    clip_frac_t.float(),
                                ]).tolist()
                            ep_actor_l.append(la_v)
                            ep_critic_l.append(lc_v)
                            ep_ent.append(ent_v)
                            ep_kl.append(approx_kl)
                            ep_clip.append(clip_frac)
                            if approx_kl > 0.03:
                                kl_exceeded = True
                                break
                        if kl_exceeded:
                            break
                    if kl_exceeded:
                        break

                t_ppo = time.perf_counter() - t_ppo0
                if profile or step_idx % 5 == 0 or step_idx == 1:
                    avg_ts = float(np.mean([b["t_steps"] for b in buckets]))
                    vram_now = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
                    prof_str = (
                        f" [feat={prof_sums['feat']:.2f}s model={prof_sums['model']:.2f}s "
                        f"step={prof_sums['step']:.2f}s post={prof_sums['post']:.2f}s]"
                        if profile
                        else ""
                    )
                    print(
                        f"  [Ep {epoch:3d}/{cfg.epochs} | Step {step_idx:3d}/{cfg.steps_per_epoch}] "
                        f"dt={time.perf_counter() - ep_t0:.1f}s (roll={t_roll:.2f}s ppo={t_ppo:.2f}s){prof_str} | "
                        f"max_T={avg_ts:.0f} | mbs={step_mbs} | "
                        f"L_a={ep_actor_l[-1]:.4f} L_c={ep_critic_l[-1]:.4f} H={ep_ent[-1]:.3f} clip={ep_clip[-1]:.3f} | VRAM={vram_now:.2f}GB",
                        flush=True,
                    )

            if interrupted_mid:
                print(f"[Stop] Interrupted mid-epoch {epoch}; last completed epoch = {last_completed_epoch}", flush=True)
                break

            scheduler.step()
            ep_sec = time.perf_counter() - ep_t0
            epoch_times.append(ep_sec)
            last_completed_epoch = epoch
            peak_vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0

            do_val = ((cfg.steps_per_epoch >= 50) or (cfg.val_every < cfg.epochs)) and (
                (epoch == 1) or (epoch % cfg.val_every == 0) or (epoch == cfg.epochs)
            )
            val_shin = float("nan")
            val_valid = float("nan")
            if do_val and val_batches:
                v_res = evaluate_heldout_val(
                    model, val_batches, cfg.crane, online_H=cfg.online_H, ablation=cfg.ablation, amp_dtype=amp_dtype
                )
                val_shin = v_res["gap_shin"]
                val_valid = v_res["gap_valid"]
                last_val_metrics = {
                    "val_gap_shin": val_shin,
                    "val_gap_valid": val_valid,
                }
                if val_shin < best_val - cfg.min_delta:
                    best_val = val_shin
                    best_epoch = epoch
                    no_improve_checks = 0
                    _atomic_torch_save({
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "best_val": best_val,
                        "best_epoch": best_epoch,
                        "ablation": asdict(cfg.ablation),
                        "model_cfg": asdict(cfg.model),
                        "online_H": cfg.online_H,
                        "horizon_diverse": cfg.horizon_diverse,
                    }, out_dir / "best.pt")
                    _mirror_file_atomic(out_dir / "best.pt", drive_dir)
                elif epoch >= cfg.min_epochs:
                    no_improve_checks += 1

                if cfg.patience > 0 and epoch >= cfg.min_epochs and no_improve_checks >= cfg.patience:
                    early_stopped = True

            if (epoch % cfg.save_every == 0) or (epoch == cfg.epochs) or early_stopped or _time_limit_hit():
                _atomic_torch_save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "py_rng": rng.getstate(),
                    "np_rng": np.random.get_state(),
                    "torch_rng": torch.random.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    "best_val": best_val,
                    "best_epoch": best_epoch,
                    "no_improve_checks": no_improve_checks,
                    "ablation": asdict(cfg.ablation),
                    "model_cfg": asdict(cfg.model),
                    "online_H": cfg.online_H,
                    "horizon_diverse": cfg.horizon_diverse,
                }, out_dir / "latest.pt")
                _mirror_file_atomic(out_dir / "latest.pt", drive_dir)

            rew_m = float(np.mean(ep_rew)) if ep_rew else 0.0
            la = float(np.mean(ep_actor_l)) if ep_actor_l else 0.0
            lc = float(np.mean(ep_critic_l)) if ep_critic_l else 0.0
            ent = float(np.mean(ep_ent)) if ep_ent else 0.0
            kl_m = float(np.mean(ep_kl)) if ep_kl else 0.0
            cf = float(np.mean(ep_clip)) if ep_clip else 0.0
            lr_now = float(scheduler.get_last_lr()[0])

            with csv_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    epoch, round(ep_sec, 2), round(eta, 4), round(c_ent, 5), f"{lr_now:.6e}",
                    round(rew_m, 4), round(la, 5), round(lc, 5), round(ent, 4), round(kl_m, 5), round(cf, 4),
                    "" if math.isnan(val_shin) else round(val_shin, 3),
                    "" if math.isnan(val_valid) else round(val_valid, 3),
                    "" if best_val >= 1e9 else round(best_val, 3),
                    round(peak_vram, 3),
                ])
            _mirror_file_atomic(csv_path, drive_dir)

            val_str = (
                f" | Val={val_shin:.2f}% (best={best_val:.2f}%@ep{best_epoch}, pat={no_improve_checks}/{cfg.patience})"
                if not math.isnan(val_shin)
                else ""
            )
            print(
                f"[Ep {epoch:3d}/{cfg.epochs}] {ep_sec:.1f}s | eta={eta:.2f} | R={rew_m:.2f} L_a={la:.4f} L_c={lc:.4f} "
                f"H={ent:.3f} kl={kl_m:.4f} clip={cf:.3f}{val_str} | VRAM={peak_vram:.2f}GB",
                flush=True,
            )

            if early_stopped:
                print(
                    f"[EarlyStop] No val improvement >= {cfg.min_delta:.2f}pp for {no_improve_checks} checks "
                    f"(min_epochs={cfg.min_epochs}); stopping cleanly at epoch {epoch} (best_val={best_val:.3f}% @ ep {best_epoch}).",
                    flush=True,
                )
                break

            if _time_limit_hit() and epoch < cfg.epochs:
                print(f"[Stop] Time limit / signal reached cleanly after epoch {epoch}/{cfg.epochs}.", flush=True)
                break
    finally:
        for sig, h in prev_handlers.items():
            try:
                signal.signal(sig, h)
            except (ValueError, OSError):
                pass

    completed = (last_completed_epoch >= cfg.epochs) or early_stopped
    if early_stopped:
        stop_reason = "early_stopped"
    elif last_completed_epoch >= cfg.epochs:
        stop_reason = "completed"
    elif stop_requested[0]:
        stop_reason = "signal"
    else:
        stop_reason = "time_limit"

    best_ckpt_path = out_dir / "best.pt"
    if completed and best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model"])

    result = {
        "job_name": cfg.name,
        "gate": "train",
        "seed": cfg.seed,
        "ablation": cfg.ablation.tag(),
        "scale_mode": cfg.scale_mode,
        "online_H": cfg.online_H,
        "horizon_diverse": cfg.horizon_diverse,
        "eta_max": cfg.eta_max,
        "gpu": gpu_name,
        "params": param_info["total"],
        "last_epoch": int(last_completed_epoch),
        "target_epochs": int(cfg.epochs),
        "best_epoch": int(best_epoch),
        "best_checkpoint": str(best_ckpt_path) if best_ckpt_path.exists() else "",
        "early_stopped": bool(early_stopped),
        "completed": bool(completed),
        "interrupted": bool(not completed),
        "stop_reason": stop_reason,
        "sec_per_epoch": round(float(np.mean(epoch_times)) if epoch_times else 0.0, 2),
        "peak_vram_gb": round((torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0, 3),
        "metrics": {
            "val_gap_shin": round(last_val_metrics.get("val_gap_shin", 0.0), 3),
            "val_gap_valid": round(last_val_metrics.get("val_gap_valid", 0.0), 3),
            "best_val_gap_shin": round(best_val, 3) if best_val < 1e9 else 0.0,
            "best_epoch": int(best_epoch),
        },
        "ok": True,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _mirror_file_atomic(out_dir / "result.json", drive_dir)
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train HiPhy-GT")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--steps-per-epoch", type=int, default=40)
    p.add_argument("--k-buckets", type=int, default=1)
    p.add_argument("--d-inst", type=int, default=64)
    p.add_argument("--m-rollouts", type=int, default=8)
    p.add_argument("--b-mb", type=int, default=4096)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--c-ent-start", type=float, default=0.015)
    p.add_argument("--c-ent-end", type=float, default=0.002)
    p.add_argument("--eta-max", type=float, default=0.3)
    p.add_argument("--e-warm", type=int, default=5)
    p.add_argument("--e-ramp", type=int, default=10)
    p.add_argument("--scale-mode", type=str, default="fair", choices=["fair", "ext"])
    p.add_argument("--online-H", type=int, default=None)
    p.add_argument("--horizon-diverse", action="store_true")
    p.add_argument("--no-tau0-delta-rel", action="store_true")
    p.add_argument("--pure-raw-order", action="store_true")
    p.add_argument("--no-coupling", action="store_true")
    p.add_argument("--use-lstm-level0", action="store_true")
    p.add_argument("--use-flat-mha", action="store_true")
    p.add_argument("--name", type=str, default="hiphy-gt")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--lr-t-max", type=int, default=None)
    p.add_argument("--save-every", type=int, default=1)
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--val-seed", type=int, default=999999)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--min-delta", type=float, default=0.03)
    p.add_argument("--min-epochs", type=int, default=35)
    p.add_argument("--max-wall-min", type=float, default=0.0)
    p.add_argument("--drive-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    abl = AblationConfig(
        no_tau0_delta_rel=args.no_tau0_delta_rel,
        pure_raw_order=args.pure_raw_order,
        no_coupling=args.no_coupling,
        use_lstm_level0=args.use_lstm_level0,
        use_flat_mha=args.use_flat_mha,
    )
    cfg = TrainConfig(
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        K=args.k_buckets,
        D=args.d_inst,
        M=args.m_rollouts,
        B_mb=args.b_mb,
        seed=args.seed,
        lr=args.lr,
        c_ent_start=args.c_ent_start,
        c_ent_end=args.c_ent_end,
        eta_max=args.eta_max,
        E_warm=args.e_warm,
        E_ramp=args.e_ramp,
        scale_mode=args.scale_mode,
        online_H=args.online_H,
        horizon_diverse=args.horizon_diverse,
        val_every=args.val_every,
        save_every=args.save_every,
        val_seed=args.val_seed,
        patience=args.patience,
        min_delta=args.min_delta,
        min_epochs=args.min_epochs,
        name=args.name,
        ablation=abl,
    )
    out_dir = Path(args.out_dir or os.environ.get("RGX_OUTPUT_DIR", "outputs"))
    resume_p = Path(args.resume) if args.resume else None
    drive_p = Path(args.drive_dir) if args.drive_dir else None
    res = train_loop(cfg, out_dir, resume_path=resume_p, lr_t_max=args.lr_t_max, profile=args.profile, max_wall_min=args.max_wall_min, drive_dir=drive_p)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
