"""Classical CRP baselines: Lin (2015), Leveling (2017), and Greedy-Regret (Corollary 1)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from .config import CraneParams
from .env import BatchedCRPEnv


def _travel(b1: int, r1_1b: int, b2: int, r2_1b: int, crane: CraneParams) -> float:
    bay_c = (crane.gamma_acc + crane.gamma_bay * abs(b1 - b2)) if b1 != b2 else 0.0
    return bay_c + crane.gamma_row * abs(r1_1b - r2_1b)


def run_lin2015(
    yard_t: torch.Tensor,
    crane: CraneParams | None = None,
    online_H: int | None = None,
    restricted: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Lin et al. (2015) heuristic (P_r=30, P_b=300) matching external/CRP_RL/baselines/lin2015.py."""
    t0 = time.perf_counter()
    c = crane or CraneParams()
    pr, pb = 30.0, 300.0
    rng = np.random.default_rng(seed)

    # yard_t: (1, B, R, T) or (B, R, T)
    arr = yard_t.squeeze(0).cpu().numpy().astype(np.int32).copy()
    B, R, T = arr.shape
    S = B * R
    flat = arr.reshape(S, T)
    n_init = int((flat > 0).sum())

    curr_bay = -1
    curr_row = -1
    total_time = 0.0
    relocs = 0
    cross_bay = 0
    well_loc = 0
    bay_coloc = 0

    def heights() -> np.ndarray:
        return (flat > 0).sum(axis=1)

    def clear_exposed() -> None:
        nonlocal curr_bay, curr_row, total_time
        while True:
            h = heights()
            n_rem = int(h.sum())
            if n_rem == 0:
                break
            inf_v = n_init + 100
            mins = np.where(flat > 0, flat, inf_v).min(axis=1)
            tgt = int(np.argmin(mins))
            th = int(h[tgt])
            if th == 0 or flat[tgt, th - 1] != 1:
                break
            tb = tgt // R + 1
            tr = tgt % R + 1
            if curr_bay == -1:
                curr_bay, curr_row = tb, tr
            total_time += _travel(curr_bay, curr_row, tb, tr, c) + c.gamma_row * tr + c.gamma_pd
            curr_bay, curr_row = tb, 0
            flat[tgt, th - 1] = 0
            flat[flat > 0] -= 1

    def move_block(src: int, dst: int) -> None:
        nonlocal curr_bay, curr_row, total_time, relocs, cross_bay, well_loc, bay_coloc
        h = heights()
        sh = int(h[src])
        dh = int(h[dst])
        sb, sr = src // R + 1, src % R + 1
        db, dr = dst // R + 1, dst % R + 1
        if curr_bay == -1:
            curr_bay, curr_row = sb, sr
        total_time += _travel(curr_bay, curr_row, sb, sr, c) + _travel(sb, sr, db, dr, c) + c.gamma_pd
        curr_bay, curr_row = db, dr
        blk = int(flat[src, sh - 1])
        # Behavioral metrics
        dst_col = flat[dst]
        inf_v = n_init + 100
        dst_min = int(np.where(dst_col > 0, dst_col, inf_v).min()) if dh > 0 else inf_v
        if dh == 0 or dst_min > blk:
            well_loc += 1
        if db != sb:
            cross_bay += 1
            pb_idx = -1
            nb_idx = -1
            if blk > 1:
                m_prev = (flat == (blk - 1)).any(axis=1)
                if m_prev.any():
                    pb_idx = int(np.argmax(m_prev)) // R + 1
            m_next = (flat == (blk + 1)).any(axis=1)
            if m_next.any():
                nb_idx = int(np.argmax(m_next)) // R + 1
            if db == pb_idx or db == nb_idx:
                bay_coloc += 1
        flat[src, sh - 1] = 0
        flat[dst, dh] = blk
        relocs += 1

    while True:
        clear_exposed()
        h = heights()
        n_rem = int(h.sum())
        if n_rem == 0:
            break

        masked = flat.copy()
        if online_H is not None:
            masked[masked > online_H] = online_H + 1

        valid_stacks = h < T
        top_prio = np.where(h > 0, masked[np.arange(S), np.maximum(h - 1, 0)], n_init * 10)
        inf_v = n_init * 10
        min_prio = np.where(masked > 0, masked, inf_v).min(axis=1)
        tgt = int(np.argmin(min_prio))
        tgt_top = top_prio[tgt]
        tb = tgt // R + 1

        ideal = (min_prio > tgt_top) & valid_stacks
        if ideal.any():
            indices = np.arange(S)
            rows_1b = indices % R + 1
            bays_1b = indices // R + 1
            ssi = min_prio.astype(np.float64) + pr * rows_1b + pb * np.abs(bays_1b - tb)
            valid_ssi = np.where(ideal, ssi, np.inf)
            min_ssi = valid_ssi.min()
            ties = np.flatnonzero(valid_ssi == min_ssi)
            dst = int(ties[int(rng.integers(0, len(ties)))])

            if not restricted:
                while T - int(h[dst]) >= 2:
                    vx = np.where(masked > 0, masked.astype(np.float64), np.inf)
                    nonempty = h > 0
                    vx[np.arange(S)[nonempty], h[nonempty] - 1] = np.inf
                    min_below_top = vx.min(axis=1)
                    cand = (
                        (min_below_top < top_prio)
                        & (tgt_top < top_prio)
                        & (min_prio[dst] - 5 < top_prio)
                        & (top_prio < min_prio[dst])
                    )
                    if not cand.any():
                        break
                    max_tp = top_prio[cand].max()
                    src = int(np.flatnonzero(cand & (top_prio == max_tp))[0])
                    move_block(src, dst)
                    h = heights()
                    masked = flat.copy()
                    if online_H is not None:
                        masked[masked > online_H] = online_H + 1
                    top_prio = np.where(h > 0, masked[np.arange(S), np.maximum(h - 1, 0)], n_init * 10)
                    min_prio = np.where(masked > 0, masked, inf_v).min(axis=1)

            move_block(tgt, dst)
        else:
            cand = valid_stacks.copy()
            cand[tgt] = False
            max_min = min_prio[cand].max()
            best_cands = np.flatnonzero(cand & (min_prio == max_min))
            if online_H is not None and len(best_cands) > 1:
                tr = tgt % R + 1
                costs = np.array([_travel(tb, tr, int(idx) // R + 1, int(idx) % R + 1, c) for idx in best_cands])
                min_c = costs.min()
                cties = best_cands[costs == min_c]
                dst = int(cties[int(rng.integers(0, len(cties)))])
            else:
                dst = int(best_cands[0])
            move_block(tgt, dst)

    runtime = time.perf_counter() - t0
    return {
        "w": float(total_time),
        "relocations": int(relocs),
        "cross_bay": int(cross_bay),
        "well_located": int(well_loc),
        "bay_coloc": int(bay_coloc),
        "runtime_s": float(runtime),
    }


def run_greedy_regret(
    yard_t: torch.Tensor,
    crane: CraneParams | None = None,
    online_H: int | None = None,
) -> dict[str, Any]:
    """Run Corollary 1 Greedy-Regret: argmin rho_1step (tie-break by shortest travel time)."""
    t0 = time.perf_counter()
    env = BatchedCRPEnv(yard_t, crane=crane)
    S = env.B * env.R
    max_steps = min(S * env.T * env.T, 3 * env.n_init + 500)
    for _ in range(max_steps):
        if env.done.all():
            break
        phys = env.compute_rho_1step(online_H=online_H)
        rho = phys["rho_1step"].view(env.E, S)
        d_rel = phys["delta_rel"].view(env.E, S)
        valid = env.valid_action_mask()
        score = rho + 1e-6 * (d_rel / env.crane.tau0)
        score = score.masked_fill(~valid, 1e12)
        actions = score.argmin(dim=-1)
        env.step(actions)
    runtime = time.perf_counter() - t0
    return {
        "w": env.total_time.cpu().numpy().tolist(),
        "solved": env.done.cpu().numpy().tolist(),
        "relocations": env.relocations.cpu().numpy().tolist(),
        "cross_bay": env.cross_bay_relocs.cpu().numpy().tolist(),
        "well_located": env.well_located_relocs.cpu().numpy().tolist(),
        "bay_coloc": env.bay_coloc_relocs.cpu().numpy().tolist(),
        "runtime_s": float(runtime),
    }


def run_leveling(
    yard_t: torch.Tensor,
    crane: CraneParams | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Leveling (Zehendner et al., 2017) with same-bay preference (Shin-2026 Sec. 5.2.5)."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=yard_t.device).manual_seed(seed)
    env = BatchedCRPEnv(yard_t, crane=crane)
    S = env.B * env.R
    bay_grid = torch.arange(env.B, device=env.device).view(1, env.B, 1).expand(env.E, env.B, env.R).reshape(env.E, S)
    max_steps = S * env.T * env.T
    for _ in range(max_steps):
        if env.done.all():
            break
        valid = env.valid_action_mask()
        h = env.heights.view(env.E, S).float()
        same_bay = bay_grid == env.target_bay.view(env.E, 1)
        same_valid = valid & same_bay
        use_same = same_valid.any(dim=-1, keepdim=True)
        pool_mask = torch.where(use_same, same_valid, valid)

        phys = env.compute_rho_1step()
        d_rel = phys["delta_rel"].view(env.E, S).float()
        noise = torch.rand((env.E, S), generator=gen, device=env.device) * 1e-7
        score = h * 1e4 + d_rel + noise
        score = score.masked_fill(~pool_mask, 1e12)
        actions = score.argmin(dim=-1)
        env.step(actions)
    runtime = time.perf_counter() - t0
    return {
        "w": env.total_time.cpu().numpy().tolist(),
        "relocations": env.relocations.cpu().numpy().tolist(),
        "cross_bay": env.cross_bay_relocs.cpu().numpy().tolist(),
        "well_located": env.well_located_relocs.cpu().numpy().tolist(),
        "bay_coloc": env.bay_coloc_relocs.cpu().numpy().tolist(),
        "runtime_s": float(runtime),
    }
