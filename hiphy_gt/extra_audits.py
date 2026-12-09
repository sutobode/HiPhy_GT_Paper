"""Zero-retrain Q1 audit benchmarks: Exact A* Optimality Audit & Yard Occupancy Sweep."""

from __future__ import annotations

import argparse
import heapq
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .baselines import run_greedy_regret, run_lin2015
from .config import CraneParams
from .env import BatchedCRPEnv, generate_random_yards
from .eval import load_model_from_ckpt
from .features import extract_features
from .vgbs import run_vgbs


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _travel_scalar(c: CraneParams, b1: int, r1_1b: int, b2: int, r2_1b: int) -> float:
    bay_c = (c.gamma_acc + c.gamma_bay * abs(b1 - b2)) if b1 != b2 else 0.0
    return bay_c + c.gamma_row * abs(r1_1b - r2_1b)


def _auto_retrieve_scalar(
    stacks: list[list[int]],
    pos: list[tuple[int, int] | None],
    next_target: int,
    n_init: int,
    cb: int,
    cr_1b: int,
    R: int,
    c: CraneParams,
) -> tuple[float, int, int, int, int, int]:
    """Mutate stacks/pos in-place to auto-retrieve all exposed targets; match BatchedCRPEnv."""
    cost = 0.0
    while next_target <= n_init:
        p = pos[next_target]
        if p is None:
            break
        tb, tr = p
        stk = stacks[tb * R + tr]
        if not stk or stk[-1] != next_target:
            break
        cost += _travel_scalar(c, cb, cr_1b, tb, tr + 1)
        cost += c.gamma_row * float(tr + 1) + c.gamma_pd
        stk.pop()
        pos[next_target] = None
        cb = tb
        cr_1b = 0
        next_target += 1

    if next_target > n_init:
        return cost, next_target, cb, cr_1b, 0, 0
    tb, tr = pos[next_target]  # type: ignore[misc]
    cost += _travel_scalar(c, cb, cr_1b, tb, tr + 1)
    return cost, next_target, tb, tr + 1, tb, tr


def _count_mandatory_scalar(stacks: list[list[int]]) -> int:
    m = 0
    for stk in stacks:
        if len(stk) <= 1:
            continue
        pref_min = stk[0]
        for v in stk[1:]:
            if pref_min < v:
                m += 1
            else:
                pref_min = v
    return m


def _admissible_h(stacks: list[list[int]], next_target: int, n_init: int, c: CraneParams) -> float:
    """Provably admissible A* lower bound on remaining cost for any valid move sequence."""
    n_rem = n_init - next_target + 1
    if n_rem <= 0:
        return 0.0
    m_count = _count_mandatory_scalar(stacks)
    min_step = min(c.gamma_row, c.gamma_acc + c.gamma_bay)
    retrieval_floor = n_rem * (c.gamma_pd + c.gamma_row) + max(0, n_rem - 1) * min_step
    relocation_floor = m_count * (c.gamma_pd + min_step)
    return float(retrieval_floor + relocation_floor)


def solve_exact_astar(
    yard_np: np.ndarray,
    crane: CraneParams | None = None,
    max_expansions: int = 400000,
    verify_replay: bool = False,
) -> dict[str, Any]:
    """Solve a small CRP instance to provable optimality using admissible A* search."""
    c = crane or CraneParams()
    B, R, T = yard_np.shape
    S = B * R
    n_init = int((yard_np > 0).sum())

    # Reference bounds from BatchedCRPEnv
    yt = torch.from_numpy(yard_np).unsqueeze(0).to(torch.int32)
    env_ref = BatchedCRPEnv(yt, crane=c, auto_clear=False)
    lb_v_t, lb_s_t, _, m_t = env_ref.compute_lb_components()
    lb_valid = float(lb_v_t[0].item())
    lb_shin = float(lb_s_t[0].item())
    m_init = int(m_t[0].item())

    stacks0: list[list[int]] = []
    pos0: list[tuple[int, int] | None] = [None] * (n_init + 1)
    for b in range(B):
        for r in range(R):
            col = [int(v) for v in yard_np[b, r] if v > 0]
            stacks0.append(col)
            for v in col:
                pos0[v] = (b, r)

    if n_init == 0:
        return {
            "w_opt": 0.0,
            "relocations_opt": 0,
            "expansions": 0,
            "exact": True,
            "lb_valid": lb_valid,
            "lb_shin": lb_shin,
            "m_init": m_init,
            "lb_valid_ok": True,
            "lb_shin_violated": False,
        }

    tb0, tr0 = pos0[1]  # type: ignore[misc]
    init_cost, next0, cb0, cr0, tb0, tr0 = _auto_retrieve_scalar(
        stacks0, pos0, 1, n_init, tb0, tr0 + 1, R, c
    )

    if next0 > n_init:
        return {
            "w_opt": float(init_cost),
            "relocations_opt": 0,
            "expansions": 0,
            "exact": True,
            "lb_valid": lb_valid,
            "lb_shin": lb_shin,
            "m_init": m_init,
            "lb_valid_ok": lb_valid <= init_cost + 1e-6,
            "lb_shin_violated": lb_shin > init_cost + 1e-6,
        }

    def _encode(stks: list[list[int]], nt: int, cb: int, cr: int) -> tuple[Any, ...]:
        return (tuple(tuple(s) for s in stks), nt, cb, cr)

    start_key = _encode(stacks0, next0, cb0, cr0)
    h0 = _admissible_h(stacks0, next0, n_init, c)
    # Heap item: (f, g, tie_idx, stacks_tuple, next_target, cb, cr_1b, tb, tr, relocs, actions_tuple)
    pq: list[tuple[float, float, int, tuple[tuple[int, ...], ...], int, int, int, int, int, int, tuple[int, ...]]] = []
    tie = 0
    heapq.heappush(pq, (init_cost + h0, init_cost, tie, start_key[0], next0, cb0, cr0, tb0, tr0, 0, ()))
    best_g: dict[tuple[Any, ...], float] = {start_key: init_cost}
    expansions = 0

    while pq and expansions < max_expansions:
        f_cur, g_cur, _, stks_t, nt, cb, cr_1b, tb, tr, relocs, act_seq = heapq.heappop(pq)
        state_key = (stks_t, nt, cb, cr_1b)
        if g_cur > best_g.get(state_key, float("inf")) + 1e-9:
            continue
        if nt > n_init:
            if verify_replay:
                env_chk = BatchedCRPEnv(yt, crane=c, auto_clear=True)
                for a in act_seq:
                    env_chk.step(torch.tensor([a], dtype=torch.long), check_valid=True, track_metrics=False)
                assert env_chk.done[0].item(), "A* replay did not reach done"
                w_chk = float(env_chk.total_time[0].item())
                assert abs(w_chk - g_cur) < 1e-6, f"A* vs Env mismatch: {g_cur} vs {w_chk}"
            return {
                "w_opt": float(g_cur),
                "relocations_opt": int(relocs),
                "expansions": int(expansions),
                "exact": True,
                "lb_valid": lb_valid,
                "lb_shin": lb_shin,
                "m_init": m_init,
                "lb_valid_ok": lb_valid <= g_cur + 1e-6,
                "lb_shin_violated": lb_shin > g_cur + 1e-6,
            }

        expansions += 1
        src_s = tb * R + tr
        c_to_src = _travel_scalar(c, cb, cr_1b, tb, tr + 1)

        for dst_s in range(S):
            if dst_s == src_s or len(stks_t[dst_s]) >= T:
                continue
            dst_b = dst_s // R
            dst_r = dst_s % R
            c_carry = _travel_scalar(c, tb, tr + 1, dst_b, dst_r + 1) + c.gamma_pd

            stks_new = [list(col) for col in stks_t]
            blk = stks_new[src_s].pop()
            stks_new[dst_s].append(blk)

            pos_new: list[tuple[int, int] | None] = [None] * (n_init + 1)
            for s_idx, col in enumerate(stks_new):
                sb, sr = s_idx // R, s_idx % R
                for val in col:
                    pos_new[val] = (sb, sr)

            ret_c, nt_new, cb_new, cr_new, tb_new, tr_new = _auto_retrieve_scalar(
                stks_new, pos_new, nt, n_init, dst_b, dst_r + 1, R, c
            )
            g_new = g_cur + c_to_src + c_carry + ret_c
            stks_new_t = tuple(tuple(col) for col in stks_new)
            next_key = (stks_new_t, nt_new, cb_new, cr_new)
            if g_new + 1e-9 < best_g.get(next_key, float("inf")):
                best_g[next_key] = g_new
                h_new = _admissible_h(stks_new, nt_new, n_init, c)
                tie += 1
                heapq.heappush(
                    pq,
                    (
                        g_new + h_new,
                        g_new,
                        tie,
                        stks_new_t,
                        nt_new,
                        cb_new,
                        cr_new,
                        tb_new,
                        tr_new,
                        relocs + 1,
                        act_seq + (dst_s,),
                    ),
                )

    return {
        "w_opt": None,
        "relocations_opt": None,
        "expansions": int(expansions),
        "exact": False,
        "lb_valid": lb_valid,
        "lb_shin": lb_shin,
        "m_init": m_init,
        "lb_valid_ok": None,
        "lb_shin_violated": None,
    }


def _gen_seeded_yards(n_inst: int, B: int, R: int, T: int, N: int, seed: int) -> torch.Tensor:
    cpu_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    try:
        return generate_random_yards(n_inst, N, B, R, T, device="cpu", inst_type="random")
    finally:
        torch.random.set_rng_state(cpu_state)


def build_exact_audit_instances(seed: int = 202601) -> list[dict[str, Any]]:
    """Generate 20 unseen compact instances (10 single-bay + 10 multi-bay) for Exact A* audit."""
    specs = [
        ("B1_R5_T4_N12", 10, 1, 5, 4, 12, seed),
        ("B2_R4_T4_N13", 10, 2, 4, 4, 13, seed + 1),
    ]
    out: list[dict[str, Any]] = []
    for label, count, B, R, T, N, sd in specs:
        yards = _gen_seeded_yards(count, B, R, T, N, sd)
        for i in range(count):
            out.append({
                "instance": f"{label}_{i+1:02d}",
                "scale": label,
                "B": B, "R": R, "T": T, "N": N,
                "yard": yards[i : i + 1],
            })
    return out


def build_occupancy_sweep_instances(seed: int = 202602) -> dict[str, torch.Tensor]:
    """Generate 5 occupancy levels x 20 instances on (B=4, R=10, T=6) (240 slots)."""
    levels = [
        ("60%", 144, seed),
        ("70%", 168, seed + 1),
        ("80%", 192, seed + 2),
        ("85%", 204, seed + 3),
        ("90%", 216, seed + 4),
    ]
    return {lbl: _gen_seeded_yards(20, 4, 10, 6, n_cont, sd) for lbl, n_cont, sd in levels}


@torch.no_grad()
def _eval_hiphy_batch(
    model: Any,
    yards: torch.Tensor,
    crane: CraneParams,
    amp_dtype: torch.dtype | None = None,
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    y_dev = yards.to(device)
    env = BatchedCRPEnv(y_dev, crane=crane, auto_clear=False)
    lb_v_arr, lb_s_arr, _, _ = env.compute_lb_components()
    lb_v_np = lb_v_arr.cpu().numpy()
    lb_s_np = lb_s_arr.cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    env.total_time += env.auto_retrieve()
    max_steps = env.B * env.R * env.T * env.T
    for _ in range(max_steps):
        if env.done.all():
            break
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            feat = extract_features(env, ablation=model.ablation)
            out = model(feat)
        act = out["logits"].argmax(dim=-1)
        env.step(act)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    rt_each = (time.perf_counter() - t0) / max(1, yards.shape[0])

    ws = env.total_time.cpu().numpy()
    rels = env.relocations.cpu().numpy()
    xbs = env.cross_bay_relocs.cpu().numpy()
    wls = env.well_located_relocs.cpu().numpy()
    recs: list[dict[str, Any]] = []
    for i in range(yards.shape[0]):
        w = float(ws[i])
        lb_v = float(lb_v_np[i])
        lb_s = float(lb_s_np[i])
        rel = int(rels[i])
        xb = int(xbs[i])
        wl = int(wls[i])
        recs.append({
            "w": w,
            "lb_valid": lb_v,
            "lb_shin": lb_s,
            "gap_valid": 100.0 * (w - lb_v) / lb_v,
            "gap_shin": 100.0 * (w - lb_s) / lb_s,
            "relocations": rel,
            "cross_bay": xb,
            "well_located": wl,
            "cross_bay_pct": (100.0 * xb / rel) if rel > 0 else 0.0,
            "well_located_pct": (100.0 * wl / rel) if rel > 0 else 100.0,
            "runtime_s": rt_each,
        })
    return recs


@torch.no_grad()
def _eval_shin_batch(
    shin_model: Any,
    yards: torch.Tensor,
    crane: CraneParams,
) -> list[dict[str, Any]]:
    device = next(shin_model.parameters()).device
    y_dev = yards.to(device)
    env = BatchedCRPEnv(y_dev, crane=crane, auto_clear=False)
    lb_v_arr, lb_s_arr, _, _ = env.compute_lb_components()
    lb_v_np = lb_v_arr.cpu().numpy()
    lb_s_np = lb_s_arr.cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    env.total_time += env.auto_retrieve()
    max_steps = env.S * env.T * env.T
    for _ in range(max_steps):
        if env.done.all():
            break
        logits = shin_model.decoder.compute_logits(env, eval_online_H=None)
        act = logits.argmax(dim=-1)
        env.step(act)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    rt_each = (time.perf_counter() - t0) / max(1, yards.shape[0])

    ws = env.total_time.cpu().numpy()
    rels = env.relocations.cpu().numpy()
    xbs = env.cross_bay_relocs.cpu().numpy()
    wls = env.well_located_relocs.cpu().numpy()
    recs: list[dict[str, Any]] = []
    for i in range(yards.shape[0]):
        w = float(ws[i])
        lb_v = float(lb_v_np[i])
        lb_s = float(lb_s_np[i])
        rel = int(rels[i])
        xb = int(xbs[i])
        wl = int(wls[i])
        recs.append({
            "w": w,
            "lb_valid": lb_v,
            "lb_shin": lb_s,
            "gap_valid": 100.0 * (w - lb_v) / lb_v,
            "gap_shin": 100.0 * (w - lb_s) / lb_s,
            "relocations": rel,
            "cross_bay": xb,
            "well_located": wl,
            "cross_bay_pct": (100.0 * xb / rel) if rel > 0 else 0.0,
            "well_located_pct": (100.0 * wl / rel) if rel > 0 else 100.0,
            "runtime_s": rt_each,
        })
    return recs


def _eval_vgbs_list(
    model: Any,
    yards: torch.Tensor,
    crane: CraneParams,
    beam_width: int = 4,
    amp_dtype: torch.dtype | None = None,
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    recs: list[dict[str, Any]] = []
    for i in range(yards.shape[0]):
        yt = yards[i : i + 1].to(device)
        env = BatchedCRPEnv(yt, crane=crane, auto_clear=False)
        lb_v_t, lb_s_t, _, _ = env.compute_lb_components()
        lb_v = float(lb_v_t[0].item())
        lb_s = float(lb_s_t[0].item())
        res = run_vgbs(model, yt, crane, beam_width=beam_width, amp_dtype=amp_dtype)
        w = float(res["w"])
        rel = int(res["relocations"])
        xb = int(res["cross_bay"])
        wl = int(res["well_located"])
        recs.append({
            "w": w,
            "lb_valid": lb_v,
            "lb_shin": lb_s,
            "gap_valid": 100.0 * (w - lb_v) / lb_v,
            "gap_shin": 100.0 * (w - lb_s) / lb_s,
            "relocations": rel,
            "cross_bay": xb,
            "well_located": wl,
            "cross_bay_pct": (100.0 * xb / rel) if rel > 0 else 0.0,
            "well_located_pct": (100.0 * wl / rel) if rel > 0 else 100.0,
            "runtime_s": float(res["runtime_s"]),
        })
    return recs


def run_exact_optimality_audit(
    models: dict[str, Any],
    crane: CraneParams,
    shin_model: Any | None = None,
    vgbs_model: Any | None = None,
    beam_width: int = 4,
    amp_dtype: torch.dtype | None = None,
    max_expansions: int = 400000,
) -> dict[str, Any]:
    """Run Exact A* + compare HiPhy-GT, VGBS, Shin-2026, Greedy-Regret, Lin against global W*."""
    items = build_exact_audit_instances()
    by_scale: dict[str, list[dict[str, Any]]] = {}
    for idx, it in enumerate(items):
        by_scale.setdefault(it["scale"], []).append({"idx": idx, **it})

    # Precompute A* exact optimum for every instance
    astar_rows: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        y_np = it["yard"].squeeze(0).cpu().numpy()
        res = solve_exact_astar(y_np, crane=crane, max_expansions=max_expansions, verify_replay=(idx < 4))
        astar_rows.append({"instance": it["instance"], "scale": it["scale"], **res})

    method_recs: dict[str, list[dict[str, Any]]] = {}
    for m_name, model in models.items():
        all_r: list[dict[str, Any] | None] = [None] * len(items)
        for s_items in by_scale.values():
            batch_y = torch.cat([x["yard"] for x in s_items], dim=0)
            recs = _eval_hiphy_batch(model, batch_y, crane, amp_dtype=amp_dtype)
            for item, rec in zip(s_items, recs):
                all_r[item["idx"]] = rec
        method_recs[m_name] = [r for r in all_r if r is not None]

    if vgbs_model is not None:
        all_v: list[dict[str, Any] | None] = [None] * len(items)
        for s_items in by_scale.values():
            batch_y = torch.cat([x["yard"] for x in s_items], dim=0)
            recs = _eval_vgbs_list(vgbs_model, batch_y, crane, beam_width=beam_width, amp_dtype=amp_dtype)
            for item, rec in zip(s_items, recs):
                all_v[item["idx"]] = rec
        method_recs[f"VGBS_W{beam_width}"] = [r for r in all_v if r is not None]

    if shin_model is not None:
        all_s: list[dict[str, Any] | None] = [None] * len(items)
        for s_items in by_scale.values():
            batch_y = torch.cat([x["yard"] for x in s_items], dim=0)
            recs = _eval_shin_batch(shin_model, batch_y, crane)
            for item, rec in zip(s_items, recs):
                all_s[item["idx"]] = rec
        method_recs["Shin-2026"] = [r for r in all_s if r is not None]

    gr_recs: list[dict[str, Any]] = []
    lin_recs: list[dict[str, Any]] = []
    for it in items:
        y_cpu = it["yard"]
        env_tmp = BatchedCRPEnv(y_cpu, crane=crane, auto_clear=False)
        lb_v_t, lb_s_t, _, _ = env_tmp.compute_lb_components()
        lb_v = float(lb_v_t[0].item())
        lb_s = float(lb_s_t[0].item())
        gr = run_greedy_regret(y_cpu, crane=crane)
        w_gr = float(gr["w"][0])
        gr_recs.append({
            "w": w_gr, "lb_valid": lb_v, "lb_shin": lb_s,
            "gap_valid": 100.0 * (w_gr - lb_v) / lb_v,
            "gap_shin": 100.0 * (w_gr - lb_s) / lb_s,
            "relocations": int(gr["relocations"][0]),
        })
        ln = run_lin2015(y_cpu, crane=crane)
        w_ln = float(ln["w"])
        lin_recs.append({
            "w": w_ln, "lb_valid": lb_v, "lb_shin": lb_s,
            "gap_valid": 100.0 * (w_ln - lb_v) / lb_v,
            "gap_shin": 100.0 * (w_ln - lb_s) / lb_s,
            "relocations": int(ln["relocations"]),
        })
    method_recs["Greedy-Regret"] = gr_recs
    method_recs["Lin"] = lin_recs

    solved_idx = [i for i, r in enumerate(astar_rows) if r["exact"]]
    summary: dict[str, Any] = {
        "n_total": len(items),
        "n_exact_solved": len(solved_idx),
        "lb_valid_all_ok": all(bool(astar_rows[i]["lb_valid_ok"]) for i in solved_idx),
        "lb_shin_violation_count": sum(1 for i in solved_idx if astar_rows[i]["lb_shin_violated"]),
        "lb_valid_tightness_pct": float(np.mean([
            100.0 * (astar_rows[i]["w_opt"] - astar_rows[i]["lb_valid"]) / astar_rows[i]["lb_valid"]
            for i in solved_idx
        ])) if solved_idx else None,
        "lb_shin_tightness_pct": float(np.mean([
            100.0 * (astar_rows[i]["w_opt"] - astar_rows[i]["lb_shin"]) / astar_rows[i]["lb_shin"]
            for i in solved_idx
        ])) if solved_idx else None,
        "mean_expansions": float(np.mean([astar_rows[i]["expansions"] for i in solved_idx])) if solved_idx else None,
        "methods": {},
    }

    for m_name, recs in method_recs.items():
        gaps_opt = [100.0 * (recs[i]["w"] - astar_rows[i]["w_opt"]) / astar_rows[i]["w_opt"] for i in solved_idx]
        gaps_val = [recs[i]["gap_valid"] for i in solved_idx]
        gaps_sh = [recs[i]["gap_shin"] for i in solved_idx]
        exact_matches = sum(1 for g in gaps_opt if abs(g) < 1e-6)
        summary["methods"][m_name] = {
            "gap_to_opt_pct": float(np.mean(gaps_opt)) if gaps_opt else None,
            "max_gap_to_opt_pct": float(np.max(gaps_opt)) if gaps_opt else None,
            "exact_opt_matches": int(exact_matches),
            "mean_gap_valid": float(np.mean(gaps_val)) if gaps_val else None,
            "mean_gap_shin": float(np.mean(gaps_sh)) if gaps_sh else None,
            "mean_relocs": float(np.mean([recs[i]["relocations"] for i in solved_idx])) if solved_idx else None,
        }

    return {"instances": astar_rows, "methods": method_recs, "summary": summary}


def run_occupancy_sweep(
    models: dict[str, Any],
    crane: CraneParams,
    shin_model: Any | None = None,
    vgbs_model: Any | None = None,
    beam_width: int = 4,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Evaluate 60% -> 90% yard occupancy sweep across HiPhy-GT, VGBS, Shin-2026, Greedy-Regret, Lin."""
    sweep_batches = build_occupancy_sweep_instances()
    per_level: dict[str, Any] = {}
    for lbl, yards in sweep_batches.items():
        lvl_res: dict[str, list[dict[str, Any]]] = {}
        for m_name, model in models.items():
            lvl_res[m_name] = _eval_hiphy_batch(model, yards, crane, amp_dtype=amp_dtype)
        if vgbs_model is not None:
            lvl_res[f"VGBS_W{beam_width}"] = _eval_vgbs_list(vgbs_model, yards, crane, beam_width=beam_width, amp_dtype=amp_dtype)
        if shin_model is not None:
            lvl_res["Shin-2026"] = _eval_shin_batch(shin_model, yards, crane)

        gr = run_greedy_regret(yards, crane=crane)
        env_tmp = BatchedCRPEnv(yards, crane=crane, auto_clear=False)
        lb_v_arr, lb_s_arr, _, _ = env_tmp.compute_lb_components()
        lb_v_np = lb_v_arr.cpu().numpy()
        lb_s_np = lb_s_arr.cpu().numpy()
        gr_recs: list[dict[str, Any]] = []
        lin_recs: list[dict[str, Any]] = []
        for i in range(yards.shape[0]):
            lb_v, lb_s = float(lb_v_np[i]), float(lb_s_np[i])
            w_g = float(gr["w"][i])
            rel_g = int(gr["relocations"][i])
            xb_g = int(gr["cross_bay"][i])
            wl_g = int(gr["well_located"][i])
            gr_recs.append({
                "w": w_g, "lb_valid": lb_v, "lb_shin": lb_s,
                "gap_valid": 100.0 * (w_g - lb_v) / lb_v,
                "gap_shin": 100.0 * (w_g - lb_s) / lb_s,
                "relocations": rel_g,
                "cross_bay_pct": (100.0 * xb_g / rel_g) if rel_g > 0 else 0.0,
                "well_located_pct": (100.0 * wl_g / rel_g) if rel_g > 0 else 100.0,
            })
            ln = run_lin2015(yards[i : i + 1], crane=crane)
            w_l = float(ln["w"])
            rel_l = int(ln["relocations"])
            xb_l = int(ln["cross_bay"])
            wl_l = int(ln["well_located"])
            lin_recs.append({
                "w": w_l, "lb_valid": lb_v, "lb_shin": lb_s,
                "gap_valid": 100.0 * (w_l - lb_v) / lb_v,
                "gap_shin": 100.0 * (w_l - lb_s) / lb_s,
                "relocations": rel_l,
                "cross_bay_pct": (100.0 * xb_l / rel_l) if rel_l > 0 else 0.0,
                "well_located_pct": (100.0 * wl_l / rel_l) if rel_l > 0 else 100.0,
            })
        lvl_res["Greedy-Regret"] = gr_recs
        lvl_res["Lin"] = lin_recs

        summary_lvl: dict[str, Any] = {}
        for m_name, recs in lvl_res.items():
            summary_lvl[m_name] = {
                "mean_gap_shin": float(np.mean([r["gap_shin"] for r in recs])),
                "mean_gap_valid": float(np.mean([r["gap_valid"] for r in recs])),
                "mean_relocs": float(np.mean([r["relocations"] for r in recs])),
                "cross_bay_pct": float(np.mean([r["cross_bay_pct"] for r in recs])),
                "well_located_pct": float(np.mean([r["well_located_pct"] for r in recs])),
            }
        per_level[lbl] = {"records": lvl_res, "summary": summary_lvl}
    return per_level


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extra Q1 Audits: Exact Optimality & Yard Occupancy Sweep")
    p.add_argument("--fair-ckpts", nargs="+", required=True)
    p.add_argument("--out", default="outputs/extra_audits.json")
    p.add_argument("--run-exact", action="store_true")
    p.add_argument("--run-occupancy", action="store_true")
    p.add_argument("--include-shin", action="store_true")
    p.add_argument("--proposed-ckpt", default="")
    p.add_argument("--beam-width", type=int, default=4)
    p.add_argument("--max-expansions", type=int, default=400000)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if Path(args.out).is_file() and not args.force:
        print(f"[ExtraAudits] Cached output already exists at {args.out}; skipping.", flush=True)
        return
    if not args.run_exact and not args.run_occupancy:
        args.run_exact = True
        args.run_occupancy = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    crane = CraneParams()

    models: dict[str, Any] = {}
    for cp in args.fair_ckpts:
        pth = Path(cp)
        m, _ = load_model_from_ckpt(pth, device)
        models[pth.stem] = m

    shin_model = None
    if args.include_shin:
        from .shin_baseline import _resolve_shin_ckpts, load_shin_model
        root = Path(__file__).resolve().parents[1]
        if args.proposed_ckpt and Path(args.proposed_ckpt).is_file():
            prop_ckpt = Path(args.proposed_ckpt)
        else:
            prop_ckpt, _ = _resolve_shin_ckpts(root, args.proposed_ckpt, "")
        shin_model = load_shin_model(prop_ckpt, device, online=False)

    vgbs_model = next(iter(models.values())) if (device.type == "cuda" and models) else None

    out_payload: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    if args.run_exact:
        print("[ExtraAudits] Running Exact A* Optimality Audit (20 instances)...", flush=True)
        exact_res = run_exact_optimality_audit(
            models=models,
            crane=crane,
            shin_model=shin_model,
            vgbs_model=vgbs_model,
            beam_width=args.beam_width,
            amp_dtype=amp_dtype,
            max_expansions=args.max_expansions,
        )
        out_payload["exact_audit"] = exact_res
        print("[ExtraAudits] Exact Audit Summary:", json.dumps(exact_res["summary"], indent=2), flush=True)

    if args.run_occupancy:
        print("[ExtraAudits] Running Yard Occupancy Sweep (60% -> 90%, 100 instances)...", flush=True)
        occ_res = run_occupancy_sweep(
            models=models,
            crane=crane,
            shin_model=shin_model,
            vgbs_model=vgbs_model,
            beam_width=args.beam_width,
            amp_dtype=amp_dtype,
        )
        out_payload["occupancy_sweep"] = occ_res
        print(
            "[ExtraAudits] Occupancy Sweep Summary:",
            json.dumps({k: v["summary"] for k, v in occ_res.items()}, indent=2),
            flush=True,
        )

    _atomic_write_json(Path(args.out), out_payload)
    print(f"[ExtraAudits] Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
