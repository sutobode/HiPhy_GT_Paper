"""Lightweight post-training verification checks for the Machine Learning submission.

Implements three zero-retraining checks:
1. Quantitative attention dilution (Full HiPhy-GT vs. Abl-5 Flat MHA) on Suite 1-R + Suite 2 (210 instances).
2. Final-epoch checkpoint control (latest.pt vs. best.pt) across all 3 seeds on Suite 1-R, Suite 1-U, Suite 2.
3. Non-learned regret-guided beam search (GR-Beam, W=4, K=3, 60 s cap) on Suite 2 (160 instances).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .baselines import run_greedy_regret, run_leveling
from .config import CraneParams
from .env import BatchedCRPEnv, load_crp_instance, parse_crp_file
from .eval import eval_suite_batched, load_model_from_ckpt
from .features import extract_features
from .model import HiPhyGT
from .shin_baseline import load_shin_model


@dataclass
class _GRNode:
    yard_np: np.ndarray  # int16 (B, R, T)
    crane_bay: int
    crane_row_1b: int
    w_acc: float
    relocs: int
    cross_bay: int
    well_loc: int
    bay_coloc: int
    cand_acts: list[int]
    f_score: float = 0.0


def _env_from_gr_nodes(
    nodes: list[_GRNode],
    crane: CraneParams,
    device: torch.device,
) -> BatchedCRPEnv:
    yards = torch.from_numpy(np.stack([n.yard_np for n in nodes], axis=0)).to(device=device, dtype=torch.int32)
    env = BatchedCRPEnv(yards, crane=crane, auto_clear=False)
    env.crane_bay = torch.tensor([n.crane_bay for n in nodes], dtype=torch.long, device=device)
    env.crane_row_1b = torch.tensor([n.crane_row_1b for n in nodes], dtype=torch.long, device=device)
    env.total_time = torch.tensor([n.w_acc for n in nodes], dtype=torch.float64, device=device)
    env.relocations = torch.tensor([n.relocs for n in nodes], dtype=torch.int32, device=device)
    env.cross_bay_relocs = torch.tensor([n.cross_bay for n in nodes], dtype=torch.int32, device=device)
    env.well_located_relocs = torch.tensor([n.well_loc for n in nodes], dtype=torch.int32, device=device)
    env.bay_coloc_relocs = torch.tensor([n.bay_coloc for n in nodes], dtype=torch.int32, device=device)
    return env


def _topk_regret_actions(
    env: BatchedCRPEnv,
    branch_k: int,
) -> list[list[int]]:
    """Return top-branch_k lowest one-step regret feasible stack indices per batch element."""
    phys = env.compute_rho_1step(dtype=torch.float64)
    rho = phys["rho_1step"].view(env.E, env.S)
    d_rel = phys["delta_rel"].view(env.E, env.S)
    valid = env.valid_action_mask()
    score = rho + 1e-6 * (d_rel / env.crane.tau0)
    score = score.masked_fill(~valid, 1e18)
    k_use = min(branch_k, env.S)
    vals, idxs = torch.topk(score, k=k_use, dim=-1, largest=False)
    vals_np = vals.cpu().numpy()
    idxs_np = idxs.cpu().numpy()
    out: list[list[int]] = []
    for e in range(env.E):
        row = [int(idxs_np[e, j]) for j in range(k_use) if vals_np[e, j] < 1e17]
        if not row:
            # Fallback should not trigger on deadlock-free yards, kept for safety.
            v_indices = torch.nonzero(valid[e], as_tuple=False).view(-1)
            row = [int(v_indices[0].item())]
        out.append(row)
    return out


def run_greedy_regret_beam(
    yard_t: torch.Tensor,
    crane: CraneParams | None = None,
    beam_width: int = 4,
    branch_k: int = 3,
    time_limit_s: float = 60.0,
) -> dict[str, Any]:
    """Non-learned Regret-Guided Beam Search ranking nodes by f(S') = W_acc(S') + LB_MC(S')."""
    t0 = time.perf_counter()
    c = crane or CraneParams()
    device = yard_t.device

    init_env = BatchedCRPEnv(yard_t.to(device), crane=c, auto_clear=True)
    if init_env.done.all():
        return {
            "w": float(init_env.total_time[0].item()),
            "relocations": 0,
            "cross_bay": 0,
            "well_located": 0,
            "bay_coloc": 0,
            "runtime_s": float(time.perf_counter() - t0),
            "timed_out": False,
        }

    root_acts = _topk_regret_actions(init_env, branch_k)
    root = _GRNode(
        yard_np=init_env.rel_yard()[0].cpu().numpy().astype(np.int16),
        crane_bay=int(init_env.crane_bay[0].item()),
        crane_row_1b=int(init_env.crane_row_1b[0].item()),
        w_acc=float(init_env.total_time[0].item()),
        relocs=0,
        cross_bay=0,
        well_loc=0,
        bay_coloc=0,
        cand_acts=root_acts[0],
    )

    beam: list[_GRNode] = [root]
    best_term: _GRNode | None = None
    best_w = float("inf")
    timed_out = False
    max_depth = init_env.S * init_env.T * init_env.T

    for _ in range(max_depth):
        if not beam:
            break
        if (time.perf_counter() - t0) >= time_limit_s:
            timed_out = True
            break

        parent_nodes: list[_GRNode] = []
        cand_actions: list[int] = []
        for node in beam:
            for a in node.cand_acts:
                parent_nodes.append(node)
                cand_actions.append(int(a))

        step_env = _env_from_gr_nodes(parent_nodes, c, device)
        act_t = torch.tensor(cand_actions, dtype=torch.long, device=device)
        step_env.step(act_t)
        lb_valid_np = step_env.compute_lb_valid().cpu().numpy()

        done_np = step_env.done.cpu().numpy()
        w_np = step_env.total_time.cpu().numpy()
        yards_np = step_env.rel_yard().cpu().numpy().astype(np.int16)
        cb_np = step_env.crane_bay.cpu().numpy()
        cr_np = step_env.crane_row_1b.cpu().numpy()
        rel_np = step_env.relocations.cpu().numpy()
        xb_np = step_env.cross_bay_relocs.cpu().numpy()
        wl_np = step_env.well_located_relocs.cpu().numpy()
        bc_np = step_env.bay_coloc_relocs.cpu().numpy()

        dedup: dict[bytes, _GRNode] = {}
        for idx in range(len(parent_nodes)):
            w_val = float(w_np[idx])
            if done_np[idx]:
                if w_val < best_w:
                    best_w = w_val
                    best_term = _GRNode(
                        yard_np=yards_np[idx],
                        crane_bay=int(cb_np[idx]),
                        crane_row_1b=int(cr_np[idx]),
                        w_acc=w_val,
                        relocs=int(rel_np[idx]),
                        cross_bay=int(xb_np[idx]),
                        well_loc=int(wl_np[idx]),
                        bay_coloc=int(bc_np[idx]),
                        cand_acts=[],
                    )
                continue
            f_val = w_val + float(lb_valid_np[idx])
            if f_val >= best_w - 1e-9:
                continue
            key = (
                yards_np[idx].tobytes()
                + int(cb_np[idx]).to_bytes(2, "little", signed=True)
                + int(cr_np[idx]).to_bytes(2, "little", signed=True)
            )
            prev = dedup.get(key)
            if prev is None or w_val < prev.w_acc:
                dedup[key] = _GRNode(
                    yard_np=yards_np[idx],
                    crane_bay=int(cb_np[idx]),
                    crane_row_1b=int(cr_np[idx]),
                    w_acc=w_val,
                    relocs=int(rel_np[idx]),
                    cross_bay=int(xb_np[idx]),
                    well_loc=int(wl_np[idx]),
                    bay_coloc=int(bc_np[idx]),
                    cand_acts=[],
                    f_score=f_val,
                )

        if not dedup:
            break

        cands = sorted(dedup.values(), key=lambda n: n.f_score)
        kept_nodes = cands[:beam_width]
        kept_env = _env_from_gr_nodes(kept_nodes, c, device)
        acts_list = _topk_regret_actions(kept_env, branch_k)
        for node, acts in zip(kept_nodes, acts_list):
            node.cand_acts = acts
        beam = kept_nodes

    if timed_out and beam:
        # Finish best active node greedily using one-step regret within remainder
        best_node = min(beam, key=lambda n: n.f_score)
        rem_env = _env_from_gr_nodes([best_node], c, device)
        max_rem = rem_env.S * rem_env.T * rem_env.T
        for _ in range(max_rem):
            if rem_env.done.all():
                break
            phys = rem_env.compute_rho_1step(dtype=torch.float64)
            rho = phys["rho_1step"].view(1, rem_env.S)
            d_rel = phys["delta_rel"].view(1, rem_env.S)
            valid = rem_env.valid_action_mask()
            score = (rho + 1e-6 * (d_rel / c.tau0)).masked_fill(~valid, 1e18)
            rem_env.step(score.argmin(dim=-1))
        w_fin = float(rem_env.total_time[0].item())
        if w_fin < best_w:
            best_w = w_fin
            best_term = _GRNode(
                yard_np=rem_env.rel_yard()[0].cpu().numpy().astype(np.int16),
                crane_bay=int(rem_env.crane_bay[0].item()),
                crane_row_1b=int(rem_env.crane_row_1b[0].item()),
                w_acc=w_fin,
                relocs=int(rem_env.relocations[0].item()),
                cross_bay=int(rem_env.cross_bay_relocs[0].item()),
                well_loc=int(rem_env.well_located_relocs[0].item()),
                bay_coloc=int(rem_env.bay_coloc_relocs[0].item()),
                cand_acts=[],
            )

    assert best_term is not None, "GR-Beam failed to reach terminal state"
    return {
        "w": float(best_term.w_acc),
        "relocations": best_term.relocs,
        "cross_bay": best_term.cross_bay,
        "well_located": best_term.well_loc,
        "bay_coloc": best_term.bay_coloc,
        "runtime_s": float(time.perf_counter() - t0),
        "timed_out": bool(timed_out),
    }


@torch.no_grad()
def _extract_abl5_attns(model: HiPhyGT, feat: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    """Run Abl-5 forward pass up to FlatMHALayers and return [(E, H, BR, BR), ...]."""
    C = feat["C"]
    E, S, _ = C.shape[:3]
    B = feat["E_bay"].shape[1]
    R = feat["E_row"].shape[0]
    d = model.cfg.d
    Z, _, _ = model.level0(
        C, feat["F"], feat["E_tier"], feat["tier_mask"], feat["heights"], feat["target_idx"], B, R, return_attn=False
    )
    Z_flat = Z.view(E, S, d)
    attns: list[torch.Tensor] = []
    for layer in model.flat_layers:
        out, attn = layer.mha(Z_flat, None, return_attn=True)
        assert attn is not None
        attns.append(attn)
        u = Z_flat + out
        Z_flat = u + layer.ffn(u)
    return attns


def _compute_attn_stats_batch(
    attn_raw: torch.Tensor,
    B: int,
    R: int,
    is_flat: bool,
    target_bay: torch.Tensor,
    prev_bay: torch.Tensor,
    next_bay: torch.Tensor,
) -> list[dict[str, float]]:
    """Compute entropy, effective support, target-bay mass, and active-chain mass per instance."""
    eps = 1e-12
    E, H_att, L_q, L_k = attn_raw.shape
    p_raw = attn_raw.float()
    h_raw = -(p_raw * torch.log(p_raw.clamp(min=eps))).sum(dim=-1)  # (E, H, L_q)
    n_eff_raw = torch.exp(h_raw).mean(dim=(1, 2))
    h_norm_raw = (h_raw / math.log(L_k)).mean(dim=(1, 2)) if L_k > 1 else torch.zeros(E, device=p_raw.device)

    if is_flat:
        # Aggregate stack weights into B bay groups: L_k = B * R
        p_bay = p_raw.view(E, H_att, L_q, B, R).sum(dim=-1)  # (E, H, BR, B)
    else:
        p_bay = p_raw  # (E, H, B, B)

    h_bay = -(p_bay * torch.log(p_bay.clamp(min=eps))).sum(dim=-1)  # (E, H, L_q)
    n_eff_bay = torch.exp(h_bay).mean(dim=(1, 2))
    h_norm_bay = (h_bay / math.log(B)).mean(dim=(1, 2)) if B > 1 else torch.zeros(E, device=p_raw.device)

    rows: list[dict[str, float]] = []
    for e in range(E):
        tb = int(target_bay[e].item())
        pb = int(prev_bay[e].item())
        nb = int(next_bay[e].item())
        chain_bays = sorted({b for b in (tb, pb, nb) if b >= 0})
        m_target = float(p_bay[e, :, :, tb].mean().item())
        m_chain = float(p_bay[e, :, :, chain_bays].sum(dim=-1).mean().item())
        rows.append(
            {
                "h_norm_raw": float(h_norm_raw[e].item()),
                "n_eff_raw": float(n_eff_raw[e].item()),
                "h_norm_bay": float(h_norm_bay[e].item()),
                "n_eff_bay": float(n_eff_bay[e].item()),
                "m_target": m_target,
                "m_chain": m_chain,
            }
        )
    return rows


def run_attention_dilution_audit(
    root: Path,
    device: torch.device,
    paths: list[Path],
) -> dict[str, Any]:
    """Check 1: Full HiPhy-GT vs. Abl-5 Flat MHA initial-state attention metrics across suites."""
    print(f"[Check 1] Attention dilution audit on {len(paths)} instances...", flush=True)
    m_full, _ = load_model_from_ckpt(root / "outputs/checkpoints/fair/seed42_best.pt", device)
    m_abl5, _ = load_model_from_ckpt(root / "outputs/checkpoints/ablations/abl5_flat_mha_best.pt", device)
    crane = CraneParams()

    groups: dict[tuple[int, int, int], list[tuple[Path, str, dict[str, int], torch.Tensor]]] = {}
    for p in paths:
        yt, name, meta = load_crp_instance(p, device=device)
        groups.setdefault((meta["B"], meta["R"], meta["T"]), []).append((p, name, meta, yt))

    records: dict[str, dict[int, list[dict[str, Any]]]] = {
        "full_l1": {},
        "full_l3": {},
        "abl5_l1": {},
        "abl5_l3": {},
    }

    done_cnt = 0
    for (B, R, T), items in sorted(groups.items()):
        for start in range(0, len(items), 10):
            chunk = items[start : start + 10]
            batch_y = torch.cat([it[3] for it in chunk], dim=0)
            env = BatchedCRPEnv(batch_y, crane=crane, auto_clear=True)
            active_idx = [i for i in range(len(chunk)) if not bool(env.done[i].item())]
            if not active_idx:
                done_cnt += len(chunk)
                continue
            if len(active_idx) < len(chunk):
                sub_y = torch.cat([chunk[i][3] for i in active_idx], dim=0)
                env = BatchedCRPEnv(sub_y, crane=crane, auto_clear=True)
                sub_items = [chunk[i] for i in active_idx]
            else:
                sub_items = chunk

            phys = env.compute_rho_1step(dtype=torch.float32)
            tb = env.target_bay
            pb = phys["prev_bay"]
            nb = phys["next_bay"]

            with torch.no_grad():
                feat_full = extract_features(env, ablation=m_full.ablation)
                out_full = m_full(feat_full, return_attn=True)
                inter_full = out_full["inter_attns"]

                feat_abl5 = extract_features(env, ablation=m_abl5.ablation)
                attns_abl5 = _extract_abl5_attns(m_abl5, feat_abl5)

            for key, tensor, is_flat in [
                ("full_l1", inter_full[0], False),
                ("full_l3", inter_full[-1], False),
                ("abl5_l1", attns_abl5[0], True),
                ("abl5_l3", attns_abl5[-1], True),
            ]:
                batch_rows = _compute_attn_stats_batch(tensor, B, R, is_flat, tb, pb, nb)
                for (_, name, meta, _), row in zip(sub_items, batch_rows):
                    row["B"] = B
                    row["R"] = R
                    row["instance"] = name
                    row["is_suite2"] = B >= 20
                    records[key].setdefault(B, []).append(row)

            done_cnt += len(chunk)
        print(f"  [Check 1] processed {done_cnt}/{len(paths)} (B={B}, R={R}, T={T})", flush=True)

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        metrics = ["h_norm_raw", "n_eff_raw", "h_norm_bay", "n_eff_bay", "m_target", "m_chain"]
        out: dict[str, Any] = {"n": len(rows)}
        for k in metrics:
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            out[k] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            }
        return out

    summary: dict[str, Any] = {}
    for model_key, by_b in records.items():
        all_rows = [r for rows in by_b.values() for r in rows]
        s2_rows = [r for r in all_rows if r["is_suite2"]]
        s1_rows = [r for r in all_rows if not r["is_suite2"] and r["B"] >= 2]
        summary[model_key] = {
            "by_B": {str(b): summarize(rows) for b, rows in sorted(by_b.items())},
            "suite1_ge2b": summarize(s1_rows) if s1_rows else {},
            "suite2_all": summarize(s2_rows) if s2_rows else {},
        }
    return summary


def _get_amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


@torch.no_grad()
def _eval_suite_batched_capped(
    model: HiPhyGT,
    paths: list[Path],
    crane: CraneParams,
    amp_dtype: torch.dtype | None = None,
    max_batch_size: int = 20,
) -> list[dict[str, Any]]:
    """Batched evaluation with safe step cap and per-group progress logging."""
    device = next(model.parameters()).device
    model.eval()
    groups: dict[tuple[int, int, int], list[tuple[int, torch.Tensor, str, dict[str, int]]]] = {}
    for idx, p in enumerate(paths):
        yt, name, meta = load_crp_instance(p, device=device)
        key = (int(meta["B"]), int(meta["R"]), int(meta["T"]))
        groups.setdefault(key, []).append((idx, yt, name, meta))

    out_records: list[dict[str, Any] | None] = [None] * len(paths)
    for (B, R, T), items in sorted(groups.items()):
        for start in range(0, len(items), max(1, max_batch_size)):
            chunk = items[start : start + max(1, max_batch_size)]
            batch_y = torch.cat([it[1] for it in chunk], dim=0)
            env = BatchedCRPEnv(batch_y, crane=crane, auto_clear=False)
            lb_v, lb_s, _, _ = env.compute_lb_components()
            lb_v_np = lb_v.cpu().numpy()
            lb_s_np = lb_s.cpu().numpy()

            t0 = time.perf_counter()
            env.total_time += env.auto_retrieve()
            max_steps = min(env.B * env.R * env.T * env.T, 3 * env.n_init + 500)
            steps_taken = 0
            for _ in range(max_steps):
                if env.done.all():
                    break
                steps_taken += 1
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    feat = extract_features(env, ablation=model.ablation)
                    out = model(feat)
                env.step(out["logits"].argmax(dim=-1))

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            ws = env.total_time.cpu().numpy()
            solved_np = env.done.cpu().numpy()
            gaps_ref = [100.0 * (float(ws[i]) - float(lb_s_np[i])) / float(lb_s_np[i]) for i in range(len(chunk))]
            n_sol = int(solved_np.sum())
            print(
                f"      ({B}x{R}x{T}, n={len(chunk)}): steps={steps_taken}, solved={n_sol}/{len(chunk)}, mean_gap_ref={np.mean(gaps_ref):.2f}%, time={dt:.1f}s",
                flush=True,
            )
            for loc_i, (orig_idx, _, name, meta) in enumerate(chunk):
                w = float(ws[loc_i])
                lb_valid = float(lb_v_np[loc_i])
                lb_shin = float(lb_s_np[loc_i])
                out_records[orig_idx] = {
                    "instance": name,
                    "B": meta["B"],
                    "R": meta["R"],
                    "T": meta["T"],
                    "N": meta["N"],
                    "w": w,
                    "lb_shin": lb_shin,
                    "lb_valid": lb_valid,
                    "gap_shin": 100.0 * (w - lb_shin) / lb_shin,
                    "gap_valid": 100.0 * (w - lb_valid) / lb_valid,
                    "solved": bool(solved_np[loc_i]),
                    "runtime_s": dt / max(1, len(chunk)),
                }
    return [r for r in out_records if r is not None]


def run_final_epoch_control(
    root: Path,
    device: torch.device,
    suite_map: list[tuple[str, list[Path]]],
) -> dict[str, Any]:
    """Check 2: Evaluate final-epoch latest.pt across 3 seeds on specified suites."""
    amp_dtype = _get_amp_dtype(device)
    print(f"[Check 2] Final-epoch (latest.pt, amp={amp_dtype}) on {[k for k, _ in suite_map]}...", flush=True)
    crane = CraneParams()
    shin_data = json.loads((root / "outputs/shin2026_fair_eval.json").read_text(encoding="utf-8"))
    shin_map: dict[str, dict[str, float]] = {}
    for s_key in ("suite1_R", "suite1_U", "suite2"):
        for r in shin_data[s_key]:
            shin_map[r["instance"]] = r

    seeds = ["42", "123", "2026"]
    per_seed: dict[str, Any] = {}

    for s in seeds:
        ckpt_path = root / f"outputs/checkpoints/gate2a-fair-s{s}/latest.pt"
        model, ckpt = load_model_from_ckpt(ckpt_path, device)
        ep = int(ckpt.get("epoch", -1))
        print(f"  [Check 2] seed {s} (epoch {ep})...", flush=True)
        seed_res: dict[str, Any] = {"epoch": ep}
        for sname, plist in suite_map:
            recs = _eval_suite_batched_capped(model, plist, crane, amp_dtype=amp_dtype, max_batch_size=20)
            g_mc = np.array([r["gap_valid"] for r in recs], dtype=np.float64)
            g_ref = np.array([r["gap_shin"] for r in recs], dtype=np.float64)
            w_arr = np.array([r["w"] for r in recs], dtype=np.float64)
            wins = sum(1 for r in recs if r["w"] < shin_map[r["instance"]]["w"] - 1e-6)
            n_solved = sum(1 for r in recs if r["solved"])
            seed_res[sname] = {
                "n": len(recs),
                "n_solved": n_solved,
                "gap_mc_mean": float(g_mc.mean()),
                "gap_ref_mean": float(g_ref.mean()),
                "w_mean": float(w_arr.mean()),
                "wins_vs_shin": wins,
            }
            print(
                f"    {sname}: Gap_MC={g_mc.mean():.2f}%, Gap_ref={g_ref.mean():.2f}%, solved={n_solved}/{len(recs)}, wins={wins}/{len(recs)}",
                flush=True,
            )
        per_seed[s] = seed_res

    agg: dict[str, Any] = {}
    for sname, _ in suite_map:
        mcs = np.array([per_seed[s][sname]["gap_mc_mean"] for s in seeds], dtype=np.float64)
        refs = np.array([per_seed[s][sname]["gap_ref_mean"] for s in seeds], dtype=np.float64)
        ws = np.array([per_seed[s][sname]["w_mean"] for s in seeds], dtype=np.float64)
        agg[sname] = {
            "gap_mc_mean": float(mcs.mean()),
            "gap_mc_std": float(mcs.std(ddof=1)),
            "gap_ref_mean": float(refs.mean()),
            "gap_ref_std": float(refs.std(ddof=1)),
            "w_mean": float(ws.mean()),
            "min_wins": min(per_seed[s][sname]["wins_vs_shin"] for s in seeds),
            "min_solved": min(per_seed[s][sname]["n_solved"] for s in seeds),
            "n": per_seed[seeds[0]][sname]["n"],
        }

    return {"per_seed": per_seed, "three_seed_summary": agg}


def _gr_beam_worker(arg: tuple[str, int, int, float]) -> dict[str, Any]:
    """Single-process CPU worker for parallel GR-Beam evaluation."""
    path_str, beam_width, branch_k, time_limit_s = arg
    torch.set_num_threads(1)
    crane = CraneParams()
    yt, name, _ = load_crp_instance(Path(path_str), device=torch.device("cpu"))
    env0 = BatchedCRPEnv(yt, crane=crane, auto_clear=False)
    lb_mc_t, lb_ref_t, _, _ = env0.compute_lb_components()
    lb_mc = float(lb_mc_t[0].item())
    lb_ref = float(lb_ref_t[0].item())
    res = run_greedy_regret_beam(
        yt, crane=crane, beam_width=beam_width, branch_k=branch_k, time_limit_s=time_limit_s
    )
    w = res["w"]
    return {
        "instance": name,
        "cfg": "_".join(name.split("_")[:2]),
        "w": w,
        "lb_mc": lb_mc,
        "lb_ref": lb_ref,
        "gap_mc": 100.0 * (w - lb_mc) / lb_mc,
        "gap_ref": 100.0 * (w - lb_ref) / lb_ref,
        "relocations": res["relocations"],
        "runtime_s": res["runtime_s"],
        "timed_out": res["timed_out"],
    }


def _summarize_gr_beam(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_cfg: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_cfg.setdefault(rec["cfg"], []).append(rec)
    cfg_summary: dict[str, Any] = {}
    for cfg, rows in sorted(by_cfg.items()):
        cfg_summary[cfg] = {
            "n": len(rows),
            "gap_ref_mean": float(np.mean([r["gap_ref"] for r in rows])),
            "gap_mc_mean": float(np.mean([r["gap_mc"] for r in rows])),
            "w_mean": float(np.mean([r["w"] for r in rows])),
            "relocs_mean": float(np.mean([r["relocations"] for r in rows])),
            "runtime_mean": float(np.mean([r["runtime_s"] for r in rows])),
            "n_timed_out": sum(1 for r in rows if r["timed_out"]),
        }
    overall = {
        "n": len(records),
        "gap_ref_mean": float(np.mean([r["gap_ref"] for r in records])),
        "gap_mc_mean": float(np.mean([r["gap_mc"] for r in records])),
        "w_mean": float(np.mean([r["w"] for r in records])),
        "relocs_mean": float(np.mean([r["relocations"] for r in records])),
        "runtime_mean": float(np.mean([r["runtime_s"] for r in records])),
        "n_timed_out": sum(1 for r in records if r["timed_out"]),
    }
    return {"overall": overall, "by_config": cfg_summary}


def run_gr_beam_suite2_parallel(
    suite2: list[Path],
    beam_width: int = 4,
    branch_k: int = 3,
    time_limit_s: float = 60.0,
    workers: int = 6,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Check 3 (parallel CPU): Non-learned GR-Beam across Suite 2 with optional partial cache."""
    cached: dict[str, dict[str, Any]] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                cached = {str(r["instance"]): r for r in loaded if isinstance(r, dict) and "instance" in r}
        except Exception:
            cached = {}

    records: list[dict[str, Any]] = list(cached.values())
    done_names = set(cached.keys())
    todo = [p for p in suite2 if p.stem not in done_names]
    print(
        f"[Check 3] GR-Beam (W={beam_width}, K={branch_k}, cap={time_limit_s}s, workers={workers}) on {len(todo)} remaining / {len(suite2)} total (cached={len(done_names)})...",
        flush=True,
    )
    if todo:
        tasks = [(str(p), beam_width, branch_k, time_limit_s) for p in todo]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for rec in ex.map(_gr_beam_worker, tasks):
                records.append(rec)
                idx = len(records)
                if idx % 10 == 0 or idx == len(suite2):
                    if cache_path is not None:
                        _save_json(cache_path, records)
                    mean_ref = float(np.mean([r["gap_ref"] for r in records]))
                    mean_rt = float(np.mean([r["runtime_s"] for r in records]))
                    n_to = sum(1 for r in records if r["timed_out"])
                    print(
                        f"  [Check 3] {idx}/{len(suite2)} | last={rec['instance']} gap_ref={rec['gap_ref']:.2f}% ({rec['runtime_s']:.2f}s) | running mean={mean_ref:.2f}% ({mean_rt:.2f}s/inst, timeouts={n_to})",
                        flush=True,
                    )
    return _summarize_gr_beam(records)


def run_gr_beam_suite2(
    root: Path,
    device: torch.device,
    suite2: list[Path],
    beam_width: int = 4,
    branch_k: int = 3,
    time_limit_s: float = 60.0,
) -> dict[str, Any]:
    """Check 3: Non-learned GR-Beam (W=4, K=3, 60s cap) on Suite 2."""
    print(f"[Check 3] GR-Beam (W={beam_width}, K={branch_k}, cap={time_limit_s}s) on {len(suite2)} instances...", flush=True)
    crane = CraneParams()
    records: list[dict[str, Any]] = []

    for idx, p in enumerate(suite2, 1):
        yt, name, meta = load_crp_instance(p, device=device)
        env0 = BatchedCRPEnv(yt, crane=crane, auto_clear=False)
        lb_mc_t, lb_ref_t, _, _ = env0.compute_lb_components()
        lb_mc = float(lb_mc_t[0].item())
        lb_ref = float(lb_ref_t[0].item())

        res = run_greedy_regret_beam(
            yt, crane=crane, beam_width=beam_width, branch_k=branch_k, time_limit_s=time_limit_s
        )
        w = res["w"]
        rec = {
            "instance": name,
            "cfg": "_".join(name.split("_")[:2]),
            "w": w,
            "lb_mc": lb_mc,
            "lb_ref": lb_ref,
            "gap_mc": 100.0 * (w - lb_mc) / lb_mc,
            "gap_ref": 100.0 * (w - lb_ref) / lb_ref,
            "relocations": res["relocations"],
            "runtime_s": res["runtime_s"],
            "timed_out": res["timed_out"],
        }
        records.append(rec)
        if idx % 2 == 0 or idx == len(suite2):
            mean_ref = float(np.mean([r["gap_ref"] for r in records]))
            mean_rt = float(np.mean([r["runtime_s"] for r in records]))
            print(
                f"  [Check 3] {idx}/{len(suite2)} | last={name} gap_ref={rec['gap_ref']:.2f}% ({rec['runtime_s']:.2f}s) | running mean={mean_ref:.2f}% ({mean_rt:.2f}s/inst)",
                flush=True,
            )

    return _summarize_gr_beam(records)


@torch.no_grad()
def run_departure_analysis(
    root: Path,
    device: torch.device,
    suite_map: list[tuple[str, list[Path]]],
) -> dict[str, Any]:
    """Check 4: Measure step-level departures of HiPhy-GT (Fair, seed 42) from Greedy-Regret."""
    amp_dtype = _get_amp_dtype(device)
    print(f"[Check 4] Step-level departure analysis (amp={amp_dtype}) vs. Greedy-Regret on {[k for k, _ in suite_map]}...", flush=True)
    model, _ = load_model_from_ckpt(root / "outputs/checkpoints/fair/seed42_best.pt", device)
    crane = CraneParams()
    results: dict[str, Any] = {}

    for sname, plist in suite_map:
        groups: dict[tuple[int, int, int], list[torch.Tensor]] = {}
        for p in plist:
            yt, _, meta = load_crp_instance(p, device=device)
            groups.setdefault((meta["B"], meta["R"], meta["T"]), []).append(yt)

        total_steps = 0
        act_depart = 0
        regret_depart = 0
        sum_delta_rho = 0.0
        wl_gt_on_act_depart = 0
        wl_gr_on_act_depart = 0
        wl_gt_on_regret_depart = 0
        wl_gr_on_regret_depart = 0

        for (B, R, T), tensors in sorted(groups.items()):
            for start in range(0, len(tensors), 20):
                batch_y = torch.cat(tensors[start : start + 20], dim=0)
                env = BatchedCRPEnv(batch_y, crane=crane, auto_clear=True)
                t_grp = time.perf_counter()
                max_steps = min(env.B * env.R * env.T * env.T, 3 * env.n_init + 500)
                steps_taken = 0
                for _ in range(max_steps):
                    active = ~env.done
                    if not active.any():
                        break
                    steps_taken += 1
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                        feat = extract_features(env, ablation=model.ablation)
                        out = model(feat)
                    act_gt = out["logits"].argmax(dim=-1)

                    phys = env.compute_rho_1step(dtype=torch.float64)
                    rho = phys["rho_1step"].view(env.E, env.S)
                    d_rel = phys["delta_rel"].view(env.E, env.S)
                    w_ij = phys["w_ij"].view(env.E, env.S)
                    valid = env.valid_action_mask()

                    rho_masked = rho.masked_fill(~valid, 1e18)
                    rho_min = rho_masked.min(dim=-1).values
                    act_gr = (rho + 1e-6 * (d_rel / crane.tau0)).masked_fill(~valid, 1e18).argmin(dim=-1)

                    rho_gt = rho.gather(1, act_gt.unsqueeze(1)).squeeze(1)
                    wl_gt = w_ij.gather(1, act_gt.unsqueeze(1)).squeeze(1) > 0.5
                    wl_gr = w_ij.gather(1, act_gr.unsqueeze(1)).squeeze(1) > 0.5

                    is_act_dep = active & (act_gt != act_gr)
                    is_reg_dep = active & (rho_gt > rho_min + 1e-6)

                    total_steps += int(active.sum().item())
                    act_depart += int(is_act_dep.sum().item())
                    regret_depart += int(is_reg_dep.sum().item())
                    if is_reg_dep.any():
                        sum_delta_rho += float((rho_gt[is_reg_dep] - rho_min[is_reg_dep]).sum().item())
                        wl_gt_on_regret_depart += int(wl_gt[is_reg_dep].sum().item())
                        wl_gr_on_regret_depart += int(wl_gr[is_reg_dep].sum().item())
                    if is_act_dep.any():
                        wl_gt_on_act_depart += int(wl_gt[is_act_dep].sum().item())
                        wl_gr_on_act_depart += int(wl_gr[is_act_dep].sum().item())

                    env.step(act_gt)
                print(
                    f"    [Check 4] {sname} ({B}x{R}x{T}, n={batch_y.shape[0]}): steps={steps_taken}, solved={int(env.done.sum().item())}/{batch_y.shape[0]}, time={time.perf_counter()-t_grp:.1f}s",
                    flush=True,
                )

        results[sname] = {
            "n_instances": len(plist),
            "total_steps": total_steps,
            "action_depart_steps": act_depart,
            "action_depart_pct": 100.0 * act_depart / max(1, total_steps),
            "regret_depart_steps": regret_depart,
            "regret_depart_pct": 100.0 * regret_depart / max(1, total_steps),
            "mean_delta_rho_on_regret_depart": sum_delta_rho / max(1, regret_depart),
            "wl_gt_on_act_depart_pct": 100.0 * wl_gt_on_act_depart / max(1, act_depart),
            "wl_gr_on_act_depart_pct": 100.0 * wl_gr_on_act_depart / max(1, act_depart),
            "wl_gt_on_regret_depart_pct": 100.0 * wl_gt_on_regret_depart / max(1, regret_depart),
            "wl_gr_on_regret_depart_pct": 100.0 * wl_gr_on_regret_depart / max(1, regret_depart),
        }
        print(f"  [Check 4] {sname}: {results[sname]}", flush=True)
    return results


@torch.no_grad()
def run_online_clustered_stress(
    root: Path,
    device: torch.device,
    suite1_r: list[Path],
    horizons: tuple[int, ...] = (1, 5, 10, 20),
) -> dict[str, Any]:
    """Check 5: Bay-clustered non-uniform arrival Online CRP stress test on 40 multi-bay geometries."""
    rng = np.random.default_rng(2026)
    crane = CraneParams()
    geoms: list[tuple[str, dict[str, int], torch.Tensor, float, float]] = []
    for p in suite1_r:
        arr, name, meta = parse_crp_file(p)
        if meta["B"] < 2:
            continue
        B, R, T = meta["B"], meta["R"], meta["T"]
        bay_perm = rng.permutation(B)
        coords = np.argwhere(arr > 0)
        keys = np.array([float(bay_perm[b]) + float(rng.uniform(0.0, 0.5)) for b, _, _ in coords], dtype=np.float64)
        order = np.argsort(keys, kind="stable")
        new_arr = np.zeros_like(arr)
        for rank_1b, idx in enumerate(order, 1):
            b, r, k = coords[idx]
            new_arr[b, r, k] = rank_1b
        yt = torch.from_numpy(new_arr).unsqueeze(0).to(device=device, dtype=torch.int32)
        env0 = BatchedCRPEnv(yt, crane=crane, auto_clear=False)
        lb_v, lb_s, _, _ = env0.compute_lb_components()
        geoms.append((name, meta, yt, float(lb_v[0].item()), float(lb_s[0].item())))

    print(f"[Check 5] Bay-clustered Online CRP on {len(geoms)} multi-bay instances...", flush=True)
    amp_dtype = _get_amp_dtype(device)

    m_hd, _ = load_model_from_ckpt(root / "outputs/checkpoints/online/hd_best.pt", device)
    m_h20, _ = load_model_from_ckpt(root / "outputs/checkpoints/online/h20_best.pt", device)
    m_shin = load_shin_model(root / "external/CRP_RL/baselines/models/online/epoch(100).pt", device, online=True)

    groups: dict[tuple[int, int, int], list[int]] = {}
    for idx, (_, meta, _, _, _) in enumerate(geoms):
        groups.setdefault((meta["B"], meta["R"], meta["T"]), []).append(idx)

    def eval_neural_clustered(model_kind: str, model_obj: Any, H: int) -> list[dict[str, Any]]:
        out_recs: list[dict[str, Any] | None] = [None] * len(geoms)
        for idxs in groups.values():
            batch_y = torch.cat([geoms[i][2] for i in idxs], dim=0)
            env = BatchedCRPEnv(batch_y, crane=crane, auto_clear=False)
            env.total_time += env.auto_retrieve()
            max_steps = min(env.S * env.T * env.T, 4 * env.n_init + 500)
            for _ in range(max_steps):
                if env.done.all():
                    break
                if model_kind == "shin":
                    logits = model_obj.decoder.compute_logits(env, eval_online_H=H)
                else:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                        feat = extract_features(env, online_H=H, ablation=model_obj.ablation)
                        logits = model_obj(feat)["logits"]
                env.step(logits.argmax(dim=-1))
            ws = env.total_time.cpu().numpy()
            solved_arr = env.done.cpu().numpy()
            for loc_i, orig_i in enumerate(idxs):
                w = float(ws[loc_i])
                _, _, _, lb_v, lb_s = geoms[orig_i]
                out_recs[orig_i] = {
                    "w": w,
                    "gap_mc": 100.0 * (w - lb_v) / lb_v,
                    "gap_ref": 100.0 * (w - lb_s) / lb_s,
                    "solved": bool(solved_arr[loc_i]),
                }
        return [r for r in out_recs if r is not None]

    # Horizon-independent Leveling
    lvl_recs = []
    for _, _, yt, lb_v, lb_s in geoms:
        lr = run_leveling(yt, crane=crane)
        w = float(lr["w"][0])
        lvl_recs.append({"w": w, "gap_mc": 100.0 * (w - lb_v) / lb_v, "gap_ref": 100.0 * (w - lb_s) / lb_s, "solved": True})

    by_horizon: dict[str, Any] = {}
    for H in horizons:
        r_hd = eval_neural_clustered("hiphy", m_hd, H)
        print(f"    [Check 5] H={H} HD done", flush=True)
        r_h20 = eval_neural_clustered("hiphy", m_h20, H)
        print(f"    [Check 5] H={H} H20 done", flush=True)
        r_shin = eval_neural_clustered("shin", m_shin, H)
        print(f"    [Check 5] H={H} Shin done", flush=True)
        r_gr = []
        for _, _, yt, lb_v, lb_s in geoms:
            gr = run_greedy_regret(yt, crane=crane, online_H=H)
            w = float(gr["w"][0])
            r_gr.append({"w": w, "gap_mc": 100.0 * (w - lb_v) / lb_v, "gap_ref": 100.0 * (w - lb_s) / lb_s, "solved": bool(gr["solved"][0])})

        def agg_recs(rs: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "gap_ref_mean": float(np.mean([r["gap_ref"] for r in rs])),
                "gap_mc_mean": float(np.mean([r["gap_mc"] for r in rs])),
                "w_mean": float(np.mean([r["w"] for r in rs])),
                "n_solved": sum(1 for r in rs if r["solved"]),
            }

        hd_wins = sum(1 for a, b in zip(r_hd, r_shin) if a["w"] < b["w"] - 1e-6)
        h20_wins = sum(1 for a, b in zip(r_h20, r_shin) if a["w"] < b["w"] - 1e-6)
        by_horizon[str(H)] = {
            "n": len(geoms),
            "HiPhy_HD": agg_recs(r_hd),
            "HiPhy_H20": agg_recs(r_h20),
            "Shin_Online": agg_recs(r_shin),
            "Greedy_Regret": agg_recs(r_gr),
            "Leveling": agg_recs(lvl_recs),
            "HD_wins_vs_Shin": hd_wins,
            "H20_wins_vs_Shin": h20_wins,
        }
        print(
            f"  [Check 5] H={H}: HD={by_horizon[str(H)]['HiPhy_HD']['gap_ref_mean']:.2f}% ({by_horizon[str(H)]['HiPhy_HD']['n_solved']}/{len(geoms)}) | H20={by_horizon[str(H)]['HiPhy_H20']['gap_ref_mean']:.2f}% | Shin={by_horizon[str(H)]['Shin_Online']['gap_ref_mean']:.2f}% ({by_horizon[str(H)]['Shin_Online']['n_solved']}/{len(geoms)}) | GR={by_horizon[str(H)]['Greedy_Regret']['gap_ref_mean']:.2f}% | wins(HD/Shin)={hd_wins}/{len(geoms)}",
            flush=True,
        )
    return {"n_instances": len(geoms), "by_horizon": by_horizon}


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["all", "cpu_fast", "gpu_suite2", "cpu_non_neural", "gpu_neural", "check3_only"],
        default="all",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("outputs/mlj_extra_checks.json"))
    parser.add_argument("--smoke", action="store_true", help="Fast local CPU sanity check on small instances")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | mode: {args.mode}", flush=True)

    suite1_r = sorted((root / "benchmarks/lee_lee").glob("R*.txt"))
    suite1_u = sorted((root / "benchmarks/lee_lee").glob("U*.txt"))
    suite2 = sorted((root / "benchmarks/large_scale").glob("*.txt"))

    if args.smoke:
        p_test = suite1_r[0]
        yt, _, _ = load_crp_instance(p_test, device=device)
        gr0 = run_greedy_regret(yt, crane=CraneParams())
        gr1 = run_greedy_regret_beam(yt, crane=CraneParams(), beam_width=1, branch_k=1)
        assert abs(gr0["w"][0] - gr1["w"]) < 1e-6, f"Mismatch: {gr0['w'][0]} vs {gr1['w']}"
        print(f"Smoke parity passed: Greedy-Regret={gr0['w'][0]:.2f} == GR-Beam(W=1)={gr1['w']:.2f}", flush=True)
        c1 = run_attention_dilution_audit(root, device, suite1_r[:2] + suite2[:1])
        c3 = run_gr_beam_suite2_parallel(suite1_r[:2], beam_width=4, branch_k=3, time_limit_s=30.0, workers=2)
        c4 = run_departure_analysis(root, device, [("suite1_R", suite1_r[:2])])
        mb_paths = [p for p in suite1_r if int(parse_crp_file(p)[2]["B"]) >= 2][:2]
        c5 = run_online_clustered_stress(root, device, mb_paths, horizons=(1, 20))
        print("Smoke Checks OK:", list(c1.keys()), c3["overall"]["n"], c4["suite1_R"]["total_steps"], c5["n_instances"], flush=True)
        return

    t_start = time.perf_counter()
    payload: dict[str, Any] = {"device": str(device), "mode": args.mode}
    ckpt_dir = root / "outputs/mlj_checks"

    if args.mode == "check3_only":
        c3 = run_gr_beam_suite2_parallel(
            suite2,
            beam_width=4,
            branch_k=3,
            time_limit_s=60.0,
            workers=args.workers,
            cache_path=ckpt_dir / "check3_partial.json",
        )
        payload["check3_gr_beam_suite2"] = c3
        _save_json(ckpt_dir / "check3.json", c3)
    elif args.mode == "cpu_non_neural":
        c1 = run_attention_dilution_audit(root, device, suite1_r + suite2)
        payload["check1_attention_dilution"] = c1
        _save_json(ckpt_dir / "check1.json", c1)
        c3 = run_gr_beam_suite2_parallel(
            suite2, beam_width=4, branch_k=3, time_limit_s=60.0, workers=args.workers
        )
        payload["check3_gr_beam_suite2"] = c3
        _save_json(ckpt_dir / "check3.json", c3)
    elif args.mode == "gpu_neural":
        c5 = run_online_clustered_stress(root, device, suite1_r, horizons=(1, 5, 10, 20))
        payload["check5_online_clustered_stress"] = c5
        _save_json(ckpt_dir / "check5.json", c5)
        c4 = run_departure_analysis(root, device, [("suite1_R", suite1_r), ("suite2", suite2)])
        payload["check4_departure_analysis"] = c4
        _save_json(ckpt_dir / "check4.json", c4)
        c2 = run_final_epoch_control(
            root, device, [("suite1_R", suite1_r), ("suite1_U", suite1_u), ("suite2", suite2)]
        )
        payload["check2_final_epoch_control"] = c2
        _save_json(ckpt_dir / "check2.json", c2)
    elif args.mode == "cpu_fast":
        payload["check1_attention_dilution"] = run_attention_dilution_audit(root, device, suite1_r + suite2)
        payload["check5_online_clustered_stress"] = run_online_clustered_stress(root, device, suite1_r, horizons=(1, 5, 10, 20))
        payload["check2_final_epoch_control"] = run_final_epoch_control(
            root, device, [("suite1_R", suite1_r), ("suite1_U", suite1_u)]
        )
        payload["check4_departure_analysis"] = run_departure_analysis(root, device, [("suite1_R", suite1_r)])
        payload["check3_gr_beam_suite2"] = run_gr_beam_suite2_parallel(
            suite2, beam_width=4, branch_k=3, time_limit_s=60.0, workers=args.workers
        )
    elif args.mode == "gpu_suite2":
        payload["check2_final_epoch_control"] = run_final_epoch_control(root, device, [("suite2", suite2)])
        payload["check4_departure_analysis"] = run_departure_analysis(root, device, [("suite2", suite2)])
    else:
        payload["check1_attention_dilution"] = run_attention_dilution_audit(root, device, suite1_r + suite2)
        payload["check2_final_epoch_control"] = run_final_epoch_control(
            root, device, [("suite1_R", suite1_r), ("suite1_U", suite1_u), ("suite2", suite2)]
        )
        payload["check4_departure_analysis"] = run_departure_analysis(
            root, device, [("suite1_R", suite1_r), ("suite2", suite2)]
        )
        payload["check5_online_clustered_stress"] = run_online_clustered_stress(root, device, suite1_r, horizons=(1, 5, 10, 20))
        payload["check3_gr_beam_suite2"] = run_gr_beam_suite2(root, device, suite2, beam_width=4, branch_k=3, time_limit_s=60.0)

    payload["total_runtime_s"] = float(time.perf_counter() - t_start)
    _save_json(args.output, payload)
    print(f"Saved results to {args.output} in {payload['total_runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
