"""Isolated zero-shot benchmark on Caserta et al. (2012) CVS (840 instances, 21 classes).

Writes outputs solely under outputs/exp_cvs/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hiphy_gt.baselines import run_greedy_regret
from hiphy_gt.config import CraneParams
from hiphy_gt.env import BatchedCRPEnv
from hiphy_gt.eval import load_model_from_ckpt
from hiphy_gt.features import extract_features
from hiphy_gt.shin_baseline import eval_shin_batch, load_shin_model

CVS_ROOT = ROOT / "outputs" / "exp_cvs" / "binaryIP_CRP"
DAT_DIR = CVS_ROOT / "CRPTestcases_Caserta"
RES_DIR = CVS_ROOT / "Results"

CLASSES: list[tuple[int, int]] = [
    (3, 3), (3, 4), (3, 5), (3, 6), (3, 7), (3, 8),
    (4, 4), (4, 5), (4, 6), (4, 7),
    (5, 4), (5, 5), (5, 6), (5, 7), (5, 8), (5, 9), (5, 10),
    (6, 6), (6, 10),
    (10, 6), (10, 10),
]


def parse_caserta_dat(path: Path, t0: int, s: int) -> tuple[torch.Tensor, int]:
    """Parse data{t0}-{s}-{id}.dat -> (1, R=s, T=t0+2) bottom-to-top int32 tensor and N."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    s_hdr, n_hdr = map(int, lines[0].split())
    assert s_hdr == s and len(lines) == s + 1
    T = t0 + 2
    arr = np.zeros((1, 1, s, T), dtype=np.int32)
    for r_idx in range(s):
        parts = [int(x) for x in lines[r_idx + 1].split()]
        h = parts[0]
        assert len(parts) == h + 1
        arr[0, 0, r_idx, :h] = parts[1:]
    return torch.from_numpy(arr), n_hdr


def load_class_opt_values(t0: int, s: int) -> dict[int, float | None]:
    rf = RES_DIR / f"{t0}-{s}_Results.csv"
    out: dict[int, float | None] = {}
    if not rf.is_file():
        return out
    with rf.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            inst = row["Instance"].strip()
            if inst.isdigit():
                val = row.get("Opt_Value", "").strip()
                out[int(inst)] = float(val) if val not in ("", "NA") else None
    return out


@torch.no_grad()
def eval_hiphy_batch(model: torch.nn.Module, batch_y: torch.Tensor, crane: CraneParams) -> dict[str, Any]:
    env = BatchedCRPEnv(batch_y, crane=crane, auto_clear=False)
    lb_v, lb_s, _, _ = env.compute_lb_components()
    t0 = time.perf_counter()
    env.total_time += env.auto_retrieve()
    max_steps = env.B * env.R * env.T * env.T
    for _ in range(max_steps):
        if env.done.all():
            break
        feat = extract_features(env, online_H=None, ablation=model.ablation)
        act = model(feat)["logits"].argmax(dim=-1)
        env.step(act)
    rt = time.perf_counter() - t0
    assert env.done.all(), "Unfinished instance in HiPhy-GT batch"
    return {
        "w": env.total_time.cpu().numpy().tolist(),
        "lb_valid": lb_v.cpu().numpy().tolist(),
        "lb_shin": lb_s.cpu().numpy().tolist(),
        "relocs": env.relocations.cpu().numpy().tolist(),
        "runtime_s": rt,
    }


@torch.no_grad()
def eval_shin_tensor_batch(model: Any, batch_y: torch.Tensor, crane: CraneParams) -> dict[str, Any]:
    env = BatchedCRPEnv(batch_y, crane=crane, auto_clear=False)
    lb_v, lb_s, _, _ = env.compute_lb_components()
    t0 = time.perf_counter()
    env.total_time += env.auto_retrieve()
    max_steps = env.B * env.R * env.T * env.T
    for _ in range(max_steps):
        if env.done.all():
            break
        act = model.decoder.compute_logits(env).argmax(dim=-1)
        env.step(act)
    rt = time.perf_counter() - t0
    assert env.done.all(), "Unfinished instance in Shin batch"
    return {
        "w": env.total_time.cpu().numpy().tolist(),
        "lb_valid": lb_v.cpu().numpy().tolist(),
        "lb_shin": lb_s.cpu().numpy().tolist(),
        "relocs": env.relocations.cpu().numpy().tolist(),
        "runtime_s": rt,
    }


def run_regime(
    name: str,
    crane: CraneParams,
    models_our: dict[int, Any],
    m_shin: Any,
    classes_data: list[tuple[int, int, torch.Tensor, list[int], list[float | None]]],
) -> dict[str, Any]:
    print(f"\n=== REGIME: {name} | {crane} ===", flush=True)
    seed_ids = sorted(models_our.keys())
    per_class: list[dict[str, Any]] = []
    all_our_w, all_sh_w, all_gr_w = [], [], []
    all_our_rel, all_sh_rel, all_gr_rel = [], [], []
    all_opt, all_our_opt, all_sh_opt, all_gr_opt = [], [], [], []
    all_our_gap_ref, all_sh_gap_ref, all_gr_gap_ref = [], [], []
    all_our_gap_mc, all_sh_gap_mc = [], []
    per_seed_w: dict[int, list[float]] = {s: [] for s in seed_ids}
    per_seed_rel: dict[int, list[float]] = {s: [] for s in seed_ids}
    per_seed_gap_ref: dict[int, list[float]] = {s: [] for s in seed_ids}
    per_seed_gap_mc: dict[int, list[float]] = {s: [] for s in seed_ids}
    t_start = time.perf_counter()

    for t0, s, batch_y, ns, opts in classes_data:
        seed_res = {sid: eval_hiphy_batch(m, batch_y, crane) for sid, m in models_our.items()}
        r_sh = eval_shin_tensor_batch(m_shin, batch_y, crane)
        r_gr = run_greedy_regret(batch_y, crane=crane)

        n_c = len(ns)
        ref_r = seed_res[seed_ids[0]]
        lb_s = np.array(ref_r["lb_shin"])
        lb_v = np.array(ref_r["lb_valid"])

        w_seeds = {sid: np.array(seed_res[sid]["w"]) for sid in seed_ids}
        rel_seeds = {sid: np.array(seed_res[sid]["relocs"]) for sid in seed_ids}
        for sid in seed_ids:
            per_seed_w[sid].extend(w_seeds[sid].tolist())
            per_seed_rel[sid].extend(rel_seeds[sid].tolist())
            per_seed_gap_ref[sid].extend((100.0 * (w_seeds[sid] - lb_s) / lb_s).tolist())
            per_seed_gap_mc[sid].extend((100.0 * (w_seeds[sid] - lb_v) / lb_v).tolist())

        w_our = np.mean(np.stack([w_seeds[sid] for sid in seed_ids], axis=0), axis=0)
        rel_our = np.mean(np.stack([rel_seeds[sid] for sid in seed_ids], axis=0), axis=0)

        w_sh, rel_sh = np.array(r_sh["w"]), np.array(r_sh["relocs"])
        w_gr, rel_gr = np.array(r_gr["w"]), np.array(r_gr["relocations"])

        gap_our_ref = 100.0 * (w_our - lb_s) / lb_s
        gap_sh_ref = 100.0 * (w_sh - lb_s) / lb_s
        gap_gr_ref = 100.0 * (w_gr - lb_s) / lb_s
        gap_our_mc = 100.0 * (w_our - lb_v) / lb_v
        gap_sh_mc = 100.0 * (w_sh - lb_v) / lb_v

        wins_w = int(np.sum(w_our < w_sh - 1e-9))
        ties_w = int(np.sum(np.abs(w_our - w_sh) <= 1e-9))
        wins_rel = int(np.sum(rel_our < rel_sh - 1e-9))

        cls_rec: dict[str, Any] = {
            "class": f"({t0},{s})",
            "t0": t0, "R": s, "T": t0 + 2, "N": ns[0], "n": n_c,
            "our_w": float(np.mean(w_our)), "shin_w": float(np.mean(w_sh)), "gr_w": float(np.mean(w_gr)),
            "our_gap_ref": float(np.mean(gap_our_ref)),
            "our_gap_ref_std": float(np.std([100.0 * np.mean((w_seeds[sid] - lb_s) / lb_s) for sid in seed_ids], ddof=1)),
            "shin_gap_ref": float(np.mean(gap_sh_ref)),
            "gr_gap_ref": float(np.mean(gap_gr_ref)),
            "our_gap_mc": float(np.mean(gap_our_mc)),
            "shin_gap_mc": float(np.mean(gap_sh_mc)),
            "our_rel": float(np.mean(rel_our)),
            "our_rel_std": float(np.std([np.mean(rel_seeds[sid]) for sid in seed_ids], ddof=1)),
            "our_rel_by_seed": {str(sid): float(np.mean(rel_seeds[sid])) for sid in seed_ids},
            "shin_rel": float(np.mean(rel_sh)),
            "gr_rel": float(np.mean(rel_gr)),
            "wins_w": wins_w, "ties_w": ties_w, "wins_rel": wins_rel,
        }
        # Exact optimal subset in this class
        opt_idx = [i for i, ov in enumerate(opts) if ov is not None]
        if opt_idx:
            ov_arr = np.array([opts[i] for i in opt_idx], dtype=np.float64)
            cls_rec["opt_n"] = len(opt_idx)
            cls_rec["opt_rel"] = float(np.mean(ov_arr))
            cls_rec["our_rel_opt_sub"] = float(np.mean(rel_our[opt_idx]))
            cls_rec["shin_rel_opt_sub"] = float(np.mean(rel_sh[opt_idx]))
            cls_rec["gr_rel_opt_sub"] = float(np.mean(rel_gr[opt_idx]))
            all_opt.extend(ov_arr.tolist())
            all_our_opt.extend(rel_our[opt_idx].tolist())
            all_sh_opt.extend(rel_sh[opt_idx].tolist())
            all_gr_opt.extend(rel_gr[opt_idx].tolist())

        per_class.append(cls_rec)
        all_our_w.extend(w_our.tolist()); all_sh_w.extend(w_sh.tolist()); all_gr_w.extend(w_gr.tolist())
        all_our_rel.extend(rel_our.tolist()); all_sh_rel.extend(rel_sh.tolist()); all_gr_rel.extend(rel_gr.tolist())
        all_our_gap_ref.extend(gap_our_ref.tolist()); all_sh_gap_ref.extend(gap_sh_ref.tolist()); all_gr_gap_ref.extend(gap_gr_ref.tolist())
        all_our_gap_mc.extend(gap_our_mc.tolist()); all_sh_gap_mc.extend(gap_sh_mc.tolist())

        print(
            f"  {cls_rec['class']:>7} T={cls_rec['T']:2d} N={cls_rec['N']:3d} | "
            f"Gap_ref: Our={cls_rec['our_gap_ref']:5.2f}% Shin={cls_rec['shin_gap_ref']:5.2f}% GR={cls_rec['gr_gap_ref']:5.2f}% | "
            f"Rel: Our={cls_rec['our_rel']:6.2f} Shin={cls_rec['shin_rel']:6.2f} GR={cls_rec['gr_rel']:6.2f}"
            + (f" Opt={cls_rec['opt_rel']:5.2f}(n={cls_rec['opt_n']})" if "opt_rel" in cls_rec else "")
            + f" | WinW={wins_w}/40",
            flush=True,
        )

    elapsed = time.perf_counter() - t_start
    our_w_arr, sh_w_arr = np.array(all_our_w), np.array(all_sh_w)
    our_rel_arr, sh_rel_arr = np.array(all_our_rel), np.array(all_sh_rel)
    stat_w = wilcoxon(our_w_arr, sh_w_arr, alternative="two-sided", zero_method="wilcox")
    stat_rel = wilcoxon(our_rel_arr, sh_rel_arr, alternative="two-sided", zero_method="wilcox")

    summary = {
        "regime": name,
        "seeds": seed_ids,
        "elapsed_s": elapsed,
        "n_total": len(all_our_w),
        "our_gap_ref": float(np.mean(all_our_gap_ref)),
        "our_gap_ref_std": float(np.std([np.mean(per_seed_gap_ref[sid]) for sid in seed_ids], ddof=1)),
        "shin_gap_ref": float(np.mean(all_sh_gap_ref)),
        "gr_gap_ref": float(np.mean(all_gr_gap_ref)),
        "our_gap_mc": float(np.mean(all_our_gap_mc)),
        "our_gap_mc_std": float(np.std([np.mean(per_seed_gap_mc[sid]) for sid in seed_ids], ddof=1)),
        "shin_gap_mc": float(np.mean(all_sh_gap_mc)),
        "our_w": float(np.mean(our_w_arr)),
        "our_w_std": float(np.std([np.mean(per_seed_w[sid]) for sid in seed_ids], ddof=1)),
        "shin_w": float(np.mean(sh_w_arr)),
        "gr_w": float(np.mean(all_gr_w)),
        "our_rel": float(np.mean(our_rel_arr)),
        "our_rel_std": float(np.std([np.mean(per_seed_rel[sid]) for sid in seed_ids], ddof=1)),
        "our_rel_by_seed": {str(sid): float(np.mean(per_seed_rel[sid])) for sid in seed_ids},
        "our_gap_ref_by_seed": {str(sid): float(np.mean(per_seed_gap_ref[sid])) for sid in seed_ids},
        "shin_rel": float(np.mean(sh_rel_arr)),
        "gr_rel": float(np.mean(all_gr_rel)),
        "wins_w_vs_shin": int(np.sum(our_w_arr < sh_w_arr - 1e-9)),
        "ties_w_vs_shin": int(np.sum(np.abs(our_w_arr - sh_w_arr) <= 1e-9)),
        "losses_w_vs_shin": int(np.sum(our_w_arr > sh_w_arr + 1e-9)),
        "wins_rel_vs_shin": int(np.sum(our_rel_arr < sh_rel_arr - 1e-9)),
        "ties_rel_vs_shin": int(np.sum(np.abs(our_rel_arr - sh_rel_arr) <= 1e-9)),
        "losses_rel_vs_shin": int(np.sum(our_rel_arr > sh_rel_arr + 1e-9)),
        "wilcoxon_p_w": float(stat_w.pvalue),
        "wilcoxon_p_rel": float(stat_rel.pvalue),
        "opt_subset_n": len(all_opt),
        "opt_rel_mean": float(np.mean(all_opt)) if all_opt else None,
        "our_rel_opt_sub": float(np.mean(all_our_opt)) if all_our_opt else None,
        "shin_rel_opt_sub": float(np.mean(all_sh_opt)) if all_sh_opt else None,
        "gr_rel_opt_sub": float(np.mean(all_gr_opt)) if all_gr_opt else None,
        "per_class": per_class,
    }
    print(
        f"OVERALL {name} ({elapsed:.1f}s): Gap_ref Our={summary['our_gap_ref']:.2f}±{summary['our_gap_ref_std']:.2f}% vs Shin={summary['shin_gap_ref']:.2f}% "
        f"(GR={summary['gr_gap_ref']:.2f}%) | Rel: Our={summary['our_rel']:.2f}±{summary['our_rel_std']:.2f} vs Shin={summary['shin_rel']:.2f} | "
        f"WinW={summary['wins_w_vs_shin']}/{summary['ties_w_vs_shin']}/{summary['losses_w_vs_shin']} (p={summary['wilcoxon_p_w']:.2e}) | "
        f"OptSub(n={summary['opt_subset_n']}): Opt={summary['opt_rel_mean']:.3f}, Our={summary['our_rel_opt_sub']:.3f}, Shin={summary['shin_rel_opt_sub']:.3f}",
        flush=True,
    )
    return summary


def main() -> None:
    device = torch.device("cpu")
    models_our = {
        sid: load_model_from_ckpt(ROOT / "outputs" / "checkpoints" / "fair" / f"seed{sid}_best.pt", device)[0]
        for sid in (42, 123, 2026)
    }
    m_shin = load_shin_model(ROOT / "external" / "CRP_RL" / "baselines" / "models" / "proposed" / "epoch(100).pt", device)

    classes_data = []
    for t0, s in CLASSES:
        opts_map = load_class_opt_values(t0, s)
        ys, ns, opts = [], [], []
        for idx in range(1, 41):
            y1, n_f = parse_caserta_dat(DAT_DIR / f"data{t0}-{s}-{idx}.dat", t0, s)
            ys.append(y1)
            ns.append(n_f)
            opts.append(opts_map.get(idx))
        classes_data.append((t0, s, torch.cat(ys, dim=0), ns, opts))

    res_a = run_regime("Regime_A_Standard_Crane_Time", CraneParams(), models_our, m_shin, classes_data)
    res_b = run_regime(
        "Regime_B_Pure_Relocation_Count",
        CraneParams(gamma_row=0.0, gamma_bay=0.0, gamma_acc=0.0, gamma_pd=1.0),
        models_our, m_shin, classes_data,
    )
    out_path = ROOT / "outputs" / "exp_cvs" / "cvs_results.json"
    out_path.write_text(json.dumps({"regime_a": res_a, "regime_b": res_b}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
