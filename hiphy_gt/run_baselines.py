"""Compute and save CPU baselines (Lin, Leveling, Greedy-Regret) across Suites 1-5."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .baselines import run_greedy_regret, run_leveling, run_lin2015
from .config import CraneParams
from .env import BatchedCRPEnv, load_crp_instance

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
OUT = ROOT / "outputs"


def _lin_worker(args: tuple[str, float, float, float, float, int | None]) -> dict[str, Any]:
    path_str, gr, gb, ga, gp, online_H = args
    p = Path(path_str)
    cp = CraneParams(gr, gb, ga, gp)
    yt, name, meta = load_crp_instance(p)
    env0 = BatchedCRPEnv(yt, crane=cp, auto_clear=False)
    lb_v, lb_s, _, _ = env0.compute_lb_components()
    lb_valid = float(lb_v[0].item())
    lb_shin = float(lb_s[0].item())
    res = run_lin2015(yt, crane=cp, online_H=online_H, restricted=False, seed=42)
    w = float(res["w"])
    return {
        "instance": name,
        "type": "R" if name.startswith("R") else "U",
        "B": meta["B"], "R": meta["R"], "T": meta["T"], "N": meta["N"],
        "w": w, "lb_shin": lb_shin, "lb_valid": lb_valid,
        "gap_shin": 100.0 * (w - lb_shin) / lb_shin,
        "gap_valid": 100.0 * (w - lb_valid) / lb_valid,
        "relocations": int(res["relocations"]),
        "cross_bay": int(res["cross_bay"]),
        "well_located": int(res["well_located"]),
        "bay_coloc": int(res["bay_coloc"]),
        "runtime_s": float(res["runtime_s"]),
    }


def eval_gr_batched(paths: list[Path], c_p: CraneParams, online_H: int | None = None, label: str = "") -> list[dict[str, Any]]:
    groups: dict[tuple[int, int, int], list[tuple[str, dict[str, int], torch.Tensor, float, float]]] = {}
    for p in paths:
        yt, name, meta = load_crp_instance(p)
        env0 = BatchedCRPEnv(yt, crane=c_p, auto_clear=False)
        lb_v, lb_s, _, _ = env0.compute_lb_components()
        groups.setdefault((meta["B"], meta["R"], meta["T"]), []).append(
            (name, meta, yt, float(lb_v[0].item()), float(lb_s[0].item()))
        )
    out_recs: list[dict[str, Any]] = []
    for key, items in groups.items():
        batch_y = torch.cat([it[2] for it in items], dim=0)
        res_b = run_greedy_regret(batch_y, crane=c_p, online_H=online_H)
        per_rt = res_b["runtime_s"] / len(items)
        for i, (name, meta, _, lb_v, lb_s) in enumerate(items):
            w = float(res_b["w"][i])
            out_recs.append({
                "instance": name,
                "B": meta["B"], "R": meta["R"], "T": meta["T"], "N": meta["N"],
                "w": w, "lb_shin": lb_s, "lb_valid": lb_v,
                "solved": bool(res_b["solved"][i]),
                "gap_shin": 100.0 * (w - lb_s) / lb_s,
                "gap_valid": 100.0 * (w - lb_v) / lb_v,
                "relocations": int(res_b["relocations"][i]),
                "cross_bay": int(res_b["cross_bay"][i]),
                "well_located": int(res_b["well_located"][i]),
                "bay_coloc": int(res_b["bay_coloc"][i]),
                "runtime_s": per_rt,
            })
        if label:
            print(f"[Baselines] {label} {key}: solved={sum(res_b['solved'])}/{len(items)}, dt={res_b['runtime_s']:.1f}s", flush=True)
    return out_recs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    crane = CraneParams()
    r_paths = sorted((BENCH / "lee_lee").glob("R*.txt"))
    u_paths = sorted((BENCH / "lee_lee").glob("U*.txt"))
    s1_paths = r_paths + u_paths
    s2_paths = sorted((BENCH / "large_scale").glob("*.txt"))
    s3_paths = sorted((BENCH / "stress_test").glob("*.txt"))

    print("[Baselines] Suite 1 (Lin, Greedy-Regret, Leveling)...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        s1_lin = list(pool.map(_lin_worker, [(str(p), crane.gamma_row, crane.gamma_bay, crane.gamma_acc, crane.gamma_pd, None) for p in s1_paths]))

    s1_gr = eval_gr_batched(s1_paths, crane, label="S1-GR")
    s1_lv: list[dict[str, Any]] = []
    for p in s1_paths:
        yt, name, meta = load_crp_instance(p)
        env0 = BatchedCRPEnv(yt, crane=crane, auto_clear=False)
        lb_v, lb_s, _, _ = env0.compute_lb_components()
        res = run_leveling(yt, crane=crane, seed=42)
        w = float(res["w"][0])
        s1_lv.append({
            "instance": name, "type": "R" if name.startswith("R") else "U",
            "B": meta["B"], "R": meta["R"], "T": meta["T"], "N": meta["N"],
            "w": w, "lb_shin": float(lb_s[0].item()), "lb_valid": float(lb_v[0].item()),
            "gap_shin": 100.0 * (w - float(lb_s[0].item())) / float(lb_s[0].item()),
            "gap_valid": 100.0 * (w - float(lb_v[0].item())) / float(lb_v[0].item()),
            "relocations": int(res["relocations"][0]),
            "cross_bay": int(res["cross_bay"][0]),
            "well_located": int(res["well_located"][0]),
            "bay_coloc": int(res["bay_coloc"][0]),
            "runtime_s": float(res["runtime_s"]),
        })

    print("[Baselines] Suite 2 Greedy-Regret (160)...", flush=True)
    s2_gr = eval_gr_batched(s2_paths, crane, label="S2-GR")

    print("[Baselines] Suite 3 Greedy-Regret & Lin (80)...", flush=True)
    s3_gr = eval_gr_batched(s3_paths, crane, label="S3-GR")
    with ProcessPoolExecutor(max_workers=4) as pool:
        s3_lin = list(pool.map(_lin_worker, [(str(p), crane.gamma_row, crane.gamma_bay, crane.gamma_acc, crane.gamma_pd, None) for p in s3_paths]))

    print("[Baselines] Suite 4 Online (H in {1,5,10,20})...", flush=True)
    s4_online: dict[str, dict[str, list[dict[str, Any]]]] = {"Greedy-Regret": {}, "Lin": {}}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for H in [1, 5, 10, 20]:
            s4_online["Greedy-Regret"][f"H{H}"] = eval_gr_batched(r_paths, crane, online_H=H)
            s4_online["Lin"][f"H{H}"] = list(pool.map(
                _lin_worker, [(str(p), crane.gamma_row, crane.gamma_bay, crane.gamma_acc, crane.gamma_pd, H) for p in r_paths]
            ))

    print("[Baselines] Suite 5 Kinematics Transfer (Profiles A-D)...", flush=True)
    profs = json.loads((BENCH / "kinematics_profiles.json").read_text(encoding="utf-8"))
    s5_kin: dict[str, dict[str, list[dict[str, Any]]]] = {"Greedy-Regret": {}, "Lin": {}}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for pkey, pval in profs.items():
            cp = CraneParams(pval["gamma_row"], pval["gamma_bay"], pval["gamma_acc"], pval["gamma_pd"])
            s5_kin["Greedy-Regret"][pkey] = eval_gr_batched(r_paths, cp)
            s5_kin["Lin"][pkey] = list(pool.map(
                _lin_worker, [(str(p), cp.gamma_row, cp.gamma_bay, cp.gamma_acc, cp.gamma_pd, None) for p in r_paths]
            ))

    payload = {
        "suite1": {"Lin": s1_lin, "Greedy-Regret": s1_gr, "Leveling": s1_lv},
        "suite2_greedy_regret": s2_gr,
        "suite3_greedy_regret": s3_gr,
        "suite3_lin": s3_lin,
        "suite4_online": s4_online,
        "suite5_kinematics": s5_kin,
    }
    (OUT / "baselines_cpu.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[Baselines] Saved {OUT / 'baselines_cpu.json'} | "
        f"S1_R Lin={np.mean([r['gap_shin'] for r in s1_lin if r['instance'].startswith('R')]):.2f}%, "
        f"S1_R GR={np.mean([r['gap_shin'] for r in s1_gr if r['instance'].startswith('R')]):.2f}%, "
        f"S2 GR={np.mean([r['gap_shin'] for r in s2_gr]):.2f}%, "
        f"S3 GR={np.mean([r['gap_shin'] for r in s3_gr]):.2f}%, "
        f"S3 Lin={np.mean([r['gap_shin'] for r in s3_lin]):.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
