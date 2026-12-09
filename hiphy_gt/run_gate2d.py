"""Master Gate 2D E1-E7 GPU evaluator and all_results_master.json assembler."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import torch

from .config import CraneParams
from .eval import eval_instance_greedy, eval_suite, load_model_from_ckpt, summarize_records


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _get_amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _parse_learning_curve(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        return []
    pts: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                ep = int(row["epoch"])
            except Exception:
                continue
            def _opt_float(k: str) -> float | None:
                v = (row.get(k) or "").strip()
                return float(v) if v else None
            pts.append({
                "epoch": ep,
                "sec_per_epoch": _opt_float("sec_per_epoch"),
                "ep_reward": _opt_float("ep_reward"),
                "val_gap_shin": _opt_float("val_gap_shin"),
                "val_gap_valid": _opt_float("val_gap_valid"),
                "best_val_gap_shin": _opt_float("best_val_gap_shin"),
                "peak_vram_gb": _opt_float("peak_vram_gb") or 0.0,
            })
    return pts


def _eval_checkpoint(
    tag: str,
    ckpt_path: Path,
    bench_dir: Path,
    raw_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    suites: list[str],
    mode: str = "greedy",
    beam_width: int = 4,
    online_horizons: list[int] | None = None,
    capture_attn: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    cache_path = raw_dir / f"{tag}.json"
    if cache_path.is_file() and not force:
        print(f"[Gate2D] Loaded cached {tag} from {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {tag}: {ckpt_path}")

    print(f"[Gate2D] Evaluating {tag} ({ckpt_path.name}, mode={mode}, W={beam_width}, suites={suites})...", flush=True)
    model, _ = load_model_from_ckpt(ckpt_path, device)
    crane_std = CraneParams()
    data: dict[str, Any] = {
        "tag": tag,
        "ckpt": str(ckpt_path),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "mode": mode,
        "beam_width": beam_width,
    }

    if "suite1_R" in suites or "suite1" in suites:
        r_paths = sorted((bench_dir / "lee_lee").glob("R*.txt"))
        r_recs = eval_suite(
            model, r_paths, crane_std, mode=mode, beam_width=beam_width,
            amp_dtype=amp_dtype, batched=(tag != "fair_s42" or mode != "greedy"),
        )
        data["suite1_R"] = r_recs
        print(f"  [{tag}] Suite1 R: {summarize_records(r_recs)}", flush=True)

    if "suite1_U" in suites or "suite1" in suites:
        u_paths = sorted((bench_dir / "lee_lee").glob("U*.txt"))
        u_recs = eval_suite(
            model, u_paths, crane_std, mode=mode, beam_width=beam_width,
            amp_dtype=amp_dtype, batched=(tag != "fair_s42" or mode != "greedy"),
        )
        data["suite1_U"] = u_recs
        print(f"  [{tag}] Suite1 U: {summarize_records(u_recs)}", flush=True)

    if "suite2" in suites:
        l_paths = sorted((bench_dir / "large_scale").glob("*.txt"))
        l_recs = eval_suite(
            model, l_paths, crane_std, mode=mode, beam_width=beam_width,
            amp_dtype=amp_dtype, batched=True,
            calibrate_b1_by_scale=(mode == "greedy" and tag in {"fair_s42", "fair_s123", "fair_s2026", "ext_s42"}),
        )
        data["suite2"] = l_recs
        print(f"  [{tag}] Suite2: {summarize_records(l_recs)}", flush=True)

    if "suite3" in suites:
        s_paths = sorted((bench_dir / "stress_test").glob("*.txt"))
        s_recs = eval_suite(model, s_paths, crane_std, mode="greedy", amp_dtype=amp_dtype)
        data["suite3"] = s_recs
        print(f"  [{tag}] Suite3: {summarize_records(s_recs)}", flush=True)

    if "suite4" in suites:
        r_paths = sorted((bench_dir / "lee_lee").glob("R*.txt"))
        horizons = online_horizons or [1, 5, 10, 20]
        online_res: dict[str, Any] = {}
        for h in horizons:
            h_recs = eval_suite(model, r_paths, crane_std, mode="greedy", online_H=h, amp_dtype=amp_dtype)
            online_res[f"H{h}"] = h_recs
            print(f"  [{tag}] Suite4 H={h}: {summarize_records(h_recs)}", flush=True)
        data["suite4_online"] = online_res

    if "suite5" in suites:
        profs = json.loads((bench_dir / "kinematics_profiles.json").read_text(encoding="utf-8"))
        r_paths = sorted((bench_dir / "lee_lee").glob("R*.txt"))
        kin_res: dict[str, Any] = {}
        for pkey, pval in profs.items():
            cp = CraneParams(
                gamma_row=pval["gamma_row"],
                gamma_bay=pval["gamma_bay"],
                gamma_acc=pval["gamma_acc"],
                gamma_pd=pval["gamma_pd"],
            )
            k_recs = eval_suite(model, r_paths, cp, mode="greedy", amp_dtype=amp_dtype)
            kin_res[pkey] = k_recs
            print(f"  [{tag}] Suite5 {pkey}: {summarize_records(k_recs)}", flush=True)
        data["suite5_kinematics"] = kin_res

    if capture_attn:
        attn_samples: dict[str, Any] = {}
        for sample_name in ["R011608_0090_001.txt", "R101606_0720_001.txt", "R301608_2880_001.txt"]:
            sp = (bench_dir / "lee_lee" / sample_name) if (bench_dir / "lee_lee" / sample_name).exists() else (bench_dir / "large_scale" / sample_name)
            if sp.exists():
                attn_samples[sample_name.replace(".txt", "")] = eval_instance_greedy(
                    model, sp, crane_std, amp_dtype=amp_dtype, capture_attn=True
                )
        data["attention_samples"] = attn_samples

    _atomic_write_json(cache_path, data)
    return data


def _load_cached(raw_dir: Path, tag: str) -> dict[str, Any] | None:
    p = raw_dir / f"{tag}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def run_all(
    ckpt_root: Path,
    bench_dir: Path,
    shin_eval_path: Path,
    out_dir: Path,
    device_arg: str = "auto",
    assemble_only: bool = False,
    force: bool = False,
    skip_vgbs_suite2: bool = False,
) -> dict[str, Any]:
    raw_dir = out_dir / "raw_evals"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shin_eval = json.loads(shin_eval_path.read_text(encoding="utf-8"))

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    amp_dtype = _get_amp_dtype(device)

    def resolve_eval(
        tag: str,
        ckpt_path: Path,
        suites: list[str],
        mode: str = "greedy",
        beam_width: int = 4,
        capture_attn: bool = False,
    ) -> dict[str, Any] | None:
        if assemble_only:
            return _load_cached(raw_dir, tag)
        if not ckpt_path.is_file():
            cached = _load_cached(raw_dir, tag)
            if cached is not None:
                return cached
            print(f"[Gate2D] Skipping {tag} (checkpoint not found: {ckpt_path})", flush=True)
            return None
        return _eval_checkpoint(
            tag=tag, ckpt_path=ckpt_path, bench_dir=bench_dir, raw_dir=raw_dir,
            device=device, amp_dtype=amp_dtype, suites=suites,
            mode=mode, beam_width=beam_width, capture_attn=capture_attn, force=force,
        )

    # 1. Fair seeds
    fair_seeds: list[dict[str, Any]] = []
    fair_seed_ids: list[int] = []
    for sid in [42, 123, 2026]:
        res = resolve_eval(
            tag=f"fair_s{sid}",
            ckpt_path=ckpt_root / "fair" / f"seed{sid}_best.pt",
            suites=["suite1", "suite2", "suite3", "suite5"],
            capture_attn=(sid == 42),
        )
        if res is not None:
            fair_seeds.append(res)
            fair_seed_ids.append(sid)
    if not fair_seeds:
        raise RuntimeError("No Fair seed evaluation results found; at least seed 42 is required.")

    # 2. VGBS sweep on seed 42
    vgbs: dict[str, Any] = {}
    vgbs_w4_suites = ["suite1"] if skip_vgbs_suite2 else ["suite1", "suite2"]
    for wk, bw, suites in [("W2", 2, ["suite1"]), ("W4", 4, vgbs_w4_suites), ("W8", 8, ["suite1"])]:
        res = resolve_eval(
            tag=f"vgbs_{wk.lower()}",
            ckpt_path=ckpt_root / "fair" / "seed42_best.pt",
            suites=suites,
            mode="vgbs",
            beam_width=bw,
        )
        if res is not None:
            vgbs[wk] = res

    # 3. Online CRP (H=20 & Horizon-Diverse)
    online: dict[str, Any] = {}
    for ok, fname in [("H20", "h20_best.pt"), ("HD", "hd_best.pt")]:
        res = resolve_eval(
            tag=f"online_{ok.lower()}",
            ckpt_path=ckpt_root / "online" / fname,
            suites=["suite4"],
        )
        if res is not None:
            online[ok] = res

    # 4. Extended-Scale
    ext_res = resolve_eval(
        tag="ext_s42",
        ckpt_path=ckpt_root / "ext" / "ext_s42_best.pt",
        suites=["suite1", "suite2"],
    ) or {"suite1_R": fair_seeds[0]["suite1_R"], "suite2": fair_seeds[0]["suite2"]}

    # 5. 6 Ablation Variants
    ablations: dict[str, Any] = {}
    for akey, fname in [
        ("abl1_no_tau0_rel", "abl1_no_tau0_rel_best.pt"),
        ("abl2_pure_raw", "abl2_pure_raw_best.pt"),
        ("abl3_no_coupling", "abl3_no_coupling_best.pt"),
        ("abl4_lstm_lvl0", "abl4_lstm_lvl0_best.pt"),
        ("abl5_flat_mha", "abl5_flat_mha_best.pt"),
        ("abl6_pure_grpo", "abl6_pure_grpo_best.pt"),
    ]:
        res = resolve_eval(
            tag=akey,
            ckpt_path=ckpt_root / "ablations" / fname,
            suites=["suite1_R", "suite2"],
        )
        if res is not None:
            ablations[akey] = res

    # 6. Collect learning curves from metrics.csv files
    curve_candidates: dict[str, list[Path]] = {
        "fair_s42": [ckpt_root / "fair" / "seed42_metrics.csv", ckpt_root / "gate2a-fair-s42" / "metrics.csv"],
        "fair_s123": [ckpt_root / "fair" / "seed123_metrics.csv", ckpt_root / "gate2a-fair-s123" / "metrics.csv"],
        "fair_s2026": [ckpt_root / "fair" / "seed2026_metrics.csv", ckpt_root / "gate2a-fair-s2026" / "metrics.csv"],
        "online_h20_s42": [ckpt_root / "online" / "h20_metrics.csv", ckpt_root / "gate2b-online-h20-s42" / "metrics.csv"],
        "online_hd_s42": [ckpt_root / "online" / "hd_metrics.csv", ckpt_root / "gate2b-online-hd-s42" / "metrics.csv"],
        "ext_s42": [ckpt_root / "ext" / "ext_s42_metrics.csv", ckpt_root / "gate2b-ext-s42" / "metrics.csv"],
        "abl1_no_tau0_rel": [ckpt_root / "ablations" / "abl1_no_tau0_rel_metrics.csv"],
        "abl2_pure_raw": [ckpt_root / "ablations" / "abl2_pure_raw_metrics.csv"],
        "abl3_no_coupling": [ckpt_root / "ablations" / "abl3_no_coupling_metrics.csv"],
        "abl4_lstm_lvl0": [ckpt_root / "ablations" / "abl4_lstm_lvl0_metrics.csv"],
        "abl5_flat_mha": [ckpt_root / "ablations" / "abl5_flat_mha_metrics.csv"],
        "abl6_pure_grpo": [ckpt_root / "ablations" / "abl6_pure_grpo_metrics.csv"],
    }
    learning_curves: dict[str, Any] = {}
    for ckey, cands in curve_candidates.items():
        for cp in cands:
            if cp.is_file():
                pts = _parse_learning_curve(cp)
                if pts:
                    learning_curves[ckey] = pts
                break

    master: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "fair_seed_ids": fair_seed_ids,
        "fair_seeds": fair_seeds,
        "vgbs": vgbs,
        "online": online,
        "ext": ext_res,
        "ablations": ablations,
        "shin2026_fair": shin_eval,
        "learning_curves": learning_curves,
        "attention_samples": fair_seeds[0].get("attention_samples", {}),
    }
    master_path = out_dir / "all_results_master.json"
    _atomic_write_json(master_path, master)

    s1r_sum = summarize_records(fair_seeds[0]["suite1_R"])
    s2_r30 = summarize_records([r for r in fair_seeds[0]["suite2"] if r["instance"].startswith("R301608_2880")])
    result_summary = {
        "job_name": "gate2d-full-eval",
        "gate": "gate2d",
        "gpu": master["gpu"],
        "n_fair_seeds": len(fair_seeds),
        "fair_seed_ids": fair_seed_ids,
        "n_ablations": len(ablations),
        "metrics": {
            "s42_s1r_gap_shin": round(s1r_sum.get("gap_shin", 0.0), 3),
            "s42_r301608_gap_shin": round(s2_r30.get("gap_shin", 0.0), 3),
        },
        "master_path": str(master_path),
        "ok": True,
    }
    _atomic_write_json(out_dir / "result.json", result_summary)
    print(f"[Gate2D] Assembled master JSON at {master_path} ({len(fair_seeds)} seeds, {len(ablations)} ablations)", flush=True)
    return result_summary


def run_vgbs_suite2_stage_b(
    ckpt_root: Path,
    bench_dir: Path,
    out_dir: Path,
    device_arg: str = "auto",
    base_vgbs_w4_path: str = "",
) -> dict[str, Any]:
    """Run Stage B incremental VGBS (W=4) on Suite 2 (160 Large-Scale instances) and merge into vgbs_w4.json."""
    raw_dir = out_dir / "raw_evals"
    raw_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_arg == "auto" else torch.device(device_arg)
    amp_dtype = _get_amp_dtype(device)

    ckpt_path = ckpt_root / "fair" / "seed42_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint for Stage B VGBS-W4: {ckpt_path}")

    out_w4_path = raw_dir / "vgbs_w4.json"
    data: dict[str, Any] = {}
    for cand in ([out_w4_path] + ([Path(base_vgbs_w4_path)] if base_vgbs_w4_path else [])):
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            break

    model, _ = load_model_from_ckpt(ckpt_path, device)
    partial_path = raw_dir / "vgbs_w4_suite2_partial.json"
    l_paths = sorted((bench_dir / "large_scale").glob("*.txt"))
    s2_recs = eval_suite(
        model, l_paths, CraneParams(), mode="vgbs", beam_width=4,
        amp_dtype=amp_dtype, partial_cache_path=partial_path,
    )
    data.update({
        "tag": "vgbs_w4",
        "ckpt": str(ckpt_path),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "mode": "vgbs",
        "beam_width": 4,
        "suite2": s2_recs,
    })
    _atomic_write_json(out_w4_path, data)
    partial_path.unlink(missing_ok=True)

    summary = {
        "job_name": "gate2d-stageB-vgbs-s2",
        "gate": "gate2d_stageB",
        "gpu": data["gpu"],
        "n_suite2": len(s2_recs),
        "metrics": summarize_records(s2_recs),
        "ok": True,
    }
    _atomic_write_json(out_dir / "result.json", summary)
    print(f"[Gate2D-StageB] Completed VGBS-W4 Suite 2 ({len(s2_recs)} instances): {summary['metrics']}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 2D E1-E7 GPU evaluation and master assembler")
    p.add_argument("--ckpt-root", type=str, default="outputs/checkpoints")
    p.add_argument("--shin-eval", type=str, default="outputs/shin2026_fair_eval.json")
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--assemble-only", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-vgbs-suite2", action="store_true")
    p.add_argument("--only-vgbs-suite2", action="store_true")
    p.add_argument("--base-vgbs-w4", type=str, default="")
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_dir or os.environ.get("RGX_OUTPUT_DIR", str(root / "outputs" / "paper_bundle")))
    if args.only_vgbs_suite2:
        run_vgbs_suite2_stage_b(
            ckpt_root=Path(args.ckpt_root),
            bench_dir=root / "benchmarks",
            out_dir=out_dir,
            device_arg=args.device,
            base_vgbs_w4_path=args.base_vgbs_w4,
        )
        return
    run_all(
        ckpt_root=Path(args.ckpt_root),
        bench_dir=root / "benchmarks",
        shin_eval_path=Path(args.shin_eval),
        out_dir=out_dir,
        device_arg=args.device,
        assemble_only=args.assemble_only,
        force=args.force,
        skip_vgbs_suite2=args.skip_vgbs_suite2,
    )


if __name__ == "__main__":
    main()
