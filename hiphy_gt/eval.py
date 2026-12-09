"""Full E1-E7 evaluation suite for HiPhy-GT (Greedy, VGBS, Online CRP, Kinematics Transfer, Attention)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import AblationConfig, CraneParams, ModelConfig
from .env import BatchedCRPEnv, load_crp_instance
from .features import extract_features
from .model import HiPhyGT
from .vgbs import run_vgbs


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[HiPhyGT, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m_cfg = ModelConfig(**ckpt.get("model_cfg", {}))
    abl = AblationConfig(**ckpt.get("ablation", {}))
    model = HiPhyGT(m_cfg, abl).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def eval_instance_greedy(
    model: HiPhyGT,
    inst_path: Path,
    crane: CraneParams,
    online_H: int | None = None,
    amp_dtype: torch.dtype | None = None,
    capture_attn: bool = False,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    yt, name, meta = load_crp_instance(inst_path, device=device)
    env = BatchedCRPEnv(yt, crane=crane, auto_clear=False)
    lb_v, lb_s, _, _ = env.compute_lb_components()
    lb_valid = float(lb_v[0].item())
    lb_shin = float(lb_s[0].item())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    env.total_time += env.auto_retrieve()
    captured: dict[str, Any] = {}
    max_steps = env.B * env.R * env.T * env.T
    for step_idx in range(max_steps):
        if env.done.all():
            break
        want_attn = capture_attn and (step_idx == 0)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            feat = extract_features(env, online_H=online_H, ablation=model.ablation)
            out = model(feat, return_attn=want_attn)
        if want_attn:
            captured["tier_attn"] = out["tier_attn"][0].float().cpu().numpy().tolist() if out.get("tier_attn") is not None else None
            # Target stack tier attn (average over heads)
            tgt_i = int(feat["target_idx"][0].item())
            if out.get("tier_attn") is not None:
                captured["target_tier_attn"] = out["tier_attn"][0, tgt_i].mean(dim=0).float().cpu().numpy().tolist()
                captured["target_height"] = int(env.heights.view(-1)[tgt_i].item())
            if out.get("inter_attns"):
                # Layer 0 and Layer L-1 averaged over heads: (B, B)
                captured["inter_attn_l0"] = out["inter_attns"][0][0].mean(dim=0).float().cpu().numpy().tolist()
                captured["inter_attn_last"] = out["inter_attns"][-1][0].mean(dim=0).float().cpu().numpy().tolist()
                captured["target_bay"] = int(env.target_bay[0].item())
        act = out["logits"].argmax(dim=-1)
        env.step(act)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    rt = time.perf_counter() - t0
    w = float(env.total_time[0].item())
    rel = int(env.relocations[0].item())
    xb = int(env.cross_bay_relocs[0].item())
    wl = int(env.well_located_relocs[0].item())
    bc = int(env.bay_coloc_relocs[0].item())

    res: dict[str, Any] = {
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
        "relocations": rel,
        "cross_bay": xb,
        "well_located": wl,
        "bay_coloc": bc,
        "well_located_pct": (100.0 * wl / rel) if rel > 0 else 100.0,
        "cross_bay_pct": (100.0 * xb / rel) if rel > 0 else 0.0,
        "bay_coloc_pct": (100.0 * bc / xb) if xb > 0 else 0.0,
        "runtime_s": rt,
    }
    if capture_attn:
        res["attention"] = captured
    return res


@torch.no_grad()
def eval_suite_batched(
    model: HiPhyGT,
    paths: list[Path],
    crane: CraneParams,
    online_H: int | None = None,
    amp_dtype: torch.dtype | None = None,
    max_batch_size: int = 20,
) -> list[dict[str, Any]]:
    """Evaluate instances batched by identical (B, R, T) dimensions, preserving input order."""
    device = next(model.parameters()).device
    model.eval()
    loaded: list[tuple[int, torch.Tensor, str, dict[str, int]]] = []
    groups: dict[tuple[int, int, int], list[int]] = {}
    for idx, p in enumerate(paths):
        yt, name, meta = load_crp_instance(p, device=device)
        loaded.append((idx, yt, name, meta))
        key = (int(meta["B"]), int(meta["R"]), int(meta["T"]))
        groups.setdefault(key, []).append(idx)

    out_records: list[dict[str, Any] | None] = [None] * len(paths)
    for (_, _, _), idxs in groups.items():
        for start in range(0, len(idxs), max(1, max_batch_size)):
            chunk = idxs[start : start + max(1, max_batch_size)]
            batch_y = torch.cat([loaded[i][1] for i in chunk], dim=0)
            env = BatchedCRPEnv(batch_y, crane=crane, auto_clear=False)
            lb_v, lb_s, _, _ = env.compute_lb_components()
            lb_v_np = lb_v.cpu().numpy()
            lb_s_np = lb_s.cpu().numpy()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            env.total_time += env.auto_retrieve()
            max_steps = env.B * env.R * env.T * env.T
            for _ in range(max_steps):
                if env.done.all():
                    break
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    feat = extract_features(env, online_H=online_H, ablation=model.ablation)
                    out = model(feat)
                act = out["logits"].argmax(dim=-1)
                env.step(act)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            rt_each = (time.perf_counter() - t0) / max(1, len(chunk))

            ws = env.total_time.cpu().numpy()
            rels = env.relocations.cpu().numpy()
            xbs = env.cross_bay_relocs.cpu().numpy()
            wls = env.well_located_relocs.cpu().numpy()
            bcs = env.bay_coloc_relocs.cpu().numpy()

            for local_i, orig_idx in enumerate(chunk):
                _, _, name, meta = loaded[orig_idx]
                w = float(ws[local_i])
                lb_valid = float(lb_v_np[local_i])
                lb_shin = float(lb_s_np[local_i])
                rel = int(rels[local_i])
                xb = int(xbs[local_i])
                wl = int(wls[local_i])
                bc = int(bcs[local_i])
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
                    "relocations": rel,
                    "cross_bay": xb,
                    "well_located": wl,
                    "bay_coloc": bc,
                    "well_located_pct": (100.0 * wl / rel) if rel > 0 else 100.0,
                    "cross_bay_pct": (100.0 * xb / rel) if rel > 0 else 0.0,
                    "bay_coloc_pct": (100.0 * bc / xb) if xb > 0 else 0.0,
                    "runtime_s": rt_each,
                }
    return [r for r in out_records if r is not None]


def eval_suite(
    model: HiPhyGT,
    paths: list[Path],
    crane: CraneParams,
    mode: str = "greedy",
    beam_width: int = 4,
    online_H: int | None = None,
    amp_dtype: torch.dtype | None = None,
    batched: bool = True,
    calibrate_b1_by_scale: bool = False,
    partial_cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    if mode == "greedy":
        if not batched:
            return [eval_instance_greedy(model, p, crane, online_H=online_H, amp_dtype=amp_dtype) for p in paths]

        results = eval_suite_batched(model, paths, crane, online_H=online_H, amp_dtype=amp_dtype)
        if calibrate_b1_by_scale and paths:
            scale_rep: dict[str, Path] = {}
            for p, rec in zip(paths, results):
                sc = "_".join(rec["instance"].split("_")[:2])
                if sc not in scale_rep or rec["instance"].endswith("_001"):
                    scale_rep[sc] = p
            b1_exact_by_name: dict[str, float] = {}
            b1_scale_means: dict[str, float] = {}
            batched_w_by_name = {rec["instance"]: rec["w"] for rec in results}
            max_rel_w_diff = 0.0
            for sc, rp in scale_rep.items():
                r_b1 = eval_instance_greedy(model, rp, crane, online_H=online_H, amp_dtype=amp_dtype)
                b1_exact_by_name[r_b1["instance"]] = r_b1["runtime_s"]
                b1_scale_means[sc] = r_b1["runtime_s"]
                bw = batched_w_by_name.get(r_b1["instance"], r_b1["w"])
                rel_diff = abs(bw - r_b1["w"]) / max(abs(r_b1["w"]), 1e-9)
                max_rel_w_diff = max(max_rel_w_diff, rel_diff)
            for rec in results:
                inst = rec["instance"]
                if inst in b1_exact_by_name:
                    rec["runtime_s"] = b1_exact_by_name[inst]
                else:
                    sc = "_".join(inst.split("_")[:2])
                    if sc in b1_scale_means:
                        rec["runtime_s"] = b1_scale_means[sc]
            print(f"  [Eval] B=1 calibration ({len(scale_rep)} scales): max_rel_w_diff={max_rel_w_diff:.2e}", flush=True)
        return results

    done_map: dict[str, dict[str, Any]] = {}
    if partial_cache_path is not None and partial_cache_path.is_file():
        try:
            cached_list = json.loads(partial_cache_path.read_text(encoding="utf-8"))
            if isinstance(cached_list, list):
                done_map = {str(r["instance"]): r for r in cached_list if isinstance(r, dict) and "instance" in r}
                print(f"[Eval] Resuming VGBS from {len(done_map)}/{len(paths)} cached instances", flush=True)
        except Exception as exc:
            print(f"[Eval] Warning reading partial VGBS cache {partial_cache_path}: {exc}", flush=True)

    results = []
    for p in paths:
        if p.stem in done_map:
            results.append(done_map[p.stem])
            continue

        yt, name, meta = load_crp_instance(p, device=device)
        if name in done_map:
            results.append(done_map[name])
            continue

        env_tmp = BatchedCRPEnv(yt, crane=crane, auto_clear=False)
        lb_v, lb_s, _, _ = env_tmp.compute_lb_components()
        lb_valid = float(lb_v[0].item())
        lb_shin = float(lb_s[0].item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        out = run_vgbs(
            model, yt, crane=crane, beam_width=beam_width, branch_k=3,
            theta_conf=0.85, use_value_guidance=(mode == "vgbs"), amp_dtype=amp_dtype,
        )
        w = float(out["w"])
        rel = int(out["relocations"])
        xb = int(out["cross_bay"])
        wl = int(out["well_located"])
        bc = int(out["bay_coloc"])
        gap_s = 100.0 * (w - lb_shin) / lb_shin
        rt = float(out["runtime_s"])
        rec = {
            "instance": name,
            "B": meta["B"],
            "R": meta["R"],
            "T": meta["T"],
            "N": meta["N"],
            "w": w,
            "lb_shin": lb_shin,
            "lb_valid": lb_valid,
            "gap_shin": gap_s,
            "gap_valid": 100.0 * (w - lb_valid) / lb_valid,
            "relocations": rel,
            "cross_bay": xb,
            "well_located": wl,
            "bay_coloc": bc,
            "well_located_pct": (100.0 * wl / rel) if rel > 0 else 100.0,
            "cross_bay_pct": (100.0 * xb / rel) if rel > 0 else 0.0,
            "bay_coloc_pct": (100.0 * bc / xb) if xb > 0 else 0.0,
            "runtime_s": rt,
        }
        results.append(rec)
        done_map[name] = rec
        if partial_cache_path is not None:
            partial_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = partial_cache_path.with_name(f"{partial_cache_path.name}.tmp")
            tmp_p.write_text(json.dumps(results), encoding="utf-8")
            os.replace(tmp_p, partial_cache_path)
            print(f"[VGBS-W{beam_width}] ({len(results)}/{len(paths)}) {name}: gap={gap_s:.2f}% rt={rt:.1f}s", flush=True)
    return results


def summarize_records(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {}
    return {
        "n": len(records),
        "gap_shin": float(np.mean([r["gap_shin"] for r in records])),
        "gap_valid": float(np.mean([r["gap_valid"] for r in records])),
        "runtime_s": float(np.mean([r["runtime_s"] for r in records])),
        "relocations": float(np.mean([r["relocations"] for r in records])),
        "well_located_pct": float(np.mean([r["well_located_pct"] for r in records])),
        "cross_bay_pct": float(np.mean([r["cross_bay_pct"] for r in records])),
        "bay_coloc_pct": float(np.mean([r["bay_coloc_pct"] for r in records])),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate HiPhy-GT checkpoint across Suites 1-5")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--tag", type=str, default="eval")
    p.add_argument("--suites", type=str, nargs="+", default=["suite1", "suite2"])
    p.add_argument("--mode", type=str, default="greedy", choices=["greedy", "vgbs", "beam"])
    p.add_argument("--beam-width", type=int, default=4)
    p.add_argument("--online-horizons", type=int, nargs="*", default=[1, 5, 10, 20])
    p.add_argument("--capture-attn", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device.type == "cuda" else None)

    model, ckpt = load_model_from_ckpt(Path(args.ckpt), device)
    root = Path(__file__).resolve().parents[1]
    bench = root / "benchmarks"
    out_dir = Path(args.out_dir or os.environ.get("RGX_OUTPUT_DIR", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    crane_std = CraneParams()
    payload: dict[str, Any] = {
        "tag": args.tag,
        "ckpt": str(args.ckpt),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "mode": args.mode,
        "beam_width": args.beam_width,
        "suites": {},
    }

    if "suite1" in args.suites:
        r_paths = sorted((bench / "lee_lee").glob("R*.txt"))
        u_paths = sorted((bench / "lee_lee").glob("U*.txt"))
        r_recs = eval_suite(model, r_paths, crane_std, mode=args.mode, beam_width=args.beam_width, amp_dtype=amp_dtype)
        u_recs = eval_suite(model, u_paths, crane_std, mode=args.mode, beam_width=args.beam_width, amp_dtype=amp_dtype)
        payload["suites"]["suite1_R"] = r_recs
        payload["suites"]["suite1_U"] = u_recs
        print(f"[{args.tag}] Suite1 R: {summarize_records(r_recs)} | U: {summarize_records(u_recs)}", flush=True)

    if "suite2" in args.suites:
        l_paths = sorted((bench / "large_scale").glob("*.txt"))
        l_recs = eval_suite(model, l_paths, crane_std, mode=args.mode, beam_width=args.beam_width, amp_dtype=amp_dtype)
        payload["suites"]["suite2"] = l_recs
        print(f"[{args.tag}] Suite2: {summarize_records(l_recs)}", flush=True)

    if "suite3" in args.suites:
        s_paths = sorted((bench / "stress_test").glob("*.txt"))
        s_recs = eval_suite(model, s_paths, crane_std, mode="greedy", amp_dtype=amp_dtype)
        payload["suites"]["suite3"] = s_recs
        print(f"[{args.tag}] Suite3: {summarize_records(s_recs)}", flush=True)

    if "suite4" in args.suites:
        r_paths = sorted((bench / "lee_lee").glob("R*.txt"))
        online_res = {}
        for h in args.online_horizons:
            h_recs = eval_suite(model, r_paths, crane_std, mode="greedy", online_H=h, amp_dtype=amp_dtype)
            online_res[f"H{h}"] = h_recs
            print(f"[{args.tag}] Suite4 H={h}: {summarize_records(h_recs)}", flush=True)
        payload["suites"]["suite4_online"] = online_res

    if "suite5" in args.suites:
        profs = json.loads((bench / "kinematics_profiles.json").read_text(encoding="utf-8"))
        r_paths = sorted((bench / "lee_lee").glob("R*.txt"))
        kin_res = {}
        for pkey, pval in profs.items():
            cp = CraneParams(
                gamma_row=pval["gamma_row"],
                gamma_bay=pval["gamma_bay"],
                gamma_acc=pval["gamma_acc"],
                gamma_pd=pval["gamma_pd"],
            )
            k_recs = eval_suite(model, r_paths, cp, mode="greedy", amp_dtype=amp_dtype)
            kin_res[pkey] = k_recs
            print(f"[{args.tag}] Suite5 {pkey}: {summarize_records(k_recs)}", flush=True)
        payload["suites"]["suite5_kinematics"] = kin_res

    if args.capture_attn:
        attn_samples = {}
        for sample_name in ["R011608_0090_001.txt", "R101606_0720_001.txt", "R301608_2880_001.txt"]:
            sp = (bench / "lee_lee" / sample_name) if (bench / "lee_lee" / sample_name).exists() else (bench / "large_scale" / sample_name)
            if sp.exists():
                attn_samples[sample_name.replace(".txt", "")] = eval_instance_greedy(
                    model, sp, crane_std, amp_dtype=amp_dtype, capture_attn=True
                )
        payload["attention_samples"] = attn_samples

    out_json = out_dir / f"{args.tag}_eval.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Standard result.json for rgx.py
    s1r = summarize_records(payload["suites"].get("suite1_R", []))
    s2 = [r for r in payload["suites"].get("suite2", []) if r["instance"].startswith("R301608_2880")]
    s2_30 = summarize_records(s2)
    summary_res = {
        "job_name": args.tag,
        "gate": "eval",
        "seed": int(ckpt.get("seed", 42)) if "seed" in ckpt else 42,
        "gpu": payload["gpu"],
        "params": sum(p.numel() for p in model.parameters()),
        "sec_per_epoch": 0.0,
        "peak_vram_gb": round((torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0, 3),
        "metrics": {
            "lee_r_gap_shin": round(s1r.get("gap_shin", 0.0), 3),
            "lee_r_gap_valid": round(s1r.get("gap_valid", 0.0), 3),
            "r301608_gap_shin": round(s2_30.get("gap_shin", 0.0), 3),
        },
        "ok": True,
    }
    (out_dir / "result.json").write_text(json.dumps(summary_res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
