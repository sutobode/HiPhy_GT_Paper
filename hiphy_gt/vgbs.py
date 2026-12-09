"""Cached Selective Value-Guided Beam Search (VGBS) & Unguided Policy Beam Search."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .config import AblationConfig, CraneParams
from .env import BatchedCRPEnv
from .features import extract_features
from .model import HiPhyGT


@dataclass
class _BeamNode:
    yard_np: np.ndarray  # int16 (B, R, T)
    crane_bay: int
    crane_row_1b: int
    w_acc: float
    relocs: int
    cross_bay: int
    well_loc: int
    bay_coloc: int
    probs: np.ndarray | None  # cached (B*R,) float32
    f_score: float = 0.0
    cum_logp: float = 0.0


def _env_from_nodes(
    nodes: list[_BeamNode],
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


@torch.no_grad()
def run_vgbs(
    model: HiPhyGT,
    yard_t: torch.Tensor,
    crane: CraneParams | None = None,
    beam_width: int = 4,
    branch_k: int = 3,
    theta_conf: float = 0.85,
    use_value_guidance: bool = True,
    ablation: AblationConfig | None = None,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Run Algorithm 2: Cached Selective VGBS (or Unguided Policy Beam Search if use_value_guidance=False)."""
    t0 = time.perf_counter()
    c = crane or CraneParams()
    device = next(model.parameters()).device
    model.eval()
    abl = ablation or model.ablation

    init_env = BatchedCRPEnv(yard_t.to(device), crane=c, auto_clear=True)
    if init_env.done.all():
        return {
            "w": float(init_env.total_time[0].item()),
            "relocations": 0,
            "cross_bay": 0,
            "well_located": 0,
            "bay_coloc": 0,
            "runtime_s": float(time.perf_counter() - t0),
        }

    # Initial batched forward pass
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
        feat0 = extract_features(init_env, ablation=abl)
        out0 = model(feat0)
    probs0 = torch.softmax(out0["logits"], dim=-1)[0].cpu().numpy()

    root = _BeamNode(
        yard_np=init_env.rel_yard()[0].cpu().numpy().astype(np.int16),
        crane_bay=int(init_env.crane_bay[0].item()),
        crane_row_1b=int(init_env.crane_row_1b[0].item()),
        w_acc=float(init_env.total_time[0].item()),
        relocs=0,
        cross_bay=0,
        well_loc=0,
        bay_coloc=0,
        probs=probs0,
    )

    if beam_width <= 1:
        # Pure greedy fast path on GPU
        env = init_env
        probs_curr = torch.from_numpy(probs0).to(device).unsqueeze(0)
        for _ in range(env.S * env.T * env.T):
            act = probs_curr.argmax(dim=-1)
            env.step(act)
            if env.done.all():
                break
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                feat = extract_features(env, ablation=abl)
                out = model(feat)
            probs_curr = torch.softmax(out["logits"], dim=-1)
        return {
            "w": float(env.total_time[0].item()),
            "relocations": int(env.relocations[0].item()),
            "cross_bay": int(env.cross_bay_relocs[0].item()),
            "well_located": int(env.well_located_relocs[0].item()),
            "bay_coloc": int(env.bay_coloc_relocs[0].item()),
            "runtime_s": float(time.perf_counter() - t0),
        }

    beam: list[_BeamNode] = [root]
    best_term: _BeamNode | None = None
    best_w = float("inf")
    max_depth = init_env.S * init_env.T * init_env.T

    for _ in range(max_depth):
        if not beam:
            break
        # Expand beam using cached policies
        parent_nodes: list[_BeamNode] = []
        cand_actions: list[int] = []
        cand_logps: list[float] = []

        for node in beam:
            assert node.probs is not None
            p = node.probs
            p_max = float(p.max())
            if p_max >= theta_conf:
                acts = [int(np.argmax(p))]
            else:
                k = min(branch_k, int((p > 1e-12).sum()) or 1)
                acts = np.argsort(-p)[:k].tolist()
            for a in acts:
                parent_nodes.append(node)
                cand_actions.append(int(a))
                cand_logps.append(node.cum_logp + float(np.log(max(float(p[a]), 1e-12))))

        # Batch step all candidate expansions on GPU
        step_env = _env_from_nodes(parent_nodes, c, device)
        act_t = torch.tensor(cand_actions, dtype=torch.long, device=device)
        step_env.step(act_t)

        done_np = step_env.done.cpu().numpy()
        w_np = step_env.total_time.cpu().numpy()
        yards_np = step_env.rel_yard().cpu().numpy().astype(np.int16)
        cb_np = step_env.crane_bay.cpu().numpy()
        cr_np = step_env.crane_row_1b.cpu().numpy()
        rel_np = step_env.relocations.cpu().numpy()
        xb_np = step_env.cross_bay_relocs.cpu().numpy()
        wl_np = step_env.well_located_relocs.cpu().numpy()
        bc_np = step_env.bay_coloc_relocs.cpu().numpy()

        # Deduplicate non-terminal states via int16 bytes key, keeping lowest W_acc
        dedup: dict[bytes, _BeamNode] = {}
        for idx in range(len(parent_nodes)):
            w_val = float(w_np[idx])
            if done_np[idx]:
                if w_val < best_w:
                    best_w = w_val
                    best_term = _BeamNode(
                        yard_np=yards_np[idx],
                        crane_bay=int(cb_np[idx]),
                        crane_row_1b=int(cr_np[idx]),
                        w_acc=w_val,
                        relocs=int(rel_np[idx]),
                        cross_bay=int(xb_np[idx]),
                        well_loc=int(wl_np[idx]),
                        bay_coloc=int(bc_np[idx]),
                        probs=None,
                        cum_logp=cand_logps[idx],
                    )
                continue
            if w_val >= best_w:
                continue
            key = yards_np[idx].tobytes() + int(cb_np[idx]).to_bytes(2, "little", signed=True) + int(cr_np[idx]).to_bytes(2, "little", signed=True)
            prev = dedup.get(key)
            if prev is None or w_val < prev.w_acc:
                dedup[key] = _BeamNode(
                    yard_np=yards_np[idx],
                    crane_bay=int(cb_np[idx]),
                    crane_row_1b=int(cr_np[idx]),
                    w_acc=w_val,
                    relocs=int(rel_np[idx]),
                    cross_bay=int(xb_np[idx]),
                    well_loc=int(wl_np[idx]),
                    bay_coloc=int(bc_np[idx]),
                    probs=None,
                    cum_logp=cand_logps[idx],
                )

        if not dedup:
            break

        cands = list(dedup.values())
        eval_env = _env_from_nodes(cands, c, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            feat = extract_features(eval_env, ablation=abl)
            out = model(feat)
        probs_batch = torch.softmax(out["logits"], dim=-1).cpu().numpy()

        if use_value_guidance:
            lb_valid = eval_env.compute_lb_valid().cpu().numpy()
            v_hat = out["v_hat"].cpu().numpy()
            for i, node in enumerate(cands):
                node.probs = probs_batch[i]
                node.f_score = node.w_acc + float(lb_valid[i]) + c.tau0 * float(v_hat[i])
            cands.sort(key=lambda n: n.f_score)
        else:
            for i, node in enumerate(cands):
                node.probs = probs_batch[i]
            cands.sort(key=lambda n: -n.cum_logp)

        beam = cands[:beam_width]

    assert best_term is not None, "VGBS failed to reach a terminal state"
    return {
        "w": float(best_term.w_acc),
        "relocations": best_term.relocs,
        "cross_bay": best_term.cross_bay,
        "well_located": best_term.well_loc,
        "bay_coloc": best_term.bay_coloc,
        "runtime_s": float(time.perf_counter() - t0),
    }
