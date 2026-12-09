"""Exact 6 scale-invariant GPU-vectorized input tensors in pure FP32 + Online CRP anti-leakage."""

from __future__ import annotations

import torch
import torch.nn.functional as nnF

from .config import AblationConfig
from .env import BatchedCRPEnv


def extract_features(
    env: BatchedCRPEnv,
    online_H: int | None = None,
    ablation: AblationConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Compute exact (C, F, E_tier, E_row, E_bay, E_act, masks) purely in FP32 on env.device."""
    abl = ablation or AblationConfig()
    E, B, R, T = env.E, env.B, env.R, env.T
    S = B * R
    dev = env.device
    tau0 = float(env.crane.tau0)

    phys = env.compute_rho_1step(online_H=online_H, no_coupling=abl.no_coupling, dtype=torch.float32)
    x_eff_yard = phys["x_eff_yard"]  # (E, B, R, T) float32
    x_blk_eff = phys["x_blk_eff"]  # (E,) float32
    x_min = phys["x_min"]  # (E, B, R) float32
    w_ij = phys["w_ij"]  # (E, B, R) float32
    delta_rel = phys["delta_rel"]  # (E, B, R) float32
    delta_ret = phys["delta_ret"]  # (E, B, R) float32
    delta_chain = phys["delta_chain"]  # (E, B, R) float32
    rho_1step = phys["rho_1step"]  # (E, B, R) float32
    prev_bay = phys["prev_bay"]  # (E,) long
    next_bay = phys["next_bay"]  # (E,) long

    n_rem_f = env.n_rem.float().clamp(min=1.0)
    log1p_n = torch.log1p(n_rem_f)  # (E,)
    tier_mask = (env.yard > 0).view(E, S, T)  # (E, BR, T) bool
    heights_flat = env.heights.view(E, S)  # (E, BR)

    delta_max = env._delta_max

    # --- 1. Container-level tensor C: (E, BR, T, 7) ---
    x_flat = x_eff_yard.view(E, S, T)
    n_rem_4 = n_rem_f.view(E, 1, 1)
    log1p_n_3 = log1p_n.view(E, 1, 1)

    x_glob = 1.0 - (x_flat - 1.0) / n_rem_4
    x_urg = 1.0 / (1.0 + torch.log(x_flat.clamp(min=1.0)))
    diff_blk = x_flat - x_blk_eff.view(E, 1, 1)
    delta_rel_prio = torch.sign(diff_blk) * torch.log1p(diff_blk.abs()) / log1p_n_3

    if abl.no_tau0_delta_rel:
        x_urg = torch.zeros_like(x_urg)
        delta_rel_prio = torch.zeros_like(delta_rel_prio)

    inf_val = float(env.n_init + 1000)
    x_safe = torch.where(tier_mask, x_flat, inf_val)
    prefix_min, _ = torch.cummin(x_safe, dim=-1)
    if T > 1:
        i_inv = nnF.pad((prefix_min[:, :, :-1] < x_flat[:, :, 1:]).float(), (1, 0))
    else:
        i_inv = torch.zeros((E, S, T), dtype=torch.float32, device=dev)

    t_denom = float(max(1, T - 1))
    dist_top = (heights_flat.float().unsqueeze(-1) - 1.0 - env._k_idx) / t_denom

    if online_H is None:
        m_known = env._ones_est
    else:
        m_known = (phys["y_rel"].view(E, S, T) <= online_H).float()

    C = torch.stack(
        [
            x_glob,
            x_urg,
            delta_rel_prio,
            i_inv,
            env._k_norm.expand(E, S, T),
            dist_top,
            m_known,
        ],
        dim=-1,
    )
    C = torch.where(tier_mask.unsqueeze(-1), C, 0.0)

    # --- 2. Stack-level tensor F: (E, BR, 8) ---
    bay_flat = env._bay_flat
    is_target_bay = (bay_flat == env.target_bay.view(E, 1)).float()
    h_f = heights_flat.float()
    h_norm = h_f / float(T)
    free_norm = (float(T) - h_f) / float(T)
    is_empty = (heights_flat == 0).float()
    alpha = (n_rem_f / float(S * T)).view(E, 1).expand(E, S)

    if abl.no_coupling:
        is_neighbor_bay = torch.zeros((E, S), dtype=torch.float32, device=dev)
    else:
        is_neighbor_bay = (
            ((prev_bay >= 0).view(E, 1) & (bay_flat == prev_bay.view(E, 1)))
            | ((next_bay >= 0).view(E, 1) & (bay_flat == next_bay.view(E, 1)))
        ).float()

    d_rel_flat = delta_rel.view(E, S)
    d_ret_flat = delta_ret.view(E, S)
    if abl.no_tau0_delta_rel:
        c_rel_hat = d_rel_flat / float(delta_max)
        c_ret_hat = d_ret_flat / float(delta_max)
    else:
        c_rel_hat = torch.log1p(d_rel_flat / tau0)
        c_ret_hat = torch.log1p(d_ret_flat / tau0)

    F = torch.stack(
        [
            c_rel_hat,
            c_ret_hat,
            is_target_bay,
            h_norm,
            free_norm,
            is_empty,
            alpha,
            is_neighbor_bay,
        ],
        dim=-1,
    )

    # --- 3 & 4. Cached E_tier (T, T, 2), E_row (R, R, 2), E_bay static (B, B, 3) ---
    E_tier = env._E_tier
    E_row, E_bay_static = env.get_static_edges(abl.no_tau0_delta_rel)

    # --- 5. E_bay: (E, B, B, 4) ---
    w_flow = torch.zeros((E, B, B), dtype=torch.float32, device=dev)
    if not abl.no_coupling and env._wf_max >= 1:
        n_known_max = env.n_init if online_H is None else min(online_H, env.n_init)
        w_f = min(20, n_known_max - 1)
        if w_f >= 1:
            wf_range = env._wf_range[:, : w_f + 1]
            cids_base = env.next_target.view(E, 1) + wf_range
            valid_c = wf_range < env.n_rem.view(E, 1)
            if online_H is not None:
                valid_c = valid_c & (wf_range < online_H)
            cids_safe = cids_base.clamp(min=0, max=env.n_init)
            pos_bay = torch.gather(env.pos_stack, 1, cids_safe) // R
            weights = env._wf_weights[:, :w_f]
            b_from = pos_bay[:, :w_f]
            b_to = pos_bay[:, 1 : w_f + 1]
            step_ok = valid_c[:, :w_f] & valid_c[:, 1 : w_f + 1]
            w_step = weights * step_ok.float()
            z_f = w_step.sum(dim=-1).clamp(min=1e-8)
            flat_flow = torch.zeros((E, B * B), dtype=torch.float32, device=dev)
            flat_flow.scatter_add_(1, b_from * B + b_to, w_step)
            w_flow = (flat_flow / z_f.view(E, 1)).view(E, B, B)

    E_bay = torch.cat([E_bay_static.unsqueeze(0).expand(E, B, B, 3), w_flow.unsqueeze(-1)], dim=-1)

    # --- 6. E_act: (E, BR, 8) ---
    w_flat = w_ij.view(E, S)
    x_min_flat = x_min.view(E, S)
    diff_min = x_min_flat - x_blk_eff.view(E, 1)
    m_signed = torch.sign(diff_min) * torch.log1p(diff_min.abs()) / log1p_n.view(E, 1)
    m_ij = torch.where(heights_flat == 0, 1.0, m_signed)
    rho_hat = torch.log1p(rho_1step.view(E, S))
    d_chain_hat = torch.tanh(delta_chain.view(E, S) / (2.0 * tau0))
    free_after = (float(T) - h_f - 1.0) / float(T)

    if abl.pure_raw_order:
        w_flat = torch.zeros_like(w_flat)
        m_ij = torch.zeros_like(m_ij)
        rho_hat = torch.zeros_like(rho_hat)
    if abl.no_coupling:
        d_chain_hat = torch.zeros_like(d_chain_hat)

    E_act = torch.stack(
        [
            w_flat,
            m_ij,
            rho_hat,
            d_chain_hat,
            c_rel_hat,
            is_target_bay,
            free_after,
            is_empty,
        ],
        dim=-1,
    )

    target_idx = env.target_bay * R + env.target_row
    return {
        "C": C,
        "F": F,
        "E_tier": E_tier,
        "E_row": E_row,
        "E_bay": E_bay,
        "E_act": E_act,
        "tier_mask": tier_mask,
        "heights": heights_flat.clone(),
        "target_idx": target_idx,
        "target_bay": env.target_bay.clone(),
        "valid_mask": env.valid_action_mask(),
        "n_rem": env.n_rem.clone(),
        "rho_1step": rho_1step.view(E, S),
    }
