"""Self-contained fair evaluation wrapper for Shin et al. (2026) pretrained checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CraneParams
from .env import BatchedCRPEnv, load_crp_instance


class _SkipConnection(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.module(x)


class _Normalization(nn.Module):
    def __init__(self, embed_dim: int, normalization: str = "instance") -> None:
        super().__init__()
        cls = {"batch": nn.BatchNorm1d, "instance": nn.InstanceNorm1d}[normalization]
        self.normalizer = cls(embed_dim, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.normalizer, nn.BatchNorm1d):
            return self.normalizer(x.view(-1, x.size(-1))).view(*x.size())
        return self.normalizer(x.permute(0, 2, 1)).permute(0, 2, 1)


class _ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k: int) -> None:
        super().__init__()
        self.d_k = d_k
        self.inf = 1e9

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        attn_score = torch.matmul(Q, K.transpose(2, 3)) / math.sqrt(self.d_k)
        if mask is not None:
            attn_score = attn_score.masked_fill(mask[:, None, None, :, 0].repeat(1, attn_score.size(1), 1, 1) == True, -self.inf)
        attn_dist = F.softmax(attn_score, dim=-1)
        return torch.matmul(attn_dist, V), attn_dist


class _MultiHeadAttention(nn.Module):
    def __init__(self, n_heads: int, embed_dim: int, is_encoder: bool) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.embed_dim = embed_dim
        self.d_k = embed_dim // n_heads
        self.d_v = embed_dim // n_heads
        self.is_encoder = is_encoder
        if self.is_encoder:
            self.W_Q = nn.Linear(embed_dim, embed_dim, bias=False)
            self.W_K = nn.Linear(embed_dim, embed_dim, bias=False)
            self.W_V = nn.Linear(embed_dim, embed_dim, bias=False)
            self.W_O = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attention = _ScaledDotProductAttention(self.d_k)

    def forward(self, x: list[torch.Tensor], mask: torch.Tensor | None = None) -> torch.Tensor:
        Q, K, V = x
        bs, lq, lk = Q.size(0), Q.size(1), K.size(1)
        if self.is_encoder:
            residual = Q
            Q, K, V = self.W_Q(Q), self.W_K(K), self.W_V(V)
        Q = Q.view(bs, lq, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(bs, lk, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(bs, lk, self.n_heads, self.d_v).transpose(1, 2)
        out, _ = self.attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(bs, lq, -1)
        if self.is_encoder:
            out = residual + self.W_O(out)
        return out


class _MultiHeadAttentionLayer(nn.Module):
    def __init__(self, n_heads: int, embed_dim: int, ff_hidden: int = 512) -> None:
        super().__init__()
        self.MHA = _MultiHeadAttention(n_heads, embed_dim=embed_dim, is_encoder=True)
        self.BN1 = _Normalization(embed_dim, "instance")
        self.BN2 = _Normalization(embed_dim, "instance")
        self.FF_sub = _SkipConnection(
            nn.Sequential(nn.Linear(embed_dim, ff_hidden), nn.ReLU(), nn.Linear(ff_hidden, embed_dim))
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.BN1(self.MHA([x, x, x], mask=mask))
        return self.BN2(self.FF_sub(x))


class ShinEncoder(nn.Module):
    def __init__(self, embed_dim: int = 128, n_layers: int = 3, n_heads: int = 8, ff_hidden: int = 512) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.init_embed_dim = 10  # 6 + fill + layout + 2 travel
        self.fcs = nn.Sequential(
            nn.Linear(self.init_embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim),
        )
        self.pos_enc = nn.Sequential(nn.Linear(1, 16, bias=True), nn.ReLU(), nn.Linear(16, 1, bias=True))
        self.init_stack_emb = nn.Sequential(
            nn.Linear(2, embed_dim // 2, bias=True), nn.ReLU(), nn.Linear(embed_dim // 2, embed_dim, bias=True)
        )
        self.LSTM = nn.LSTM(input_size=embed_dim, hidden_size=embed_dim, batch_first=True, num_layers=1)
        self.LSTM_embed = nn.Linear(embed_dim * 2, embed_dim, bias=True)
        self.fcs3 = nn.Sequential(nn.Linear(embed_dim * 2, ff_hidden), nn.ReLU(), nn.Linear(ff_hidden, embed_dim))
        self.encoder_layers = nn.ModuleList(
            [_MultiHeadAttentionLayer(n_heads, embed_dim, ff_hidden) for _ in range(n_layers)]
        )
        self.fcs2 = nn.Sequential(nn.Linear(embed_dim * 2, ff_hidden), nn.ReLU(), nn.Linear(ff_hidden, embed_dim))

    def stack_position_feature(
        self, x: torch.Tensor, tier: int, empty_prio: torch.Tensor,
        t_acc: float, t_bay: float, t_row: float, batch: int, stack: int, n_bays: int, n_rows: int,
    ) -> torch.Tensor:
        dev = x.device
        stack_len = (x > 0).sum(dim=2)
        change_empty = torch.where(x == 0., empty_prio, x)
        min_due = change_empty.min(dim=2)[0].view(batch, stack, 1)
        is_target = torch.where((min_due == 1) & (stack_len.unsqueeze(-1) > 0), 1., 0.)
        zero_rows = is_target.sum(dim=1).squeeze(-1) == 0
        if zero_rows.any():
            is_target[zero_rows, 0, 0] += 1
        stack_height = stack_len.view(batch, stack, 1).float()

        stack_indices = torch.arange(stack, device=dev)
        stack_rows = (stack_indices % n_rows + 1).unsqueeze(0).expand(batch, -1)
        target_mask = is_target.squeeze(-1).bool()
        target_rows = stack_rows[target_mask]
        stack_bays = (stack_indices // n_rows + 1).unsqueeze(0).expand(batch, -1)
        target_bays = stack_bays[target_mask]

        row_diff = (stack_rows - target_rows.unsqueeze(-1)).abs().float().unsqueeze(-1)
        bay_diff = (stack_bays - target_bays.unsqueeze(-1)).abs().float().unsqueeze(-1)

        reloc_time = t_row * row_diff + t_bay * bay_diff + t_acc * (bay_diff > 0).float()
        truck_time = t_row * stack_rows.unsqueeze(-1).float()
        travel_time = torch.cat([reloc_time, truck_time], dim=-1)
        max_val = travel_time.amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        travel_time = travel_time / max_val

        stack_rows_f = (stack_rows - 1) / (n_rows - 1) if n_rows > 1 else (stack_rows - 1).float()
        row_diff_f = row_diff / (n_rows - 1) if n_rows > 1 else row_diff
        stack_bays_f = (stack_bays - 1) / (n_bays - 1) if n_bays > 1 else (stack_bays - 1).float()
        bay_diff_f = bay_diff / (n_bays - 1) if n_bays > 1 else bay_diff

        nonzero_count = (x > 0).sum(dim=(1, 2), keepdim=True).float()
        fill_ratio = (nonzero_count / (x.shape[1] * x.shape[2])).expand(-1, x.shape[1], -1)
        layout_ratio = torch.full_like(min_due, n_bays / n_rows)

        ft = torch.cat([
            stack_height, tier - stack_height,
            stack_rows_f.unsqueeze(-1), row_diff_f,
            stack_bays_f.unsqueeze(-1), bay_diff_f,
            fill_ratio, layout_ratio, travel_time,
        ], dim=2)
        return self.fcs(ft)

    def forward(self, x: torch.Tensor, n_bays: int, n_rows: int, t_acc: float, t_bay: float, t_row: float) -> tuple[torch.Tensor, torch.Tensor]:
        batch, stack, tier = x.size()
        empty_priority = (x > 0).sum(dim=(1, 2)).view(batch, 1, 1).float() + 1.0
        x2 = self.stack_position_feature(x, tier, empty_priority, t_acc, t_bay, t_row, batch, stack, n_bays, n_rows)

        xc = x.clone()
        xmax = xc.amax(dim=(1, 2), keepdim=True).clamp(min=1.0)
        xc = torch.where(xc > 0, 1.0 - (xc - 1.0) / xmax, xc)
        xc = xc.view(batch, stack, tier, 1)
        asc = self.pos_enc(torch.linspace(0, 1, tier, device=x.device).repeat(batch, stack, 1).unsqueeze(-1))
        xc = self.init_stack_emb(torch.cat([xc, asc], dim=3)).view(batch * stack, tier, self.embed_dim)
        output, (hidden_states, _) = self.LSTM(xc)
        o = output.mean(dim=1).view(batch, stack, self.embed_dim)
        h = hidden_states[0].view(batch, stack, self.embed_dim)
        x_enc = self.fcs3(torch.cat([self.LSTM_embed(torch.cat([o, h], dim=2)), x2], dim=2))

        for layer in self.encoder_layers:
            x_enc = layer(x_enc, None)
            x_reshaped = x_enc.view(batch, n_bays, n_rows, self.embed_dim)
            bay_emb = x_reshaped.mean(dim=2).unsqueeze(2).repeat(1, 1, n_rows, 1).reshape(batch, -1, self.embed_dim)
            x_enc = self.fcs2(torch.cat([x_enc, bay_emb], dim=2))

        return x_enc, x_enc.mean(dim=1)


class ShinDecoder(nn.Module):
    def __init__(self, online: bool = False, online_known_num: int = 20) -> None:
        super().__init__()
        d = 128
        self.tanh_c = 10.0
        self.encoder = ShinEncoder(d, 3, 8, 512)
        self.W_target = nn.Linear(d, d, bias=False)
        self.W_global = nn.Linear(d, d, bias=False)
        self.W_K1 = nn.Linear(d, d, bias=False)
        self.W_K2 = nn.Linear(d, d, bias=False)
        self.W_Q = nn.Linear(d, d, bias=False)
        self.W_V = nn.Linear(d, d, bias=False)
        self.MHA = _MultiHeadAttention(8, d, is_encoder=False)
        self.online = online
        if online:
            self.mask_token = nn.Parameter(torch.tensor(float(online_known_num + 1)))

    def compute_logits(self, env: BatchedCRPEnv, eval_online_H: int | None = None) -> torch.Tensor:
        x_in = env.rel_yard().view(env.E, env.S, env.T).float()
        if self.online and eval_online_H is not None:
            x_in = x_in.clone()
            x_in[x_in > eval_online_H] = self.mask_token
        node_emb, graph_emb = self.encoder(
            x_in, env.B, env.R, env.crane.gamma_acc, env.crane.gamma_bay, env.crane.gamma_row
        )
        tgt_s = env.target_bay * env.R + env.target_row
        target_emb = node_emb[torch.arange(env.E, device=env.device), tgt_s, :]
        ctx = (self.W_target(target_emb) + self.W_global(graph_emb)).unsqueeze(1)
        q_ = self.W_Q(self.MHA([ctx, self.W_K1(node_emb), self.W_V(node_emb)]))
        k_ = self.W_K2(node_emb)
        logits = torch.matmul(q_, k_.transpose(1, 2)).squeeze(1) / math.sqrt(q_.size(-1))
        logits = self.tanh_c * torch.tanh(logits)
        return logits.float().masked_fill(~env.valid_action_mask(), -1e9)


class ShinModel(nn.Module):
    def __init__(self, online: bool = False, online_known_num: int = 20) -> None:
        super().__init__()
        self.decoder = ShinDecoder(online=online, online_known_num=online_known_num)


def load_shin_model(ckpt_path: Path, device: torch.device, online: bool = False) -> ShinModel:
    m = ShinModel(online=online, online_known_num=20).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


@dataclass
class _ShinBeamNode:
    yard_np: np.ndarray
    crane_bay: int
    crane_row_1b: int
    w_acc: float
    relocs: int
    cross_bay: int
    well_loc: int
    bay_coloc: int
    probs: np.ndarray | None
    cum_logp: float = 0.0


@torch.no_grad()
def eval_shin_instance(
    model: ShinModel,
    inst_path: Path,
    crane: CraneParams,
    beam_width: int = 1,
    branch_k: int = 3,
    theta_conf: float = 0.85,
    online_H: int | None = None,
) -> dict[str, Any]:
    device = next(model.decoder.parameters()).device
    yt, name, meta = load_crp_instance(inst_path, device=device)
    env = BatchedCRPEnv(yt, crane=crane, auto_clear=False)
    lb_v, lb_s, _, _ = env.compute_lb_components()
    lb_valid = float(lb_v[0].item())
    lb_shin = float(lb_s[0].item())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    env.total_time += env.auto_retrieve()
    if beam_width <= 1:
        max_steps = env.S * env.T * env.T
        for _ in range(max_steps):
            if env.done.all():
                break
            logits = model.decoder.compute_logits(env, eval_online_H=online_H)
            act = logits.argmax(dim=-1)
            env.step(act)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rt = time.perf_counter() - t0
        w = float(env.total_time[0].item())
        rel = int(env.relocations[0].item())
        xb = int(env.cross_bay_relocs[0].item())
        wl = int(env.well_located_relocs[0].item())
        bc = int(env.bay_coloc_relocs[0].item())
    else:
        # Fair Unguided Policy Beam Search with same K_b=3, theta_conf=0.85, int16 dedup
        if env.done.all():
            w, rel, xb, wl, bc = float(env.total_time[0].item()), 0, 0, 0, 0
        else:
            p0 = torch.softmax(model.decoder.compute_logits(env), dim=-1)[0].cpu().numpy()
            beam: list[_ShinBeamNode] = [_ShinBeamNode(
                yard_np=env.rel_yard()[0].cpu().numpy().astype(np.int16),
                crane_bay=int(env.crane_bay[0].item()),
                crane_row_1b=int(env.crane_row_1b[0].item()),
                w_acc=float(env.total_time[0].item()),
                relocs=0, cross_bay=0, well_loc=0, bay_coloc=0, probs=p0,
            )]
            best_w = float("inf")
            best_term: _ShinBeamNode | None = None
            for _ in range(env.S * env.T * env.T):
                if not beam:
                    break
                parents: list[_ShinBeamNode] = []
                acts: list[int] = []
                logps: list[float] = []
                for nd in beam:
                    assert nd.probs is not None
                    p = nd.probs
                    if float(p.max()) >= theta_conf:
                        chosen = [int(np.argmax(p))]
                    else:
                        k = min(branch_k, int((p > 1e-12).sum()) or 1)
                        chosen = np.argsort(-p)[:k].tolist()
                    for a in chosen:
                        parents.append(nd)
                        acts.append(int(a))
                        logps.append(nd.cum_logp + float(np.log(max(float(p[a]), 1e-12))))

                yards = torch.from_numpy(np.stack([n.yard_np for n in parents], axis=0)).to(device=device, dtype=torch.int32)
                senv = BatchedCRPEnv(yards, crane=crane, auto_clear=False)
                senv.crane_bay = torch.tensor([n.crane_bay for n in parents], dtype=torch.long, device=device)
                senv.crane_row_1b = torch.tensor([n.crane_row_1b for n in parents], dtype=torch.long, device=device)
                senv.total_time = torch.tensor([n.w_acc for n in parents], dtype=torch.float64, device=device)
                senv.relocations = torch.tensor([n.relocs for n in parents], dtype=torch.int32, device=device)
                senv.cross_bay_relocs = torch.tensor([n.cross_bay for n in parents], dtype=torch.int32, device=device)
                senv.well_located_relocs = torch.tensor([n.well_loc for n in parents], dtype=torch.int32, device=device)
                senv.bay_coloc_relocs = torch.tensor([n.bay_coloc for n in parents], dtype=torch.int32, device=device)
                senv.step(torch.tensor(acts, dtype=torch.long, device=device))

                done_np = senv.done.cpu().numpy()
                w_np = senv.total_time.cpu().numpy()
                y_np = senv.rel_yard().cpu().numpy().astype(np.int16)
                cb_np = senv.crane_bay.cpu().numpy()
                cr_np = senv.crane_row_1b.cpu().numpy()
                rel_np = senv.relocations.cpu().numpy()
                xb_np = senv.cross_bay_relocs.cpu().numpy()
                wl_np = senv.well_located_relocs.cpu().numpy()
                bc_np = senv.bay_coloc_relocs.cpu().numpy()

                dedup: dict[bytes, _ShinBeamNode] = {}
                for i in range(len(parents)):
                    wv = float(w_np[i])
                    if done_np[i]:
                        if wv < best_w:
                            best_w = wv
                            best_term = _ShinBeamNode(
                                y_np[i], int(cb_np[i]), int(cr_np[i]), wv,
                                int(rel_np[i]), int(xb_np[i]), int(wl_np[i]), int(bc_np[i]), None, logps[i]
                            )
                        continue
                    if wv >= best_w:
                        continue
                    key = y_np[i].tobytes() + int(cb_np[i]).to_bytes(2, "little", signed=True) + int(cr_np[i]).to_bytes(2, "little", signed=True)
                    prev = dedup.get(key)
                    if prev is None or wv < prev.w_acc:
                        dedup[key] = _ShinBeamNode(
                            y_np[i], int(cb_np[i]), int(cr_np[i]), wv,
                            int(rel_np[i]), int(xb_np[i]), int(wl_np[i]), int(bc_np[i]), None, logps[i]
                        )
                if not dedup:
                    break
                cands = list(dedup.values())
                ey = torch.from_numpy(np.stack([n.yard_np for n in cands], axis=0)).to(device=device, dtype=torch.int32)
                eenv = BatchedCRPEnv(ey, crane=crane, auto_clear=False)
                probs_b = torch.softmax(model.decoder.compute_logits(eenv), dim=-1).cpu().numpy()
                for i, nd in enumerate(cands):
                    nd.probs = probs_b[i]
                cands.sort(key=lambda n: -n.cum_logp)
                beam = cands[:beam_width]
            assert best_term is not None
            w = float(best_term.w_acc)
            rel, xb, wl, bc = best_term.relocs, best_term.cross_bay, best_term.well_loc, best_term.bay_coloc
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rt = time.perf_counter() - t0

    return {
        "instance": name,
        "B": meta["B"], "R": meta["R"], "T": meta["T"], "N": meta["N"],
        "w": w, "lb_shin": lb_shin, "lb_valid": lb_valid,
        "gap_shin": 100.0 * (w - lb_shin) / lb_shin,
        "gap_valid": 100.0 * (w - lb_valid) / lb_valid,
        "relocations": rel, "cross_bay": xb, "well_located": wl, "bay_coloc": bc,
        "well_located_pct": (100.0 * wl / rel) if rel > 0 else 100.0,
        "cross_bay_pct": (100.0 * xb / rel) if rel > 0 else 0.0,
        "bay_coloc_pct": (100.0 * bc / xb) if xb > 0 else 0.0,
        "runtime_s": rt,
    }


@torch.no_grad()
def eval_shin_batch(
    model: ShinModel,
    inst_paths: list[Path],
    crane: CraneParams,
    online_H: int | None = None,
) -> list[dict[str, Any]]:
    """Exact batched evaluation for Shin-2026 (InstanceNorm1d is batch-independent), preserving order."""
    device = next(model.decoder.parameters()).device
    groups: dict[tuple[int, int, int], list[tuple[int, torch.Tensor, str, dict[str, int], float, float]]] = {}
    for idx, p in enumerate(inst_paths):
        yt, name, meta = load_crp_instance(p, device=device)
        env0 = BatchedCRPEnv(yt, crane=crane, auto_clear=False)
        lb_v, lb_s, _, _ = env0.compute_lb_components()
        key = (meta["B"], meta["R"], meta["T"])
        groups.setdefault(key, []).append((idx, yt, name, meta, float(lb_v[0].item()), float(lb_s[0].item())))

    out: list[dict[str, Any] | None] = [None] * len(inst_paths)
    for items in groups.values():
        batch_y = torch.cat([it[1] for it in items], dim=0)
        env = BatchedCRPEnv(batch_y, crane=crane, auto_clear=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        env.total_time += env.auto_retrieve()
        max_steps = env.S * env.T * env.T
        for _ in range(max_steps):
            if env.done.all():
                break
            logits = model.decoder.compute_logits(env, eval_online_H=online_H)
            act = logits.argmax(dim=-1)
            env.step(act)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rt_each = (time.perf_counter() - t0) / max(1, len(items))

        ws = env.total_time.cpu().numpy()
        rels = env.relocations.cpu().numpy()
        xbs = env.cross_bay_relocs.cpu().numpy()
        wls = env.well_located_relocs.cpu().numpy()
        bcs = env.bay_coloc_relocs.cpu().numpy()
        for k, (orig_idx, _, name, meta, lb_valid, lb_shin) in enumerate(items):
            w = float(ws[k])
            rel = int(rels[k])
            xb = int(xbs[k])
            wl = int(wls[k])
            bc = int(bcs[k])
            out[orig_idx] = {
                "instance": name,
                "B": meta["B"], "R": meta["R"], "T": meta["T"], "N": meta["N"],
                "w": w, "lb_shin": lb_shin, "lb_valid": lb_valid,
                "gap_shin": 100.0 * (w - lb_shin) / lb_shin,
                "gap_valid": 100.0 * (w - lb_valid) / lb_valid,
                "relocations": rel, "cross_bay": xb, "well_located": wl, "bay_coloc": bc,
                "well_located_pct": (100.0 * wl / rel) if rel > 0 else 100.0,
                "cross_bay_pct": (100.0 * xb / rel) if rel > 0 else 0.0,
                "bay_coloc_pct": (100.0 * bc / xb) if xb > 0 else 0.0,
                "runtime_s": rt_each,
            }
    return [r for r in out if r is not None]


def _resolve_shin_ckpts(root: Path, prop_arg: str, onl_arg: str) -> tuple[Path, Path]:
    if prop_arg and Path(prop_arg).is_file() and onl_arg and Path(onl_arg).is_file():
        return Path(prop_arg), Path(onl_arg)
    local_base = root / "external" / "CRP_RL" / "baselines" / "models"
    if (local_base / "proposed" / "epoch(100).pt").is_file() and (local_base / "online" / "epoch(100).pt").is_file():
        return local_base / "proposed" / "epoch(100).pt", local_base / "online" / "epoch(100).pt"
    clone_dir = Path("/tmp/crp_rl")
    if not clone_dir.exists():
        print("[Shin2026] Cloning operagang/CRP_RL (--depth 1) into /tmp/crp_rl...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/operagang/CRP_RL", str(clone_dir)],
            check=True,
        )
    return (
        clone_dir / "baselines" / "models" / "proposed" / "epoch(100).pt",
        clone_dir / "baselines" / "models" / "online" / "epoch(100).pt",
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Fair evaluation of Shin-2026 checkpoints")
    p.add_argument("--proposed-ckpt", type=str, default="")
    p.add_argument("--online-ckpt", type=str, default="")
    p.add_argument("--out-dir", type=str, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    root = Path(__file__).resolve().parents[1]
    bench = root / "benchmarks"
    out_dir = Path(args.out_dir or os.environ.get("RGX_OUTPUT_DIR", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    prop_ckpt, onl_ckpt = _resolve_shin_ckpts(root, args.proposed_ckpt, args.online_ckpt)
    crane_std = CraneParams()
    m_prop = load_shin_model(prop_ckpt, device, online=False)
    m_onl = load_shin_model(onl_ckpt, device, online=True)

    r_paths = sorted((bench / "lee_lee").glob("R*.txt"))
    u_paths = sorted((bench / "lee_lee").glob("U*.txt"))
    l_paths = sorted((bench / "large_scale").glob("*.txt"))
    s_paths = sorted((bench / "stress_test").glob("*.txt"))

    def _flush_eval() -> None:
        tmp_p = out_dir / "shin2026_fair_eval.json.tmp"
        tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_p, out_dir / "shin2026_fair_eval.json")

    payload: dict[str, Any] = {"gpu": gpu_name}

    # Suite 1: exact B=1 runtime & quality on all 70 Lee & Lee instances
    s1_r = [eval_shin_instance(m_prop, x, crane_std) for x in r_paths]
    s1_u = [eval_shin_instance(m_prop, x, crane_std) for x in u_paths]
    payload["suite1_R"] = s1_r
    payload["suite1_U"] = s1_u
    _flush_eval()
    print(f"[Shin2026] Suite1 R={np.mean([r['gap_shin'] for r in s1_r]):.2f}%, U={np.mean([r['gap_shin'] for r in s1_u]):.2f}%", flush=True)

    # Suite 2: exact batched evaluation across all 160 Large-Scale + exact B=1 latency calibration on _001 per scale
    s2 = eval_shin_batch(m_prop, l_paths, crane_std)
    scales_l2 = [
        "R201606_1440", "R301606_2160", "R201608_1920", "R301608_2880",
        "U201606_1440", "U301606_2160", "U201608_1920", "U301608_2880",
    ]
    b1_exact_by_name: dict[str, float] = {}
    b1_scale_means: dict[str, float] = {}
    for sc in scales_l2:
        sp = bench / "large_scale" / f"{sc}_001.txt"
        if sp.is_file():
            r_b1 = eval_shin_instance(m_prop, sp, crane_std)
            b1_exact_by_name[r_b1["instance"]] = r_b1["runtime_s"]
            b1_scale_means[sc] = r_b1["runtime_s"]
    for rec in s2:
        inst = rec["instance"]
        if inst in b1_exact_by_name:
            rec["runtime_s"] = b1_exact_by_name[inst]
        else:
            sc_prefix = "_".join(inst.split("_")[:2])
            if sc_prefix in b1_scale_means:
                rec["runtime_s"] = b1_scale_means[sc_prefix]
    payload["suite2"] = s2
    payload["suite2_b1_runtime_by_scale"] = b1_scale_means
    _flush_eval()
    print(f"[Shin2026] Suite2 avg={np.mean([r['gap_shin'] for r in s2]):.2f}% | B1_R301608={b1_scale_means.get('R301608_2880', 0.0):.2f}s", flush=True)

    s3 = eval_shin_batch(m_prop, s_paths, crane_std)
    payload["suite3"] = s3
    _flush_eval()
    print(f"[Shin2026] Suite3 avg={np.mean([r['gap_shin'] for r in s3]):.2f}%", flush=True)

    s4 = {}
    for h in [1, 5, 10, 20]:
        s4[f"H{h}"] = eval_shin_batch(m_onl, r_paths, crane_std, online_H=h)
        print(f"[Shin2026] Suite4 H={h} avg={np.mean([r['gap_shin'] for r in s4[f'H{h}']]):.2f}%", flush=True)
    payload["suite4_online"] = s4
    _flush_eval()

    profs = json.loads((bench / "kinematics_profiles.json").read_text(encoding="utf-8"))
    s5 = {}
    for pkey, pval in profs.items():
        cp = CraneParams(pval["gamma_row"], pval["gamma_bay"], pval["gamma_acc"], pval["gamma_pd"])
        s5[pkey] = eval_shin_batch(m_prop, r_paths, cp)
        print(f"[Shin2026] Suite5 {pkey} avg={np.mean([r['gap_shin'] for r in s5[pkey]]):.2f}%", flush=True)
    payload["suite5_kinematics"] = s5
    _flush_eval()

    beam_w4_r = [eval_shin_instance(m_prop, x, crane_std, beam_width=4) for x in r_paths]
    beam_w8_r = [eval_shin_instance(m_prop, x, crane_std, beam_width=8) for x in r_paths]
    payload["suite1_R_beam_w4"] = beam_w4_r
    payload["suite1_R_beam_w8"] = beam_w8_r
    _flush_eval()
    print(f"[Shin2026] Suite1 R Beam-W4={np.mean([r['gap_shin'] for r in beam_w4_r]):.2f}%, Beam-W8={np.mean([r['gap_shin'] for r in beam_w8_r]):.2f}%", flush=True)

    r30 = [r for r in s2 if r["instance"].startswith("R301608_2880")]
    res = {
        "job_name": "gate05-shin2026-fair",
        "gate": "gate0.5",
        "seed": 0,
        "gpu": gpu_name,
        "params": sum(p.numel() for p in m_prop.parameters()),
        "sec_per_epoch": 0.0,
        "peak_vram_gb": round((torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0, 3),
        "metrics": {
            "lee_r_gap_shin": round(float(np.mean([r["gap_shin"] for r in s1_r])), 3),
            "lee_r_gap_valid": round(float(np.mean([r["gap_valid"] for r in s1_r])), 3),
            "r301608_gap_shin": round(float(np.mean([r["gap_shin"] for r in r30])), 3),
        },
        "ok": True,
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
