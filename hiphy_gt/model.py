"""HiPhy-GT (1,573,698 params): Unified 3-Level Pure Graph Transformer + Pairwise Decoder + Detached Critic."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AblationConfig, ModelConfig


class FastRMSNorm(nn.Module):
    """bf16/fp16-safe fused RMSNorm (casts FP32 weights to x.dtype for F.rms_norm kernel)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)
        return self.weight.to(x.dtype) * x * torch.rsqrt(
            x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps
        ).to(x.dtype)


def make_rmsnorm(dim: int, eps: float = 1e-6) -> nn.Module:
    return FastRMSNorm(dim, eps=eps)


class EdgeBiasedMHA(nn.Module):
    """Multi-Head Attention with optional Pre-RMSNorm and edge bias MLP."""

    def __init__(self, d: int, n_heads: int, edge_dim: int, pre_norm: bool = True) -> None:
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.norm = make_rmsnorm(d) if pre_norm else None
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, d, bias=True)
        self.v_proj = nn.Linear(d, d, bias=True)
        self.o_proj = nn.Linear(d, d, bias=True)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, 16),
            nn.GELU(),
            nn.Linear(16, n_heads),
        ) if edge_dim > 0 else None

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor | None = None,
        edge_feat: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        q_in: (N, L_q, d)
        kv_in: (N, L_k, d) or None (self-attention)
        edge_feat: broadcastable to (N, L_q, L_k, edge_dim)
        key_mask: bool (N, L_k) where True = valid, False = masked
        """
        if kv_in is None:
            x_q = self.norm(q_in) if self.norm is not None else q_in
            x_kv = x_q
        else:
            x_q = self.norm(q_in) if self.norm is not None else q_in
            x_kv = kv_in

        N, L_q, _ = x_q.shape
        L_k = x_kv.shape[1]

        q = self.q_proj(x_q).view(N, L_q, self.n_heads, self.d_h).transpose(1, 2)  # (N, H, L_q, d_h)
        k = self.k_proj(x_kv).view(N, L_k, self.n_heads, self.d_h).transpose(1, 2)
        v = self.v_proj(x_kv).view(N, L_k, self.n_heads, self.d_h).transpose(1, 2)

        if not return_attn:
            sdpa_mask: torch.Tensor | None = None
            if self.edge_mlp is not None and edge_feat is not None:
                bias = self.edge_mlp(edge_feat)  # (..., L_q, L_k, H)
                if bias.dim() == 3:
                    bias = bias.unsqueeze(0)
                sdpa_mask = bias.permute(0, 3, 1, 2).to(q.dtype)
            if key_mask is not None:
                neg_inf = -1e4 if q.dtype == torch.float16 else -1e9
                km_bias = torch.where(key_mask.view(N, 1, 1, L_k), 0.0, neg_inf).to(q.dtype)
                sdpa_mask = km_bias if sdpa_mask is None else (sdpa_mask + km_bias)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
            out = out.transpose(1, 2).contiguous().view(N, L_q, self.d)
            return self.o_proj(out), None

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_h)  # (N, H, L_q, L_k)
        if self.edge_mlp is not None and edge_feat is not None:
            bias = self.edge_mlp(edge_feat)  # (..., L_q, L_k, H)
            if bias.dim() == 3:
                bias = bias.unsqueeze(0)
            bias = bias.permute(0, 3, 1, 2)  # (1 or N, H, L_q, L_k)
            scores = scores + bias

        # Compute softmax in fp32 for full fp16/bf16 numerical stability
        scores_f = scores.float()
        if key_mask is not None:
            scores_f = scores_f.masked_fill(~key_mask.view(N, 1, 1, L_k), -1e9)
        attn = torch.softmax(scores_f, dim=-1).to(v.dtype)  # (N, H, L_q, L_k)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(N, L_q, self.d)
        out = self.o_proj(out)
        return out, attn


class PreNormFFN(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.norm = make_rmsnorm(d)
        self.net = nn.Sequential(
            nn.Linear(d, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x))


class Level0VerticalEncoder(nn.Module):
    """Level 0: Vertical Directed Tier Attention (233,208 params) or LSTM ablation."""

    def __init__(self, cfg: ModelConfig, use_lstm: bool = False) -> None:
        super().__init__()
        d = cfg.d
        self.use_lstm = use_lstm
        self.fc_init_lin = nn.Linear(7, d)
        self.fc_init_norm = make_rmsnorm(d)

        if use_lstm:
            self.lstm = nn.LSTM(d, d, num_layers=1, batch_first=True)
        else:
            self.tier_mha = EdgeBiasedMHA(d, cfg.H_att, edge_dim=2, pre_norm=True)
            self.tier_ffn = PreNormFFN(d, cfg.d_ff)

        self.crit_w1 = nn.Linear(d, 64, bias=True)
        self.crit_w2 = nn.Linear(64, 1, bias=False)
        self.e_empty = nn.Parameter(torch.zeros(d))
        self.w_prio = nn.Linear(3 * d, d, bias=True)

        self.mlp_lay = nn.Sequential(
            nn.Linear(8, 64),
            nn.GELU(),
            nn.Linear(64, d),
        )
        self.w_stk = nn.Linear(2 * d, d, bias=True)
        self.norm_stk = make_rmsnorm(d)

    def forward(
        self,
        C: torch.Tensor,
        F_feat: torch.Tensor,
        E_tier: torch.Tensor,
        tier_mask: torch.Tensor,
        heights: torch.Tensor,
        target_idx: torch.Tensor,
        B: int,
        R: int,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Returns:
            Z0: (E, B, R, d)
            e_block: (E, d)
            tier_attn: optional (E, BR, H, T, T)
        """
        E, S, T, _ = C.shape
        d = self.fc_init_lin.out_features

        h_c = F.gelu(self.fc_init_norm(self.fc_init_lin(C)))  # (E, BR, T, d)
        flat_h = heights.view(E * S)
        flat_mask = tier_mask.view(E * S, T)
        # Branchless Safe Empty-Stack Masking: unmask k=0 for empty stacks inside attention & crit_att
        safe_mask = flat_mask.clone()
        empty_rows = flat_h == 0
        safe_mask[:, 0] = safe_mask[:, 0] | empty_rows

        h_flat = h_c.view(E * S, T, d)
        tier_attn = None
        if self.use_lstm:
            packed_out, _ = self.lstm(h_flat)
            H = packed_out
        else:
            mha_out, attn_w = self.tier_mha(
                h_flat, None, edge_feat=E_tier, key_mask=safe_mask, return_attn=return_attn
            )
            H = h_flat + mha_out
            H = H + self.tier_ffn(H)
            if return_attn and attn_w is not None:
                tier_attn = attn_w.view(E, S, -1, T, T)

        # Tri-channel readout
        top_k = (flat_h - 1).clamp(min=0).long()
        h_top = H.gather(1, top_k.view(E * S, 1, 1).expand(-1, 1, d)).squeeze(1)  # (E*S, d)

        denom = flat_h.clamp(min=1).to(H.dtype).unsqueeze(-1)
        h_mean = (H * flat_mask.unsqueeze(-1).to(H.dtype)).sum(dim=1) / denom

        crit_scores = self.crit_w2(torch.tanh(self.crit_w1(H))).squeeze(-1).float()  # (E*S, T)
        crit_scores = crit_scores.masked_fill(~safe_mask, -1e9)
        crit_alpha = torch.softmax(crit_scores, dim=-1).to(H.dtype)
        h_crit = (H * crit_alpha.unsqueeze(-1)).sum(dim=1)

        x_prio_nonempty = self.w_prio(torch.cat([h_top, h_crit, h_mean], dim=-1))
        x_prio = torch.where(empty_rows.unsqueeze(-1), self.e_empty.to(H.dtype), x_prio_nonempty)
        x_prio = x_prio.view(E, S, d)

        e_block = h_top.view(E, S, d).gather(1, target_idx.view(E, 1, 1).expand(-1, 1, d)).squeeze(1)  # (E, d)

        f_emb = self.mlp_lay(F_feat)  # (E, S, d)
        Z0 = self.norm_stk(self.w_stk(torch.cat([x_prio, f_emb], dim=-1)))
        return Z0.view(E, B, R, d), e_block, tier_attn


class HiPhyGTLayer(nn.Module):
    """One hierarchical layer (Level 1 Intra-Bay + 2-Query Pool + Level 2 Inter-Bay + Gated FiLM): 364,176 params."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d
        self.intra_mha = EdgeBiasedMHA(d, cfg.H_att, edge_dim=2, pre_norm=True)
        self.intra_ffn = PreNormFFN(d, cfg.d_ff)

        # 2-Query Attentive Bay Pool
        self.pool_seeds = nn.Parameter(torch.randn(cfg.M_q, d) * 0.02)
        self.w_pool_k = nn.Linear(d, d, bias=True)
        self.w_pool = nn.Linear(cfg.M_q * d, d, bias=True)
        self.norm_pool = make_rmsnorm(d)

        # Level 2 Inter-Bay
        self.inter_mha = EdgeBiasedMHA(d, cfg.H_att, edge_dim=4, pre_norm=True)
        self.inter_ffn = PreNormFFN(d, cfg.d_ff)

        # Top-Down Gated FiLM
        self.w_gate = nn.Linear(2 * d, d, bias=True)
        self.w_fuse = nn.Linear(d, d, bias=True)
        self.norm_film = make_rmsnorm(d)

    def forward(
        self,
        Z: torch.Tensor,
        E_row: torch.Tensor,
        E_bay: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Z: (E, B, R, d)
        E_row: (R, R, 2)
        E_bay: (E, B, B, 4)
        """
        E, B, R, d = Z.shape

        # Level 1: Intra-Bay MHA over R stacks per bay
        z_eb = Z.view(E * B, R, d)
        u_out, _ = self.intra_mha(z_eb, None, edge_feat=E_row)
        u = z_eb + u_out
        z_hat = (u + self.intra_ffn(u)).view(E, B, R, d)

        # 2-Query Attentive Bay Pool -> (E, B, d)
        k_pool = self.w_pool_k(z_hat)  # (E, B, R, d)
        logits_pool = torch.einsum("md,ebrd->ebmr", self.pool_seeds, k_pool) / math.sqrt(d)
        beta = torch.softmax(logits_pool.float(), dim=-1).to(z_hat.dtype)  # (E, B, M_q, R)
        pooled = torch.einsum("ebmr,ebrd->ebmd", beta, z_hat).reshape(E, B, -1)
        G = self.norm_pool(self.w_pool(pooled))  # (E, B, d)

        # Level 2: Inter-Bay MHA over B bay supernodes
        v_out, inter_attn = self.inter_mha(G, None, edge_feat=E_bay, return_attn=return_attn)
        V = G + v_out
        G_tilde = V + self.inter_ffn(V)  # (E, B, d)

        # Top-Down Gated FiLM
        g_exp = G_tilde.unsqueeze(2).expand(E, B, R, d)
        gamma = torch.sigmoid(self.w_gate(torch.cat([z_hat, g_exp], dim=-1)))
        fused = F.gelu(self.w_fuse(g_exp))
        Z_next = self.norm_film(z_hat + gamma * fused)
        return Z_next, G_tilde, inter_attn


class FlatMHALayer(nn.Module):
    """Variant 5 ablation: 3-layer flat MHA over all BR stacks (with no hierarchical bay pooling)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d
        self.mha = EdgeBiasedMHA(d, cfg.H_att, edge_dim=0, pre_norm=True)
        self.ffn = PreNormFFN(d, cfg.d_ff)

    def forward(self, Z_flat: torch.Tensor) -> torch.Tensor:
        out, _ = self.mha(Z_flat, None)
        u = Z_flat + out
        return u + self.ffn(u)


class HiPhyGT(nn.Module):
    """Complete HiPhy-GT architecture (exact 1,573,698 trainable params in standard config)."""

    def __init__(
        self,
        model_cfg: ModelConfig | None = None,
        ablation: AblationConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = model_cfg or ModelConfig()
        self.ablation = ablation or AblationConfig()
        d = self.cfg.d

        self.level0 = Level0VerticalEncoder(self.cfg, use_lstm=self.ablation.use_lstm_level0)

        if self.ablation.use_flat_mha:
            self.flat_layers = nn.ModuleList([FlatMHALayer(self.cfg) for _ in range(self.cfg.L)])
            self.bay_proj = nn.Linear(d, d)
        else:
            self.layers = nn.ModuleList([HiPhyGTLayer(self.cfg) for _ in range(self.cfg.L)])

        # Module 4: Pairwise Relational Decoder & Detached Auxiliary Critic (247,962 params)
        self.s_glob = nn.Parameter(torch.randn(d) * 0.02)
        self.w_glob_k = nn.Linear(d, d, bias=True)
        self.w_dec = nn.Linear(4 * d, d, bias=True)
        self.norm_dec = make_rmsnorm(d)

        self.dec_xatt = EdgeBiasedMHA(d, self.cfg.H_att, edge_dim=8, pre_norm=False)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)
        self.psi_rel = nn.Sequential(
            nn.Linear(d + 8, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.critic_mlp = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.GELU(),
            nn.Linear(d, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        feat: dict[str, torch.Tensor],
        return_attn: bool = False,
    ) -> dict[str, Any]:
        C = feat["C"]
        F_feat = feat["F"]
        E_tier = feat["E_tier"]
        E_row = feat["E_row"]
        E_bay = feat["E_bay"]
        E_act = feat["E_act"]
        tier_mask = feat["tier_mask"]
        heights = feat["heights"]
        target_idx = feat["target_idx"]
        target_bay = feat["target_bay"]
        valid_mask = feat["valid_mask"]
        n_rem = feat["n_rem"]

        E, S, _, _ = C.shape
        B = E_bay.shape[1]
        R = E_row.shape[0]
        d = self.cfg.d

        Z, e_block, tier_attn = self.level0(
            C, F_feat, E_tier, tier_mask, heights, target_idx, B, R, return_attn=return_attn
        )

        inter_attns: list[torch.Tensor] = []
        if self.ablation.use_flat_mha:
            Z_flat = Z.view(E, S, d)
            for layer in self.flat_layers:
                Z_flat = layer(Z_flat)
            Z = Z_flat.view(E, B, R, d)
            G_tilde = self.bay_proj(Z.mean(dim=2))  # (E, B, d)
        else:
            G_tilde = torch.zeros((E, B, d), dtype=Z.dtype, device=Z.device)
            for layer in self.layers:
                Z, G_tilde, inter_a = layer(Z, E_row, E_bay, return_attn=return_attn)
                if return_attn and inter_a is not None:
                    inter_attns.append(inter_a)
            Z_flat = Z.view(E, S, d)

        # Global 1-query pooling over bay supernodes
        k_glob = self.w_glob_k(G_tilde)  # (E, B, d)
        glob_logits = torch.einsum("d,ebd->eb", self.s_glob, k_glob) / math.sqrt(d)
        alpha_glob = torch.softmax(glob_logits.float(), dim=-1).to(G_tilde.dtype)
        z_global_att = torch.einsum("eb,ebd->ed", alpha_glob, G_tilde)  # (E, d)

        z_target = Z_flat.gather(1, target_idx.view(E, 1, 1).expand(-1, 1, d)).squeeze(1)  # (E, d)
        g_target = G_tilde.gather(1, target_bay.view(E, 1, 1).expand(-1, 1, d)).squeeze(1)  # (E, d)

        q_ctx = self.norm_dec(
            self.w_dec(torch.cat([e_block, z_target, g_target, z_global_att], dim=-1))
        ).unsqueeze(1)  # (E, 1, d)

        # Edge-biased cross attention: E_act has shape (E, BR, 8) -> broadcast as (E, 1, BR, 8)
        q_dec, _ = self.dec_xatt(q_ctx, Z_flat, edge_feat=E_act.unsqueeze(1), key_mask=None)
        q_dec = q_dec.squeeze(1)  # (E, d)

        Q = self.w_q(q_dec).unsqueeze(1)  # (E, 1, d)
        K = self.w_k(Z_flat)  # (E, BR, d)
        qk_prod = Q * K  # (E, BR, d)
        dot_term = qk_prod.sum(dim=-1) / math.sqrt(d)
        rel_term = self.psi_rel(torch.cat([qk_prod, E_act], dim=-1)).squeeze(-1)
        raw_logits = self.cfg.clip_C * torch.tanh(dot_term + rel_term)

        # Cast to fp32 BEFORE invalid mask & log_softmax
        logits = raw_logits.float().masked_fill(~valid_mask, -1e9)

        # Detached auxiliary critic
        critic_in = torch.cat([z_global_att, g_target, z_target], dim=-1).detach()
        v_rate = F.softplus(self.critic_mlp(critic_in)).squeeze(-1).float()
        v_hat = n_rem.float() * v_rate

        out: dict[str, Any] = {
            "logits": logits,
            "v_rate": v_rate,
            "v_hat": v_hat,
        }
        if return_attn:
            out["tier_attn"] = tier_attn
            out["inter_attns"] = inter_attns
        return out

    def parameter_breakdown(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        critic = sum(p.numel() for p in self.critic_mlp.parameters() if p.requires_grad)
        lvl0 = sum(p.numel() for p in self.level0.parameters() if p.requires_grad)
        if hasattr(self, "layers"):
            enc = sum(p.numel() for p in self.layers.parameters() if p.requires_grad)
        else:
            enc = sum(p.numel() for p in self.flat_layers.parameters() if p.requires_grad)
        return {
            "total": total,
            "actor": total - critic,
            "critic": critic,
            "level0": lvl0,
            "encoder_lvl12": enc,
            "module4": total - lvl0 - enc,
        }
