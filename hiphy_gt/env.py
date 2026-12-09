"""100% GPU-vectorized batched CRP environment with O(1) container-position indexing."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch

from .config import CraneParams


def parse_crp_file(path: str | Path) -> tuple[np.ndarray, str, dict[str, int]]:
    """Parse a Lee & Lee / Shin CRP .txt instance file into (B, R, T) int32 array."""
    p = Path(path)
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header = lines[0].split()
    name = header[0]
    n_bays, n_rows, n_tiers, n_cont = int(header[1]), int(header[2]), int(header[3]), int(header[4])
    yard = np.zeros((n_bays, n_rows, n_tiers), dtype=np.int32)
    for ln in lines[1:]:
        vals = list(map(int, ln.split()))
        bay, row, cnt = vals[0] - 1, vals[1] - 1, vals[2]
        raw_cids = vals[3:]
        cids = raw_cids[::2] if len(raw_cids) == 2 * cnt else raw_cids
        if len(cids) != cnt:
            cids = list(dict.fromkeys(raw_cids))
        assert len(cids) == cnt, f"Malformed stack in {p}: {ln}"
        yard[bay, row, :cnt] = np.asarray(cids, dtype=np.int32)
    meta = {"B": n_bays, "R": n_rows, "T": n_tiers, "N": n_cont}
    return yard, name, meta


def load_crp_instance(path: str | Path, device: torch.device | str = "cpu") -> tuple[torch.Tensor, str, dict[str, int]]:
    """Load a single CRP instance as (1, B, R, T) int32 tensor."""
    arr, name, meta = parse_crp_file(path)
    return torch.from_numpy(arr).unsqueeze(0).to(device=device, dtype=torch.int32), name, meta


def sample_layout(
    rng: random.Random,
    scale_mode: str = "fair",
    utilization_range: tuple[float, float] = (0.6, 0.8),
) -> tuple[int, int, int, int]:
    """Sample (N, B, R, T) matching Shin-2026 ('fair') or extended-scale ('ext')."""
    if scale_mode == "fair":
        n_min, n_max, b_max = 35, 70, 10
    elif scale_mode == "ext":
        n_min, n_max, b_max = 35, 180, 6
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    for _ in range(200):
        n_cont = rng.randint(n_min, n_max)
        n_tiers = rng.choice([6, 8])
        min_total = int(math.ceil(n_cont / utilization_range[1]))
        max_total = int(math.floor(n_cont / utilization_range[0]))
        candidates = []
        for total_slots in range(min_total, max_total + 1):
            if total_slots % n_tiers != 0:
                continue
            area = total_slots // n_tiers
            for b in range(1, min(b_max, area) + 1):
                if area % b == 0:
                    r = area // b
                    if r > b and r <= 16 and (total_slots - n_cont) >= (n_tiers - 1):
                        candidates.append((b, r))
        if candidates:
            b, r = rng.choice(candidates)
            return n_cont, b, r, n_tiers
    return (35, 2, 4, 6) if scale_mode == "fair" else (120, 4, 6, 8)


def generate_random_yards(
    batch_size: int,
    n_containers: int,
    n_bays: int,
    n_rows: int,
    n_tiers: int,
    device: torch.device | str = "cpu",
    inst_type: str = "random",
) -> torch.Tensor:
    """1-shot vectorized generator of (batch_size, B, R, T) int32 random/upsidedown CRP yards."""
    n_stacks = n_bays * n_rows
    total_slots = n_stacks * n_tiers
    assert n_containers <= total_slots
    chosen = torch.rand((batch_size, total_slots), device=device).argsort(dim=-1)[:, :n_containers]
    occ = torch.zeros((batch_size, total_slots), dtype=torch.int32, device=device)
    occ.scatter_(1, chosen, 1)
    sorted_occ, _ = occ.view(batch_size, n_stacks, n_tiers).sort(dim=-1, descending=True)

    flat_occ = sorted_occ.view(batch_size, total_slots)
    slot_idx = (flat_occ.cumsum(dim=-1) * flat_occ).long()  # 0 for empty, 1..N for occupied
    perms = torch.zeros((batch_size, n_containers + 1), dtype=torch.int32, device=device)
    perms[:, 1:] = torch.rand((batch_size, n_containers), device=device).argsort(dim=-1).to(torch.int32) + 1
    yard = torch.gather(perms, 1, slot_idx).view(batch_size, n_stacks, n_tiers)

    if inst_type == "upsidedown":
        inf_val = n_containers + 10
        masked = torch.where(yard > 0, yard, inf_val)
        sorted_y, _ = torch.sort(masked, dim=-1)
        yard = torch.where(sorted_y < inf_val, sorted_y, 0)

    return yard.view(batch_size, n_bays, n_rows, n_tiers)


class BatchedCRPEnv:
    """Vectorized Batched CRP Environment with O(1) position tracking and exact physics.

    Internal `yard` stores original IDs `1..n_init_e` (0 = empty) while `next_target` tracks
    the current target container ID so auto-retrieval never scans or re-writes the whole yard.
    Call `rel_yard()` to obtain 1-based re-indexed priorities `1..N_rem`.
    """

    def __init__(
        self,
        yard: torch.Tensor,
        crane: CraneParams | None = None,
        auto_clear: bool = True,
    ) -> None:
        self.crane = crane or CraneParams()
        self.yard = yard.clone().to(dtype=torch.int32)
        self.device = self.yard.device
        self.E, self.B, self.R, self.T = self.yard.shape
        self.S = self.B * self.R
        self.n_init_e = (self.yard > 0).sum(dim=(1, 2, 3)).to(torch.int32)
        self.n_init = int(self.n_init_e.max().item()) if self.E > 0 else 0

        self.heights = (self.yard > 0).sum(dim=-1).to(torch.int32)  # (E, B, R)
        self.n_rem = self.n_init_e.clone()
        self.next_target = torch.ones(self.E, dtype=torch.long, device=self.device)
        self.done = self.n_rem == 0
        self.total_time = torch.zeros(self.E, dtype=torch.float64, device=self.device)
        self.relocations = torch.zeros(self.E, dtype=torch.int32, device=self.device)
        self.cross_bay_relocs = torch.zeros(self.E, dtype=torch.int32, device=self.device)
        self.well_located_relocs = torch.zeros(self.E, dtype=torch.int32, device=self.device)
        self.bay_coloc_relocs = torch.zeros(self.E, dtype=torch.int32, device=self.device)

        # O(1) lookup tables pos_stack, pos_tier indexed by [e, container_id] (1..n_init)
        self.pos_stack = torch.zeros((self.E, self.n_init + 1), dtype=torch.long, device=self.device)
        self.pos_tier = torch.zeros((self.E, self.n_init + 1), dtype=torch.long, device=self.device)
        nz = (self.yard > 0).nonzero(as_tuple=False)
        if nz.numel() > 0:
            e_n, b_n, r_n, t_n = nz[:, 0], nz[:, 1], nz[:, 2], nz[:, 3]
            cid = self.yard[e_n, b_n, r_n, t_n].long()
            self.pos_stack[e_n, cid] = b_n * self.R + r_n
            self.pos_tier[e_n, cid] = t_n

        self.target_bay = torch.zeros(self.E, dtype=torch.long, device=self.device)
        self.target_row = torch.zeros(self.E, dtype=torch.long, device=self.device)

        # Pre-cache static episode geometry on device (eliminates per-step allocations)
        self._e_idx = torch.arange(self.E, device=self.device)
        self._bay_grid = torch.arange(self.B, device=self.device).view(1, self.B, 1).expand(self.E, self.B, self.R)
        self._row_grid_1b = (torch.arange(self.R, device=self.device) + 1).view(1, 1, self.R).expand(self.E, self.B, self.R)
        self._bay_flat = self._bay_grid.reshape(self.E, self.S)
        tk = torch.arange(self.T, dtype=torch.float32, device=self.device).view(self.T, 1)
        tkp = torch.arange(self.T, dtype=torch.float32, device=self.device).view(1, self.T)
        self._E_tier = torch.stack([torch.tanh((tk - tkp) / 4.0), (tk > tkp).to(torch.float32)], dim=-1)
        self._k_norm = (torch.arange(self.T, dtype=torch.float32, device=self.device) / float(max(1, self.T - 1))).view(1, 1, self.T)
        self._k_idx = torch.arange(self.T, dtype=torch.float32, device=self.device).view(1, 1, self.T)
        self._ones_est = torch.ones((self.E, self.S, self.T), dtype=torch.float32, device=self.device)
        self._wf_max = min(20, max(0, self.n_init - 1))
        self._wf_range = torch.arange(self._wf_max + 1, device=self.device).view(1, self._wf_max + 1)
        self._wf_weights = (
            1.0 / torch.log2(1.0 + torch.arange(1, self._wf_max + 1, dtype=torch.float32, device=self.device))
        ).view(1, self._wf_max)
        self._delta_max = float(
            max(
                1.0,
                (self.crane.gamma_acc if self.B > 1 else 0.0)
                + self.crane.gamma_bay * max(0, self.B - 1)
                + self.crane.gamma_row * max(0, self.R - 1),
            )
        )
        self._static_edge_cache: dict[bool, tuple[torch.Tensor, torch.Tensor]] = {}

        self._update_targets()

        self.crane_bay = self.target_bay.clone()
        self.crane_row_1b = (self.target_row + 1).clone()

        if auto_clear:
            init_cost = self.auto_retrieve()
            self.total_time += init_cost

    def get_static_edges(self, no_tau0_delta_rel: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached (E_row (R,R,2), E_bay_static (B,B,3)) in float32."""
        cached = self._static_edge_cache.get(no_tau0_delta_rel)
        if cached is not None:
            return cached
        dev = self.device
        delta_max = max(
            1.0,
            (self.crane.gamma_acc if self.B > 1 else 0.0)
            + self.crane.gamma_bay * max(0, self.B - 1)
            + self.crane.gamma_row * max(0, self.R - 1),
        )
        denom = delta_max if no_tau0_delta_rel else self.crane.tau0
        rj = torch.arange(self.R, dtype=torch.float32, device=dev).view(self.R, 1)
        rjp = torch.arange(self.R, dtype=torch.float32, device=dev).view(1, self.R)
        e_row = torch.stack([(rj - rjp).abs() * float(self.crane.gamma_row / denom), (rjp - rj) / float(self.R)], dim=-1)

        bi = torch.arange(self.B, device=dev).view(self.B, 1)
        bip = torch.arange(self.B, device=dev).view(1, self.B)
        bdiff = (bip - bi).float()
        d_bay = torch.where(bi != bip, float(self.crane.gamma_acc) + float(self.crane.gamma_bay) * bdiff.abs(), 0.0)
        d_bay_feat = (d_bay / float(delta_max)) if no_tau0_delta_rel else torch.log1p(d_bay / float(self.crane.tau0))
        same_bay = (bi == bip).float()
        signed_bay = torch.sign(bdiff) / (1.0 + bdiff.abs())
        e_bay_static = torch.stack([d_bay_feat, same_bay, signed_bay], dim=-1)  # (B, B, 3)

        self._static_edge_cache[no_tau0_delta_rel] = (e_row, e_bay_static)
        return e_row, e_bay_static

    def rel_yard(self) -> torch.Tensor:
        """Return (E, B, R, T) int32 yard with priorities re-indexed to 1..N_rem."""
        offset = (self.next_target - 1).to(torch.int32).view(self.E, 1, 1, 1)
        return torch.where(self.yard > 0, self.yard - offset, 0)

    def clone(self) -> BatchedCRPEnv:
        env = BatchedCRPEnv.__new__(BatchedCRPEnv)
        env.crane = self.crane
        env.yard = self.yard.clone()
        env.device = self.device
        env.E, env.B, env.R, env.T = self.E, self.B, self.R, self.T
        env.S = self.S
        env.n_init = self.n_init
        env.n_init_e = self.n_init_e.clone()
        env.heights = self.heights.clone()
        env.n_rem = self.n_rem.clone()
        env.next_target = self.next_target.clone()
        env.done = self.done.clone()
        env.total_time = self.total_time.clone()
        env.relocations = self.relocations.clone()
        env.cross_bay_relocs = self.cross_bay_relocs.clone()
        env.well_located_relocs = self.well_located_relocs.clone()
        env.bay_coloc_relocs = self.bay_coloc_relocs.clone()
        env.pos_stack = self.pos_stack.clone()
        env.pos_tier = self.pos_tier.clone()
        env.target_bay = self.target_bay.clone()
        env.target_row = self.target_row.clone()
        env.crane_bay = self.crane_bay.clone()
        env.crane_row_1b = self.crane_row_1b.clone()
        env._e_idx = self._e_idx
        env._bay_grid = self._bay_grid
        env._row_grid_1b = self._row_grid_1b
        env._bay_flat = self._bay_flat
        env._E_tier = self._E_tier
        env._k_norm = self._k_norm
        env._k_idx = self._k_idx
        env._ones_est = self._ones_est
        env._wf_max = self._wf_max
        env._wf_range = self._wf_range
        env._wf_weights = self._wf_weights
        env._delta_max = self._delta_max
        env._static_edge_cache = self._static_edge_cache
        return env

    def _bay_travel(self, b1: torch.Tensor, b2: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        diff = (b1 - b2).abs().to(dtype)
        return torch.where(b1 != b2, self.crane.gamma_acc + self.crane.gamma_bay * diff, 0.0)

    def _travel(self, b1: torch.Tensor, r1_1b: torch.Tensor, b2: torch.Tensor, r2_1b: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        return self._bay_travel(b1, b2, dtype=dtype) + self.crane.gamma_row * (r1_1b - r2_1b).abs().to(dtype)

    def _update_targets(self) -> None:
        if self.n_init == 0:
            return
        e_idx = self._e_idx
        tid = self.next_target.clamp(max=self.n_init)
        tgt_s = self.pos_stack[e_idx, tid]
        self.target_bay = torch.where(self.done, 0, tgt_s // self.R)
        self.target_row = torch.where(self.done, 0, tgt_s % self.R)

    def auto_retrieve(self) -> torch.Tensor:
        """O(1)-per-container vectorized retrieval of exposed target containers."""
        step_cost = torch.zeros(self.E, dtype=torch.float64, device=self.device)
        if self.n_init == 0:
            return step_cost
        e_idx = self._e_idx
        flat_yard = self.yard.view(self.E, self.S, self.T)
        flat_h = self.heights.view(self.E, self.S)

        while True:
            active = ~self.done
            tid = self.next_target.clamp(max=self.n_init)
            tgt_s = self.pos_stack[e_idx, tid]
            tgt_k = self.pos_tier[e_idx, tid]
            th = flat_h[e_idx, tgt_s]
            exposed = active & (th > 0) & (tgt_k == (th - 1))
            if not exposed.any():
                break

            tb = tgt_s // self.R
            tr = tgt_s % self.R
            c_to_tgt = self._travel(self.crane_bay, self.crane_row_1b, tb, tr + 1)
            c_ret = self.crane.gamma_row * (tr + 1).to(torch.float64) + self.crane.gamma_pd
            step_cost = torch.where(exposed, step_cost + c_to_tgt + c_ret, step_cost)

            exp_i32 = exposed.to(torch.int32)
            exp_l = exposed.to(torch.long)
            old_y = flat_yard[e_idx, tgt_s, tgt_k]
            flat_yard[e_idx, tgt_s, tgt_k] = torch.where(exposed, torch.zeros_like(old_y), old_y)
            flat_h[e_idx, tgt_s] = flat_h[e_idx, tgt_s] - exp_i32
            self.n_rem = self.n_rem - exp_i32
            self.next_target = self.next_target + exp_l

            self.crane_bay = torch.where(exposed, tb, self.crane_bay)
            self.crane_row_1b = torch.where(exposed, 0, self.crane_row_1b)
            self.done = self.n_rem == 0

        self._update_targets()
        active = ~self.done
        c_move = self._travel(self.crane_bay, self.crane_row_1b, self.target_bay, self.target_row + 1)
        step_cost = torch.where(active, step_cost + c_move, step_cost)
        self.crane_bay = torch.where(active, self.target_bay, self.crane_bay)
        self.crane_row_1b = torch.where(active, self.target_row + 1, self.crane_row_1b)

        return step_cost

    def valid_action_mask(self) -> torch.Tensor:
        """Branchless boolean (E, B*R) mask of feasible destination stacks."""
        flat_h = self.heights.view(self.E, self.S)
        mask = flat_h < self.T
        tgt_s = self.target_bay * self.R + self.target_row
        mask[self._e_idx, tgt_s] = False
        mask[:, 0] = mask[:, 0] | self.done
        return mask

    def blocking_priority(self) -> torch.Tensor:
        """Return 1-based relative x_block (E,) for active environments (0 if done)."""
        e_idx = self._e_idx
        th = self.heights[e_idx, self.target_bay, self.target_row]
        top_k = (th - 1).clamp(min=0)
        orig_val = self.yard[e_idx, self.target_bay, self.target_row, top_k]
        rel_val = orig_val - (self.next_target - 1).to(torch.int32)
        return torch.where(self.done | (th == 0), torch.zeros_like(rel_val), rel_val)

    def step(
        self,
        actions: torch.Tensor,
        check_valid: bool = False,
        track_metrics: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Execute 1 relocation decision per active env, then auto-retrieve."""
        active = ~self.done
        e_idx = self._e_idx
        actions = actions.to(torch.long)
        dst_b = actions // self.R
        dst_r = actions % self.R

        tb = self.target_bay
        tr = self.target_row
        src_h = self.heights[e_idx, tb, tr]
        dst_h = self.heights[e_idx, dst_b, dst_r]

        if check_valid:
            bad = active & ((dst_h >= self.T) | ((dst_b == tb) & (dst_r == tr)) | (src_h <= 0))
            if bad.any():
                raise ValueError(f"Invalid action executed in {bad.sum().item()} active envs")

        src_top_k = (src_h - 1).clamp(min=0)
        orig_blk = self.yard[e_idx, tb, tr, src_top_k]

        if track_metrics:
            # Behavioral tracking using original IDs (order-preserving)
            dst_col = self.yard[e_idx, dst_b, dst_r]
            inf_val = self.n_init + 100
            dst_min = torch.where(dst_col > 0, dst_col, inf_val).amin(dim=-1)
            is_well_loc = active & ((dst_h == 0) | (dst_min > orig_blk))
            is_cross_bay = active & (dst_b != tb)

            prev_bay, next_bay = self._neighbor_bays_orig(orig_blk)
            is_coloc = is_cross_bay & ((dst_b == prev_bay) | (dst_b == next_bay))

        c_to_src = self._travel(self.crane_bay, self.crane_row_1b, tb, tr + 1)
        c_carry = self._travel(tb, tr + 1, dst_b, dst_r + 1) + self.crane.gamma_pd
        reloc_cost = torch.where(active, c_to_src + c_carry, 0.0)

        act_i32 = active.to(torch.int32)
        old_src = self.yard[e_idx, tb, tr, src_top_k]
        self.yard[e_idx, tb, tr, src_top_k] = torch.where(active, torch.zeros_like(old_src), old_src)
        self.heights[e_idx, tb, tr] = self.heights[e_idx, tb, tr] - act_i32

        dst_h_safe = dst_h.clamp(max=self.T - 1)
        old_dst = self.yard[e_idx, dst_b, dst_r, dst_h_safe]
        self.yard[e_idx, dst_b, dst_r, dst_h_safe] = torch.where(active, orig_blk, old_dst)
        self.heights[e_idx, dst_b, dst_r] = self.heights[e_idx, dst_b, dst_r] + act_i32

        # Branchless O(1) position table update (zero CUDA nonzero syncs)
        blk_l = orig_blk.long().clamp(min=0, max=self.n_init)
        self.pos_stack[e_idx, blk_l] = torch.where(active, actions, self.pos_stack[e_idx, blk_l])
        self.pos_tier[e_idx, blk_l] = torch.where(active, dst_h.long(), self.pos_tier[e_idx, blk_l])

        self.crane_bay = torch.where(active, dst_b, self.crane_bay)
        self.crane_row_1b = torch.where(active, dst_r + 1, self.crane_row_1b)

        self.relocations += act_i32
        if track_metrics:
            self.cross_bay_relocs += is_cross_bay.to(torch.int32)
            self.well_located_relocs += is_well_loc.to(torch.int32)
            self.bay_coloc_relocs += is_coloc.to(torch.int32)

        ret_cost = self.auto_retrieve()
        step_cost = reloc_cost + ret_cost
        self.total_time += step_cost

        info = (
            {
                "well_located": is_well_loc,
                "cross_bay": is_cross_bay,
                "bay_coloc": is_coloc,
            }
            if track_metrics
            else {}
        )
        return step_cost, self.done, info

    def _neighbor_bays_orig(self, orig_blk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """O(1) lookup of 0-based bay index (-1 if none) of orig_blk - 1 and orig_blk + 1."""
        if self.n_init == 0:
            neg = torch.full((self.E,), -1, dtype=torch.long, device=self.device)
            return neg, neg
        e_idx = self._e_idx
        blk_l = orig_blk.long()
        prev_id = blk_l - 1
        next_id = blk_l + 1
        has_prev = (~self.done) & (prev_id >= self.next_target) & (prev_id <= self.n_init_e.long())
        has_next = (~self.done) & (next_id <= self.n_init_e.long()) & (next_id >= self.next_target)

        pb = self.pos_stack[e_idx, prev_id.clamp(min=0, max=self.n_init)] // self.R
        nb = self.pos_stack[e_idx, next_id.clamp(min=0, max=self.n_init)] // self.R
        prev_bay = torch.where(has_prev, pb, -1)
        next_bay = torch.where(has_next, nb, -1)
        return prev_bay, next_bay

    def container_positions(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """O(1) slice returning (pos_bay (E, N_max), pos_row_0b (E, N_max), valid_n (E, N_max)) for 1..N_rem."""
        n_max = int(self.n_rem.max().item()) if self.E > 0 else 0
        if n_max == 0:
            z = torch.zeros((self.E, 0), dtype=torch.long, device=self.device)
            return z, z, z.bool()

        offsets = torch.arange(n_max, device=self.device).view(1, n_max)
        cids = self.next_target.view(self.E, 1) + offsets  # (E, n_max)
        valid_n = offsets < self.n_rem.view(self.E, 1)
        cids_safe = cids.clamp(min=0, max=self.n_init)
        e_idx = torch.arange(self.E, device=self.device).view(self.E, 1)
        stk = self.pos_stack[e_idx, cids_safe]
        pos_bay = stk // self.R
        pos_row = stk % self.R
        return pos_bay, pos_row, valid_n

    def compute_lb_components(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact vectorized (LB_valid, LB_Shin, LB_ret, |M(S)|) in float64."""
        pos_bay, pos_row, valid_n = self.container_positions()
        if pos_bay.shape[1] == 0:
            z = torch.zeros(self.E, dtype=torch.float64, device=self.device)
            return z, z, z, torch.zeros(self.E, dtype=torch.int32, device=self.device)

        r_1b = pos_row + 1
        ret_each = self.crane.gamma_row * r_1b.to(torch.float64) + self.crane.gamma_pd
        lb_ret = (ret_each * valid_n.to(torch.float64)).sum(dim=-1)

        if pos_bay.shape[1] > 1:
            pair_valid = valid_n[:, :-1] & valid_n[:, 1:]
            b_curr, b_next = pos_bay[:, :-1], pos_bay[:, 1:]
            r_next = r_1b[:, 1:]
            trans = self._bay_travel(b_curr, b_next) + self.crane.gamma_row * r_next.to(torch.float64)
            lb_ret = lb_ret + (trans * pair_valid.to(torch.float64)).sum(dim=-1)

        inf_val = self.n_init + 100
        y_safe = torch.where(self.yard > 0, self.yard, inf_val)
        prefix_min, _ = torch.cummin(y_safe, dim=-1)
        if self.T > 1:
            is_mand = (self.yard[:, :, :, 1:] > 0) & (prefix_min[:, :, :, :-1] < self.yard[:, :, :, 1:])
            m_count = is_mand.sum(dim=(1, 2, 3)).to(torch.int32)
        else:
            m_count = torch.zeros(self.E, dtype=torch.int32, device=self.device)

        lb_valid = lb_ret + self.crane.gamma_pd * m_count.to(torch.float64)
        lb_shin = lb_ret + self.crane.tau0 * m_count.to(torch.float64)
        return lb_valid, lb_shin, lb_ret, m_count

    def compute_lb_valid(self) -> torch.Tensor:
        lb_valid, _, _, _ = self.compute_lb_components()
        return lb_valid

    def compute_lb_shin(self) -> torch.Tensor:
        _, lb_shin, _, _ = self.compute_lb_components()
        return lb_shin

    def compute_rho_1step(
        self,
        online_H: int | None = None,
        no_coupling: bool = False,
        dtype: torch.dtype = torch.float64,
    ) -> dict[str, torch.Tensor]:
        """Exact O(1) per-stack analytical regret (Corollary 1) and intermediate physics terms."""
        y_rel = self.rel_yard()
        e_idx = self._e_idx
        th = self.heights[e_idx, self.target_bay, self.target_row]
        top_k = (th - 1).clamp(min=0)
        orig_blk = torch.where(
            self.done | (th == 0),
            torch.zeros(self.E, dtype=torch.int32, device=self.device),
            self.yard[e_idx, self.target_bay, self.target_row, top_k],
        )
        x_blk = torch.where(
            self.done | (th == 0),
            torch.zeros_like(orig_blk),
            orig_blk - (self.next_target - 1).to(torch.int32),
        )
        n_rem_f = self.n_rem.to(dtype)
        inf_val = float(self.n_init + 1000)

        if online_H is None:
            x_eff_yard = y_rel.to(dtype)
            x_blk_eff = x_blk.to(dtype)
        else:
            H = float(online_H)
            unk_val = (H + (n_rem_f - H + 1.0) / 2.0).view(self.E, 1, 1, 1)
            x_eff_yard = torch.where(
                y_rel > online_H,
                unk_val.expand_as(y_rel),
                y_rel.to(dtype),
            )
            x_blk_eff = torch.where(
                x_blk > online_H,
                unk_val.view(self.E),
                x_blk.to(dtype),
            )

        y_safe = torch.where(self.yard > 0, x_eff_yard, inf_val)
        x_min = y_safe.amin(dim=-1)
        is_empty = self.heights == 0
        w_ij = (is_empty | (x_min > x_blk_eff.view(self.E, 1, 1))).to(dtype)

        bay_grid = self._bay_grid
        row_grid_1b = self._row_grid_1b
        tb = self.target_bay.view(self.E, 1, 1)
        tr_1b = (self.target_row + 1).view(self.E, 1, 1)

        delta_rel = self._travel(tb, tr_1b, bay_grid, row_grid_1b, dtype=dtype)
        delta_ret = self.crane.gamma_row * row_grid_1b.to(dtype)

        if no_coupling:
            prev_bay = torch.full((self.E,), -1, dtype=torch.long, device=self.device)
            next_bay = torch.full((self.E,), -1, dtype=torch.long, device=self.device)
            delta_chain = 2.0 * self.crane.gamma_row * (row_grid_1b - tr_1b).to(dtype)
        else:
            prev_bay, next_bay = self._neighbor_bays_orig(orig_blk)
            if online_H is not None:
                prev_ok = (x_blk <= online_H) & ((x_blk - 1) >= 1) & ((x_blk - 1) <= online_H)
                next_ok = (x_blk + 1) <= online_H
                prev_bay = torch.where(prev_ok, prev_bay, -1)
                next_bay = torch.where(next_ok, next_bay, -1)

            has_prev = (prev_bay >= 0).view(self.E, 1, 1)
            has_next = (next_bay >= 0).view(self.E, 1, 1)
            pb_clamped = prev_bay.clamp(min=0).view(self.E, 1, 1)
            nb_clamped = next_bay.clamp(min=0).view(self.E, 1, 1)

            d_prev = torch.where(
                has_prev,
                self._bay_travel(pb_clamped, bay_grid, dtype=dtype) - self._bay_travel(pb_clamped, tb, dtype=dtype),
                0.0,
            )
            d_next = torch.where(
                has_next,
                self._bay_travel(bay_grid, nb_clamped, dtype=dtype) - self._bay_travel(tb, nb_clamped, dtype=dtype),
                0.0,
            )
            delta_chain = 2.0 * self.crane.gamma_row * (row_grid_1b - tr_1b).to(dtype) + d_prev + d_next

        rho_1step = (2.0 * delta_rel + delta_chain + self.crane.gamma_pd * (1.0 - w_ij)) / self.crane.tau0
        rho_1step = rho_1step.clamp(min=0.0)

        return {
            "y_rel": y_rel,
            "x_eff_yard": x_eff_yard,
            "x_blk": x_blk,
            "x_blk_eff": x_blk_eff,
            "x_min": x_min,
            "w_ij": w_ij,
            "delta_rel": delta_rel,
            "delta_ret": delta_ret,
            "delta_chain": delta_chain,
            "rho_1step": rho_1step,
            "prev_bay": prev_bay,
            "next_bay": next_bay,
        }
