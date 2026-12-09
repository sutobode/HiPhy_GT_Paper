"""Self-contained unit tests for HiPhy-GT theoretical invariants, features, and architecture."""

from __future__ import annotations

import torch

from hiphy_gt.config import AblationConfig, CraneParams, ModelConfig
from hiphy_gt.env import BatchedCRPEnv, generate_random_yards
from hiphy_gt.features import extract_features
from hiphy_gt.model import HiPhyGT


def test_proposition1_counterexamples() -> None:
    """Verify Proposition 1: LB_ref can exceed optimal working time while LB_MC remains admissible."""
    crane = CraneParams()  # (1.2, 3.5, 40.0, 30.0), tau0 = 32.4

    # 1. Single-bay counterexample: B=1, R=16, T=4, N=2; stack (1,16)=[1,2]
    y1 = torch.zeros((1, 1, 16, 4), dtype=torch.int32)
    y1[0, 0, 15, 0] = 1
    y1[0, 0, 15, 1] = 2
    env1 = BatchedCRPEnv(y1, crane=crane, auto_clear=True)
    lb_mc, lb_ref, _, _ = env1.compute_lb_components()
    assert abs(float(lb_ref[0]) - 150.0) < 1e-6
    assert abs(float(lb_mc[0]) - 147.6) < 1e-6
    env1.step(torch.tensor([0], dtype=torch.long))  # relocate container 2 to (1,1)
    assert bool(env1.done[0])
    assert abs(float(env1.total_time[0]) - 147.6) < 1e-6
    assert float(env1.total_time[0]) < float(lb_ref[0])
    assert float(env1.total_time[0]) >= float(lb_mc[0]) - 1e-6

    # 2. Multi-bay counterexample: B=2, R=4, T=4, N=4; (1,4)=[1,3], (2,1)=[2], (2,2)=[4], (2,3)=[]
    y2 = torch.zeros((1, 2, 4, 4), dtype=torch.int32)
    y2[0, 0, 3, 0] = 1
    y2[0, 0, 3, 1] = 3
    y2[0, 1, 0, 0] = 2
    y2[0, 1, 1, 0] = 4
    env2 = BatchedCRPEnv(y2, crane=crane, auto_clear=True)
    lb_mc2, lb_ref2, _, _ = env2.compute_lb_components()
    assert abs(float(lb_ref2[0]) - 304.5) < 1e-6
    assert abs(float(lb_mc2[0]) - 302.1) < 1e-6
    env2.step(torch.tensor([6], dtype=torch.long))  # relocate container 3 to bay 2, row 3 (idx 1*4+2=6)
    assert bool(env2.done[0])
    assert abs(float(env2.total_time[0]) - 302.1) < 1e-6
    assert float(env2.total_time[0]) < float(lb_ref2[0])
    assert float(env2.total_time[0]) >= float(lb_mc2[0]) - 1e-6


def test_theorem2_consistency_and_corollary3_regret() -> None:
    """Verify Theorem 2 consistency and Corollary 3 closed-form one-step regret along random rollouts."""
    torch.manual_seed(0)
    crane = CraneParams()
    yards = generate_random_yards(8, 36, 2, 6, 6, device=torch.device("cpu"))
    env = BatchedCRPEnv(yards, crane=crane, auto_clear=True)
    lb_init = env.compute_lb_valid() + env.total_time

    for _ in range(200):
        if env.done.all():
            break
        active = ~env.done
        lb_before = env.compute_lb_valid()
        rho_all = env.compute_rho_1step(dtype=torch.float64)["rho_1step"].view(env.E, env.S)
        valid = env.valid_action_mask()
        # Pick lowest-regret valid stack
        masked_rho = rho_all.masked_fill(~valid, 1e9)
        actions = masked_rho.argmin(dim=-1)
        rho_chosen = rho_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)

        step_cost, _, _ = env.step(actions, track_metrics=False)
        lb_after = env.compute_lb_valid()
        surplus = (step_cost + lb_after - lb_before) / crane.tau0

        assert torch.all(surplus[active] >= -1e-6)
        assert torch.allclose(surplus[active], rho_chosen[active], atol=1e-5)

    assert env.done.all()
    assert torch.all(env.total_time >= lb_init - 1e-5)


def test_model_parameter_counts_and_forward_pass() -> None:
    """Verify exact parameter counts (1,573,698 full; 894,354 Abl-5) and forward shapes."""
    full_model = HiPhyGT(ModelConfig(), AblationConfig())
    bd = full_model.parameter_breakdown()
    assert bd["total"] == 1_573_698
    assert bd["actor"] == 1_516_097
    assert bd["critic"] == 57_601

    abl5_model = HiPhyGT(ModelConfig(), AblationConfig(use_flat_mha=True))
    assert abl5_model.parameter_breakdown()["total"] == 894_354

    yards = generate_random_yards(2, 24, 2, 4, 6, device=torch.device("cpu"))
    env = BatchedCRPEnv(yards, crane=CraneParams(), auto_clear=True)
    feat = extract_features(env, online_H=10)
    out = full_model(feat)
    assert out["logits"].shape == (2, 8)
    assert out["v_hat"].shape == (2,)
    assert torch.all(out["v_hat"] >= 0.0)
