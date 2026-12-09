"""Configuration dataclasses and deterministic seeding for HiPhy-GT."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
import numpy as np
import torch


@dataclass(frozen=True)
class CraneParams:
    """Standard crane kinematic parameters (Lee & Lee, 2010; Shin et al., 2026)."""

    gamma_row: float = 1.2
    gamma_bay: float = 3.5
    gamma_acc: float = 40.0
    gamma_pd: float = 30.0

    @property
    def tau0(self) -> float:
        """Physics-invariant relocation time unit (32.4 s under standard params)."""
        return self.gamma_pd + 2.0 * self.gamma_row


@dataclass(frozen=True)
class ModelConfig:
    """Frozen HiPhy-GT architecture hyperparameters (1,573,698 params total)."""

    d: int = 128
    L: int = 3
    H_att: int = 8
    d_ff: int = 256
    M_q: int = 2
    clip_C: float = 10.0


@dataclass
class AblationConfig:
    """Ablation toggles matching E6 (7-variant study)."""

    no_tau0_delta_rel: bool = False
    pure_raw_order: bool = False
    no_coupling: bool = False
    use_lstm_level0: bool = False
    use_flat_mha: bool = False

    def tag(self) -> str:
        flags = []
        if self.no_tau0_delta_rel:
            flags.append("no_tau0_rel")
        if self.pure_raw_order:
            flags.append("pure_raw")
        if self.no_coupling:
            flags.append("no_coupling")
        if self.use_lstm_level0:
            flags.append("lstm_lvl0")
        if self.use_flat_mha:
            flags.append("flat_mha")
        return "+".join(flags) if flags else "full"


@dataclass
class TrainConfig:
    """Scale-Bucketed Clipped GRPO + Warm-up Consistent PBRS-GAE hyperparameters."""

    epochs: int = 100
    steps_per_epoch: int = 40
    K: int = 1
    D: int = 64
    M: int = 8
    K_ppo: int = 2
    B_mb: int = 4096
    eps_clip: float = 0.2
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    c_ent_start: float = 0.015
    c_ent_end: float = 0.002
    c_val: float = 0.5
    E_warm: int = 5
    E_ramp: int = 10
    eta_max: float = 0.3
    gae_lambda: float = 0.95
    seed: int = 42
    scale_mode: str = "fair"  # "fair" (N in [35, 70]) or "ext" (N in [35, 180])
    online_H: int | None = None
    horizon_diverse: bool = False
    val_every: int = 5
    save_every: int = 1
    val_seed: int = 999999
    patience: int = 7
    min_delta: float = 0.03
    min_epochs: int = 35
    name: str = "hiphy-gt"
    crane: CraneParams = field(default_factory=CraneParams)
    model: ModelConfig = field(default_factory=ModelConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)


def seed_everything(seed: int) -> None:
    """Set deterministic RNG states across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
