"""Safe RL (Masked PPO + PBRS & sb3-contrib MaskablePPO) with exact action masking."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from stage6_advanced_strategies import (
    MaskedPolicyGradientAgent,
    SAFE_RL_EAC_TIERS,
    SAFE_RL_N_ACTIONS,
    SAFE_RL_POWER_TIERS,
    SafeRLPolicyStrategy,
    build_safe_rl_obs_and_mask,
    decode_safe_rl_action,
    train_safe_rl_bess,
)

__all__ = [
    "MaskedPolicyGradientAgent",
    "SAFE_RL_EAC_TIERS",
    "SAFE_RL_N_ACTIONS",
    "SAFE_RL_POWER_TIERS",
    "SafeRLPolicyStrategy",
    "build_safe_rl_obs_and_mask",
    "decode_safe_rl_action",
    "train_safe_rl_bess",
]
