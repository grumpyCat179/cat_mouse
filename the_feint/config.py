# the_feint/config.py
from __future__ import annotations
import os
import torch

# ================================================================
# Utility Functions for Environment Variable Parsing
# ================================================================

def _env_int(key: str, default: int) -> int:
    """Parses an integer from an environment variable."""
    try:
        return int(os.getenv(key, str(default)))
    except (ValueError, TypeError):
        return int(default)

def _env_float(key: str, default: float) -> float:
    """Parses a float from an environment variable."""
    try:
        return float(os.getenv(key, str(default)))
    except (ValueError, TypeError):
        return float(default)

# ================================================================
# Device and Precision Settings
# ================================================================
TORCH_DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE: torch.dtype = torch.float32

# ================================================================
# World and Simulation Parameters
# ================================================================
GRID_WIDTH: int = _env_int("FEINT_GRID_W", 12)
GRID_HEIGHT: int = _env_int("FEINT_GRID_H", 12)
TICK_LIMIT: int = _env_int("FEINT_TICK_LIMIT", 50000)

# ================================================================
# Map Generation
# ================================================================
NUM_SOURCES: int = _env_int("FEINT_NUM_SOURCES", 5)
RANDOM_WALLS: int = _env_int("FEINT_RAND_WALLS", 2)
WALL_SEG_MIN: int = _env_int("FEINT_WALL_SEG_MIN", 1)
WALL_SEG_MAX: int = _env_int("FEINT_WALL_SEG_MAX", 5)

# ================================================================
# Agent Parameters
# ================================================================
RAY_COUNT: int = 64
RAY_FEATURE_COUNT: int = 5
RAY_MAX_STEPS: int = 16
NUM_ACTIONS: int = 9
MAX_ENERGY: float = _env_float("FEINT_MAX_ENERGY", 100.0)
METABOLISM_PER_TICK: float = _env_float("FEINT_METABOLISM", 0.1)

# ================================================================
# Rewards and Punishments
# ================================================================
REWARD_RUNNER_GETS_SOURCE: float = _env_float("FEINT_REW_RUNNER_SRC", 10.0)
PENALTY_HUNTER_RUNNER_SCORES: float = _env_float("FEINT_PEN_HUNTER_FAIL", -5.0)
REWARD_HUNTER_KILLS_RUNNER: float = _env_float("FEINT_REW_HUNTER_KILL", 10.0)
PENALTY_RUNNER_IS_KILLED: float = _env_float("FEINT_PEN_RUNNER_DEATH", -10.0)
PENALTY_METABOLIC_DEATH: float = _env_float("FEINT_PEN_METABOLIC_DEATH", -2.0)

# ================================================================
# PPO & Learning (--- NEW SECTION ---)
# ================================================================
PPO_UPDATE_TICKS: int = _env_int("FEINT_PPO_TICKS", 64)      # Train every N ticks.
PPO_EPOCHS: int = _env_int("FEINT_PPO_EPOCHS", 3)            # Number of optimization epochs per update.
PPO_LR: float = _env_float("FEINT_PPO_LR", 3e-4)             # Learning rate.
PPO_GAMMA: float = _env_float("FEINT_PPO_GAMMA", 0.99)       # Discount factor for future rewards.
PPO_LAMBDA: float = _env_float("FEINT_PPO_LAMBDA", 0.95)     # GAE parameter.
PPO_CLIP: float = _env_float("FEINT_PPO_CLIP", 0.2)          # PPO clipping parameter.
PPO_ENTROPY_BONUS: float = _env_float("FEINT_PPO_ENTROPY", 0.01) # Encourages exploration.
PPO_VALUE_COEF: float = _env_float("FEINT_PPO_VCOEF", 0.5)   # Value function loss coefficient.

# ================================================================
# UI / Viewer Settings
# ================================================================
ENABLE_UI: bool = os.getenv("FEINT_UI", "true").lower() in {"1", "true", "yes"}
CELL_SIZE: int = _env_int("FEINT_CELL_SIZE", 12)
TARGET_FPS: int = _env_int("FEINT_TARGET_FPS", 60)

# the_feint/config.py
METABOLISM_FINAL: float = _env_float("FEINT_METABOLISM", 0.1)
METABOLISM_START: float = _env_float("FEINT_METABOLISM_START", 0.01)
METABOLISM_ANNEAL_TICKS: int = _env_int("FEINT_METABOLISM_ANNEAL", 100000)