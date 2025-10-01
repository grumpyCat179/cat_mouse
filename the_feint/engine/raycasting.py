# the_feint/engine/raycasting.py
from __future__ import annotations
import torch
import numpy as np
import torch.nn.functional as F

from .. import config
from .grid import CHANNEL_WALLS, CHANNEL_SOURCE
from .agent_registry import AgentsRegistry, COL_TEAM_ID, TEAM_RUNNER, TEAM_HUNTER


def _generate_dirs() -> torch.Tensor:
    """
    Unit direction vectors for config.RAY_COUNT rays (cos, sin) around the circle.
    Returned on CPU; moved to device at use-site.
    """
    angles = np.linspace(0, 2 * np.pi, config.RAY_COUNT, endpoint=False)
    dx = np.cos(angles)
    dy = np.sin(angles)
    arr = np.stack([dx, dy], axis=1)  # (R, 2)
    return torch.tensor(arr, dtype=config.TORCH_DTYPE)  # CPU tensor


DIRS = _generate_dirs()  # (R, 2)


@torch.no_grad()
def raycast(registry: AgentsRegistry, grid: torch.Tensor) -> torch.Tensor:
    """
    Cast RAY_COUNT rays for each alive agent and return per-ray features:
      - features[..., 0] = normalized first-hit distance in [0, 1]
      - features[..., 1:5] = one-hot of first-hit type among {wall, source, runner, hunter}
    Shape: (N_alive, RAY_COUNT, RAY_FEATURE_COUNT)
    """
    device = config.TORCH_DEVICE
    H, W = config.GRID_HEIGHT, config.GRID_WIDTH
    R = config.RAY_COUNT
    R_MAX = config.RAY_MAX_STEPS

    # --- alive agents (compute ONCE, reuse everywhere) ---
    alive_indices = registry.get_alive_indices().to(device)              # (N,)
    N = int(alive_indices.numel())
    if N == 0:
        return torch.empty((0, R, config.RAY_FEATURE_COUNT), device=device)

    # Get integer grid positions for placement, and float copy for ray marching
    pos_int = registry.get_positions(alive_indices).to(device).long()    # (N, 2)  (x, y) in grid indices
    pos_xy = pos_int.to(dtype=config.TORCH_DTYPE)                         # (N, 2)  float for math

    # --- precompute march coordinates ---
    dirs = DIRS.to(device).view(1, R, 2)                                  # (1, R, 2)
    steps = torch.arange(1, R_MAX + 1, device=device,
                         dtype=config.TORCH_DTYPE).view(1, 1, R_MAX, 1)   # (1, 1, S, 1)

    base_pos = pos_xy.view(N, 1, 1, 2)                                    # (N, 1, 1, 2)
    coords = base_pos + dirs.view(1, R, 1, 2) * steps                     # (N, R, S, 2)
    coords_l = coords.long()
    x_coords = coords_l[..., 0].clamp_(0, W - 1)                          # (N, R, S)
    y_coords = coords_l[..., 1].clamp_(0, H - 1)                          # (N, R, S)

    # --- static hits (walls, sources) ---
    # grid shape assumed (C, H, W)
    hit_wall_mask = grid[CHANNEL_WALLS].to(device)[y_coords, x_coords] == 1.0  # (N, R, S) bool
    hit_source_mask = grid[CHANNEL_SOURCE].to(device)[y_coords, x_coords] == 1.0  # (N, R, S) bool

    # --- agent hits (place alive agents on an ID grid, then sample along rays) ---
    agent_grid = torch.full((H, W), -1, dtype=torch.long, device=device)        # -1 = empty
    agent_grid[pos_int[:, 1], pos_int[:, 0]] = alive_indices                    # bijective: same set both sides

    hit_agent_id = agent_grid[y_coords, x_coords]                                # (N, R, S) long (or -1)
    hit_agent_mask = hit_agent_id != -1

    # Do not count self
    self_ids = alive_indices.view(N, 1, 1).expand_as(hit_agent_id)              # (N, R, S)
    hit_agent_mask &= (hit_agent_id != self_ids)

    # Resolve hit team for agent hits
    agent_teams = registry.agent_data[:, COL_TEAM_ID].to(device)                # (TotalAgents,)
    hit_team = torch.zeros_like(hit_agent_id, dtype=config.TORCH_DTYPE)         # (N, R, S)
    valid_hits = hit_agent_mask.nonzero(as_tuple=True)
    if valid_hits[0].numel() > 0:
        hit_ids = hit_agent_id[valid_hits]
        hit_team[valid_hits] = agent_teams[hit_ids]

    hit_runner_mask = hit_agent_mask & (hit_team == TEAM_RUNNER)
    hit_hunter_mask = hit_agent_mask & (hit_team == TEAM_HUNTER)

    # --- first-hit distance per ray for each category ---
    big = float(R_MAX + 1)
    step_idx = torch.arange(R_MAX, device=device) + 1.0                        # (S,)

    def first_hit(mask: torch.Tensor) -> torch.Tensor:
        # mask: (N, R, S) -> return min step index along S, else big
        masked = torch.where(mask, step_idx, big)
        return torch.min(masked, dim=-1).values                                # (N, R)

    dist_wall   = first_hit(hit_wall_mask)
    dist_source = first_hit(hit_source_mask)
    dist_runner = first_hit(hit_runner_mask)
    dist_hunter = first_hit(hit_hunter_mask)

    # --- combine to overall first-hit ---
    # stack order defines class indices {0:wall, 1:source, 2:runner, 3:hunter}
    all_dists = torch.stack([dist_wall, dist_source, dist_runner, dist_hunter], dim=-1)  # (N, R, 4)
    first_hit_dist, first_hit_type_idx = torch.min(all_dists, dim=-1)                    # (N, R)

    # --- features tensor ---
    feats = torch.zeros(N, R, config.RAY_FEATURE_COUNT, device=device, dtype=config.TORCH_DTYPE)

    # distance normalized to [0,1]; if no hit, we clamp at R_MAX (==1.0 after normalization)
    feats[..., 0] = first_hit_dist.clamp_max(R_MAX) / R_MAX

    # one-hot type flags written only where a hit actually happened (< big)
    hit_occurred = first_hit_dist < big                                           # (N, R)
    type_onehot = F.one_hot(first_hit_type_idx, num_classes=4).to(feats.dtype)    # (N, R, 4)

    # channels: 1:wall, 2:source, 3:runner, 4:hunter
    if hit_occurred.any():
        # expand mask to (N,R,4) and apply
        m = hit_occurred.unsqueeze(-1).expand_as(type_onehot)                     # (N, R, 4)
        feats[..., 1:5][m] = type_onehot[m]

    return feats
