# the_feint/engine/grid.py
from __future__ import annotations
import torch
from .. import config

# Grid Channel Constants
CHANNEL_WALLS: int = 0
CHANNEL_SOURCE: int = 1
NUM_CHANNELS: int = 2

def make_grid(device: torch.device | str | None = None) -> torch.Tensor:
    """
    Creates the main simulation grid tensor.

    Channels:
      0: is_wall (1.0 for wall, 0.0 for empty space)
      1: is_source (1.0 for a source, 0.0 otherwise)
    """
    device = device or config.TORCH_DEVICE
    H, W = config.GRID_HEIGHT, config.GRID_WIDTH
    
    grid = torch.zeros(
        (NUM_CHANNELS, H, W),
        dtype=config.TORCH_DTYPE,
        device=device
    )
    
    # Initialize boundary walls
    grid[CHANNEL_WALLS, 0, :] = 1.0
    grid[CHANNEL_WALLS, H - 1, :] = 1.0
    grid[CHANNEL_WALLS, :, 0] = 1.0
    grid[CHANNEL_WALLS, :, W - 1] = 1.0
    
    return grid

def is_cell_vacant(grid: torch.Tensor, x: int, y: int) -> bool:
    """Checks if a cell at (x, y) is not a wall."""
    if not (0 <= x < config.GRID_WIDTH and 0 <= y < config.GRID_HEIGHT):
        return False
    return grid[CHANNEL_WALLS, y, x].item() == 0.0