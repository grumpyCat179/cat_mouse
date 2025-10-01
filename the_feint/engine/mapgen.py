# the_feint/engine/mapgen.py
from __future__ import annotations
import random
import torch
from .. import config
from .grid import CHANNEL_WALLS, CHANNEL_SOURCE, is_cell_vacant

@torch.no_grad()
def add_random_walls(grid: torch.Tensor) -> None:
    """
    Carves 1-cell-thick random wall segments into the grid's wall channel.
    This function is adapted from the source project to fit the new grid structure. [cite: 142, 144]
    """
    occ = grid[CHANNEL_WALLS]
    H, W = occ.shape
    n_segments = config.RANDOM_WALLS
    seg_min, seg_max = config.WALL_SEG_MIN, config.WALL_SEG_MAX

    # 8-connected step vectors (dx, dy)
    dirs8 = torch.tensor(
        [[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1]],
        dtype=torch.long,
        device=occ.device
    )

    for _ in range(max(0, n_segments)):
        # Start away from the boundary
        x = random.randint(2, W - 3)
        y = random.randint(2, H - 3)
        
        if not is_cell_vacant(grid, x, y):
            continue

        length = random.randint(seg_min, seg_max)
        last_dir_idx = random.randrange(8)

        for _ in range(length):
            # Place wall if the cell is valid
            if 0 <= x < W and 0 <= y < H:
                occ[y, x] = 1.0

            # Meander by having a high chance to continue in the same direction [cite: 150]
            if random.random() < 0.70:
                dir_idx = last_dir_idx
            else:
                dir_idx = (last_dir_idx + random.choice([-1, 1])) % 8
            last_dir_idx = dir_idx
            
            dx, dy = dirs8[dir_idx].tolist()

            # Step and clamp inside the interior to avoid touching boundary walls
            x = max(1, min(W - 2, x + dx))
            y = max(1, min(H - 2, y + dy))

@torch.no_grad()
def place_one_new_source(grid: torch.Tensor) -> tuple[int, int] | None:
    """
    Finds a random vacant cell and places a SINGLE source on it.

    This function is designed to be called during the simulation tick.
    It does NOT clear existing sources. A cell is considered "vacant"
    for a new source if it is not a wall and not already a source.

    Returns:
        The (x, y) coordinates of the new source, or None if no space is found.
    """
    # A cell is vacant if it is not a wall AND not already a source.
    vacant_cells = ((grid[CHANNEL_WALLS] == 0) & (grid[CHANNEL_SOURCE] == 0)).nonzero(as_tuple=False)

    if vacant_cells.numel() == 0:
        return None

    # Choose a random available cell from the list of valid locations
    choice = random.randint(0, vacant_cells.size(0) - 1)
    y, x = vacant_cells[choice].tolist()

    grid[CHANNEL_SOURCE, y, x] = 1.0
    return x, y

@torch.no_grad()
def add_initial_sources(grid: torch.Tensor) -> int:
    """
    Clears all existing sources and places `config.NUM_SOURCES` new ones.

    This function is intended to be called once at the start of a simulation.
    It ensures the map begins in a clean state with the correct number of sources.

    Returns:
        The total number of sources that were successfully placed. This can be
        less than the requested number if the map runs out of vacant cells.
    """
    # Ensure a clean slate by removing any pre-existing sources
    grid[CHANNEL_SOURCE].zero_()
    
    placed_count = 0
    # Loop to place the configured number of sources
    for _ in range(config.NUM_SOURCES):
        if place_one_new_source(grid) is not None:
            placed_count += 1
            
    return placed_count
