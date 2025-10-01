# the_feint/engine/agent_registry.py (Corrected)
from __future__ import annotations
from typing import List, Optional
import torch
import torch.nn as nn
from .. import config

# Column layout for the agent data tensor (Struct-of-Arrays)
COL_IS_ALIVE: int = 0
COL_TEAM_ID: int = 1
COL_X: int = 2
COL_Y: int = 3
COL_ENERGY: int = 4
COL_SCORE: int = 5
NUM_COLS: int = 6

# Team Constants
TEAM_RUNNER: float = 1.0
TEAM_HUNTER: float = 2.0

class AgentsRegistry:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.device = config.TORCH_DEVICE
        self.agent_data = torch.zeros(
            (self.capacity, NUM_COLS),
            dtype=config.TORCH_DTYPE,
            device=self.device
        )
        self.brains: List[Optional[nn.Module]] = [None] * self.capacity

    def clear(self) -> None:
        self.agent_data.zero_()
        self.brains = [None] * self.capacity

    def spawn_agent(
        self,
        slot: int,
        team_id: float,
        x: int,
        y: int,
        brain: nn.Module,
    ) -> None:
        if not (0 <= slot < self.capacity):
            raise ValueError(f"Invalid agent slot: {slot}")
        d = self.agent_data
        d[slot, COL_IS_ALIVE] = 1.0
        d[slot, COL_TEAM_ID] = team_id
        d[slot, COL_X] = float(x)
        d[slot, COL_Y] = float(y)
        d[slot, COL_ENERGY] = config.MAX_ENERGY
        d[slot, COL_SCORE] = 0.0
        self.brains[slot] = brain.to(self.device)

    def kill_agents(self, slots: torch.Tensor) -> None:
        if slots.numel() > 0:
            self.agent_data[slots, COL_IS_ALIVE] = 0.0
            self.agent_data[slots, COL_ENERGY] = 0.0

    def get_alive_indices(self) -> torch.Tensor:
        return (self.agent_data[:, COL_IS_ALIVE] > 0.5).nonzero(as_tuple=False).squeeze(-1)

    def get_positions(self, indices: torch.Tensor) -> torch.Tensor:
        """Returns a (N, 2) tensor of long xy-coordinates for the given indices."""
        if indices.numel() == 0:
            return torch.empty((0, 2), dtype=torch.long, device=self.device)
        
        # This is a more robust way to select the coordinates that avoids the bug.
        # It ensures that if you ask for N agents, you get N pairs of coordinates back.
        positions = self.agent_data[indices, :][:, [COL_X, COL_Y]]
        
        # Ensure the output is always a 2D tensor of shape (N, 2), even if N=1.
        return positions.view(-1, 2).to(torch.long)