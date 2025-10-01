# the_feint/engine/tick.py
from __future__ import annotations
from typing import Dict, Tuple
import random
import torch
from .. import config
from ..rl import PPORuntime
from .grid import is_cell_vacant, CHANNEL_SOURCE, CHANNEL_WALLS
from .mapgen import place_one_new_source
from .agent_registry import AgentsRegistry, COL_IS_ALIVE, COL_X, COL_Y, COL_ENERGY, COL_SCORE, COL_TEAM_ID, TEAM_RUNNER, TEAM_HUNTER
from .raycasting import raycast

# 8 directions (dx, dy): N, NE, E, SE, S, SW, W, NW
DIRS8 = torch.tensor([
    [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1],
], dtype=torch.long)

class TickEngine:
    def __init__(self, registry: AgentsRegistry, grid: torch.Tensor):
        self.registry = registry
        self.grid = grid
        self.device = config.TORCH_DEVICE
        self.dirs8_device = DIRS8.to(self.device)
        self.tick_count = 0

        self.runner_spawn_pos = (2, 2)
        h, w = config.GRID_HEIGHT, config.GRID_WIDTH
        self.hunter_spawn_pos = (w - 3, h - 3)

        self.ppo_runtime = PPORuntime(registry)

    def _respawn_agents_if_needed(self) -> torch.Tensor:
        data = self.registry.agent_data
        dead_mask = data[:, COL_IS_ALIVE] < 0.5
        respawned_indices = dead_mask.nonzero(as_tuple=False).squeeze(-1)

        for slot in respawned_indices:
            team = data[slot, COL_TEAM_ID].item()
            spawn_pos = self.runner_spawn_pos if team == TEAM_RUNNER else self.hunter_spawn_pos
            x, y = spawn_pos[0] + random.randint(-1, 1), spawn_pos[1] + random.randint(-1, 1)

            if is_cell_vacant(self.grid, x, y):
                data[slot, COL_IS_ALIVE] = 1.0
                data[slot, COL_ENERGY] = config.MAX_ENERGY
                data[slot, COL_X], data[slot, COL_Y] = float(x), float(y)
        return respawned_indices
    
    def run_tick(self) -> Dict[str, float]:
        self.tick_count += 1
        
        rewards_for_ppo = {i: 0.0 for i in range(self.registry.capacity)}
        dones = {i: False for i in range(self.registry.capacity)}

        respawned = self._respawn_agents_if_needed()
        for slot in respawned.tolist():
            dones[slot] = True

        alive_indices = self.registry.get_alive_indices()
        if alive_indices.numel() == 0: return {}

        obs_rays = raycast(self.registry, self.grid)
        energy = self.registry.agent_data[alive_indices, COL_ENERGY]
        obs_rich = (energy / config.MAX_ENERGY).unsqueeze(-1)

        actions, log_probs, values = self._get_actions_from_brains(alive_indices, obs_rays, obs_rich)
        
        self._execute_moves(alive_indices, actions)
        
        source_collected = self._handle_source_collection(rewards_for_ppo)
        kill_made = self._handle_hunter_kills(rewards_for_ppo)
        metabolic_deaths = self._handle_metabolism(alive_indices, rewards_for_ppo)
        
        for slot in (kill_made + metabolic_deaths):
            dones[slot] = True

        for i, agent_slot in enumerate(alive_indices.tolist()):
            self.ppo_runtime.record_step(
                agent_slot=agent_slot,
                obs_ray=obs_rays[i], obs_rich=obs_rich[i],
                action=actions[i], log_prob=log_probs[i], value=values[i],
                reward=rewards_for_ppo[agent_slot], done=dones[agent_slot]
            )

        return {"sources": float(source_collected), "kills": float(len(kill_made) > 0)}

    def _get_actions_from_brains(self, alive_indices, obs_rays, obs_rich) -> Tuple[torch.Tensor, ...]:
        actions = torch.zeros(alive_indices.numel(), dtype=torch.long, device=self.device)
        log_probs = torch.zeros(alive_indices.numel(), device=self.device)
        values = torch.zeros(alive_indices.numel(), device=self.device)

        for i, agent_idx in enumerate(alive_indices.tolist()):
            brain = self.registry.brains[agent_idx]
            if brain is None: continue
            
            logits, value = brain(obs_rays[i].unsqueeze(0), obs_rich[i].unsqueeze(0))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            
            actions[i] = action.item()
            log_probs[i] = dist.log_prob(action)
            values[i] = value.item()
            
        return actions, log_probs, values

    def _execute_moves(self, alive_indices, actions):
        is_move = actions < 8
        move_indices = alive_indices[is_move]
        if move_indices.numel() > 0:
            current_pos = self.registry.get_positions(move_indices)
            action_dirs = self.dirs8_device[actions[is_move]]
            next_pos = current_pos + action_dirs
            
            h, w = config.GRID_HEIGHT, config.GRID_WIDTH
            wall_hits = self.grid[CHANNEL_WALLS][next_pos[:,1].clamp(0,h-1), next_pos[:,0].clamp(0,w-1)] == 1.0
            
            valid_move = ~wall_hits
            self.registry.agent_data[move_indices[valid_move], COL_X] = next_pos[valid_move, 0].float()
            self.registry.agent_data[move_indices[valid_move], COL_Y] = next_pos[valid_move, 1].float()

    def _handle_source_collection(self, rewards: Dict[int, float]) -> bool:
        data = self.registry.agent_data
        alive_mask = data[:, COL_IS_ALIVE] > 0.5
        runner_mask = alive_mask & (data[:, COL_TEAM_ID] == TEAM_RUNNER)
        runner_indices = runner_mask.nonzero(as_tuple=False).squeeze(-1)

        if runner_indices.numel() == 0:
            return False

        runner_pos = self.registry.get_positions(runner_indices)
        on_source_mask = self.grid[CHANNEL_SOURCE][runner_pos[:, 1], runner_pos[:, 0]] == 1.0

        if on_source_mask.any():
            # Identify the specific runner and their position on the source
            scoring_runner_idx_in_mask = on_source_mask.nonzero(as_tuple=False)[0].item()
            runner_slot = runner_indices[scoring_runner_idx_in_mask].item()
            collected_source_pos = runner_pos[scoring_runner_idx_in_mask]

            # Deactivate the specific source that was collected
            self.grid[CHANNEL_SOURCE, collected_source_pos[1], collected_source_pos[0]] = 0.0

            # Apply rewards and penalties
            rewards[runner_slot] += config.REWARD_RUNNER_GETS_SOURCE
            data[runner_slot, COL_SCORE] += config.REWARD_RUNNER_GETS_SOURCE
            data[runner_slot, COL_ENERGY] = config.MAX_ENERGY
            
            hunter_indices = (alive_mask & (data[:, COL_TEAM_ID] == TEAM_HUNTER)).nonzero(as_tuple=False)
            if hunter_indices.numel() > 0:
                hunter_slot = hunter_indices.item()
                rewards[hunter_slot] += config.PENALTY_HUNTER_RUNNER_SCORES
                data[hunter_slot, COL_SCORE] += config.PENALTY_HUNTER_RUNNER_SCORES
            
            # Spawn a new source to replace the one collected
            place_one_new_source(self.grid)
            return True
            
        return False

    def _handle_hunter_kills(self, rewards: Dict[int, float]) -> list:
        data = self.registry.agent_data
        hunter_mask = (data[:, COL_IS_ALIVE] > 0.5) & (data[:, COL_TEAM_ID] == TEAM_HUNTER)
        runner_mask = (data[:, COL_IS_ALIVE] > 0.5) & (data[:, COL_TEAM_ID] == TEAM_RUNNER)
        
        if not (hunter_mask.any() and runner_mask.any()): 
            return []

        hunter_pos = data[hunter_mask, [COL_X, COL_Y]].long()
        runner_pos = data[runner_mask, [COL_X, COL_Y]].long()
        
        if torch.equal(hunter_pos, runner_pos):
            runner_slot = runner_mask.nonzero(as_tuple=False).item()
            hunter_slot = hunter_mask.nonzero(as_tuple=False).item()

            self.registry.kill_agents(torch.tensor([runner_slot], device=self.device))
            
            rewards[runner_slot] += config.PENALTY_RUNNER_IS_KILLED
            rewards[hunter_slot] += config.REWARD_HUNTER_KILLS_RUNNER
            
            data[runner_slot, COL_SCORE] += config.PENALTY_RUNNER_IS_KILLED
            data[hunter_slot, COL_SCORE] += config.REWARD_HUNTER_KILLS_RUNNER
            
            data[hunter_slot, COL_ENERGY] = config.MAX_ENERGY
            return [runner_slot]
            
        return []

    def _handle_metabolism(self, alive_indices: torch.Tensor, rewards: Dict[int, float]) -> list:
        progress = min(1.0, self.tick_count / config.METABOLISM_ANNEAL_TICKS)
        current_metabolism = (
            config.METABOLISM_START +
            (config.METABOLISM_FINAL - config.METABOLISM_START) * progress
        )

        data = self.registry.agent_data
        data[alive_indices, COL_ENERGY] -= current_metabolism

        newly_dead_mask = (data[alive_indices, COL_ENERGY] <= 0.0)
        dead_slots = []
        if newly_dead_mask.any():
            dead_indices = alive_indices[newly_dead_mask]
            self.registry.kill_agents(dead_indices)
            
            for slot in dead_indices.tolist():
                rewards[slot] += config.PENALTY_METABOLIC_DEATH
                data[slot, COL_SCORE] += config.PENALTY_METABOLIC_DEATH
                dead_slots.append(slot)
                
        return dead_slots
