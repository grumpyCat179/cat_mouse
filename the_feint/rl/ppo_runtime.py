# the_feint/rl/ppo_runtime.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F
from torch import nn, optim
from .. import config
from ..engine.agent_registry import AgentsRegistry

@dataclass
class ExperienceBuffer:
    """Stores the experience for a single agent over a training window."""
    obs_rays: List[torch.Tensor] = field(default_factory=list)
    obs_rich: List[torch.Tensor] = field(default_factory=list)
    actions: List[torch.Tensor] = field(default_factory=list)
    log_probs: List[torch.Tensor] = field(default_factory=list)
    values: List[torch.Tensor] = field(default_factory=list)
    rewards: List[torch.Tensor] = field(default_factory=list)
    dones: List[torch.Tensor] = field(default_factory=list)

    def __len__(self):
        return len(self.obs_rays)

class PPORuntime:
    """
    Manages the PPO training process for each agent.
    This class is called by the TickEngine to record experiences and trigger updates.
    """
    def __init__(self, registry: AgentsRegistry):
        self.registry = registry
        self.device = config.TORCH_DEVICE
        
        # Hyperparameters from config
        self.T = int(getattr(config, "PPO_UPDATE_TICKS", 64))
        self.epochs = int(getattr(config, "PPO_EPOCHS", 3))
        self.lr = float(getattr(config, "PPO_LR", 3e-4))
        self.clip = float(getattr(config, "PPO_CLIP", 0.2))
        self.ent_coef = float(getattr(config, "PPO_ENTROPY_BONUS", 0.01))
        self.vf_coef = float(getattr(config, "PPO_VALUE_COEF", 0.5))
        self.gamma = float(getattr(config, "PPO_GAMMA", 0.99))
        self.lam = float(getattr(config, "PPO_LAMBDA", 0.95))

        self._buffers: Dict[int, ExperienceBuffer] = {}
        self._optimizers: Dict[int, optim.Adam] = {}

    def _get_buffer(self, agent_slot: int) -> ExperienceBuffer:
        if agent_slot not in self._buffers:
            self._buffers[agent_slot] = ExperienceBuffer()
        return self._buffers[agent_slot]

    def _get_optimizer(self, agent_slot: int) -> optim.Adam:
        if agent_slot not in self._optimizers:
            brain = self.registry.brains[agent_slot]
            if brain is None: raise RuntimeError("Agent has no brain to optimize.")
            self._optimizers[agent_slot] = optim.Adam(brain.parameters(), lr=self.lr)
        return self._optimizers[agent_slot]

    def record_step(self, agent_slot: int, obs_ray: torch.Tensor, obs_rich: torch.Tensor,
                    action: torch.Tensor, log_prob: torch.Tensor, value: torch.Tensor,
                    reward: float, done: bool):
        """Records a single step of experience for one agent."""
        buffer = self._get_buffer(agent_slot)
        buffer.obs_rays.append(obs_ray.detach().cpu())
        buffer.obs_rich.append(obs_rich.detach().cpu())
        buffer.actions.append(action.detach().cpu())
        buffer.log_probs.append(log_prob.detach().cpu())
        buffer.values.append(value.detach().cpu())
        buffer.rewards.append(torch.tensor(reward, dtype=torch.float32))
        buffer.dones.append(torch.tensor(done, dtype=torch.bool))
        
        # If buffer is full, trigger training for this agent
        if len(buffer) >= self.T:
            self.train(agent_slot)

    def _calculate_gae(self, rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """Calculates Generalized Advantage Estimation (GAE)."""
        advantages = torch.zeros_like(rewards)
        last_gae_lam = 0.0
        for t in reversed(range(len(rewards))):
            next_non_terminal = 1.0 - dones[t].float()
            next_values = values[t + 1] if t < len(rewards) - 1 else values[t] # Bootstrap with last value
            delta = rewards[t] + self.gamma * next_values * next_non_terminal - values[t]
            advantages[t] = last_gae_lam = delta + self.gamma * self.lam * next_non_terminal * last_gae_lam
        return advantages

    def train(self, agent_slot: int):
        """Performs a PPO update for a single agent."""
        buffer = self._buffers.pop(agent_slot, None)
        if buffer is None or len(buffer) == 0:
            return

        brain = self.registry.brains[agent_slot]
        optimizer = self._get_optimizer(agent_slot)
        if brain is None: return

        # Collate and move data to the correct device
        obs_rays = torch.stack(buffer.obs_rays).to(self.device)
        obs_rich = torch.stack(buffer.obs_rich).to(self.device)
        actions = torch.stack(buffer.actions).to(self.device)
        old_log_probs = torch.stack(buffer.log_probs).to(self.device)
        values = torch.stack(buffer.values).to(self.device).squeeze()
        rewards = torch.stack(buffer.rewards).to(self.device)
        dones = torch.stack(buffer.dones).to(self.device)

        # Calculate advantages and returns
        with torch.no_grad():
            advantages = self._calculate_gae(rewards, values, dones)
            returns = advantages + values
            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Perform PPO updates
        for _ in range(self.epochs):
            logits, new_values = brain(obs_rays, obs_rich)
            new_values = new_values.squeeze()
            
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            # Policy loss (PPO-Clip)
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = F.mse_loss(new_values, returns)

            # Total loss
            loss = policy_loss - self.ent_coef * entropy + self.vf_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(brain.parameters(), max_norm=0.5)
            optimizer.step()