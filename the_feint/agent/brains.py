# the_feint/agent/brains.py
from __future__ import annotations
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from .. import config

# --- Transformer Building Blocks ---

class SelfAttentionBlock(nn.Module):
    """A standard Self-Attention block with LayerNorm and a Feed-Forward Network."""
    def __init__(self, embed_dim: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_output, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + attn_output)
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        return x

class CrossAttentionBlock(nn.Module):
    """A standard Cross-Attention block to fuse a query with key/value context."""
    def __init__(self, embed_dim: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        attn_output, _ = self.attn(query, key_value, key_value, need_weights=False)
        x = self.norm1(query + attn_output)
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        return x

# --- The Main Transformer Brain ---

class TransformerBrain(nn.Module):
    """
    A Transformer-based brain for the Runner and Hunter agents.

    It processes 64 rays of environmental data, using self-attention to find
    relationships between rays. It enriches this perception with its own internal
    state (e.g., energy) via cross-attention, before deciding on an action.
    """
    def __init__(self, embed_dim: int = 64, mlp_hidden: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        self.ray_feat_dim = config.RAY_FEATURE_COUNT
        self.num_rays = config.RAY_COUNT
        
        # 1. Input Embedding
        # Project raw ray features into the main embedding dimension
        self.ray_embed_proj = nn.Linear(self.ray_feat_dim, self.embed_dim)
        
        # Project the single "rich" feature (energy) into the embedding dimension
        self.rich_feat_dim = 1 # Just current energy
        self.rich_embed_proj = nn.Linear(self.rich_feat_dim, self.embed_dim)

        # Learnable positional encodings for the 64 ray directions
        self.positional_encoding = nn.Parameter(torch.randn(1, self.num_rays, self.embed_dim))

        # 2. Attention Blocks
        # Cross-attention to inject agent's own state into its perception
        self.cross_attention = CrossAttentionBlock(self.embed_dim)
        # Self-attention to process the contextualized perceptions
        self.self_attention = SelfAttentionBlock(self.embed_dim)

        # 3. Output Heads (Actor-Critic)
        # MLP trunk processes the final summary token
        mlp_input_dim = self.embed_dim * 2 # Pooled ray summary + rich token
        self.mlp_trunk = nn.Sequential(
            nn.Linear(mlp_input_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.GELU()
        )
        self.actor_head = nn.Linear(mlp_hidden, config.NUM_ACTIONS)
        self.critic_head = nn.Linear(mlp_hidden, 1)
        
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, obs_rays: torch.Tensor, obs_rich: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            obs_rays (Tensor): Batch of raycasting observations, shape (B, 64, 5).
            obs_rich (Tensor): Batch of rich agent state, shape (B, 1).

        Returns:
            A tuple containing action logits (B, 9) and the state value (B, 1).
        """
        B = obs_rays.shape[0]

        # Embed inputs
        ray_tokens = self.ray_embed_proj(obs_rays)
        rich_token = self.rich_embed_proj(obs_rich).unsqueeze(1) # Add sequence dimension

        # Add positional information to rays
        ray_tokens = ray_tokens + self.positional_encoding

        # Process through attention
        # 1. Fuse agent state with perception
        contextual_ray_tokens = self.cross_attention(query=ray_tokens, key_value=rich_token)
        # 2. Let perceptions "talk" to each other
        processed_ray_tokens = self.self_attention(contextual_ray_tokens)

        # Summarize the processed information
        pooled_ray_summary = processed_ray_tokens.mean(dim=1)
        
        # Concatenate ray summary and the original rich token for the final decision
        mlp_input = torch.cat([pooled_ray_summary, rich_token.squeeze(1)], dim=-1)

        # Get action logits and state value
        h = self.mlp_trunk(mlp_input)
        logits = self.actor_head(h)
        value = self.critic_head(h)

        return logits, value