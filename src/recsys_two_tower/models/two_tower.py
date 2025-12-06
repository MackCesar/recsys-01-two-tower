from __future__ import annotations

import torch
from torch import nn


class Tower(nn.Module):
    def __init__(self, input_dim: int, embedding_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwoTowerModel(nn.Module):
    """Simple two-tower model for user–item scoring.

    Given user_features and item_features, returns a relevance score.
    """

    def __init__(self, user_dim: int, item_dim: int, embedding_dim: int) -> None:
        super().__init__()
        self.user_tower = Tower(user_dim, embedding_dim)
        self.item_tower = Tower(item_dim, embedding_dim)

    def encode_user(self, user_features: torch.Tensor) -> torch.Tensor:
        return self.user_tower(user_features)

    def encode_item(self, item_features: torch.Tensor) -> torch.Tensor:
        return self.item_tower(item_features)

    def forward(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
    ) -> torch.Tensor:
        u = self.encode_user(user_features)
        v = self.encode_item(item_features)
        # dot product similarity
        scores = (u * v).sum(dim=-1)
        return scores