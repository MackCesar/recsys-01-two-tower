from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset, DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"


@dataclass
class TwoTowerSample:
    user_features: torch.Tensor
    item_features: torch.Tensor
    label: torch.Tensor


class TwoTowerDummyDataset(Dataset):
    """Small synthetic dataset for testing/model dev.

    Real project: replace with dataset loading from DATA_DIR/raw.
    """

    def __init__(self, num_samples: int, user_dim: int, item_dim: int) -> None:
        self.num_samples = num_samples
        self.user_dim = user_dim
        self.item_dim = item_dim

        g = torch.Generator().manual_seed(42)
        self.user_features = torch.randn(num_samples, user_dim, generator=g)
        self.item_features = torch.randn(num_samples, item_dim, generator=g)
        # simple synthetic labels: dot-product > 0 -> 1 else 0
        score = (self.user_features * self.item_features).sum(dim=1)
        self.labels = (score > 0).float()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.user_features[idx],
            self.item_features[idx],
            self.labels[idx],
        )


def build_dataloader(
    batch_size: int,
    user_dim: int,
    item_dim: int,
    num_samples: int = 512,
) -> DataLoader:
    ds = TwoTowerDummyDataset(num_samples=num_samples, user_dim=user_dim, item_dim=item_dim)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)