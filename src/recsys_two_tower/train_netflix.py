from __future__ import annotations

from pathlib import Path
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader

from recsys_two_tower.config import PROJECT_ROOT


INTERACTIONS_PATH = PROJECT_ROOT / "data" / "raw" / "interactions_netflix.csv"


# -----------------------------
# Dataset
# -----------------------------
class NetflixInteractionDataset(Dataset):
    """
    Turns (movie_id, user_id, rating) into integer-coded IDs suitable for embeddings.
    """

    def __init__(self, df: pd.DataFrame):
        # Factorize (convert arbitrary IDs → contiguous integer indices)
        user_codes, user_index = pd.factorize(df["user_id"])
        item_codes, item_index = pd.factorize(df["movie_id"])

        self.user_index = user_index
        self.item_index = item_index

        self.user_ids = torch.tensor(user_codes, dtype=torch.long)
        self.item_ids = torch.tensor(item_codes, dtype=torch.long)

        # Binary label: liked if rating >= 4
        labels = (df["rating"] >= 4).astype("float32")
        self.labels = torch.tensor(labels.values, dtype=torch.float32)

        self.num_users = len(user_index)
        self.num_items = len(item_index)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            self.user_ids[idx],
            self.item_ids[idx],
            self.labels[idx],
        )


# -----------------------------
# Model
# -----------------------------
class IDTwoTowerModel(nn.Module):
    """
    Two-tower architecture with embedding tables.
    user_tower: Embedding(num_users, embedding_dim)
    item_tower: Embedding(num_items, embedding_dim)
    """

    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 64):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.item_emb = nn.Embedding(num_items, embedding_dim)

    def encode_user(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_emb(user_ids)

    def encode_item(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_emb(item_ids)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        u = self.encode_user(user_ids)
        v = self.encode_item(item_ids)
        return (u * v).sum(dim=-1)  # dot product


# -----------------------------
# Training utilities
# -----------------------------
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    n_batches = 0

    for user_ids, item_ids, labels in loader:
        user_ids = user_ids.to(device)
        item_ids = item_ids.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(user_ids, item_ids)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# -----------------------------
# Main training entrypoint
# -----------------------------
def main():
    if not INTERACTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {INTERACTIONS_PATH}. Run netflix_to_interactions.py first."
        )

    print(f"[INFO] Loading {INTERACTIONS_PATH}")
    df = pd.read_csv(INTERACTIONS_PATH)

    # Optional subsampling for speed
    MAX_ROWS = 500_000
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=42).reset_index(drop=True)
        print(f"[INFO] Subsampled to {len(df):,} rows")

    dataset = NetflixInteractionDataset(df)
    loader = DataLoader(dataset, batch_size=1024, shuffle=True)

    print(
        f"[INFO] Dataset: {len(dataset):,} interactions, "
        f"{dataset.num_users:,} users, {dataset.num_items:,} items"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IDTwoTowerModel(
        num_users=dataset.num_users,
        num_items=dataset.num_items,
        embedding_dim=64,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    EPOCHS = 2
    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, loader, optimizer, device)
        print(f"[INFO] Epoch {epoch+1}/{EPOCHS} — loss={loss:.4f}")

    # Save checkpoint
    out_dir = PROJECT_ROOT / "data" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "two_tower_netflix.pt"

    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_users": dataset.num_users,
            "num_items": dataset.num_items,
            "embedding_dim": 64,
        },
        ckpt_path,
    )

    print(f"[INFO] Saved model → {ckpt_path}")


if __name__ == "__main__":
    main()