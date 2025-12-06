from __future__ import annotations

import torch
from torch import nn, optim

from recsys_two_tower.config import load_config, PROJECT_ROOT
from recsys_two_tower.data import build_dataloader
from recsys_two_tower.models import TwoTowerModel


def train_one_epoch(
    model: TwoTowerModel,
    loader,
    optimizer,
    device: torch.device,
) -> float:
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    n_batches = 0

    for user_feats, item_feats, labels in loader:
        user_feats = user_feats.to(device)
        item_feats = item_feats.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(user_feats, item_feats)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def main() -> None:
    cfg = load_config()
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TwoTowerModel(
        user_dim=model_cfg["user_feature_dim"],
        item_dim=model_cfg["item_feature_dim"],
        embedding_dim=model_cfg["embedding_dim"],
    ).to(device)

    loader = build_dataloader(
        batch_size=train_cfg["batch_size"],
        user_dim=model_cfg["user_feature_dim"],
        item_dim=model_cfg["item_feature_dim"],
        num_samples=512,
    )

    optimizer = optim.Adam(model.parameters(), lr=train_cfg["lr"])

    print(f"[INFO] Starting training on {device} for {train_cfg['epochs']} epochs")
    for epoch in range(train_cfg["epochs"]):
        loss = train_one_epoch(model, loader, optimizer, device)
        print(f"[INFO] Epoch {epoch+1}: loss={loss:.4f}")

    # save a tiny checkpoint
    out_dir = PROJECT_ROOT / "data" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "two_tower_demo.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"[INFO] Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()