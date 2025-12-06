import torch

from recsys_two_tower.models import TwoTowerModel


def test_two_tower_forward_shapes():
    user_dim, item_dim, emb_dim = 16, 16, 32
    model = TwoTowerModel(user_dim=user_dim, item_dim=item_dim, embedding_dim=emb_dim)

    batch_size = 4
    user_feats = torch.randn(batch_size, user_dim)
    item_feats = torch.randn(batch_size, item_dim)

    scores = model(user_feats, item_feats)
    assert scores.shape == (batch_size,)