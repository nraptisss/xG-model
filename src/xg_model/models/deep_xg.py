"""PyTorch-based deep xG model for freeze-frame data."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


if nn is not None:

    class FreezeFrameEncoder(nn.Module):
        """Encode a variable-length set of player positions as a fixed-size vector."""

        def __init__(self, hidden_dim: int = 32):
            super().__init__()
            self.embed = nn.Sequential(
                nn.Linear(3, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        def forward(self, player_positions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            emb = self.embed(player_positions)
            emb = emb * mask.unsqueeze(-1)
            return emb.sum(dim=1)


    class DeepXG(nn.Module):
        """Combine tabular shot features with a freeze-frame encoder."""

        def __init__(self, tabular_dim: int, freeze_dim: int = 32):
            super().__init__()
            self.freeze_encoder = FreezeFrameEncoder(freeze_dim)
            self.head = nn.Sequential(
                nn.Linear(tabular_dim + freeze_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        def forward(self, tabular: torch.Tensor, positions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            ff_emb = self.freeze_encoder(positions, mask)
            x = torch.cat([tabular, ff_emb], dim=-1)
            return self.head(x).squeeze(-1)

        def predict_proba(self, tabular: Any, positions: Any, mask: Any) -> np.ndarray:
            probabilities = predict_deep_xg(self, tabular, positions, mask)
            return np.column_stack([1.0 - probabilities, probabilities])

else:

    class FreezeFrameEncoder:  # pragma: no cover
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _raise_torch_import()


    class DeepXG:  # pragma: no cover
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _raise_torch_import()


def freeze_frame_to_tensor(freeze_frames: list[list[dict[str, Any]] | None], max_players: int = 22):
    """Convert raw freeze-frame payloads into padded tensors."""
    if torch is None:
        _raise_torch_import()

    batch_size = len(freeze_frames)
    positions = torch.zeros((batch_size, max_players, 3), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_players), dtype=torch.float32)

    for batch_index, players in enumerate(freeze_frames):
        for player_index, player in enumerate((players or [])[:max_players]):
            location = player.get("location") if isinstance(player, dict) else None
            if not isinstance(location, (list, tuple)) or len(location) < 2:
                continue
            positions[batch_index, player_index, 0] = float(location[0])
            positions[batch_index, player_index, 1] = float(location[1])
            positions[batch_index, player_index, 2] = 1.0 if player.get("teammate") else 0.0
            mask[batch_index, player_index] = 1.0

    return positions, mask


def predict_deep_xg(model: Any, tabular: Any, positions: Any, mask: Any) -> np.ndarray:
    """Run a trained DeepXG model in inference mode and return probabilities."""
    if torch is None:
        _raise_torch_import()

    model.eval()
    with torch.no_grad():
        tabular_tensor = _as_tensor(tabular)
        positions_tensor = _as_tensor(positions)
        mask_tensor = _as_tensor(mask)
        preds = model(tabular_tensor, positions_tensor, mask_tensor)
    return preds.detach().cpu().numpy().reshape(-1)


def _as_tensor(value: Any):
    if torch is None:
        _raise_torch_import()
    if isinstance(value, torch.Tensor):
        return value.float()
    return torch.as_tensor(value, dtype=torch.float32)


def _raise_torch_import() -> None:
    raise ImportError("torch is required for the deep freeze-frame model.")
