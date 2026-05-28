"""Multi-output neural network model for predicting weekly population patterns."""

import torch
import torch.nn as nn
from typing import List


class MultiOutputPopulationModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 168,
        hidden_dims: List[int] = [512, 256, 128],
        dropout_rate: float = 0.2
    ):
        super(MultiOutputPopulationModel, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def get_model_summary(self) -> str:
        total_params = sum(p.numel() for p in self.parameters())
        return f"MultiOutputPopulationModel: in={self.input_dim}, out={self.output_dim}, hidden={self.hidden_dims}, params={total_params:,}"


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, metric: float) -> bool:
        if self.best_score is None:
            self.best_score = metric
            return False

        if self.mode == 'min':
            improved = metric < (self.best_score - self.min_delta)
        else:
            improved = metric > (self.best_score + self.min_delta)

        if improved:
            self.best_score = metric
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False


def create_model(input_dim: int, config: dict = None) -> nn.Module:
    if config is None:
        config = {}

    return MultiOutputPopulationModel(
        input_dim=input_dim,
        output_dim=config.get('output_dim', 168),
        hidden_dims=config.get('hidden_dims', [512, 256, 128]),
        dropout_rate=config.get('dropout_rate', 0.2),
    )
