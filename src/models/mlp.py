from __future__ import annotations

import torch
from torch import nn

from .stratified_norm import StratifiedNorm1d


class StratifiedMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.25,
        norm: str = "stratified",
    ):
        super().__init__()
        self.norm = norm.lower()
        if self.norm not in {"stratified", "batch", "none"}:
            raise ValueError("norm must be one of: stratified, batch, none")

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, num_classes)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

        if self.norm == "stratified":
            self.n1 = StratifiedNorm1d(hidden_dim)
            self.n2 = StratifiedNorm1d(hidden_dim)
            self.n3 = StratifiedNorm1d(hidden_dim)
        elif self.norm == "batch":
            self.n1 = nn.BatchNorm1d(hidden_dim, affine=False, track_running_stats=False)
            self.n2 = nn.BatchNorm1d(hidden_dim, affine=False, track_running_stats=False)
            self.n3 = nn.BatchNorm1d(hidden_dim, affine=False, track_running_stats=False)
        else:
            self.n1 = nn.Identity()
            self.n2 = nn.Identity()
            self.n3 = nn.Identity()

    def _apply_norm(self, layer: nn.Module, x: torch.Tensor, subject_idx: torch.Tensor | None) -> torch.Tensor:
        if self.norm == "stratified":
            if subject_idx is None:
                raise ValueError("subject_idx is required when norm='stratified'")
            return layer(x, subject_idx)
        return layer(x)

    def forward(self, x: torch.Tensor, subject_idx: torch.Tensor | None = None) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self._apply_norm(self.n1, x, subject_idx)

        x = self.fc2(x)
        x = self.act(x)
        x = self.drop(x)
        x = self._apply_norm(self.n2, x, subject_idx)

        x = self.fc3(x)
        x = self.act(x)
        x = self._apply_norm(self.n3, x, subject_idx)

        return self.out(x)
