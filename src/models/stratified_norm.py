from __future__ import annotations

import torch
from torch import nn


class StratifiedNorm1d(nn.Module):
    """
    Subject-wise normalization for 2D tensors shaped [N, F].

    Each subject/domain is normalized independently using the samples belonging
    to that subject in the current tensor. This matches the key idea of
    stratified normalization for cross-subject EEG features: reduce subject
    identity information while preserving class-related variation.
    """

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"StratifiedNorm1d expects x with shape [N, F], got {tuple(x.shape)}")
        if x.shape[1] != self.num_features:
            raise ValueError(f"Expected {self.num_features} features, got {x.shape[1]}")
        if subject_ids.ndim != 1 or subject_ids.shape[0] != x.shape[0]:
            raise ValueError("subject_ids must be a 1D tensor with the same length as x")

        subject_ids = subject_ids.to(device=x.device)
        out = torch.empty_like(x)

        unique_subjects = torch.unique(subject_ids)
        for sid in unique_subjects:
            mask = subject_ids == sid
            xs = x[mask]
            if xs.shape[0] <= 1:
                mean = xs.mean(dim=0, keepdim=True)
                out[mask] = xs - mean
            else:
                mean = xs.mean(dim=0, keepdim=True)
                var = xs.var(dim=0, unbiased=False, keepdim=True)
                out[mask] = (xs - mean) / torch.sqrt(var + self.eps)
        return out
