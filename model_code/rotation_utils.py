"""Rotation utilities for 6D rotation representation."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rot6d_to_matrix(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert 6D rotation representation to matrices with Gram-Schmidt."""

    if x.shape[-1] != 6:
        raise ValueError(f"rot6d_to_matrix expects last dimension 6, got {tuple(x.shape)}")
    a1 = x[..., 0:3]
    a2 = x[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=eps)
    dot = torch.sum(b1 * a2, dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1, eps=eps)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def geodesic_angular_error(
    pred_R: torch.Tensor,
    gt_R: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return SO(3) angular distance in radians for each rotation matrix pair."""

    rel = pred_R.transpose(-1, -2) @ gt_R
    trace = rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cos_theta = (trace - 1.0) * 0.5
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0 - eps)
    return torch.acos(cos_theta)


def geodesic_loss(pred_6d: torch.Tensor, gt_6d: torch.Tensor) -> torch.Tensor:
    """Mean geodesic loss from 6D rotation tensors shaped [B, J, 6]."""

    pred_R = rot6d_to_matrix(pred_6d)
    gt_R = rot6d_to_matrix(gt_6d)
    return geodesic_angular_error(pred_R, gt_R).mean()
