"""Lightweight stage 3 models for 6D rotation estimation."""

from __future__ import annotations

import torch
from torch import nn


def select_condition_output(
    pred_with: torch.Tensor,
    pred_without: torch.Tensor,
    cane_label: torch.Tensor | None,
) -> torch.Tensor:
    if cane_label is None:
        raise ValueError("condition-aware model requires cane_label.")
    mask = cane_label.to(device=pred_with.device).view(-1, 1) == 0
    return torch.where(mask, pred_with, pred_without)


class TemporalAttentionPooling(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(input_dim, input_dim), nn.Tanh(), nn.Linear(input_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(x), dim=1)
        return torch.sum(weights * x, dim=1)


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(out_channels),
            nn.Dropout(dropout),
        )
        self.residual = nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, 1)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.net(x) + self.residual(x))


class Stage3TCNBiGRURot6D(nn.Module):
    def __init__(
        self,
        input_dim: int = 24,
        output_dim: int = 36,
        tcn_channels: int = 64,
        tcn_kernel_size: int = 5,
        tcn_dilations: list[int] | tuple[int, ...] = (1, 2, 4),
        gru_hidden_size: int = 64,
        gru_num_layers: int = 1,
        dropout: float = 0.1,
        readout: str = "center",
        condition_aware: bool = False,
    ) -> None:
        super().__init__()
        self.condition_aware = condition_aware
        blocks = []
        in_channels = input_dim
        for dilation in tcn_dilations:
            blocks.append(
                TemporalBlock(
                    in_channels=in_channels,
                    out_channels=tcn_channels,
                    kernel_size=tcn_kernel_size,
                    dilation=int(dilation),
                    dropout=dropout,
                )
            )
            in_channels = tcn_channels
        self.tcn = nn.Sequential(*blocks)
        self.bigru = nn.GRU(
            input_size=tcn_channels,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(gru_hidden_size * 2, gru_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden_size, output_dim),
        )
        if condition_aware:
            self.with_cane_head = nn.Sequential(
                nn.Linear(gru_hidden_size * 2, gru_hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(gru_hidden_size, output_dim),
            )
            self.without_cane_head = nn.Sequential(
                nn.Linear(gru_hidden_size * 2, gru_hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(gru_hidden_size, output_dim),
            )
        self.readout = readout
        self.attention = TemporalAttentionPooling(gru_hidden_size * 2) if readout == "attention" else None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.tcn(x)
        x = x.transpose(1, 2)
        output, _ = self.bigru(x)
        if self.attention is not None:
            pooled = self.attention(output)
        else:
            pooled = output[:, -1, :] if self.readout == "last" else output[:, output.shape[1] // 2, :]
        return pooled

    def forward(
        self,
        x: torch.Tensor,
        cane_label: torch.Tensor | None = None,
        return_all: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = self.encode(x)
        if not self.condition_aware:
            return self.head(pooled)
        pred_with = self.with_cane_head(pooled)
        pred_without = self.without_cane_head(pooled)
        pred = select_condition_output(pred_with, pred_without, cane_label)
        if return_all:
            return pred, pred_with, pred_without
        return pred


class Stage3MLPRot6D(nn.Module):
    def __init__(
        self,
        window_size: int = 60,
        input_dim: int = 24,
        output_dim: int = 36,
        hidden_dims: list[int] | tuple[int, ...] = (256, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = window_size * input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, int(hidden)))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = int(hidden)
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(start_dim=1))


def build_model(config: dict, model_type: str | None = None) -> nn.Module:
    model_cfg = config.get("model", {})
    window_cfg = config.get("window", {})
    selected = model_type or str(model_cfg.get("model_type", "tcn_bigru"))
    if selected == "mlp":
        return Stage3MLPRot6D(
            window_size=int(window_cfg.get("window_size", 60)),
            input_dim=int(model_cfg.get("input_dim", 24)),
            output_dim=int(model_cfg.get("output_dim", 36)),
            hidden_dims=list(model_cfg.get("mlp_hidden_dims", [256, 128])),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    if selected in {"tcn_bigru", "tcn_bigru_attention_rot6d"}:
        return Stage3TCNBiGRURot6D(
            input_dim=int(model_cfg.get("input_dim", 24)),
            output_dim=int(model_cfg.get("output_dim", 36)),
            tcn_channels=int(model_cfg.get("tcn_channels", 64)),
            tcn_kernel_size=int(model_cfg.get("tcn_kernel_size", 5)),
            tcn_dilations=list(model_cfg.get("tcn_dilations", [1, 2, 4])),
            gru_hidden_size=int(model_cfg.get("gru_hidden_size", 64)),
            gru_num_layers=int(model_cfg.get("gru_num_layers", 1)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            readout=str(model_cfg.get("readout", "center")),
            condition_aware=bool(model_cfg.get("condition_aware", False)),
        )
    raise ValueError("model_type must be 'tcn_bigru', 'tcn_bigru_attention_rot6d', or 'mlp', got: " + selected)


def checkpoint_name(model_type: str) -> str:
    if model_type == "mlp":
        return "stage3_mlp_rot6d_model.pt"
    return "stage3_tcn_bigru_rot6d_model.pt"
