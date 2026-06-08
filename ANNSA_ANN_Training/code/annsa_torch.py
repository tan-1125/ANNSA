"""ANNSA 使用的 PyTorch 模型定义和训练预设。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


class AnnSurrogate(nn.Module):
    """把几何参数映射到 S11 曲线的全连接 ANN。"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_units: int = 15,
        hidden_layers: int = 3,
        activation: str = "sigmoid",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        # 激活函数保持可配置，使同一个类既能复现论文设置，
        # 也能用于改进版训练预设。
        activations = {
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "gelu": nn.GELU,
        }
        if activation not in activations:
            raise ValueError(f"Unsupported activation: {activation}")

        # 构建紧凑 MLP：4 个输入、若干隐藏层，
        # 每个采样频点对应 1 个输出神经元。
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_units))
            layers.append(activations[activation]())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_units
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)
        self._init_weights(activation)

    def _init_weights(self, activation: str) -> None:
        """根据激活函数类型选择合适的权重初始化方式。"""

        for module in self.modules():
            if isinstance(module, nn.Linear):
                if activation in {"relu", "gelu"}:
                    nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                else:
                    nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对一批天线几何参数进行 S11 曲线预测。"""

        return self.net(x)


@dataclass
class TrainConfig:
    """一个训练预设对应的超参数集合。"""

    hidden_units: int
    hidden_layers: int
    activation: str
    dropout: float
    learning_rate: float
    weight_decay: float
    batch_size: int
    epochs: int
    patience: int
    min_delta: float


def preset_config(name: str) -> TrainConfig:
    """返回论文风格预设或效果更强的实用预设。"""

    if name == "paper":
        # 接近参考论文中描述的小规模神经网络。
        return TrainConfig(
            hidden_units=15,
            hidden_layers=3,
            activation="sigmoid",
            dropout=0.0,
            learning_rate=1e-3,
            weight_decay=0.0,
            batch_size=32,
            epochs=3000,
            patience=300,
            min_delta=1e-8,
        )
    if name == "improved":
        # 更宽的 tanh 网络，用于最终 ANN+SA 优化和 HFSS 验证闭环。
        return TrainConfig(
            hidden_units=64,
            hidden_layers=4,
            activation="tanh",
            dropout=0.0,
            learning_rate=1e-3,
            weight_decay=1e-6,
            batch_size=64,
            epochs=2500,
            patience=300,
            min_delta=1e-8,
        )
    raise ValueError("preset must be 'paper' or 'improved'")
