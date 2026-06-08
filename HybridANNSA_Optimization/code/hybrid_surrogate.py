"""供模拟退火优化器调用的 ANN 代理模型封装。"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


# 特征顺序必须和训练时完全一致，因为归一化器依赖这个顺序。
FEATURE_COLS = ["L1", "L2", "Y", "Wp"]


class AnnSurrogate(nn.Module):
    """训练时 MLP 结构的最小推理副本。"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_units: int,
        hidden_layers: int,
        activation: str,
        dropout: float,
    ) -> None:
        super().__init__()
        # 网络结构参数从每个模型 checkpoint 中读取。
        activations = {
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "gelu": nn.GELU,
        }
        if activation not in activations:
            raise ValueError(f"Unsupported activation: {activation}")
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HybridSurrogate:
    """读取已训练 ANN，并向 SA 提供统一预测接口。"""

    def __init__(self, models_dir: str | Path, device: str = "auto") -> None:
        self.models_dir = Path(models_dir)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
        # 将模型、输入归一化器、输出归一化器和元数据放在一起管理。
        self.models: dict[str, tuple[AnnSurrogate, object, object, dict]] = {}
        for model_name in ["ANN_t", "ANN_1", "ANN_2", "ANN_3"]:
            model_dir = self.models_dir / model_name
            if model_dir.exists():
                self.models[model_name] = self._load_one(model_dir)
        if not self.models:
            raise FileNotFoundError(f"No models found under {self.models_dir}")
        # 所有模型共享同一频率轴，因此读取任意一个元数据即可。
        first_meta = next(iter(self.models.values()))[3]
        self.freqs = np.asarray(first_meta["freqs_GHz"], dtype=float)

    def _load_one(self, model_dir: Path) -> tuple[AnnSurrogate, object, object, dict]:
        """读取一个 ANN checkpoint 及其预处理归一化器。"""

        checkpoint = torch.load(model_dir / "model.pt", map_location=self.device)
        model = AnnSurrogate(
            input_dim=checkpoint["input_dim"],
            output_dim=checkpoint["output_dim"],
            hidden_units=checkpoint["hidden_units"],
            hidden_layers=checkpoint["hidden_layers"],
            activation=checkpoint["activation"],
            dropout=checkpoint["dropout"],
        ).to(self.device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        x_scaler = joblib.load(model_dir / "x_scaler.joblib")
        y_scaler = joblib.load(model_dir / "y_scaler.joblib")
        metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        return model, x_scaler, y_scaler, metadata

    @staticmethod
    def model_for_wp(wp: float) -> str:
        """把连续 Wp 请求映射到最近的已训练 Wp 分块。"""

        mapping = {18.2: "ANN_1", 20.8: "ANN_2", 23.4: "ANN_3"}
        nearest = min(mapping, key=lambda value: abs(value - wp))
        return mapping[nearest]

    def predict(self, params: dict[str, float], model_name: str = "auto") -> np.ndarray:
        """根据几何参数预测一条 S11 幅度曲线。"""

        if model_name == "auto":
            model_name = self.model_for_wp(float(params["Wp"]))
        model, x_scaler, y_scaler, _ = self.models[model_name]
        x_df = pd.DataFrame([[params[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)
        x_scaled = x_scaler.transform(x_df).astype(np.float32)
        with torch.no_grad():
            y_scaled = model(torch.from_numpy(x_scaled).to(self.device)).cpu().numpy()
        y = y_scaler.inverse_transform(y_scaled)[0]
        # 在代价函数评估前，把预测值限制到物理上合理的正数范围。
        return np.clip(y.astype(float), 1e-6, 2.0)


def s11_mag_to_db(s11_mag: np.ndarray) -> np.ndarray:
    """把 |S11| 幅度转换为 dB，同时避免 log(0)。"""

    return 20.0 * np.log10(np.maximum(s11_mag, 1e-12))
