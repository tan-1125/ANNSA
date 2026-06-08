"""对比 ANN 代理模型预测曲线与 HFSS 验证曲线。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn


# 包根目录；默认路径指向最终改进 ANN 模型和 HFSS 导出结果。
ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = ROOT / "ANNSA_ANN_Training" / "result" / "improved" / "models"
HFSS_RESULT = ROOT / "HybridANNSA_HFSS_Validation" / "result"
CASES_CSV = ROOT / "HybridANNSA_HFSS_Validation" / "code" / "hfss_cases.csv"
OUT_DIR = ROOT / "ANN_Vision" / "HFSS_Validation" / "result"


FEATURE_COLS = ["L1", "L2", "Y", "Wp"]


class AnnSurrogate(nn.Module):
    """仅用于推理的已训练 MLP 网络结构副本。"""

    def __init__(self, input_dim: int, output_dim: int, hidden_units: int, hidden_layers: int, activation: str, dropout: float) -> None:
        super().__init__()
        activations = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU, "gelu": nn.GELU}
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


def choose_model_name(wp: float) -> str:
    """根据候选 Wp 选择最近的 Wp 分块 ANN。"""

    mapping = {18.2: "ANN_1", 20.8: "ANN_2", 23.4: "ANN_3"}
    nearest = min(mapping, key=lambda value: abs(value - wp))
    return mapping[nearest]


def load_model(model_name: str, device: torch.device):
    """读取一个改进版 ANN 模型及其归一化器。"""

    model_dir = MODEL_ROOT / model_name
    ckpt = torch.load(model_dir / "model.pt", map_location=device)
    model = AnnSurrogate(
        input_dim=ckpt["input_dim"],
        output_dim=ckpt["output_dim"],
        hidden_units=ckpt["hidden_units"],
        hidden_layers=ckpt["hidden_layers"],
        activation=ckpt["activation"],
        dropout=ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    x_scaler = joblib.load(model_dir / "x_scaler.joblib")
    y_scaler = joblib.load(model_dir / "y_scaler.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    return model, x_scaler, y_scaler, np.asarray(metadata["freqs_GHz"], dtype=float)


def predict_ann(row: pd.Series, device: torch.device) -> pd.DataFrame:
    """为一个 HFSS 验证案例预测 ANN S11 曲线。"""

    model_name = choose_model_name(float(row["Wp"]))
    model, x_scaler, y_scaler, freqs = load_model(model_name, device)
    x = pd.DataFrame([[row["L1"], row["L2"], row["dY"], row["Wp"]]], columns=FEATURE_COLS)
    x_scaled = torch.from_numpy(x_scaler.transform(x).astype(np.float32)).to(device)
    with torch.no_grad():
        pred = y_scaler.inverse_transform(model(x_scaled).cpu().numpy())[0]
    pred = np.clip(pred, 1e-8, 2.0)
    return pd.DataFrame({"Freq_GHz": freqs, "ANN_S11_mag": pred, "ANN_S11_dB": 20 * np.log10(pred), "ann_model": model_name})


def band_from_db(freqs: np.ndarray, s11_db: np.ndarray, target_f0: float, prefix: str) -> dict:
    """从 dB 形式的 S11 曲线中提取 -10 dB 频带指标。"""

    ok = s11_db <= -10.0
    # 一条曲线可能有多个有效频带；选择中心最接近目标频率的那一段。
    runs = []
    start = None
    for idx, flag in enumerate(ok):
        if flag and start is None:
            start = idx
        is_last = idx == len(ok) - 1
        if start is not None and ((not flag) or is_last):
            end = idx if flag and is_last else idx - 1
            runs.append((start, end))
            start = None
    min_idx = int(np.argmin(s11_db))
    if not runs:
        return {
            f"{prefix}_f1_GHz": np.nan,
            f"{prefix}_f2_GHz": np.nan,
            f"{prefix}_center_GHz": np.nan,
            f"{prefix}_relative_bandwidth": 0.0,
            f"{prefix}_min_s11_dB": float(s11_db[min_idx]),
            f"{prefix}_min_s11_freq_GHz": float(freqs[min_idx]),
        }
    best = min(runs, key=lambda r: (abs((freqs[r[0]] + freqs[r[1]]) / 2 - target_f0), -(freqs[r[1]] - freqs[r[0]])))
    f1, f2 = float(freqs[best[0]]), float(freqs[best[1]])
    center = (f1 + f2) / 2
    return {
        f"{prefix}_f1_GHz": f1,
        f"{prefix}_f2_GHz": f2,
        f"{prefix}_center_GHz": center,
        f"{prefix}_relative_bandwidth": (f2 - f1) / center if center else 0.0,
        f"{prefix}_min_s11_dB": float(s11_db[min_idx]),
        f"{prefix}_min_s11_freq_GHz": float(freqs[min_idx]),
    }


def plot_case(case_id: str, target: float, merged: pd.DataFrame, out_path: Path) -> None:
    """在同一个 dB 坐标轴上绘制 ANN 与 HFSS 的 S11 曲线。"""

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.plot(merged["Freq_GHz"], merged["HFSS_S11_dB"], linewidth=2.0, marker="o", markersize=4, label="HFSS full-wave")
    ax.plot(merged["Freq_GHz"], merged["ANN_S11_dB"], "--", linewidth=2.0, marker="s", markersize=3.5, label="ANN surrogate")
    ax.axhline(-10, color="red", linestyle=":", linewidth=1.2, label="-10 dB")
    ax.axvline(target, color="gray", linestyle="--", linewidth=1.0, label=f"target {target:g} GHz")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S11 (dB)")
    ax.set_title(case_id)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_summary_bars(summary: pd.DataFrame, out_path: Path) -> None:
    """汇总 ANN 与 HFSS 的带宽、中心频率和曲线误差。"""

    labels = summary["case_id"].str.replace("sa_discrete_", "", regex=False).str.replace("_", "\n")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    x = np.arange(len(summary))
    width = 0.36
    axes[0].bar(x - width / 2, summary["ann_relative_bandwidth"] * 100, width, label="ANN")
    axes[0].bar(x + width / 2, summary["hfss_relative_bandwidth"] * 100, width, label="HFSS")
    axes[0].set_ylabel("Relative bandwidth (%)")
    axes[0].set_title("Bandwidth")
    axes[1].bar(x - width / 2, summary["ann_center_GHz"], width, label="ANN")
    axes[1].bar(x + width / 2, summary["hfss_center_GHz"], width, label="HFSS")
    axes[1].plot(x, summary["target_f0_GHz"], "k_", markersize=16, label="target")
    axes[1].set_ylabel("Center frequency (GHz)")
    axes[1].set_title("Center frequency")
    axes[2].bar(x, summary["curve_mae_dB"], color="#4C78A8")
    axes[2].set_ylabel("MAE between curves (dB)")
    axes[2].set_title("Curve error")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    """生成合并曲线 CSV、单案例图和汇总误差指标。"""

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "case_plots").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "merged_curves").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = pd.read_csv(CASES_CSV)

    rows = []
    for _, row in cases.iterrows():
        case_id = row["case_id"]
        hfss_csv = HFSS_RESULT / "s11_exports" / f"{case_id}_hfss_s11.csv"
        hfss = pd.read_csv(hfss_csv)
        ann = predict_ann(row, device)
        # 按相同频点合并，确保逐点 dB 误差有明确物理含义。
        merged = hfss.merge(ann, on="Freq_GHz", how="inner")
        merged["S11_error_dB"] = merged["ANN_S11_dB"] - merged["HFSS_S11_dB"]
        merged.to_csv(OUT_DIR / "merged_curves" / f"{case_id}_ann_vs_hfss.csv", index=False, encoding="utf-8-sig")
        plot_case(case_id, float(row["target_f0_GHz"]), merged, OUT_DIR / "case_plots" / f"{case_id}_ann_vs_hfss.png")

        # 在生成汇总表前，对 ANN 与 HFSS 曲线计算同一套频带指标。
        ann_band = band_from_db(merged["Freq_GHz"].to_numpy(float), merged["ANN_S11_dB"].to_numpy(float), float(row["target_f0_GHz"]), "ann")
        hfss_band = band_from_db(merged["Freq_GHz"].to_numpy(float), merged["HFSS_S11_dB"].to_numpy(float), float(row["target_f0_GHz"]), "hfss")
        rows.append(
            {
                "case_id": case_id,
                "target_f0_GHz": float(row["target_f0_GHz"]),
                "L1": float(row["L1"]),
                "L2": float(row["L2"]),
                "dY": float(row["dY"]),
                "Wp": float(row["Wp"]),
                "ann_model": merged["ann_model"].iloc[0],
                "curve_mae_dB": float(np.mean(np.abs(merged["S11_error_dB"]))),
                "curve_rmse_dB": float(np.sqrt(np.mean(merged["S11_error_dB"] ** 2))),
                **ann_band,
                **hfss_band,
            }
        )

    summary = pd.DataFrame(rows)
    summary["center_error_GHz"] = summary["ann_center_GHz"] - summary["hfss_center_GHz"]
    summary["rbw_error_pct_points"] = 100 * (summary["ann_relative_bandwidth"] - summary["hfss_relative_bandwidth"])
    summary.to_csv(OUT_DIR / "ANN_vs_HFSS_validation_summary.csv", index=False, encoding="utf-8-sig")
    plot_summary_bars(summary, OUT_DIR / "ANN_vs_HFSS_summary_bars.png")
    print(summary.to_string(index=False))
    print(f"Saved HFSS validation vision to: {OUT_DIR}")


if __name__ == "__main__":
    main()
