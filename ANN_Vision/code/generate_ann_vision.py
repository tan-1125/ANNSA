"""生成仅 ANN 模型相关的对比图片和评分表。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 包根目录；本脚本会从同级工程文件夹读取数据和已训练模型。
ROOT = Path(__file__).resolve().parents[2]
ANN_CODE = ROOT / "ANNSA_ANN_Training" / "code"
sys.path.insert(0, str(ANN_CODE))

from annsa_data import FEATURE_COLS, add_band_columns, long_to_wide, mark_table_i_grid, read_hfss_csv  # noqa: E402
from annsa_torch import AnnSurrogate  # noqa: E402


DATASET = ROOT / "dataset" / "ANNSA.csv"
ANN_RESULT = ROOT / "ANNSA_ANN_Training" / "result"
OUT_DIR = ROOT / "ANN_Vision" / "result"


def load_model(model_dir: Path, device: torch.device) -> tuple[AnnSurrogate, object, object, dict]:
    """读取一个已训练 ANN，以及对应的归一化器和元数据。"""

    checkpoint = torch.load(model_dir / "model.pt", map_location=device)
    model = AnnSurrogate(
        input_dim=checkpoint["input_dim"],
        output_dim=checkpoint["output_dim"],
        hidden_units=checkpoint["hidden_units"],
        hidden_layers=checkpoint["hidden_layers"],
        activation=checkpoint["activation"],
        dropout=checkpoint["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    x_scaler = joblib.load(model_dir / "x_scaler.joblib")
    y_scaler = joblib.load(model_dir / "y_scaler.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    return model, x_scaler, y_scaler, metadata


def predict_model(model_dir: Path, x_df: pd.DataFrame, device: torch.device) -> np.ndarray:
    """分批预测多个天线结构的 S11 曲线。"""

    model, x_scaler, y_scaler, _ = load_model(model_dir, device)
    x_scaled = x_scaler.transform(x_df).astype(np.float32)
    preds = []
    # 分批推理可以避免数据集较大时 GPU/CPU 内存突然升高。
    batch = 1024
    with torch.no_grad():
        for start in range(0, len(x_scaled), batch):
            xb = torch.from_numpy(x_scaled[start : start + batch]).to(device)
            preds.append(model(xb).cpu().numpy())
    pred_scaled = np.vstack(preds)
    return y_scaler.inverse_transform(pred_scaled)


def predict_blocked(model_root: Path, x_df: pd.DataFrame, device: torch.device) -> np.ndarray:
    """使用按 Wp 分块训练的 ANN_1/2/3 模型进行预测。"""

    out = np.zeros((len(x_df), 41), dtype=np.float32)
    mapping = {18.2: "ANN_1", 20.8: "ANN_2", 23.4: "ANN_3"}
    for wp, model_name in mapping.items():
        mask = np.isclose(x_df["Wp"].to_numpy(dtype=float), wp)
        if mask.any():
            out[mask] = predict_model(model_root / model_name, x_df.loc[mask].reset_index(drop=True), device)
    return out


def metrics_for(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """在所有频点和样本上计算整体质量指标。"""

    yt = y_true.reshape(-1)
    yp = y_pred.reshape(-1)
    mse = mean_squared_error(yt, yp)
    mae = mean_absolute_error(yt, yp)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(yt, yp)
    max_abs = float(np.max(np.abs(yt - yp)))
    score = max(0.0, min(100.0, 100.0 * r2))
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "max_abs_error": max_abs, "score_0_100": score}


def plot_metric_bars(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """绘制 ANN_t 与分块 ANN 的指标柱状图。"""

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, title in zip(axes, ["mse", "mae", "r2"], ["MSE lower is better", "MAE lower is better", "R2 higher is better"]):
        labels = metrics_df["model_set"] + "\n" + metrics_df["mode"]
        ax.bar(labels, metrics_df[metric], color=["#4C78A8", "#F58518", "#54A24B", "#E45756"])
        ax.set_title(title)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def sample_indices(x_df: pd.DataFrame) -> list[int]:
    """选择具有代表性的 Table-I 样本，用于论文风格曲线图。"""

    requested = [
        {"L1": 13.0, "L2": 5.0, "Y": 7.0, "Wp": 18.2},
        {"L1": 9.0, "L2": 2.0, "Y": 7.0, "Wp": 20.8},
        {"L1": 7.0, "L2": 0.5, "Y": 9.0, "Wp": 23.4},
    ]
    indices = []
    for req in requested:
        mask = np.ones(len(x_df), dtype=bool)
        for col, value in req.items():
            mask &= np.isclose(x_df[col].to_numpy(dtype=float), value)
        found = np.flatnonzero(mask)
        if len(found):
            indices.append(int(found[0]))
    return indices


def plot_fig4_like(model_set: str, freqs: np.ndarray, x_df: pd.DataFrame, y_true: np.ndarray, pred_t: np.ndarray, pred_block: np.ndarray, out_path: Path) -> None:
    """生成类似论文 Fig.4 的不分块 ANN 与分块 ANN 对比图。"""

    idxs = sample_indices(x_df)
    colors = ["#1f77b4", "#111111", "#d62728"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, pred, title in [(axes[0], pred_t, "(a) ANN_t without Wp blocks"), (axes[1], pred_block, "(b) ANN_1/2/3 with Wp blocks")]:
        for color, idx in zip(colors, idxs):
            row = x_df.iloc[idx]
            label_base = f"L1={row.L1:g}, L2={row.L2:g}, Y={row.Y:g}, Wp={row.Wp:g}"
            ax.plot(freqs, y_true[idx], color=color, linewidth=1.8, label=f"HFSS {label_base}")
            ax.plot(freqs, pred[idx], color=color, linestyle="--", marker="o", markersize=3, linewidth=1.2, label=f"ANN {label_base}")
        ax.axhline(10 ** (-10 / 20), color="gray", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("|S11| magnitude")
    axes[1].legend(fontsize=7, loc="best")
    fig.suptitle(f"Fig.4-like prediction comparison - {model_set}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig5_like(band_df: pd.DataFrame, out_path: Path) -> None:
    """生成类似论文 Fig.5 的带宽分布散点图。"""

    plt.figure(figsize=(7, 5))
    markers = {18.2: "o", 20.8: "x", 23.4: "^"}
    for wp, group in band_df.groupby("Wp"):
        plt.scatter(group["relative_bandwidth"], group["center_freq_GHz"], s=24, marker=markers.get(float(wp), "o"), label=f"Wp={wp:g} mm", alpha=0.82)
    plt.xlabel("Relative Bandwidth")
    plt.ylabel("Center Frequency (GHz)")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def main() -> None:
    """重新计算 ANN 评分，并保存所有仅 ANN 相关的可视化结果。"""

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 评分只使用训练所对应的 1200 个 Table-I 网格样本。
    long_df = read_hfss_csv(DATASET)
    x_all, y_all, freqs = long_to_wide(long_df, target="mag")
    grid_mask = mark_table_i_grid(x_all)
    x_df = x_all.loc[grid_mask].reset_index(drop=True)
    y_df = y_all.loc[grid_mask].reset_index(drop=True)
    y_true = y_df.to_numpy(dtype=np.float32)

    band_df = add_band_columns(x_df, y_df, freqs, target="mag")
    band_df.to_csv(OUT_DIR / "ANNSA_band_analysis_tableI.csv", index=False, encoding="utf-8-sig")
    plot_fig5_like(band_df, OUT_DIR / "ANNSA_fig5_like_data_blocks.png")

    # 对比论文风格训练参数和最终改进训练参数。
    model_sets = {
        "paper": ANN_RESULT,
        "improved": ANN_RESULT / "improved",
    }
    rows = []
    per_wp_rows = []
    for name, model_root in model_sets.items():
        pred_t = predict_model(model_root / "models" / "ANN_t", x_df, device)
        pred_block = predict_blocked(model_root / "models", x_df, device)
        for mode, pred in [("unblocked_ANN_t", pred_t), ("blocked_ANN_1_2_3", pred_block)]:
            row = {"model_set": name, "mode": mode, **metrics_for(y_true, pred)}
            rows.append(row)
            for wp in [18.2, 20.8, 23.4]:
                # 按 Wp 分别评分，用来判断分块是否在每个子区域都有提升。
                mask = np.isclose(x_df["Wp"].to_numpy(dtype=float), wp)
                per_wp_rows.append({"model_set": name, "mode": mode, "Wp": wp, **metrics_for(y_true[mask], pred[mask])})
        plot_fig4_like(name, freqs, x_df, y_true, pred_t, pred_block, OUT_DIR / f"ANNSA_fig4_like_{name}_blocked_vs_unblocked.png")

    metrics_df = pd.DataFrame(rows)
    per_wp_df = pd.DataFrame(per_wp_rows)
    metrics_df.to_csv(OUT_DIR / "ANNSA_block_vs_unblock_scores.csv", index=False, encoding="utf-8-sig")
    per_wp_df.to_csv(OUT_DIR / "ANNSA_block_vs_unblock_scores_by_Wp.csv", index=False, encoding="utf-8-sig")
    plot_metric_bars(metrics_df, OUT_DIR / "ANNSA_block_vs_unblock_metric_bars.png")
    print(metrics_df.to_string(index=False))
    print(f"Saved ANN vision outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
