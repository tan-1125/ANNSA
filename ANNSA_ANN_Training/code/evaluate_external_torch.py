"""在网格外部样本上评估已训练的分块 ANN。"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from annsa_data import FEATURE_COLS
from annsa_torch import AnnSurrogate


def choose_model_name(wp: float) -> str:
    """把样本分配给最接近其 Wp 的分块 ANN。"""

    candidates = {18.2: "ANN_1", 20.8: "ANN_2", 23.4: "ANN_3"}
    nearest = min(candidates, key=lambda value: abs(value - wp))
    return candidates[nearest]


def load_model(model_dir: Path, device: torch.device) -> tuple[AnnSurrogate, dict]:
    """读取用于外部样本评估的已训练 ANN 和元数据。"""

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
    metadata = pd.read_json(model_dir / "metadata.json", typ="series").to_dict()
    return model, metadata


def parse_args() -> argparse.Namespace:
    """解析结果目录和计算设备参数。"""

    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluate non-grid samples with trained PyTorch sub-ANNs.")
    parser.add_argument("--result-dir", default=str(root / "result"))
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    """对比外部 HFSS 曲线与 ANN 预测，并保存评估图片。"""

    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    result_dir = Path(args.result_dir)
    external_path = result_dir / "processed" / "ANNSA_external_non_grid_mag.csv"
    if not external_path.exists():
        raise FileNotFoundError(f"External file not found: {external_path}")

    external = pd.read_csv(external_path)
    plot_dir = result_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for i, row in external.iterrows():
        # 外部样本不属于 Table-I 训练网格，可用于快速检查
        # 代理模型对邻近设计的泛化能力。
        model_name = choose_model_name(float(row["Wp"]))
        model_dir = result_dir / "models" / model_name
        model, metadata = load_model(model_dir, device)
        x_scaler = joblib.load(model_dir / "x_scaler.joblib")
        y_scaler = joblib.load(model_dir / "y_scaler.joblib")
        freqs = np.asarray(metadata["freqs_GHz"], dtype=float)

        # 目标列是 prepare_data.py 生成的 41 个频点采样值。
        y_cols = [c for c in external.columns if c.startswith("s11_")]
        x_df = pd.DataFrame([[row[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)
        y_true = row[y_cols].to_numpy(dtype=float)
        x_scaled = torch.from_numpy(x_scaler.transform(x_df).astype(np.float32)).to(device)
        with torch.no_grad():
            y_pred = y_scaler.inverse_transform(model(x_scaled).cpu().numpy())[0]

        # ANN 的训练目标是 |S11| 幅度，因此这里的误差指标也以幅度为单位。
        mse = float(np.mean((y_true - y_pred) ** 2))
        mae = float(np.mean(np.abs(y_true - y_pred)))
        rows.append(
            {
                "sample_index": int(i),
                "model": model_name,
                "L1": float(row["L1"]),
                "L2": float(row["L2"]),
                "Y": float(row["Y"]),
                "Wp": float(row["Wp"]),
                "mse": mse,
                "mae": mae,
            }
        )

        plt.figure(figsize=(7, 4.5))
        plt.plot(freqs, y_true, linewidth=1.8, label="HFSS external")
        plt.plot(freqs, y_pred, "--", linewidth=1.8, label=f"{model_name} prediction")
        plt.axhline(10 ** (-10 / 20), color="red", linestyle=":", linewidth=1.0, label="-10 dB")
        plt.xlabel("Frequency (GHz)")
        plt.ylabel("|S11| magnitude")
        plt.title(f"External sample {i}: L1={row['L1']:g}, L2={row['L2']:g}, Y={row['Y']:g}, Wp={row['Wp']:g}")
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_dir / f"external_sample_{i}_{model_name}.png", dpi=180)
        plt.close()

    metrics = pd.DataFrame(rows)
    metrics.to_csv(result_dir / "ANNSA_external_metrics.csv", index=False, encoding="utf-8-sig")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
