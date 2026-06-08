"""使用已训练的 ANNSA PyTorch 代理模型预测一条 S11 曲线。"""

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
    """选择与输入 Wp 最接近的分块子网络。"""

    candidates = {18.2: "ANN_1", 20.8: "ANN_2", 23.4: "ANN_3"}
    nearest = min(candidates, key=lambda value: abs(value - wp))
    return candidates[nearest]


def load_model(model_dir: Path, device: torch.device) -> tuple[AnnSurrogate, dict]:
    """从模型目录中读取已保存的 ANN 模型和元数据。"""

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
    """读取单次预测所需的几何参数和输出选项。"""

    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Predict an S11 curve with a trained PyTorch ANN.")
    parser.add_argument("--result-dir", default=str(root / "result"))
    parser.add_argument("--model", default="auto", help="ANN_t, ANN_1, ANN_2, ANN_3, or auto")
    parser.add_argument("--l1", type=float, required=True)
    parser.add_argument("--l2", type=float, required=True)
    parser.add_argument("--y", type=float, required=True)
    parser.add_argument("--wp", type=float, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main() -> None:
    """缩放输入几何参数，运行 ANN，并保存 CSV 和图片结果。"""

    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    result_dir = Path(args.result_dir)
    model_name = choose_model_name(args.wp) if args.model == "auto" else args.model
    model_dir = result_dir / "models" / model_name

    # 推理阶段必须复用训练阶段保存的同一组归一化器。
    model, metadata = load_model(model_dir, device)
    x_scaler = joblib.load(model_dir / "x_scaler.joblib")
    y_scaler = joblib.load(model_dir / "y_scaler.joblib")
    freqs = np.asarray(metadata["freqs_GHz"], dtype=float)

    x_df = pd.DataFrame([[args.l1, args.l2, args.y, args.wp]], columns=FEATURE_COLS)
    x_scaled = torch.from_numpy(x_scaler.transform(x_df).astype(np.float32)).to(device)
    # no_grad 可降低推理开销，并避免保存自动求导计算图。
    with torch.no_grad():
        y_scaled = model(x_scaled).cpu().numpy()
    pred = y_scaler.inverse_transform(y_scaled)[0]

    # 同时保存幅度和 dB 两种形式，方便后续工具按需要读取。
    out_csv = Path(args.out) if args.out else result_dir / "predictions" / f"{model_name}_single_curve.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "Freq_GHz": freqs,
            "S11_pred_mag": pred,
            "S11_pred_dB": 20 * np.log10(np.maximum(pred, 1e-12)),
        }
    ).to_csv(out_csv, index=False, encoding="utf-8-sig")

    plot_path = out_csv.with_suffix(".png")
    plt.figure(figsize=(7, 4.5))
    plt.plot(freqs, pred, marker="o", linewidth=1.6)
    plt.axhline(10 ** (-10 / 20), color="red", linestyle="--", linewidth=1.0, label="-10 dB")
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("|S11| magnitude")
    plt.title(f"{model_name}: L1={args.l1:g}, L2={args.l2:g}, Y={args.y:g}, Wp={args.wp:g}")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=180)
    plt.close()

    print(f"Used model: {model_name}")
    print(f"Saved CSV: {out_csv}")
    print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
