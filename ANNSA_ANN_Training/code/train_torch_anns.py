"""训练 ANNSA 的论文风格和改进版 ANN 代理模型。

脚本会训练一个全局模型 ANN_t，以及三个按 Wp 分块的模型
ANN_1、ANN_2、ANN_3，并保存模型权重、归一化器、指标和图片。
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from annsa_data import FEATURE_COLS, add_band_columns, long_to_wide, mark_table_i_grid, read_hfss_csv, write_json
from annsa_torch import AnnSurrogate, preset_config


def set_seed(seed: int) -> None:
    """固定随机种子，使多次运行结果更容易对比。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(name: str) -> torch.device:
    """把 auto、cpu 或 cuda 转换为 PyTorch 设备对象。"""

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def plot_loss(history: pd.DataFrame, out_path: Path) -> None:
    """保存单个 ANN 的训练/测试损失曲线。"""

    plt.figure(figsize=(7, 4.5))
    plt.plot(history["epoch"], history["train_mse_scaled"], label="train")
    plt.plot(history["epoch"], history["test_mse_scaled"], label="test")
    plt.xlabel("Epoch")
    plt.ylabel("MSE on scaled target")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_prediction_examples(
    model_name: str,
    freqs: np.ndarray,
    x_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
    max_examples: int = 4,
) -> None:
    """绘制若干 HFSS 曲线与 ANN 预测曲线的对比。"""

    n = min(max_examples, len(x_test))
    if n == 0:
        return
    indices = np.linspace(0, len(x_test) - 1, n, dtype=int)
    plt.figure(figsize=(8, 5))
    for idx in indices:
        row = x_test.iloc[idx]
        label = f"L1={row.L1:g}, L2={row.L2:g}, Y={row.Y:g}, Wp={row.Wp:g}"
        plt.plot(freqs, y_true[idx], linewidth=1.6, label=f"HFSS {label}")
        plt.plot(freqs, y_pred[idx], "--", linewidth=1.4, label=f"ANN {label}")
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("|S11| magnitude")
    plt.title(model_name)
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_fig5_like(band_df: pd.DataFrame, out_path: Path) -> None:
    """生成论文风格的“相对带宽-中心频率”散点图。"""

    plt.figure(figsize=(7, 5))
    markers = {18.2: "o", 20.8: "x", 23.4: "^"}
    for wp, group in band_df.groupby("Wp"):
        plt.scatter(
            group["relative_bandwidth"],
            group["center_freq_GHz"],
            s=22,
            marker=markers.get(float(wp), "o"),
            alpha=0.8,
            label=f"Wp={wp:g} mm",
        )
    plt.xlabel("Relative Bandwidth")
    plt.ylabel("Center Frequency (GHz)")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def evaluate_scaled(model: torch.nn.Module, x_tensor: torch.Tensor, y_tensor: torch.Tensor, device: torch.device) -> float:
    """在归一化后的目标空间计算 MSE，用于早停判断。"""

    model.eval()
    with torch.no_grad():
        pred = model(x_tensor.to(device))
        loss = torch.mean((pred - y_tensor.to(device)) ** 2)
    return float(loss.detach().cpu().item())


def train_one_model(
    model_name: str,
    x_df: pd.DataFrame,
    y_df: pd.DataFrame,
    freqs: np.ndarray,
    args: argparse.Namespace,
    result_dir: Path,
    device: torch.device,
) -> dict:
    """针对指定样本子集训练并导出一个 ANN 模型。"""

    cfg = preset_config(args.preset)
    # 命令行覆盖参数便于快速实验，而不必修改预设本身。
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.hidden_units is not None:
        cfg.hidden_units = args.hidden_units
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate

    # 按天线结构行划分训练/测试集，保证每个测试样本都是完整 S11 曲线。
    x_train, x_test, y_train, y_test = train_test_split(
        x_df,
        y_df,
        test_size=args.test_size,
        shuffle=True,
        random_state=args.seed,
    )

    # 几何参数和曲线幅度处在不同数值尺度上，标准化能明显稳定训练。
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x_train_s = x_scaler.fit_transform(x_train).astype(np.float32)
    x_test_s = x_scaler.transform(x_test).astype(np.float32)
    y_train_s = y_scaler.fit_transform(y_train).astype(np.float32)
    y_test_s = y_scaler.transform(y_test).astype(np.float32)

    # DataLoader 只用于训练集；测试集作为一个整体张量评估。
    train_ds = TensorDataset(torch.from_numpy(x_train_s), torch.from_numpy(y_train_s))
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    x_test_t = torch.from_numpy(x_test_s)
    y_test_t = torch.from_numpy(y_test_s)

    model = AnnSurrogate(
        input_dim=x_train_s.shape[1],
        output_dim=y_train_s.shape[1],
        hidden_units=cfg.hidden_units,
        hidden_layers=cfg.hidden_layers,
        activation=cfg.activation,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.MSELoss()

    model_dir = result_dir / "models" / model_name
    plot_dir = result_dir / "plots"
    log_dir = result_dir / "logs"
    pred_dir = result_dir / "predictions"
    for directory in [model_dir, plot_dir, log_dir, pred_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    # 保存验证集表现最好的权重，而不是只使用最后一个 epoch。
    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    wait = 0
    history_rows = []
    start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu().item()) * len(xb)
            seen += len(xb)

        train_loss = total_loss / max(seen, 1)
        test_loss = evaluate_scaled(model, x_test_t, y_test_t, device)
        history_rows.append({"epoch": epoch, "train_mse_scaled": train_loss, "test_mse_scaled": test_loss})

        # 早停依据是归一化目标空间中的测试 MSE。
        if test_loss < best_loss - cfg.min_delta:
            best_loss = test_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if args.verbose and (epoch == 1 or epoch % args.log_every == 0):
            print(f"{model_name:>5s} epoch {epoch:4d} train={train_loss:.6f} test={test_loss:.6f}")

        if wait >= cfg.patience:
            break

    train_seconds = time.time() - start
    if best_state is not None:
        model.load_state_dict(best_state)

    # 将预测值还原到物理目标单位，再计算最终指标和绘图。
    model.eval()
    with torch.no_grad():
        pred_scaled = model(x_test_t.to(device)).cpu().numpy()
    y_pred = y_scaler.inverse_transform(pred_scaled)
    y_true = y_test.to_numpy(dtype=np.float32)

    mse = mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1))
    mae = mean_absolute_error(y_true.reshape(-1), y_pred.reshape(-1))
    r2 = r2_score(y_true.reshape(-1), y_pred.reshape(-1))

    history = pd.DataFrame(history_rows)
    history.to_csv(log_dir / f"{model_name}_history.csv", index=False, encoding="utf-8-sig")
    plot_loss(history, plot_dir / f"{model_name}_loss.png")
    plot_prediction_examples(model_name, freqs, x_test.reset_index(drop=True), y_true, y_pred, plot_dir / f"{model_name}_prediction_examples.png")

    # 保存足够的结构信息，确保预测阶段可以重建同样的模型。
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": int(x_train_s.shape[1]),
            "output_dim": int(y_train_s.shape[1]),
            "hidden_units": int(cfg.hidden_units),
            "hidden_layers": int(cfg.hidden_layers),
            "activation": cfg.activation,
            "dropout": float(cfg.dropout),
        },
        model_dir / "model.pt",
    )
    # 归一化器属于模型产物的一部分，推理时必须严格复用。
    joblib.dump(x_scaler, model_dir / "x_scaler.joblib")
    joblib.dump(y_scaler, model_dir / "y_scaler.joblib")

    metadata = {
        "model_name": model_name,
        "preset": args.preset,
        "feature_cols": FEATURE_COLS,
        "freqs_GHz": [float(f) for f in freqs],
        "target": args.target,
        "device": str(device),
        "hidden_units": int(cfg.hidden_units),
        "hidden_layers": int(cfg.hidden_layers),
        "activation": cfg.activation,
        "dropout": float(cfg.dropout),
        "learning_rate": float(cfg.learning_rate),
        "weight_decay": float(cfg.weight_decay),
        "batch_size": int(cfg.batch_size),
        "epochs_ran": int(len(history_rows)),
        "best_epoch": int(best_epoch),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "test_mse": float(mse),
        "test_mae": float(mae),
        "test_r2": float(r2),
        "train_seconds": float(train_seconds),
    }
    write_json(model_dir / "metadata.json", metadata)

    # 保存完整测试集预测，便于后续逐条曲线审查。
    pd.concat(
        [
            x_test.reset_index(drop=True),
            pd.DataFrame(y_true, columns=[f"true_{c}" for c in y_df.columns]),
            pd.DataFrame(y_pred, columns=[f"pred_{c}" for c in y_df.columns]),
        ],
        axis=1,
    ).to_csv(pred_dir / f"{model_name}_test_predictions.csv", index=False, encoding="utf-8-sig")

    return {
        "model": model_name,
        "samples_total": int(len(x_df)),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "epochs_ran": int(len(history_rows)),
        "best_epoch": int(best_epoch),
        "train_seconds": round(train_seconds, 3),
        "test_mse": float(mse),
        "test_mae": float(mae),
        "test_r2": float(r2),
    }


def parse_args() -> argparse.Namespace:
    """解析训练选项和包内默认路径。"""

    root = Path(__file__).resolve().parent.parent
    package_dataset = root.parent / "dataset" / "ANNSA.csv"
    parser = argparse.ArgumentParser(description="Train PyTorch ANN surrogate models for ANN-SA antenna optimization.")
    parser.add_argument("--dataset", default=str(package_dataset))
    parser.add_argument("--result-dir", default=str(root / "result"))
    parser.add_argument("--target", choices=["mag", "db"], default="mag")
    parser.add_argument("--preset", choices=["paper", "improved"], default="paper")
    parser.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    parser.add_argument("--epochs", type=int, default=None, help="Override preset epochs")
    parser.add_argument("--hidden-units", type=int, default=None, help="Override preset hidden units")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override preset learning rate")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    """准备数据、训练 ANN_t 和 Wp 分块 ANN，并汇总指标。"""

    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    result_dir = Path(args.result_dir)
    for sub in ["processed", "models", "plots", "logs", "predictions"]:
        (result_dir / sub).mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"Reading dataset: {args.dataset}")

    # 这里重复执行数据准备，使训练脚本只依赖原始数据集也能独立运行。
    long_df = read_hfss_csv(args.dataset)
    x_all, y_all, freqs = long_to_wide(long_df, target=args.target)
    grid_mask = mark_table_i_grid(x_all)
    x_grid = x_all.loc[grid_mask].reset_index(drop=True)
    y_grid = y_all.loc[grid_mask].reset_index(drop=True)
    x_external = x_all.loc[~grid_mask].reset_index(drop=True)
    y_external = y_all.loc[~grid_mask].reset_index(drop=True)

    pd.concat([x_all, y_all], axis=1).to_csv(result_dir / "processed" / f"ANNSA_wide_all_{args.target}.csv", index=False, encoding="utf-8-sig")
    pd.concat([x_grid, y_grid], axis=1).to_csv(result_dir / "processed" / f"ANNSA_wide_tableI_1200_{args.target}.csv", index=False, encoding="utf-8-sig")
    if len(x_external):
        pd.concat([x_external, y_external], axis=1).to_csv(result_dir / "processed" / f"ANNSA_external_non_grid_{args.target}.csv", index=False, encoding="utf-8-sig")

    band_df = add_band_columns(x_grid, y_grid, freqs, target=args.target)
    band_df.to_csv(result_dir / "processed" / "ANNSA_band_analysis_tableI.csv", index=False, encoding="utf-8-sig")
    plot_fig5_like(band_df, result_dir / "plots" / "ANNSA_fig5_like_band_scatter.png")

    print(f"Geometries total: {len(x_all)}")
    print(f"Table-I training geometries: {len(x_grid)}")
    print(f"External non-grid geometries: {len(x_external)}")
    print(f"Frequency points: {len(freqs)} from {freqs.min():g} to {freqs.max():g} GHz")

    metrics = []
    # ANN_t 是不分块模型，会在所有 Wp 样本上训练。
    metrics.append(train_one_model("ANN_t", x_grid, y_grid, freqs, args, result_dir, device))
    wp_to_name = {18.2: "ANN_1", 20.8: "ANN_2", 23.4: "ANN_3"}
    for wp, group in x_grid.groupby("Wp", sort=True):
        # 分块模型复现论文思路：每个 Wp 子区域单独训练一个 ANN。
        model_name = wp_to_name.get(round(float(wp), 1), f"ANN_Wp_{wp:g}")
        idx = group.index
        metrics.append(train_one_model(model_name, x_grid.loc[idx].reset_index(drop=True), y_grid.loc[idx].reset_index(drop=True), freqs, args, result_dir, device))

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(result_dir / "ANNSA_torch_metrics_summary.csv", index=False, encoding="utf-8-sig")
    print("\nTraining finished:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved results to: {result_dir}")


if __name__ == "__main__":
    main()
