"""运行完整的 ANN + 模拟退火优化流程。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hybrid_surrogate import HybridSurrogate, s11_mag_to_db
from simulated_annealing import cost_from_curve, simulated_annealing


# 包根目录；所有默认输入/输出路径都相对于该目录。
ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    """读取优化器设置和输出位置。"""

    parser = argparse.ArgumentParser(description="Hybrid ANN + SA optimization for wideband patch antennas.")
    parser.add_argument("--models-dir", default=str(ROOT / "ANNSA_ANN_Training" / "result" / "improved" / "models"))
    parser.add_argument("--result-dir", default=str(ROOT / "HybridANNSA_Optimization" / "result"))
    parser.add_argument("--targets", nargs="+", type=float, default=[9.0, 10.0, 11.0])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--wp-mode", choices=["fixed_by_target", "discrete"], default="fixed_by_target")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument("--inner-loop", type=int, default=50)
    parser.add_argument("--cooling", type=float, default=0.96)
    parser.add_argument("--omega", type=float, default=0.02)
    return parser.parse_args()


def plot_curve(freqs: np.ndarray, s11_mag: np.ndarray, f0: float, band, params: dict[str, float], cost: float, out_path: Path) -> None:
    """绘制某个目标频率下最终 ANN 预测的 S11 曲线。"""

    plt.figure(figsize=(7, 4.6))
    plt.plot(freqs, s11_mag, marker="o", linewidth=1.8, label="ANN predicted |S11|")
    plt.axhline(10 ** (-10 / 20), color="red", linestyle="--", linewidth=1.0, label="-10 dB")
    plt.axvline(f0, color="gray", linestyle=":", linewidth=1.0, label=f"target {f0:g} GHz")
    if band is not None:
        plt.axvspan(band.f1, band.f2, color="#54A24B", alpha=0.16, label=f"band {band.f1:.2f}-{band.f2:.2f} GHz")
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("|S11| magnitude")
    plt.title(
        f"f0={f0:g} GHz, cost={cost:.4f}\n"
        f"L1={params['L1']:.3f}, L2={params['L2']:.3f}, Y={params['Y']:.3f}, Wp={params['Wp']:.1f}"
    )
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_trace(trace_df: pd.DataFrame, out_path: Path) -> None:
    """绘制模拟退火收敛轨迹。"""

    plt.figure(figsize=(7, 4.4))
    plt.plot(trace_df["step"], trace_df["best_cost"], linewidth=1.5, label="best cost")
    plt.plot(trace_df["step"], trace_df["current_cost"], linewidth=1.0, alpha=0.5, label="current cost")
    plt.xlabel("SA iteration")
    plt.ylabel("Cost")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def main() -> None:
    """读取已训练 ANN，逐个目标频率优化，并保存结果文件。"""

    args = parse_args()
    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "traces").mkdir(parents=True, exist_ok=True)
    (result_dir / "plots").mkdir(parents=True, exist_ok=True)
    (result_dir / "curves").mkdir(parents=True, exist_ok=True)

    # 在模拟退火循环中，ANN 代理模型替代耗时的 HFSS 求解。
    surrogate = HybridSurrogate(args.models_dir, device=args.device)
    freqs = surrogate.freqs
    print(f"Loaded models from: {args.models_dir}")
    print(f"Using device: {surrogate.device}")
    print(f"Frequency range: {freqs.min():g}-{freqs.max():g} GHz, {len(freqs)} points")

    def objective(params: dict[str, float], f0: float):
        """预测候选几何的 S11，并转换为优化代价。"""

        s11 = surrogate.predict(params, model_name="auto")
        return cost_from_curve(freqs, s11, f0, omega=args.omega)

    rows = []
    for index, f0 in enumerate(args.targets):
        print(f"\nOptimizing target f0={f0:g} GHz...")
        # 每个目标频率使用不同的种子偏移，同时保持整体可复现。
        best, best_cost, best_band, trace = simulated_annealing(
            objective,
            f0,
            seed=args.seed + index,
            wp_mode=args.wp_mode,
            cooling=args.cooling,
            inner_loop=args.inner_loop,
            max_steps=args.max_steps,
        )
        # 保存完整搜索轨迹、最终曲线、图片和简洁汇总行。
        trace_df = pd.DataFrame(trace)
        trace_path = result_dir / "traces" / f"trace_f0_{f0:g}GHz.csv"
        trace_df.to_csv(trace_path, index=False, encoding="utf-8-sig")
        plot_trace(trace_df, result_dir / "plots" / f"trace_f0_{f0:g}GHz.png")

        s11 = surrogate.predict(best, model_name="auto")
        curve_df = pd.DataFrame({"Freq_GHz": freqs, "S11_mag": s11, "S11_dB": s11_mag_to_db(s11)})
        curve_df.to_csv(result_dir / "curves" / f"optimized_curve_f0_{f0:g}GHz.csv", index=False, encoding="utf-8-sig")
        plot_curve(freqs, s11, f0, best_band, best, best_cost, result_dir / "plots" / f"optimized_curve_f0_{f0:g}GHz.png")

        row = {
            "target_f0_GHz": f0,
            "best_cost": best_cost,
            **best,
            "f1_GHz": np.nan if best_band is None else best_band.f1,
            "f2_GHz": np.nan if best_band is None else best_band.f2,
            "center_GHz": np.nan if best_band is None else best_band.center,
            "relative_bandwidth": np.nan if best_band is None else best_band.relative_bandwidth,
            "model_used": surrogate.model_for_wp(best["Wp"]),
            "trace_csv": str(trace_path),
        }
        rows.append(row)
        print(pd.DataFrame([row]).to_string(index=False))

    summary = pd.DataFrame(rows)
    summary.to_csv(result_dir / "HybridANNSA_optimization_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved summary: {result_dir / 'HybridANNSA_optimization_summary.csv'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted")
