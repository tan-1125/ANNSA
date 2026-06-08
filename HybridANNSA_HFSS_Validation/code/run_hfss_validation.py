"""对 ANN+SA 优化得到的候选天线参数运行 HFSS 全波验证。"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ansys.aedt.core import Hfss


# 测试中发现 AEDT 2023 R1 在纯英文路径下运行自动化更稳定。
ASCII_WORK = Path(r"D:\Adapted Antenna\HybridANNSA_HFSS_Work")
SOURCE_PROJECT = Path(r"D:\Adapted Antenna\ANN_SA aedt_projects\Project1.aedt")
WORK_PROJECT = ASCII_WORK / "projects" / "Project1_hfss_validation.aedt"
WORK_EXPORTS = ASCII_WORK / "exports"


def parse_args() -> argparse.Namespace:
    """读取 AEDT 工程、设计、扫频和验证案例列表参数。"""

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run HFSS validation for ANN+SA optimized antenna candidates.")
    parser.add_argument("--cases", default=str(root / "code" / "hfss_cases.csv"))
    parser.add_argument("--result-dir", default=str(root / "result"))
    parser.add_argument("--version", default="2023.1")
    parser.add_argument("--design", default="HFSSDesign1")
    parser.add_argument("--setup", default="Setup1")
    parser.add_argument("--sweep", default="Sweep")
    parser.add_argument("--non-graphical", action="store_true", default=True)
    parser.add_argument("--skip-existing", action="store_true", help="Skip a case if the exported CSV already exists.")
    parser.add_argument("--max-cases", type=int, default=None)
    return parser.parse_args()


def ensure_work_project() -> None:
    """创建纯英文 AEDT 工作目录，并在需要时复制源工程。"""

    (ASCII_WORK / "projects").mkdir(parents=True, exist_ok=True)
    WORK_EXPORTS.mkdir(parents=True, exist_ok=True)
    if not WORK_PROJECT.exists():
        shutil.copy2(SOURCE_PROJECT, WORK_PROJECT)


def set_case_variables(hfss: Hfss, row: pd.Series) -> None:
    """把一个候选天线参数写入已打开的 HFSS 设计变量。"""

    hfss["L1"] = f"{float(row['L1']):.12g}mm"
    hfss["L2"] = f"{float(row['L2']):.12g}mm"
    hfss["dY"] = f"{float(row['dY']):.12g}mm"
    hfss["Wp"] = f"{float(row['Wp']):.12g}mm"


def solution_to_dataframe(solution_data) -> pd.DataFrame:
    """把 PyAEDT 解算结果转换为规整的频率/S11 数据表。"""

    freqs = np.asarray(solution_data.primary_sweep_values, dtype=float)
    data = np.asarray(solution_data.data_real(), dtype=float)
    # PyAEDT 返回的频率单位取决于报告显示单位；本工程中通常为 GHz。
    if np.nanmax(freqs) > 1e6:
        freqs_ghz = freqs / 1e9
    else:
        freqs_ghz = freqs
    return pd.DataFrame({"Freq_GHz": freqs_ghz, "HFSS_S11_dB": data, "HFSS_S11_mag": 10 ** (data / 20.0)})


def export_s11(hfss: Hfss, setup: str, sweep: str) -> pd.DataFrame:
    """从指定 setup/sweep 中提取 dB(S(1,1)) 曲线。"""

    solution_name = f"{setup} : {sweep}"
    expressions = ["dB(S(1,1))"]
    data = hfss.post.get_solution_data(expressions=expressions, setup_sweep_name=solution_name)
    if not data:
        # 部分 AEDT 版本更适合使用不指定上下文的读取方式。
        data = hfss.post.get_solution_data(expressions=expressions)
    if not data:
        raise RuntimeError(f"Could not extract {expressions} from {solution_name}")
    return solution_to_dataframe(data)


def band_metrics(df: pd.DataFrame, target_f0: float) -> dict:
    """计算 HFSS -10 dB 带宽和最小 S11 指标。"""

    ok = df["HFSS_S11_dB"].to_numpy(dtype=float) <= -10.0
    freqs = df["Freq_GHz"].to_numpy(dtype=float)
    # 先记录每个低于 -10 dB 的连续频段，再选择目标频带。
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
    if not runs:
        min_idx = int(np.argmin(df["HFSS_S11_dB"].to_numpy(dtype=float)))
        return {
            "hfss_f1_GHz": np.nan,
            "hfss_f2_GHz": np.nan,
            "hfss_center_GHz": np.nan,
            "hfss_relative_bandwidth": 0.0,
            "hfss_min_s11_dB": float(df["HFSS_S11_dB"].iloc[min_idx]),
            "hfss_min_s11_freq_GHz": float(freqs[min_idx]),
        }
    # HFSS 曲线可能出现多个谐振凹陷；选择最接近目标频率的频带。
    best = min(runs, key=lambda r: (abs((freqs[r[0]] + freqs[r[1]]) / 2 - target_f0), -(freqs[r[1]] - freqs[r[0]])))
    f1, f2 = float(freqs[best[0]]), float(freqs[best[1]])
    center = (f1 + f2) / 2
    min_idx = int(np.argmin(df["HFSS_S11_dB"].to_numpy(dtype=float)))
    return {
        "hfss_f1_GHz": f1,
        "hfss_f2_GHz": f2,
        "hfss_center_GHz": center,
        "hfss_relative_bandwidth": (f2 - f1) / center if center else 0.0,
        "hfss_min_s11_dB": float(df["HFSS_S11_dB"].iloc[min_idx]),
        "hfss_min_s11_freq_GHz": float(freqs[min_idx]),
    }


def main() -> None:
    """逐个运行验证案例，并保存曲线和汇总表。"""

    args = parse_args()
    result_dir = Path(args.result_dir)
    s11_dir = result_dir / "s11_exports"
    logs_dir = result_dir / "logs"
    s11_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    ensure_work_project()

    cases = pd.read_csv(args.cases)
    if args.max_cases:
        cases = cases.head(args.max_cases)

    print(f"Opening AEDT project: {WORK_PROJECT}")
    # 使用新的 AEDT 桌面会话，避免与其他工程状态互相影响。
    hfss = Hfss(
        project=str(WORK_PROJECT),
        design=args.design,
        version=args.version,
        non_graphical=args.non_graphical,
        new_desktop=True,
        close_on_exit=True,
        remove_lock=True,
    )

    summary_rows = []
    try:
        for _, row in cases.iterrows():
            case_id = str(row["case_id"])
            out_csv = s11_dir / f"{case_id}_hfss_s11.csv"
            # 只需要重建汇总表时，可以复用已经存在的导出曲线。
            if args.skip_existing and out_csv.exists():
                print(f"Skipping existing case: {case_id}")
                curve = pd.read_csv(out_csv)
                metrics = band_metrics(curve, float(row["target_f0_GHz"]))
                summary_rows.append({**row.to_dict(), **metrics, "hfss_csv": str(out_csv), "solve_seconds": np.nan, "status": "skipped_existing"})
                continue

            print(f"\n=== Running case {case_id} ===")
            print(row.to_string())
            set_case_variables(hfss, row)
            hfss.save_project()
            start = time.time()
            # 这里是耗时最长的 HFSS 全波求解步骤。
            ok = hfss.analyze_setup(args.setup)
            solve_seconds = time.time() - start
            if not ok:
                raise RuntimeError(f"HFSS analyze_setup returned False for case {case_id}")

            # 导出已求解 S11 曲线，并对所有案例计算统一指标。
            curve = export_s11(hfss, args.setup, args.sweep)
            curve.insert(0, "case_id", case_id)
            curve.to_csv(out_csv, index=False, encoding="utf-8-sig")
            metrics = band_metrics(curve, float(row["target_f0_GHz"]))
            summary_rows.append({**row.to_dict(), **metrics, "hfss_csv": str(out_csv), "solve_seconds": solve_seconds, "status": "solved"})
            print(f"Saved {out_csv}")
            print(metrics)
    finally:
        # 始终释放 AEDT 桌面，确保运行结束后许可证被归还。
        hfss.save_project()
        hfss.release_desktop(close_projects=True, close_desktop=True)

    summary = pd.DataFrame(summary_rows)
    summary_path = result_dir / "HybridANNSA_HFSS_validation_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
