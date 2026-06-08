"""ANNSA 复现包的数据处理公共工具。

本模块负责把 HFSS 导出的长表 S11 数据转换为 ANN 训练所需的宽表，
并从曲线中提取 -10 dB 带宽等指标。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# 所有 ANN 模型都使用同一组几何输入特征，并且顺序必须保持一致。
FEATURE_COLS = ["L1", "L2", "Y", "Wp"]

# 同时兼容 HFSS 原始列名和已经标准化后的列名。
SOURCE_RENAME = {
    "dY [mm]": "Y",
    "Y [mm]": "Y",
    "L1 [mm]": "L1",
    "L2 [mm]": "L2",
    "Wp [mm]": "Wp",
    "Freq [GHz]": "Freq_GHz",
    "dB(S(1,1)) []": "S11_dB",
    "S11_dB": "S11_dB",
}

# 参考流程 Table I 中使用的参数网格。
TABLE_I_VALUES = {
    "Y": np.array([1.0, 3.0, 5.0, 7.0, 9.0]),
    "L1": np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]),
    "L2": np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]),
    "Wp": np.array([18.2, 20.8, 23.4]),
}


def read_hfss_csv(path: str | Path) -> pd.DataFrame:
    """读取原始 HFSS CSV，并统一列名和数值类型。"""

    path = Path(path)
    last_error: Exception | None = None
    # HFSS/Excel 导出文件会随系统区域设置出现不同编码。
    for encoding in ["utf-8-sig", "utf-8", "gb18030", "gbk"]:
        try:
            raw = pd.read_csv(path, encoding=encoding)
            break
        except Exception as exc:
            last_error = exc
    else:
        raise RuntimeError(f"Cannot read CSV file: {path}") from last_error

    df = raw.rename(columns={col: SOURCE_RENAME.get(col, col) for col in raw.columns})
    required = FEATURE_COLS + ["Freq_GHz", "S11_dB"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Original columns: {list(raw.columns)}")

    df = df[required].copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df.isna().any().any():
        counts = df.isna().sum()
        raise ValueError(f"Found non-numeric or missing values:\n{counts[counts > 0]}")

    # 默认用幅度值训练神经网络，同时保留 dB 值用于分析和绘图。
    df["S11_mag"] = np.power(10.0, df["S11_dB"] / 20.0)
    return df.sort_values(FEATURE_COLS + ["Freq_GHz"]).reset_index(drop=True)


def long_to_wide(df: pd.DataFrame, target: str = "mag") -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """把长表频点数据转换为“一行一个天线结构”的宽表。

    返回输入特征表、目标曲线表和频率轴。
    """

    if target not in {"mag", "db"}:
        raise ValueError("target must be 'mag' or 'db'")
    value_col = "S11_mag" if target == "mag" else "S11_dB"

    # 每个输出列对应 S11 曲线上的一个采样频点。
    pivot = df.pivot_table(
        index=FEATURE_COLS,
        columns="Freq_GHz",
        values=value_col,
        aggfunc="mean",
    ).sort_index(axis=1)
    if pivot.isna().any(axis=1).any():
        bad_count = int(pivot.isna().any(axis=1).sum())
        raise ValueError(f"{bad_count} geometry rows have missing frequency samples.")

    freqs = pivot.columns.to_numpy(dtype=float)
    x_df = pivot.reset_index()[FEATURE_COLS]
    y_df = pivot.reset_index(drop=True)
    y_df.columns = [f"s11_{freq:.1f}GHz_{target}" for freq in freqs]
    return x_df, y_df, freqs


def _is_close_to_any(values: pd.Series, allowed: Iterable[float], atol: float = 1e-8) -> np.ndarray:
    """带容差的向量化取值范围判断，用于处理浮点微小误差。"""

    values_arr = values.to_numpy(dtype=float)
    allowed_arr = np.asarray(list(allowed), dtype=float)
    return np.any(np.isclose(values_arr[:, None], allowed_arr[None, :], atol=atol), axis=1)


def mark_table_i_grid(x_df: pd.DataFrame) -> np.ndarray:
    """返回样本是否属于 Table-I 训练网格的布尔掩码。"""

    mask = np.ones(len(x_df), dtype=bool)
    for col, allowed in TABLE_I_VALUES.items():
        mask &= _is_close_to_any(x_df[col], allowed)
    return mask


def extract_minus10db_band(freqs: np.ndarray, s11_values: np.ndarray, target: str = "mag") -> tuple[float, float] | None:
    """寻找曲线低于 -10 dB 的最宽连续频带。"""

    if target == "mag":
        ok = s11_values <= 10 ** (-10 / 20)
    elif target == "db":
        ok = s11_values <= -10.0
    else:
        raise ValueError("target must be 'mag' or 'db'")

    # 可能存在多个不连续谐振频带，因此先记录所有连续区间。
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(ok):
        if flag and start is None:
            start = i
        is_last = i == len(ok) - 1
        if start is not None and ((not flag) or is_last):
            end = i if flag and is_last else i - 1
            runs.append((start, end))
            start = None

    if not runs:
        return None
    # 对数据集统计而言，最宽的有效频带通常最有代表性。
    best = max(runs, key=lambda r: freqs[r[1]] - freqs[r[0]])
    return float(freqs[best[0]]), float(freqs[best[1]])


def add_band_columns(x_df: pd.DataFrame, y_df: pd.DataFrame, freqs: np.ndarray, target: str = "mag") -> pd.DataFrame:
    """为每个样本附加 -10 dB 频带边界、中心频率和相对带宽。"""

    rows = []
    for x_row, values in zip(x_df.to_dict("records"), y_df.to_numpy(dtype=float)):
        band = extract_minus10db_band(freqs, values, target=target)
        row = dict(x_row)
        if band is None:
            row.update({"f1_GHz": np.nan, "f2_GHz": np.nan, "center_freq_GHz": np.nan, "relative_bandwidth": np.nan})
        else:
            f1, f2 = band
            center = (f1 + f2) / 2
            row.update(
                {
                    "f1_GHz": f1,
                    "f2_GHz": f2,
                    "center_freq_GHz": center,
                    "relative_bandwidth": (f2 - f1) / center if center else np.nan,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def write_json(path: str | Path, data: dict) -> None:
    """用 UTF-8 JSON 写入元数据，让模型文件具备自说明能力。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
