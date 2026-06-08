"""为 ANN 训练和分析准备原始 HFSS S11 数据。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from annsa_data import add_band_columns, long_to_wide, mark_table_i_grid, read_hfss_csv


def parse_args() -> argparse.Namespace:
    """读取数据转换所需的命令行参数。"""

    root = Path(__file__).resolve().parent.parent
    package_dataset = root.parent / "dataset" / "ANNSA.csv"
    parser = argparse.ArgumentParser(description="Convert HFSS long-format S11 CSV to ANN wide-format datasets.")
    parser.add_argument("--dataset", default=str(package_dataset))
    parser.add_argument("--result-dir", default=str(root / "result"))
    parser.add_argument("--target", choices=["mag", "db"], default="mag")
    return parser.parse_args()


def main() -> None:
    """把长表 CSV 转为 ANN 宽表目标和带宽统计表。"""

    args = parse_args()
    result_dir = Path(args.result_dir)
    processed_dir = result_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 原始 CSV 中每一行对应一个“天线结构-频率点”组合。
    long_df = read_hfss_csv(args.dataset)
    x_all, y_all, freqs = long_to_wide(long_df, target=args.target)
    grid_mask = mark_table_i_grid(x_all)

    # Table-I 样本用于训练，网格外样本保留作外部验证。
    x_grid = x_all.loc[grid_mask].reset_index(drop=True)
    y_grid = y_all.loc[grid_mask].reset_index(drop=True)
    x_external = x_all.loc[~grid_mask].reset_index(drop=True)
    y_external = y_all.loc[~grid_mask].reset_index(drop=True)

    pd.concat([x_all, y_all], axis=1).to_csv(processed_dir / f"ANNSA_wide_all_{args.target}.csv", index=False, encoding="utf-8-sig")
    pd.concat([x_grid, y_grid], axis=1).to_csv(processed_dir / f"ANNSA_wide_tableI_1200_{args.target}.csv", index=False, encoding="utf-8-sig")
    if len(x_external):
        pd.concat([x_external, y_external], axis=1).to_csv(processed_dir / f"ANNSA_external_non_grid_{args.target}.csv", index=False, encoding="utf-8-sig")

    # 带宽表用于复现论文风格的带宽散点图。
    band_df = add_band_columns(x_grid, y_grid, freqs, target=args.target)
    band_df.to_csv(processed_dir / "ANNSA_band_analysis_tableI.csv", index=False, encoding="utf-8-sig")

    print(f"Long rows: {len(long_df)}")
    print(f"Geometries: {len(x_all)}")
    print(f"Table-I geometries: {len(x_grid)}")
    print(f"External non-grid geometries: {len(x_external)}")
    print(f"Frequency points: {len(freqs)} from {freqs.min():g} to {freqs.max():g} GHz")
    print(f"Saved processed data to: {processed_dir}")


if __name__ == "__main__":
    main()
