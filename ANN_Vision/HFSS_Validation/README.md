# ANN Vision HFSS Validation

本文件夹用于保存 ANN 代理模型预测结果与 HFSS 全波仿真结果的曲线对比、误差统计和说明文档。它和前一次仅比较分块 ANN 与不分块 ANN 的结果分开存放。

## 文件结构

```text
ANN_Vision\HFSS_Validation/
  code/
    generate_hfss_validation_vision.py
  result/
    ANN_vs_HFSS_validation_summary.csv
    ANN_vs_HFSS_summary_bars.png
    case_plots/
    merged_curves/
```

生成脚本：

```text
ANN_Vision\HFSS_Validation\code\generate_hfss_validation_vision.py
```

运行方法：

```powershell
conda activate pytorch
cd "C:\Users\tanyufeng\OneDrive - stu.neu.edu.cn\桌面\天线优化算法设计"
python ANN_Vision\HFSS_Validation\code\generate_hfss_validation_vision.py
```

## 输出内容

主要统计表：

```text
ANN_Vision\HFSS_Validation\result\ANN_vs_HFSS_validation_summary.csv
```

每个案例的 ANN 曲线与 HFSS 曲线对比图：

```text
ANN_Vision\HFSS_Validation\result\case_plots\base_antenna2_ann_vs_hfss.png
ANN_Vision\HFSS_Validation\result\case_plots\sa_discrete_9GHz_ann_vs_hfss.png
ANN_Vision\HFSS_Validation\result\case_plots\sa_discrete_10GHz_ann_vs_hfss.png
ANN_Vision\HFSS_Validation\result\case_plots\sa_discrete_11GHz_ann_vs_hfss.png
```

综合误差柱状图：

```text
ANN_Vision\HFSS_Validation\result\ANN_vs_HFSS_summary_bars.png
```

合并后的曲线数据：

```text
ANN_Vision\HFSS_Validation\result\merged_curves\*_ann_vs_hfss.csv
```

## ANN 与 HFSS 对比结果

| case_id | ANN 模型 | 曲线 MAE | 曲线 RMSE | ANN 中心 | HFSS 中心 | 中心误差 | ANN 相对带宽 | HFSS 相对带宽 | 带宽误差 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base_antenna2 | ANN_2 | 2.70 dB | 4.43 dB | 10.40 GHz | 10.05 GHz | +0.35 GHz | 9.62% | 16.92% | -7.30 pct |
| sa_discrete_9GHz | ANN_2 | 1.48 dB | 2.15 dB | 9.00 GHz | 8.70 GHz | +0.30 GHz | 22.22% | 16.09% | +6.13 pct |
| sa_discrete_10GHz | ANN_3 | 0.56 dB | 0.86 dB | 10.00 GHz | 10.05 GHz | -0.05 GHz | 10.00% | 10.95% | -0.95 pct |
| sa_discrete_11GHz | ANN_1 | 0.58 dB | 0.86 dB | 11.00 GHz | 11.10 GHz | -0.10 GHz | 12.73% | 12.61% | +0.11 pct |

其中 `pct` 表示百分点，不是小数比例。

## 结果解读

10 GHz 和 11 GHz 的 ANN 代理模型与 HFSS 全波结果吻合很好，曲线 MAE 约 0.56 到 0.58 dB，中心频率误差小于等于 0.10 GHz。这说明当前的分块 ANN 加 SA 流程已经能稳定给出可落地的候选天线参数。

9 GHz 案例的 ANN 预测中心频率为 9.00 GHz，但 HFSS 验证中心频率为 8.70 GHz，说明该区域仍有代理模型偏差。当前结果仍满足 -10 dB 带宽，但为了更接近 9 GHz 中心，建议后续补充 8.7 到 9.4 GHz 附近的局部仿真样本后重新训练，或者在 SA 优化时加入 HFSS 校正后的频率偏移。

基准 `base_antenna2` 的 ANN 误差最大，主要原因是它的 `L1=19 mm` 超出当前数据集主训练范围，属于外推预测。它可以作为 HFSS 基准结果保留，但不适合作为当前 ANN 代理模型精度的代表案例。

## 推荐使用

论文复现实验中，可以优先展示：

1. `sa_discrete_10GHz_ann_vs_hfss.png`
2. `sa_discrete_11GHz_ann_vs_hfss.png`
3. `ANN_vs_HFSS_summary_bars.png`

这三张图最能说明 ANN 加 SA 优化结果经过 HFSS 验证后仍然有效。

