# HybridANNSA HFSS Validation

本文件夹用于把 `HybridANNSA` 代理模型加模拟退火算法得到的优化参数，重新放回 HFSS/AEDT 做全波电磁仿真验证。这里和前面只训练 ANN、只做 ANN 加 SA 代理优化的代码与结果分开存放。

## 文件结构

```text
HybridANNSA_HFSS_Validation/
  code/
    hfss_cases.csv
    run_hfss_validation.py
  result/
    HybridANNSA_HFSS_validation_summary.csv
    ANN_vs_HFSS_validation_summary.csv
    s11_exports/
  aedt_projects/
    Project1_base_copy.aedt
    Project1_hfss_validation_solved.aedt
```

原始工程文件：

```text
D:\Adapted Antenna\ANN_SA aedt_projects\Project1.aedt
```

由于 AEDT 2023 R1 对含中文的工程路径支持不稳定，实际求解时脚本会把工程复制到纯英文路径运行：

```text
D:\Adapted Antenna\HybridANNSA_HFSS_Work\projects\Project1_hfss_validation.aedt
```

求解完成后的 AEDT 工程副本已经归档到：

```text
HybridANNSA_HFSS_Validation\aedt_projects\Project1_hfss_validation_solved.aedt
```

## 验证案例

参数表位于：

```text
HybridANNSA_HFSS_Validation\code\hfss_cases.csv
```

本轮验证共 4 个案例：

| case_id | 目标频率 | L1 mm | L2 mm | dY mm | Wp mm | 来源 |
|---|---:|---:|---:|---:|---:|---|
| base_antenna2 | 10 GHz | 19.0000 | 2.4300 | 9.0500 | 20.8 | 原始 Project1 当前参数 |
| sa_discrete_9GHz | 9 GHz | 11.0295 | 4.6351 | 1.3502 | 20.8 | ANN 加 SA, 离散 Wp 搜索 |
| sa_discrete_10GHz | 10 GHz | 13.4875 | 0.9918 | 6.9583 | 23.4 | ANN 加 SA, 离散 Wp 搜索 |
| sa_discrete_11GHz | 11 GHz | 13.3301 | 0.5000 | 6.8617 | 18.2 | ANN 加 SA, 离散 Wp 搜索 |

脚本会逐组修改 HFSS 设计变量：

```text
L1, L2, dY, Wp
```

然后运行：

```text
Setup1 : Sweep
```

## 运行方法

```powershell
conda activate pytorch
cd "C:\Users\tanyufeng\OneDrive - stu.neu.edu.cn\桌面\天线优化算法设计\HybridANNSA_HFSS_Validation\code"
python run_hfss_validation.py
```

如果只想跳过已有结果继续运行：

```powershell
python run_hfss_validation.py --skip-existing
```

## HFSS 验证结果

完整结果表：

```text
HybridANNSA_HFSS_Validation\result\HybridANNSA_HFSS_validation_summary.csv
```

| case_id | HFSS -10 dB 频带 | 中心频率 | 相对带宽 | 最小 S11 | 最小 S11 频点 |
|---|---:|---:|---:|---:|---:|
| base_antenna2 | 9.2 到 10.9 GHz | 10.05 GHz | 16.92% | -20.10 dB | 9.4 GHz |
| sa_discrete_9GHz | 8.0 到 9.4 GHz | 8.70 GHz | 16.09% | -21.84 dB | 8.8 GHz |
| sa_discrete_10GHz | 9.5 到 10.6 GHz | 10.05 GHz | 10.95% | -32.03 dB | 9.9 GHz |
| sa_discrete_11GHz | 10.4 到 11.8 GHz | 11.10 GHz | 12.61% | -33.02 dB | 11.1 GHz |

## 结论

`sa_discrete_10GHz` 和 `sa_discrete_11GHz` 的 HFSS 验证效果最好。它们的中心频率分别为 10.05 GHz 和 11.10 GHz，和目标 10 GHz、11 GHz 很接近，并且最小 S11 都低于 -30 dB。

`sa_discrete_9GHz` 在 HFSS 中的中心频率为 8.70 GHz，比目标 9 GHz 偏低约 0.30 GHz。它仍然满足 -10 dB 带宽要求，但如果论文复现要求中心频率更精确，建议围绕当前 9 GHz 解继续补充局部样本，或者在 ANN 加 SA 阶段把目标频率临时提高到约 9.3 GHz 再搜索。

`base_antenna2` 本身在 HFSS 中带宽较宽，但它的 `L1=19 mm` 超出了当前 ANN 训练数据主范围，因此 ANN 对这个基准天线的外推误差较大。若要用 ANN 准确覆盖论文 Antenna 2 附近结构，应额外补充 `L1=15 到 20 mm` 附近的训练样本。

## 对应可视化

ANN 预测曲线与 HFSS 全波仿真曲线的对比图片、误差柱状图和合并曲线数据存放在：

```text
ANN_Vision\HFSS_Validation
```

