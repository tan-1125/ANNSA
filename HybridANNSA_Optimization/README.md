# HybridANNSA Optimization

这个文件夹只放 ANN + SA 整合优化相关代码，与前面的纯 ANN 训练工程区分开。

默认使用更高精度的代理模型：

```text
ANNSA_ANN_Training\result\improved\models
```

搜索边界默认限制在 Table I 的训练域内：

```text
L1: 1 to 15
L2: 0.5 to 5
Y : 1 to 9
Wp: 18.2 / 20.8 / 23.4
```

这样做是为了避免 ANN 在 `L1=19` 等训练域外位置做不可靠外推。

## 运行

```powershell
conda activate pytorch
cd "C:\Users\tanyufeng\OneDrive - stu.neu.edu.cn\桌面\天线优化算法设计\HybridANNSA_Optimization\code"
python run_hybrid_annsa.py
```

输出：

```text
HybridANNSA_Optimization\result\HybridANNSA_optimization_summary.csv
HybridANNSA_Optimization\result\curves\optimized_curve_f0_*.csv
HybridANNSA_Optimization\result\plots\optimized_curve_f0_*.png
HybridANNSA_Optimization\result\plots\trace_f0_*.png
HybridANNSA_Optimization\result\traces\trace_f0_*.csv
```

## 切换到论文结构模型

```powershell
python run_hybrid_annsa.py --models-dir "C:\Users\tanyufeng\OneDrive - stu.neu.edu.cn\桌面\天线优化算法设计\ANNSA_ANN_Training\result\models"
```

## 允许 Wp 离散自由搜索

默认按目标频率固定 `Wp`：

```text
9 GHz -> Wp=18.2
10 GHz -> Wp=20.8
11 GHz -> Wp=23.4
```

如果希望 SA 自己在三个 `Wp` 中切换：

```powershell
python run_hybrid_annsa.py --wp-mode discrete
```

## 注意

本优化结果是 ANN 代理模型预测结果，下一步必须把最优几何参数放回 HFSS 做全波验证。

## 本次本地运行结果

默认设置：使用 `improved` 代理模型，`Wp` 按目标频率固定：

| f0 | L1 | L2 | Y | Wp | ANN 预测频带 | 相对带宽 | cost |
|---:|---:|---:|---:|---:|---|---:|---:|
| 9 GHz | 8.714 | 0.500 | 1.000 | 18.2 | 8.50-9.50 GHz | 11.11% | 0.0179 |
| 10 GHz | 9.890 | 2.795 | 1.000 | 20.8 | 9.90-10.10 GHz | 2.00% | 0.0196 |
| 11 GHz | 10.067 | 3.288 | 1.627 | 23.4 | 10.80-11.20 GHz | 3.64% | 0.0193 |

离散 `Wp` 自由搜索结果，保存于：

```text
result\discrete\
```

| f0 | L1 | L2 | Y | Wp | ANN 预测频带 | 相对带宽 | cost |
|---:|---:|---:|---:|---:|---|---:|---:|
| 9 GHz | 11.030 | 4.635 | 1.350 | 20.8 | 8.00-10.00 GHz | 22.22% | 0.0160 |
| 10 GHz | 13.488 | 0.992 | 6.958 | 23.4 | 9.50-10.50 GHz | 10.00% | 0.0181 |
| 11 GHz | 13.330 | 0.500 | 6.862 | 18.2 | 10.30-11.70 GHz | 12.73% | 0.0176 |

从代理模型预测看，离散 `Wp` 自由搜索更容易找到宽带解。下一步建议优先把 `result\discrete` 中三组参数放回 HFSS 仿真验证。
