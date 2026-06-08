# ANNSA PyTorch ANN Training

本工程用于训练论文中的 ANN 正向代理模型：

```text
L1, L2, Y, Wp -> 41 个频点的 |S11|
```

目录结构：

```text
ANNSA_ANN_Training/
  code/
    annsa_data.py
    annsa_torch.py
    prepare_data.py
    train_torch_anns.py
    predict_torch.py
    evaluate_external_torch.py
    check_environment.py
  result/
    processed/
    models/
    plots/
    logs/
    predictions/
```

## 1. 激活你的 PyTorch 环境

你当前可用的 conda 环境路径是：

```text
C:\Users\tanyufeng\.conda\envs\pytorch
```

推荐运行：

```powershell
conda activate pytorch
cd "C:\Users\tanyufeng\OneDrive - stu.neu.edu.cn\桌面\天线优化算法设计\ANNSA_ANN_Training\code"
```

如果 `conda activate pytorch` 不生效，也可以直接用完整解释器路径：

```powershell
& "C:\Users\tanyufeng\.conda\envs\pytorch\python.exe" check_environment.py
```

## 2. 检查环境

```powershell
python check_environment.py
```

应看到：

```text
cuda_available: true
cuda_device: NVIDIA GeForce RTX 4060 Laptop GPU
```

## 3. 数据预处理

默认读取：

```text
..\dataset\ANNSA.csv
```

运行：

```powershell
python prepare_data.py
```

会生成：

```text
result\processed\ANNSA_wide_tableI_1200_mag.csv
result\processed\ANNSA_external_non_grid_mag.csv
result\processed\ANNSA_band_analysis_tableI.csv
```

当前数据集中共有 1201 个几何样本，其中 1200 个是 Table-I 网格样本，1 个是非网格外部样本。

## 4. 训练论文结构 ANN

论文结构：

```text
4 -> 15 -> 15 -> 15 -> 41
activation = sigmoid
target = |S11| magnitude
```

训练：

```powershell
python train_torch_anns.py --preset paper --device auto
```

会训练：

```text
ANN_t: 1200 个 Table-I 样本
ANN_1: Wp=18.2 mm
ANN_2: Wp=20.8 mm
ANN_3: Wp=23.4 mm
```

核心结果：

```text
result\ANNSA_torch_metrics_summary.csv
result\models\ANN_t\model.pt
result\models\ANN_1\model.pt
result\models\ANN_2\model.pt
result\models\ANN_3\model.pt
result\plots\*_prediction_examples.png
```

## 5. 训练更强一点的 ANN

如果你想优先追求预测效果，而不是完全贴论文结构：

```powershell
python train_torch_anns.py --preset improved --device auto --result-dir "C:\Users\tanyufeng\OneDrive - stu.neu.edu.cn\桌面\天线优化算法设计\ANNSA_ANN_Training\result\improved"
```

`improved` 使用更宽的网络：

```text
4 hidden layers, 64 units/layer, tanh activation
```

## 6. 本次已完成训练结果

论文结构模型已保存到：

```text
result\models\
```

指标汇总：

| 模型 | test MSE | test MAE | R2 |
|---|---:|---:|---:|
| ANN_t | 5.784e-4 | 1.609e-2 | 0.9723 |
| ANN_1 | 5.598e-4 | 1.574e-2 | 0.9736 |
| ANN_2 | 4.168e-4 | 1.401e-2 | 0.9815 |
| ANN_3 | 5.265e-4 | 1.473e-2 | 0.9774 |

`improved` 模型已保存到：

```text
result\improved\models\
```

指标汇总：

| 模型 | test MSE | test MAE | R2 |
|---|---:|---:|---:|
| ANN_t | 1.475e-4 | 8.188e-3 | 0.9929 |
| ANN_1 | 2.093e-4 | 1.050e-2 | 0.9901 |
| ANN_2 | 2.183e-4 | 1.002e-2 | 0.9903 |
| ANN_3 | 1.654e-4 | 7.755e-3 | 0.9929 |

后续做 SA 优化时，建议优先调用 `result\improved\models\` 里的模型；写论文复现报告时，则同时报告 `paper` 和 `improved` 两组结果。

## 7. 单个天线预测

例如预测论文 Antenna 2：

```powershell
python predict_torch.py --model ANN_2 --l1 19 --l2 2.43 --y 9.05 --wp 20.8
```

或自动按 `Wp` 选择模型：

```powershell
python predict_torch.py --model auto --l1 19 --l2 2.43 --y 9.05 --wp 20.8
```

如果要使用 `improved` 模型：

```powershell
python predict_torch.py --result-dir "C:\Users\tanyufeng\OneDrive - stu.neu.edu.cn\桌面\天线优化算法设计\ANNSA_ANN_Training\result\improved" --model ANN_2 --l1 19 --l2 2.43 --y 9.05 --wp 20.8
```

## 8. 外部样本验证

```powershell
python evaluate_external_torch.py
```

输出：

```text
result\ANNSA_external_metrics.csv
result\plots\external_sample_0_ANN_2.png
```

注意：这个外部样本 `L1=19` 超出 Table I 的训练范围，因此误差大并不代表代码错误，而是代理模型正在外推。
