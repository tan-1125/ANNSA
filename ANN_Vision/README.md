# ANN_Vision

本文件夹用于保存 ANN 模型量化打分和分块/不分块对比图。

## 已生成文件

```text
result\ANNSA_block_vs_unblock_scores.csv
result\ANNSA_block_vs_unblock_scores_by_Wp.csv
result\ANNSA_block_vs_unblock_metric_bars.png
result\ANNSA_fig4_like_paper_blocked_vs_unblocked.png
result\ANNSA_fig4_like_improved_blocked_vs_unblocked.png
result\ANNSA_fig5_like_data_blocks.png
result\ANNSA_band_analysis_tableI.csv
```

## 统一量化评价

评价方式：在同一批 1200 个 Table-I 样本上比较：

- `unblocked_ANN_t`：不按 `Wp` 分块，一个总 ANN 预测全部样本。
- `blocked_ANN_1_2_3`：按 `Wp` 选择 `ANN_1/ANN_2/ANN_3` 组成 ensemble。

结果：

| model_set | mode | MSE | MAE | R2 | score |
|---|---|---:|---:|---:|---:|
| paper | unblocked_ANN_t | 5.40e-4 | 1.56e-2 | 0.9752 | 97.52 |
| paper | blocked_ANN_1_2_3 | 3.79e-4 | 1.27e-2 | 0.9826 | 98.26 |
| improved | unblocked_ANN_t | 6.86e-5 | 5.60e-3 | 0.9969 | 99.69 |
| improved | blocked_ANN_1_2_3 | 8.23e-5 | 5.99e-3 | 0.9962 | 99.62 |

结论：

- 在论文结构 `paper` 模型下，按 `Wp` 分块确实提高了预测精度。
- 在增强结构 `improved` 模型下，总模型 `ANN_t` 已经足够强，统一评价中略优于分块 ensemble。
- 后续若写论文复现，建议展示 `paper` 模型的分块优势；若做工程优化，建议优先使用 `improved` 模型。

## 重新生成

```powershell
conda activate pytorch
cd "C:\Users\tanyufeng\OneDrive - stu.neu.edu.cn\桌面\天线优化算法设计\ANN_Vision\code"
python generate_ann_vision.py
```

