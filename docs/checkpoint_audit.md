# Checkpoint、RMSE 与参数量核验

核验日期：2026-12-15。范围为原 `wind/multi_model_unrar/multi_model` 单点预测项目；未把 `wind/downsampling` 的空间降尺度模型混入。主模型直接 checkpoint 目录共发现 **25 份 `best.pth`**；另核验了北京局地微调 `runs` 与 `runs_40` 中两份权重。

## 最低历史分数与现存权重

| 项目 | 风速大小最优历史记录 | u/v 最优历史记录、PPT 主结果关联实验 |
|---|---|---|
| 结果目录 | `output_checkpoints_fusion_large_2B_tin12_best` | `output_checkpoints_fusion_large_qres_tin12` |
| 现存权重路径 | `checkpoints_fusion_large_2B_tin12/best.pth` | `checkpoints_fusion_large_qres_tin12/best.pth` |
| 样本数 | 905,940 | 905,940 |
| 风速大小 RMSE，分季节汇总 | 2.092702… m/s | 2.101930… m/s |
| u/v 综合 RMSE，分季节汇总 | 1.972758… m/s | 1.972648… m/s |
| 精确参数数目 | **1,257,793,586** | **531,743,306** |
| epoch / global step | 3 / 28,047 | 3 / 15,777 |
| 历史输入 / 预测长度 | 12 / 6 | 12 / 6 |
| 融合层数 / 主编码器层数 / 输出头深度配置 | 96 / 216 / 96 | 16 / 132 / 36 |
| `d_model / nhead / ffn_dim` | 512 / 16 / 1024 | 512 / 16 / 1024 |
| 输出头 | cross-attention，delta | cross-attention，delta |
| 输出 query / KV residual | false / false | true / false |

参数量通过 checkpoint 内 `model_config` 实例化结构、对 `model.parameters()` 求和，并与 checkpoint `model_state_dict` 的所有键名、形状及元素数核对。两份检查均无 missing/unexpected keys 或 shape mismatch。主模型的 state dict 不包含持久化位置 buffer，元素数等于参数数目。

风速最优记录关联模型的参数分布：

| 模块 | 参数 |
|---|---:|
| 历史风编码器 | 11,776 |
| 热力编码器 | 16,384 |
| 地貌编码器 | 3,237,792 |
| 门控融合模块 | 509,761,312 |
| 主 Transformer 编码器 | 693,437,704 |
| 多时效输出头 | 51,328,618 |
| 总计 | **1,257,793,586** |

`best.pth` 可能还保存 AdamW 状态。不能把 checkpoint 文件大小除以每权重字节数，当成模型参数量；也不能将目录中的“1B/2B/4B”名称当成精确计数。

## RMSE 重建方式

原始评估实现先把归一化预测与目标乘以 `WIND_SCALE=20`，再计算 m/s 指标。已保存 CSV 把每项四舍五入到四位小数，原始整体指标仅打印在终端，没有保留下来。

本次在每份 `metrics_by_season.csv` 中计算：

```text
RMSE_all ≈ sqrt(sum_s N_s * RMSE_s^2 / sum_s N_s)
```

每样本具有相同的六时效、六高度和两个分量，故可按季节样本数加权平方误差。不能直接对 RMSE 作算术平均。

另外用两个关键实验的 `metrics_full_grid.csv`（72 个高度×时效×分量单元等权平方汇总）与 `metrics_speed_dir_by_timestep.csv`（6 个时效等权平方汇总）交叉验证：

| 记录 | u/v 网格汇总 | 风速时效汇总 |
|---|---:|---:|
| `2B_tin12_best` | 1.972762… | 2.092710… |
| `large_qres_tin12` | 1.972684… | 2.101941… |

差异符合历史表格舍入的精度范围。对外建议报告 **约 2.093 m/s** 与 **约 1.973 m/s**，不把上述六位小数当成原始推理精度。两者 u/v 的差距极小，不宜宣称有实质优势。

排名按样本数组分组；905,940 和 913,500 不能直接认作同一评估集。更早缺少分季节样本数的结果没有被混入该排行榜。32 份可汇总记录与输入 CSV 文本见 [ranking.json](../evidence/ranking.json)、[historical_season_metrics.json](../evidence/historical_season_metrics.json)。

## 证据能说明什么

已完成：

1. 实时列出原目录中现存的模型权重和评估文件。
2. 读取 25 份主 checkpoint 的 epoch、步数、模型配置和 state tensor 数量。
3. 对两份关键主模型与两份局地微调模型，在 CPU/meta 模式下逐键核对结构，并计算精确参数量。
4. 从历史 CSV 重建整体 RMSE，并用独立维度的汇总交叉检查。
5. PPT 第19页与对应多时效 CSV 全表相等；PPT 第25–26页局地 MAE 表与远端逐高度、逐时效 CSV 的 t+1 行相等。
6. 核心小模型 CPU 前向、损失、反向、各模态梯度以及热力输入敏感性检查通过。

尚不能由这些文件证明：

- 历史 CSV 与当前 `best.pth` 是同一权重快照。旧 CSV 没有 checkpoint SHA256、运行命令或输入样本清单；`2B_tin12` 权重内甚至残留旧 `output_dir`。关联依据是实验/结果目录命名，必须保留这一限制。
- 全部权重张量值完整、无损或有限。本次使用 FakeTensorMode/meta 检查元信息，**没有完整读取大型张量载荷并重新推理**。
- 两份主结果在完全相同输入名单上评估。样本数与时效匹配不是样本身份哈希。
- 真正独立测试性能。原主加载器将 val/test 选到同组文件；局地微调直接用 test loader 选 best，且滑窗后切分没有显式 purge gap。
- PPT 的速度、训练样本数和所有 baseline 的预算公平性。归档未包含每次运行的完整数据快照与命令。

核验时原目录不存在 `preprocessed_chengdu*` 缓存目录，因此没有启动依赖该缓存的全量重评估，也没有擅自重建大规模数据或改动正在运行的其他训练任务。数据重新到位后，可用保留的评估入口生成新的严格绑定结果。

## 北京微调

[local_finetuned_checkpoints.json](../evidence/local_finetuned_checkpoints.json) 显示：总参数 **531,743,306**，实际微调 **18,427,950**，`trainable_scope=head_mlp`，两份 best 均为 epoch 11。原北京评估表报告六时效总体风速 RMSE **1.9462 m/s**，与成都仿真结果属于不同数据域。

两份北京权重的 val loss 不完全相同；同名 epoch 不等于同一权重。表格历史绑定限制同上。细项表格、PPT 表和原始叠加曲线见 [实验评估](evaluation.md)。
