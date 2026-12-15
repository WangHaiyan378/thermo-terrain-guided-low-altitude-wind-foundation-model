# 评估协议与参数量

## t+1 统计口径

主结果为未来第 1 小时的风速大小误差，汇总全部评估样本及六个高度：

```text
speed = sqrt(u² + v²)
RMSE_t1 = sqrt(mean_samples,heights((speed_pred[t+1] - speed_true[t+1])²))
```

不包含 t+2 至 t+6，也不对不同高度的 RMSE 直接取算术平均。评估前将归一化风分量乘以 `WIND_SCALE=20`，恢复为 m/s。t+1 数值直接选取原始逐时效 CSV 的对应行，保留原表四位小数精度。

历史全时效汇总采用 `sqrt(sum(N_s × RMSE_s²) / sum(N_s))`，是按样本数加权的均方误差开根号，与本页 t+1 统计范围不同。[全时效归档](../evidence/ranking.csv) 保留用于复核，不作为当前 t+1 排名。

## 主结果与现存 checkpoint

| 项目 | t+1 最优记录关联模型 | 较大容量模型 |
|---|---|---|
| 实验 | `large_qres_tin12` | `large_2B_tin12` |
| checkpoint | `checkpoints_fusion_large_qres_tin12/best.pth` | `checkpoints_fusion_large_2B_tin12/best.pth` |
| 输入 / 输出 | 12h / 6h | 12h / 6h |
| 评估样本数 | 905,940 | 905,940 |
| t+1 风速 RMSE | **1.4339 m/s** | 1.4480 m/s |
| 参数量 | **531,743,306** | 1,257,793,586 |
| epoch / global step | 3 / 15,777 | 3 / 28,047 |
| 融合 / 编码器 / 输出头深度 | 16 / 132 / 36 | 96 / 216 / 96 |
| d_model / nhead / ffn_dim | 512 / 16 / 1024 | 512 / 16 / 1024 |
| 输出头 | cross-attention + delta | cross-attention + delta |
| query / KV residual | true / false | false / false |

“最优”限定在现存同为 12h 输入、905,940 样本组的七份记录中；仅相同样本数不能证明样本身份完全相同。成都仿真与北京实测独立列示，不跨数据域排名。

参数量通过 checkpoint 的 `model_config` 实例化结构，对 `model.parameters()` 求和，并与 `model_state_dict` 的键名、形状及元素数核对；两份主模型均无缺失键、多余键或形状不匹配。目录名中的 `1B/2B/4B` 不作为实际参数数目。

### t+1 主模型参数分布

| 模块 | 参数量 |
|---|---|
| 历史风编码器 | 11,776 |
| 热力编码器 | 16,384 |
| 地貌编码器 | 3,237,792 |
| 门控融合模块 | 84,961,072 |
| 主编码器 | 423,767,884 |
| 多时效输出头 | 19,748,398 |
| 合计 | 531,743,306 |

主模型结构记录见 [531,743,306 参数模型](../evidence/best_uv_checkpoint.json) 与 [1,257,793,586 参数模型](../evidence/best_speed_checkpoint.json)。JSON 文件沿用最初全时效审计时的命名。

## 数据划分与评估边界

- 主数据加载器将 `val` 与 `test` 指向同一组评估分片，因此不能将二者视作两个独立集合。
- 局地微调每个 epoch 使用名为 `test` 的加载器选择 best checkpoint，该集合承担验证/选模功能。
- 局地样本先构建连续小时滑窗再按时间切分，未显式设置边界隔离间隔；严格独立测试需排查边界窗口共享目标时刻的问题。
- 历史 CSV 未保存 checkpoint 哈希、完整评估命令与样本身份清单。指标与现存权重依据实验目录关联，尚未通过新的全量推理严格绑定。
- 两份主模型最初通过 CPU/meta 元信息核验结构与参数数目。发布至 Hugging Face 的 531,743,306 参数模型进一步完成全部 6,673 个张量的有限值检查、无损导出与逐张量数值相等核对，并通过严格加载和合成输入前向检查；这些检查不替代真实数据集的全量评估。另一较大模型仍仅完成元信息核验。

重新评估时应固定训练、验证和独立测试期，消除划分边界重叠，并保存样本清单、checkpoint SHA256、配置与运行命令。基线比较还需固定训练预算及实际运行配置。

## 北京局地微调

模型总参数 **531,743,306**，实际微调 **18,427,950**，`trainable_scope=head_mlp`，现存两份局地 best 权重均记录 epoch 11。其验证 loss 不完全相同，不能仅凭 epoch 相同认定为相同权重。结构核验见 [局地权重记录](../evidence/local_finetuned_checkpoints.json)。

本文使用局地训练比较表的 t+1 行：风速 RMSE **1.5410 → 1.4129 m/s**。北京与成都结果采用不同数据域，分别解释。

## 公开权重

[Hugging Face 模型仓库](https://huggingface.co/sdfwasdf/thermo-terrain-guided-low-altitude-wind-foundation-model) 提供完整 float32 推理权重、配置与加载代码，文件大小 **2,127,700,640 字节**。不包含优化器状态。原训练 checkpoint 的 SHA256、导出权重 SHA256 及数值核对记录见 [weights_manifest.json](https://huggingface.co/sdfwasdf/thermo-terrain-guided-low-altitude-wind-foundation-model/blob/main/weights_manifest.json)。

```text
model.safetensors SHA256
cbfa58d6c496fabad2d0da0643db76959e4d5a459a94e52df013b14bf3f8df48
```
