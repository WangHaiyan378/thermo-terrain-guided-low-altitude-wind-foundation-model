# 实验评估、对比与局地微调

来源：用户提供的《4号王海岩.pptx》第 18–26 页，以及原模型目录中保留的评估 CSV。所有数值均为历史记录；本次执行的是文件、口径、结构与参数核验，没有重新训练或全量推理。PPT 原生表格已导出到 [results/ppt](../results/ppt)，图表从 PPT 原始媒体提取；[来源与页码](../results/ppt/provenance.json)、[交叉核验](../results/ppt/crosscheck.json) 可追溯。

## 指标与可比范围

- **u/v RMSE**：分别衡量两个风分量的误差，单位 m/s。
- **u/v 综合 RMSE**：对两个分量全部误差平方求均值再开根号。
- **风速大小 RMSE / MAE**：先由 `(u,v)` 求 `sqrt(u²+v²)`，再计算误差，单位 m/s。
- **ACC**：本项目主评估代码的 Pearson 线性相关系数，不是分类准确率。代码没有显式扣除气候态，不能按另一种“异常相关系数”实现解释。
- **风向 MAE / RMSE**：角度误差，单位 °；其阈值筛选和统计范围须沿用对应评估脚本。
- **t+1** 是未来第 1 小时；“overall”汇总未来六个时效与六个高度，二者不能互换。
- 905,940 与 913,500 样本结果分别列组；成都仿真和北京实测不在同一排行榜里。相同样本数不等同于已验证相同样本身份。

## 主模型的多时效结果

PPT 第 19 页的下表与原 `output_checkpoints_fusion_large_qres_tin12/metrics_by_timestep.csv` 六行 **逐项完全一致**。这组的六时效综合 u/v RMSE 约 1.9726 m/s、风速大小 RMSE 约 2.1019 m/s；它不是风速大小 RMSE 最低的 `2B_tin12` 记录。

| step | u_RMSE | u_MAE | u_ACC | v_RMSE | v_MAE | v_ACC |
| --- | --- | --- | --- | --- | --- | --- |
| t+1 | 1.2738 | 0.6781 | 0.9388 | 1.3678 | 0.7076 | 0.9215 |
| t+2 | 1.6023 | 0.9603 | 0.9013 | 1.7064 | 0.9888 | 0.8748 |
| t+3 | 1.8517 | 1.1509 | 0.8657 | 1.9452 | 1.1681 | 0.8340 |
| t+4 | 2.0575 | 1.3002 | 0.8311 | 2.1310 | 1.2973 | 0.7973 |
| t+5 | 2.2283 | 1.4271 | 0.7986 | 2.2852 | 1.4074 | 0.7648 |
| t+6 | 2.3876 | 1.5478 | 0.7654 | 2.4188 | 1.5068 | 0.7343 |

![未来1–6小时分量RMSE](../assets/results/horizon_rmse.png)

PPT 标注训练 2,692,620 条、验证 905,940 条、测试 905,940 条，`tin=12, tout=6`，训练速度 1.54 s/batch、batch size 64。样本数与速度在这里按 PPT 记录保留，未重新计数或测速。原加载器把 `val` / `test` 都映射到同一组评估文件，不是两个独立测试集合。

**参数标注纠正：**PPT 此页写“12 亿参数”，但逐时效表对应实验现存的 `checkpoints_fusion_large_qres_tin12/best.pth` 为 **531,743,306 参数（5.317 亿）**。另一 `2B_tin12` 实验的现存权重才是 **1,257,793,586 参数（12.58 亿）**，其 CSV 首时效为 u=1.2811、v=1.3775，不能用 PPT 的 1.2738/1.3678 替代。历史结果没有权重哈希，具体限制见 [权重审计](checkpoint_audit.md)。

### 六高度预测示例（PPT 第19页）

黑线为输入历史，蓝线为未来真值，红线为模型预测。这些是选定案例，不能替代全量误差统计。

| 10 m | 80 m | 100 m |
|---|---|---|
| ![](../assets/ppt/slide19_01.png) | ![](../assets/ppt/slide19_02.png) | ![](../assets/ppt/slide19_03.png) |

| 160 m | 220 m | 300 m |
|---|---|---|
| ![](../assets/ppt/slide19_04.png) | ![](../assets/ppt/slide19_05.png) | ![](../assets/ppt/slide19_06.png) |

## 容量与历史长度预实验

来自 PPT 第 18 页；指标为 t+1 分量 RMSE。参数量为 PPT 近似标注，并非本次逐一读回的精确计数。

|  | M =8，N =2<br>参数量500万 | M =16，N =2<br>参数量1500万 | M =16，N =8<br>参数量2000万 |
| --- | --- | --- | --- |
| U_RMSE(t+1) | 1.4249 | 1.3939 | 1.3669 |
| V_RMSE(t+1) | 1.4952 | 1.4599 | 1.4301 |

|  | tin = 6 | tin = 12 |
| --- | --- | --- |
| U_RMSE(t+1) | 1.3669 | 1.3489 |
| V_RMSE(t+1) | 1.4301 | 1.4207 |

这些有限预实验展示了扩大所试结构或增加所试历史长度时的改善趋势，不能仅凭三种规模拟合或证明普适 scaling law。后续更大模型也并非单调更优，历史 `4B` 命名实验的误差高于 `2B` 命名实验。

## 消融实验

PPT 第 20 页表格为嵌入图片，以下数据经图像核读转为 [ablation.csv](../results/ppt/ablation.csv)。六行数值均已与保留 CSV 的 t+1 行交叉核对（见 [crosscheck.json](../results/ppt/crosscheck.json) 和 [原始消融时效表](../results/ablation/)）。完整模型行与历史较小模型的 t+1 结果对应，**不是上面的 5.317 亿或 12.58 亿模型完整消融矩阵**。

| variant | u_RMSE | u_ACC | v_RMSE | v_ACC |
| --- | --- | --- | --- | --- |
| Full model | 1.3602 | 0.9299 | 1.462 | 0.9104 |
| Without vertical attention | 1.4342 | 0.9222 | 1.535 | 0.9011 |
| Without physics consistency loss | 1.4064 | 0.9246 | 1.5255 | 0.9011 |
| Without multimodal fusion | 1.4183 | 0.9239 | 1.5312 | 0.9019 |
| Without thermodynamics | 1.382 | 0.9278 | 1.4861 | 0.9076 |
| Without static terrain | 1.4225 | 0.9234 | 1.5218 | 0.9025 |

![原始消融表](../assets/ppt/slide20_01.png)

![原始多时效消融曲线](../assets/ppt/slide20_02.png)

这些表内移除模块后的分量 RMSE 均上升。控制变量是否在每次历史运行中完全一致，仍依赖当次配置与日志；仓库保留归档结果，不将 PPT 的“其他条件完全一致”当作本次已独立验证的事实。

## 与基础深度学习模型对比

PPT 第 21 页原表，Ours 与上述 **t+1** 行一致；其他模型在 PPT 表中未单独标注预测时效，以下忠实保留原汇报口径。没有找到各基线此表对应的原始逐样本预测和评估哈希，不能据此重新证明所有运行的训练预算与数据完全一致。

| 基础深度学习模型 | u_RMSE | u_ACC | v_RMSE | v_ACC |
| --- | --- | --- | --- | --- |
| DLinear [6] | 1.7003 | 0.8877 | 1.8355 | 0.8533 |
| GRU [3] | 1.5994 | 0.9014 | 1.7345 | 0.8701 |
| LSTM [2] | 1.6098 | 0.9000 | 1.7468 | 0.8680 |
| MLP [7] | 1.5944 | 0.9019 | 1.7286 | 0.8709 |
| NLinear [6] | 1.7374 | 0.8861 | 1.8821 | 0.8519 |
| Persistence [1] | 1.7616 | 0.8860 | 1.9212 | 0.8508 |
| N-BEATS [4] | 1.6021 | 0.9011 | 1.7398 | 0.8699 |
| N-HiTS [5] | 1.5958 | 0.9019 | 1.7302 | 0.8709 |
| Transformer [8] | 1.5706 | 0.9063 | 1.7035 | 0.8767 |
| Ours | 1.2738 | 0.9388 | 1.3678 | 0.9215 |

![基础模型预测曲线对比](../assets/ppt/slide22_01.png)

更多示例：[基础模型案例组](../assets/ppt/slide22_02.png)。黑线为历史输入，蓝线为未来真值，红线为本模型，虚线为基线。

## 与时间序列模型对比

PPT 第 23 页原表；Ours 仍为同一 t+1 行。各 baseline 是本项目保留的适配实现，不能自动等同于论文作者的官方训练结果。

| 改进的时间序列预测模型 | u_RMSE | u_ACC | v_RMSE | v_ACC |
| --- | --- | --- | --- | --- |
| Autoformer [2] | 1.7471 | 0.8863 | 1.8687 | 0.8540 |
| FEDformer [3] | 1.6860 | 0.8926 | 1.8246 | 0.8597 |
| Informer [1] | 1.7199 | 0.8932 | 1.8796 | 0.8595 |
| iTransformer [4] | 1.6132 | 0.9019 | 1.7538 | 0.8705 |
| Timemixer [5] | 1.6893 | 0.8894 | 1.8182 | 0.8563 |
| TimesNet [6] | 1.5877 | 0.9046 | 1.7256 | 0.8742 |
| Ours | 1.2738 | 0.9388 | 1.3678 | 0.9215 |

![时间序列模型预测曲线对比](../assets/ppt/slide24_01.png)

更多示例：[时间序列模型案例组](../assets/ppt/slide24_02.png)。PPT 叙述“改进时间序列模型总体优于基础模型”不能由所有表项一致支持；本仓库展示逐模型数字，不作该概括。归档的若干 baseline 配置包含训练/验证 batch 截断，复现实验须核对当次实际配置，不能直接宣称同预算。

## 局地实测与微调

### 方法与现存权重

PPT 第 25–26 页描述北京实测风廓线局地适配，训练时间为 **4 月 29 日–6 月 9 日**、测试时间为 **6 月 10–23 日**。日期按 PPT 保留。代码实际先生成连续小时滑窗，再按时间顺序将样本前 80% / 后 20% 切分；日期与样本身份尚未逐条回放。

[`apply_freeze`](../finetune_region/finetune.py#L89) 冻结除输出头 MLP 之外的参数；当前核验的 `runs/beijing/best.pth` 与 `runs_40/beijing/best.pth` 都标记 `head_mlp`、epoch 11。两份模型总参数均为 **531,743,306**，实际微调 **18,427,950（约 3.47%）**；cross-attention 与 horizon query 不属于该默认微调范围。两份 checkpoint 验证 loss 略有不同，不能只因 epoch 相同就认定权重相同，见 [核验 JSON](../evidence/local_finetuned_checkpoints.json)。

### t+1 各高度 MAE：微调前后

PPT 的两份 MAE 表已逐高度与 [by_height_step_beijing.csv](../results/eval_baselines_region_out/by_height_step_beijing.csv) 核对，**均为 t+1**，不是未来六小时总体 MAE。

微调前（PPT 第25页）：

| height | speed_MAE | dir_MAE |
| --- | --- | --- |
| 10m | 0.6599 | 29.6513 |
| 80m | 1.1753 | 35.5454 |
| 100m | 1.1476 | 29.9582 |
| 160m | 1.2711 | 30.4118 |
| 220m | 1.3408 | 30.9206 |
| 300m | 1.3726 | 30.2411 |

微调后（PPT 第26页，改进率为 PPT 取整值）：

| height | speed_MAE | dir_MAE | 改进率 |
| --- | --- | --- | --- |
| 10m | 0.6055 | 26.8598 | 8% |
| 80m | 0.9453 | 30.1915 | 20% |
| 100m | 1.0500 | 29.8231 | 8% |
| 160m | 1.1755 | 29.4164 | 8% |
| 220m | 1.2498 | 29.9428 | 7% |
| 300m | 1.2473 | 30.5583 | 9% |

六层风速 MAE 均改善；但 300 m 的 t+1 风向 MAE 从 **30.2411° 增至 30.5583°**，不能写成“所有高度、所有指标全面改善”。

### 六时效总体与分高度效果

下表来自原 `finetune_region/runs/beijing/compare/comparison_by_height.csv`。这里汇总六个未来时效，数值与前述 t+1 MAE 不同是统计范围不同。

| height | pre_RMSE | ft_RMSE | dRMSE | impr_% | pre_MAE | ft_MAE | pre_ACC | ft_ACC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 1.2302 | 1.0098 | -0.2204 | +17.92 | 0.9321 | 0.7795 | 0.0703 | 0.4059 |
| 80 | 2.3699 | 1.7269 | -0.6430 | +27.13 | 1.7883 | 1.2908 | 0.3801 | 0.4856 |
| 100 | 2.2205 | 1.9192 | -0.3012 | +13.57 | 1.7011 | 1.4631 | 0.3604 | 0.5064 |
| 160 | 2.6381 | 2.1885 | -0.4496 | +17.04 | 2.0269 | 1.6555 | 0.3433 | 0.5092 |
| 220 | 2.8031 | 2.2410 | -0.5621 | +20.05 | 2.1745 | 1.6885 | 0.3391 | 0.5318 |
| 300 | 2.9101 | 2.2867 | -0.6234 | +21.42 | 2.2121 | 1.6621 | 0.3185 | 0.5262 |
| overall | 2.4271 | 1.9462 | -0.4809 | +19.81 | 1.8058 | 1.4233 | 0.3899 | 0.5876 |

**北京总体风速 RMSE：2.4271 → 1.9462 m/s，降低约 19.81%；MAE：1.8058 → 1.4233 m/s；相关系数：0.3899 → 0.5876。**

![局地微调各高度RMSE与总体对比](../assets/results/local_finetuning.png)

原始同例曲线叠加：

| 10 m | 80 m | 100 m |
|---|---|---|
| ![](../assets/local_finetuning/overlay_h0_10m.png) | ![](../assets/local_finetuning/overlay_h1_80m.png) | ![](../assets/local_finetuning/overlay_h2_100m.png) |

| 160 m | 220 m | 300 m |
|---|---|---|
| ![](../assets/local_finetuning/overlay_h3_160m.png) | ![](../assets/local_finetuning/overlay_h4_220m.png) | ![](../assets/local_finetuning/overlay_h5_300m.png) |

这些图来自远端 `runs/beijing/compare`，不是把 PPT 第26页的展示曲线当作一次新的实测推理证据。

### 与局地训练后的基线比较

PPT 第26页表格与原 [局地模型排行榜](../results/eval_baselines_region_out/ranking_beijing.csv) 对应。下表保留完整远端表，包括 PPT 省略的预训练模型和另一 Transformer 版本。

| rank | model | speed_RMSE | speed_MAE | speed_ACC | dir_RMSE |
| --- | --- | --- | --- | --- | --- |
| 1 | MyModel(finetuned) | 1.9462 | 1.4233 | 0.5876 | 64.28 |
| 2 | baselines/mlp | 2.0069 | 1.4821 | 0.5662 | 68.72 |
| 3 | baselines_advanced/transformer | 2.0434 | 1.4895 | 0.5539 | 70.80 |
| 4 | baselines/transformer | 2.0451 | 1.4945 | 0.5496 | 70.68 |
| 5 | baselines_advanced/informer | 2.0509 | 1.4989 | 0.5569 | 70.16 |
| 6 | baselines_advanced/itransformer | 2.0514 | 1.5101 | 0.5367 | 71.29 |
| 7 | baselines/gru | 2.0555 | 1.5169 | 0.5576 | 68.46 |
| 8 | baselines/lstm | 2.0734 | 1.5167 | 0.5593 | 69.50 |
| 9 | baselines_advanced/timesnet | 2.1817 | 1.6170 | 0.5005 | 69.34 |
| 10 | baselines_advanced/nhits | 2.2937 | 1.7338 | 0.5420 | 69.71 |
| 11 | baselines_advanced/nbeats | 2.3615 | 1.8121 | 0.5520 | 70.19 |
| 12 | baselines_advanced/autoformer | 2.3939 | 1.7916 | 0.3667 | 82.33 |
| 13 | MyModel(pretrained) | 2.4271 | 1.8058 | 0.3899 | 77.53 |
| 14 | baselines_advanced/fedformer | 3.2334 | 2.4564 | 0.2280 | 88.15 |
| 15 | baselines_advanced/tsmixer | 3.2500 | 2.4514 | 0.0429 | 102.37 |
| 16 | baselines/dlinear | 3.7735 | 3.0339 | 0.0427 | 96.88 |
| 17 | baselines/nlinear | 4.5630 | 3.6010 | 0.2971 | 89.01 |

![局地基线对比](../assets/results/local_baselines.png)

在此历史评估中，微调模型 RMSE 1.9462 m/s，低于排名第二的 MLP 2.0069 m/s，降低约 **3.02%**。提升率按 `(baseline−ours)/baseline` 计算。另有一份 [直接迁移/截取末6小时的基线排行榜](../results/eval_realdata_baselines_out/ranking_beijing.csv)，其中 Transformer 为 1.9990；它和“局地训练后”的表属于不同实验条件，不能混成一张排行榜。

### 复现入口与评估边界

```bash
# 配置数据与地形路径后，才执行微调或评估
python finetune_region/finetune.py --config finetune_region/config.yaml
python finetune_region/evaluate.py --help
python finetune_region/eval_pretrained.py --help
python train_baseline_region.py --help
python eval_baseline_region.py --help
```

提供的 YAML 是运行模板；当前配置文件不自动等于每份历史 checkpoint 当时的全部环境与 loss 设置。`finetune_region/finetune.py` 每个 epoch 用名为 test 的加载器选 best，所以该集合承担验证/选模功能，**不是从未参与选模的独立测试集**。此外，代码在生成重叠滑窗后切分样本，没有显式设置边界 purge gap；需核验边界窗口是否共享目标时刻。重新报告泛化能力时，应固定独立测试期、清除边界重叠并保存输入清单、checkpoint 哈希与评估命令。本次整理没有擅自改变这些历史代码或重新标算结果。

## 文件与来源

- [PPT 逐表 CSV](../results/ppt/)：原生表格直接提取，消融表经图像核读；同时保留来源页码与原 PPT SHA256。
- [成都历史模型 CSV](../evidence/metrics/) 与 [32 份分季节记录](../evidence/historical_season_metrics.json)。
- [局地微调逐高度/逐时效结果](../results/finetune_region/)。
- [局地训练基线总体/逐高度/逐时效结果](../results/eval_baselines_region_out/)。
- [直接迁移基线结果](../results/eval_realdata_baselines_out/)。
- [图表生成脚本](../scripts/plot_results.py)：只将已有 CSV 可视化，不合成新的实验指标。
