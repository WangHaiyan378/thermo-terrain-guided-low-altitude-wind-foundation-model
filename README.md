# Thermo–Terrain Wind：热力与地形条件化的单点多高度风速预测

面向城市低空风况预测，在一个水平位置联合预测 **10、80、100、160、220、300 m** 六个高度的风矢量。模型输入过去 **12 小时**的风速、温湿度与近地面温度，并结合 LCZ 下垫面类别与 DEM 地形，输出未来 **1–6 小时**的 `u/v` 分量。

本仓库整理自 `wind/multi_model_unrar/multi_model`。核心模型、损失、训练和数据处理源码保留原文件内容；新增配置、机制索引、历史结果与核验工具。研究背景、对比实验与局地微调结果来自《4号王海岩.pptx》中的“研究内容一”，详见 [研究背景](docs/background.md) 与 [实验评估和对比](docs/evaluation.md)。

## 当前保留结果与 checkpoint

**按现存同一 905,940 样本组的历史评估表，风速大小 RMSE 最低约为 2.093 m/s；相应 `2B_tin12` 实验现存 checkpoint 的实际参数量是 1,257,793,586（约 12.58 亿 / 1.258B）。**

| 历史结果口径 | 结果目录所关联的 checkpoint | 风速大小 RMSE | u/v 综合 RMSE | 实际参数量 |
|---|---|---:|---:|---:|
| 风速大小 RMSE 最低 | `checkpoints_fusion_large_2B_tin12/best.pth` | ≈ **2.0927 m/s** | ≈ 1.9728 m/s | **1,257,793,586** |
| u/v 综合 RMSE 最低记录 | `checkpoints_fusion_large_qres_tin12/best.pth` | ≈ 2.1019 m/s | ≈ **1.9726 m/s** | **531,743,306** |

这些数值按保存到四位小数的分季节 RMSE、以各季样本数加权平方后开根号得到，**不是本次重新推理的结果**。两份 u/v 综合结果几乎相同。风速大小 `sqrt(u²+v²)` 的误差与两个分量的综合误差不是同一指标。

权重路径相对于原模型目录。两份现存权重已在 CPU 上读取元信息，并逐一核对当前模型的参数键名及形状；参数总数与 state dict 元素总数一致。`2B` 文件夹是实验名称，不能作为参数量。该权重为 epoch 3、global step 28,047，验证联合损失 `0.05727983856331402`，这一 loss 不是 RMSE。

历史 CSV 没有保存 checkpoint 哈希或评估命令，目录对应关系不能作为权重与指标的严格绑定证据；尤其 `2B` 权重内的 `output_dir` 仍留有旧实验名称。这里分别报告**可核验的历史分数**和**可核验的现存权重参数量**，不把两者描述为本次重新评估闭环。原加载器的 `val` / `test` 都选取同一组评估分片，不能将 PPT 中相同数量的验证集和测试集解释成两个独立集合。详见 [结果口径与限制](docs/checkpoint_audit.md)。

- [32 份历史评估汇总](evidence/ranking.csv) / [机器可读结果](evidence/ranking.json)
- [风速最优记录关联权重核验](evidence/best_speed_checkpoint.json)
- [u/v 最优记录关联权重核验](evidence/best_uv_checkpoint.json)
- [25 份现存 checkpoint 元信息](evidence/checkpoint_inventory.json)
- [PPT 多时效、消融、基线、局地微调对比](docs/evaluation.md)

## 评估与局地微调摘要

| 场景 | 历史结果 | 数据与口径 |
|---|---|---|
| 成都单点多高度预测 | 风速大小 RMSE ≈ 2.0927 m/s | 12h 输入、未来 6h，905,940 样本；历史评估表汇总 |
| PPT 展示的主模型 | t+1 u/v RMSE = 1.2738 / 1.3678 m/s | 对应 `large_qres_tin12` 表；现存模型 5.317 亿参数 |
| 北京局地微调 | 风速 RMSE **2.4271 → 1.9462 m/s（−19.81%）** | 六时效总体；基座 5.317 亿参数，仅训练 1,842.8 万输出头 MLP 参数 |
| 北京局地训练后基线对比 | 本模型 1.9462，MLP 2.0069 m/s | 本模型比该表最优基线低约 3.02%；详细条件见实验文档 |

![局地微调结果](assets/results/local_finetuning.png)

[完整实验文档](docs/evaluation.md) 包含 PPT 的研究背景、预实验、多时效精度、消融表、基础/时间序列模型对比，以及北京微调前后逐高度、逐时效与基线结果。所有图片、CSV 和统计口径均随仓库保留；上述局地评估集合参与选模，不称独立盲测。

## 研究背景与设计目标

城市建筑、植被、水体和地形共同改变局地风况，温湿度等热力条件的影响也随环境和天气变化。不同高度的风既有关联，也有不同的近地摩擦影响；不同未来时效需要关注不同的历史变化。因此，本方法分别编码风速、热力状态和静态地貌，以风速为主查询自适应吸收条件信息，建模时间与高度耦合，再进行多时效联合预测。

```mermaid
flowchart LR
  W[历史 u/v] --> WE[WindEncoder]
  M[温度 / 湿度 / t2m] --> ME[MeteorologicalEncoder]
  L[LCZ 类别或邻域] --> TE[StaticTopographicEncoder]
  D[DEM 特征与邻域] --> TE
  WE --> F[风速自注意力 + 跨模态注意力 + 双门控]
  ME --> F
  TE --> F
  F --> E[时间–高度 RoPE 自注意力]
  E --> V[垂直层间注意力 + FFN]
  V --> O[各时效 query + 历史 cross-attention + 独立输出头]
  W --> A[最后观测锚点]
  A --> Y[未来 6 小时 × 6 高度 × u/v]
  O --> Y
```

## 九项机制：代码位置与核心思路

下表是本项目的设计与实现索引，不等同于已经完成文献层面的原创性认定。行号对应本仓库保留的原始源码。

| 设计 | 代码位置 | 核心思路与实现细节 |
|---|---|---|
| **温湿度等热力条件编码器** | [`MeteorologicalEncoder`](model.py#L331)，[`forward`](model.py#L347)；[温湿度读取](temperature_loader.py#L319) | 将各高度温度、相对湿度与广播到各高度的 `t2m` 拼成三通道，线性映射后分别做时间 `(3,1)` 与高度 `(1,3)` 的 depthwise 卷积，再加时/高可学习嵌入和 LayerNorm，输出 `T×H` 个动态热力 token。源文件把 `t2m` 称为“地表温度”，实际读取变量名为 `t2m`，文档按近地面温度描述。 |
| **静态地貌数据条件编码** | [`LCZPointEncoder`](model.py#L361)、[`LCZPatchEncoder`](model.py#L377)、[`DEMEncoder`](model.py#L399)、[`StaticTopographicEncoder`](model.py#L427)；[`DEMLoader`](dem_loader.py#L43) | LCZ 类别经 embedding，可选 3×3 邻域 CNN；DEM 的高程、坡度、粗糙度、坡向东/北分量和 TPI 经 MLP，可叠加高程邻域 CNN。两类特征分别生成多个有 token bias 的静态条件 token，再拼成地貌记忆库。**3×3 是栅格像元邻域，实际公里范围由栅格分辨率决定。** |
| **历史风速序列编码器** | [`WindEncoder`](model.py#L312) | 对每个历史时刻、每个高度的 `(u,v)` 做线性投影，加入时间与高度嵌入，展开为 `T×H` token 并归一化；保留时间—高度结构作为后续查询主干。 |
| **多模态气象变量融合** | [`ThermoTerrainWindModel.forward`](model.py#L931)、[`GatedFusionModule.forward`](model.py#L552)、[`GatedFusionBlock.forward`](model.py#L511) | 先分别编码历史风、热力状态与地貌。以风速 token 为 Q，以 `concat(热力 token, 地貌 token)` 为 K/V 做 cross-attention，将条件信息按当前风场相关性读入。静态地貌不被虚构为额外观测时间序列。 |
| **三模态门控融合机制** | [`GatedFusionBlock`](model.py#L470)，[双门控](model.py#L503)，[`AttentionResidual`](model.py#L243) | 三个模态各自全局池化后拼接，分别经两支 MLP+sigmoid 产生逐通道 `g_attn` 与 `g_ffn`，调节跨模态注意力和 FFN 的注入强度。残差支路还有逐头 sigmoid 门与 ReZero 系数。这里是**双分支逐通道门控**，不是对三个模态施加归一化 softmax 权重。 |
| **垂直层间注意力** | [`VerticalInterLayerAttention`](model.py#L581)，[`EncoderBlock`](model.py#L613) | 将 `(B,T×H,d)` 重排为 `(B×T,H,d)`，在同一时刻的六个高度之间单独执行多头注意力；加入可学习的每头高度对偏置。与覆盖整个时高序列的自注意力互补。 |
| **时间–高度旋转编码机制** | [`TimeHeightRoPE`](model.py#L160)，[`RoPEMultiheadAttention`](model.py#L268)，[高度位置构造](model.py#L882)，[`_wind_positions`](model.py#L912) | 将每个注意力头的特征子空间分给时间轴与高度轴，对 Q/K 分别旋转。时间取历史索引；高度使用真实米数归一化后的相对位置，因此 10→80 m 与 80→100 m 不会被视为等间距。用于风速自注意力与主编码器；跨模态注意力及独立垂直注意力没有套用该 RoPE。 |
| **面向多步预测的多时效自适应输出机制** | [`CrossAttnHorizonOutputHead`](model.py#L741)，[`MultiHorizonOutputHead`](model.py#L671)，[`build_output_head`](model.py#L845) | 最优记录关联配置采用 `cross_attn`：每个未来时效拥有 query 与 horizon embedding，分别读取各高度完整历史；共享可残差深堆的 MLP 主干，再接每时效独立头。`delta` 模式输出最后观测锚点加预测增量。另保留先时间池化的 `pooled` 版本与消融用简单输出头。 |
| **考虑物理一致性的抗平滑损失函数** | [`PhysicsConsistencyLoss`](losses.py#L90)，[各子损失](losses.py#L45)，[训练调用](train.py) | 联合逐时效加权 L1、时间差分 Smooth-L1、高度差分 Smooth-L1、强风条件 L1、单侧方差保持与时间 FFT 幅值 L1。兼顾数值误差、变化趋势、垂直结构、强风及短时波动，降低多步回归过平滑的倾向。它是软约束损失，不是求解流体方程的硬物理约束。 |

损失的实际形式：

```text
L = λ_base · L1_horizon
  + λ_tendency · SmoothL1(Δt prediction, Δt target)
  + λ_shear · SmoothL1(Δheight prediction, Δheight target)
  + λ_highwind · L1_on_highwind
  + λ_fluct · [mean(relu(var(target)-var(prediction)))
               + λ_spectral · L1(|rFFT(prediction)|, |rFFT(target)|)]
```

`shear_loss` 目前比较相邻高度层差分，**没有除以物理层间距**，不能称为严格的 `∂u/∂z` 约束。强风阈值在归一化尺度上计算；`WIND_SCALE=20` 时阈值 `0.6` 约等于 12 m/s。风速最优记录关联配置的四项辅助系数均为 `0.01`、频谱子系数 `0.01`、时效权重 `horizon_alpha=-0.8`；负值表示近期权重更高，不能按注释泛称该次训练“远期加权更高”。详见 [从权重提取的配置](configs/best_speed.yaml)。

## 输入、输出和数据划分

| 字段 | 张量形状 | 含义 |
|---|---|---|
| `hist_uv` | `(B,12,6,2)` | 历史 u/v，除以 20 m/s |
| `hist_trh` | `(B,12,6,2)` | 温度 `(K−273.15)/30`、相对湿度 `%/100` |
| `hist_t2m` | `(B,12,1)` | 近地面温度 `(K−273.15)/30` |
| `lcz_patch` | `(B,3,3)` | LCZ 整数类别；也支持点类别 `lcz` |
| `dem_feat` / `dem_patch` | `(B,6)` / `(B,3,3)` | 归一化地形特征与高程邻域 |
| `target_uv` / 模型输出 | `(B,6,6,2)` | 未来六个时效的六层 u/v；物理值需乘 20 |

成都数据读取、预处理和 HDF5 分片接口保留在 [`preprocess_chengdu.py`](preprocess_chengdu.py)、[`chengdu_dataset.py`](chengdu_dataset.py) 与 [`preprocessed_dataset.py`](preprocessed_dataset.py)。默认 `train_ratio=0.8` 在实现中产生月份边界 `round(12×0.8)=10`：每年 1–9 月训练，10–12 月评估；这不是随机 80/20 划分，也不是后来降尺度项目的“每月 1–25 日”方案。确切实验划分仍须与当次 HDF5 分片清单核对。

## 使用

建议 Python 3.10+。先安装适合本机 CPU/CUDA 的 PyTorch，再安装其余依赖；本次核心 CPU 检查环境为 PyTorch 2.10.0。`configs/default.yaml` 是便于试运行的小型配置，**不是上述 12.58 亿参数模型**。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke_test.py
python scripts/rebuild_ranking.py
```

将已授权的原始数据、LCZ/DEM 和 HDF5 缓存放在 `data/`，或通过 `--override paths.xxx=...` 指定路径。原始数据、预处理缓存和权重不包含在 Git 中。预处理示例：

```bash
python preprocess_chengdu.py \
  --chengdu-root /path/to/multi_model \
  --temperature-root /path/to/multi_model/temperature \
  --lcz-tif /path/to/lcz_probability_v3.tif \
  --output-dir ./data/preprocessed_chengdu_tin12 \
  --years 2020 2023 --tin 12 --tout 6 --train-ratio 0.8
```

训练与评估示例（**执行这些命令会启动计算**）：

```bash
python train.py --config configs/default.yaml

# 复用已留存权重评估；权重内 model_config 决定模型结构
python evaluate.py --config configs/best_speed.yaml \
  --checkpoint /path/to/checkpoints_fusion_large_2B_tin12/best.pth \
  --split test

# 从最优实验配置重新训练：需自行准备足够资源与数据
# torchrun --standalone --nproc_per_node=8 train.py --config configs/best_speed.yaml

# 仅 CPU 元信息、参数数目和结构核验，不运行推理
CUDA_VISIBLE_DEVICES='' python scripts/audit_checkpoint.py \
  /path/to/checkpoints_fusion_large_2B_tin12/best.pth
```

只加载可信来源的旧 checkpoint；其序列化包含 `ModelConfig` 对象，需要 `weights_only=False`。恢复模型时保留 checkpoint 内的输出头与残差开关；擅自打开 query/KV residual 会改变前向行为。

## 仓库内容与核验范围

```text
model.py / losses.py             模型与损失：九项设计的主索引
train.py / evaluate.py           原始训练和评估入口
config.py / configs/             配置解析、小模型及现存最优实验配置
*dataset.py / *loader.py         风廓线、热力条件与地形数据接口
scripts/                        CPU 冒烟、权重结构核验、历史分数汇总
results/                        PPT 表格、远端对比和局地微调结果
assets/                         架构、预测曲线与结果图
baselines/ / baselines_advanced/ 对比模型源码
finetune_region/                局地微调、预训练评估与微调评估源码
docs/                           背景、实验结果、checkpoint 核验说明
evidence/                       源文件清单、历史 CSV、核验 JSON
```

已通过核心小模型 CPU 前向/反向、各模态梯度和条件敏感性检查，两份关键权重的结构与参数计数核验，以及历史 RMSE 汇总交叉检查。没有重训、重跑全量评估或修改原训练任务。源码来源与 SHA256 见 [source_manifest.json](evidence/source_manifest.json)；[smoke_test.json](evidence/smoke_test.json) 只验证代码链路，不代表模型预测精度。
