# 热力-地形引导的低空风速大模型

面向复杂城市环境的单点、多高度风速预测。模型结合历史风廓线、温湿度等热力条件与静态地貌，输入过去 **12 小时**，联合预测未来 **1–6 小时**、**10、80、100、160、220、300 m** 六个高度的 `u/v` 风分量。

[模型权重（Hugging Face）](https://huggingface.co/sdfwasdf/thermo-terrain-guided-low-altitude-wind-foundation-model) · [研究背景](docs/background.md) · [实验评估与对比](docs/evaluation.md) · [评估协议与参数量](docs/checkpoint_audit.md)

## t+1 预测结果

**未来第 1 小时（t+1）的风速 RMSE 为 1.4339 m/s，关联模型参数量为 531,743,306（约 5.317 亿）。** 该记录在现存 12h 输入、905,940 样本组的七份评估中最低，对应 `checkpoints_fusion_large_qres_tin12/best.pth`，配置见 [best_t1.yaml](configs/best_t1.yaml)。

以下指标均仅统计 **t+1**，汇总六个高度与全部评估样本；不对未来六个时效取平均。

| 场景 | 风速 RMSE（m/s） | 风速 MAE（m/s） | 参数量 |
|---|---:|---:|---:|
| 成都单点多高度预测 | **1.4339** | **0.7189** | 531,743,306 |
| 北京局地适配前 | 1.5410 | 1.1612 | 531,743,306 |
| 北京局地微调后 | **1.4129** | **1.0456** | 531,743,306 |

成都 t+1 的 **u/v RMSE 分别为 1.2738 / 1.3678 m/s**。北京局地微调仅更新输出头 MLP 的 **18,427,950 个参数（约 3.47%）**，风速 RMSE 降低 **8.31%**；相较同表最优局地训练基线 MLP（1.4280 m/s），RMSE 降低 **1.06%**。成都仿真与北京实测为不同数据域，分别报告。

![北京局地微调 t+1 结果](assets/results/local_finetuning.png)

指标取自留存评估 CSV，参数量经现存 checkpoint 结构核验；未重新进行全量推理。局地评估集合参与模型选择，详细统计定义与实验边界见 [评估协议](docs/checkpoint_audit.md)。可下载 [t+1 模型记录](results/t1/main_models.csv)、[局地基线对比](results/t1/local_baselines.csv) 与 [分高度结果](results/t1/local_by_height.csv)。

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

以下列出九项关键机制的代码位置与核心思路。

| 设计 | 代码位置 | 核心思路与实现细节 |
|---|---|---|
| **温湿度等热力条件编码器** | [`MeteorologicalEncoder`](model.py#L331)，[`forward`](model.py#L347)；[温湿度读取](temperature_loader.py#L319) | 将各高度温度、相对湿度与广播到各高度的 `t2m` 拼成三通道，线性映射后分别做时间 `(3,1)` 与高度 `(1,3)` 的 depthwise 卷积，再加时/高可学习嵌入和 LayerNorm，输出 `T×H` 个动态热力 token。源文件把 `t2m` 称为“地表温度”，实际读取变量名为 `t2m`，文档按近地面温度描述。 |
| **静态地貌数据条件编码** | [`LCZPointEncoder`](model.py#L361)、[`LCZPatchEncoder`](model.py#L377)、[`DEMEncoder`](model.py#L399)、[`StaticTopographicEncoder`](model.py#L427)；[`DEMLoader`](dem_loader.py#L43) | LCZ 类别经 embedding，可选 3×3 邻域 CNN；DEM 的高程、坡度、粗糙度、坡向东/北分量和 TPI 经 MLP，可叠加高程邻域 CNN。两类特征分别生成多个有 token bias 的静态条件 token，再拼成地貌记忆库。**3×3 是栅格像元邻域，实际公里范围由栅格分辨率决定。** |
| **历史风速序列编码器** | [`WindEncoder`](model.py#L312) | 对每个历史时刻、每个高度的 `(u,v)` 做线性投影，加入时间与高度嵌入，展开为 `T×H` token 并归一化；保留时间—高度结构作为后续查询主干。 |
| **多模态气象变量融合** | [`ThermoTerrainWindModel.forward`](model.py#L931)、[`GatedFusionModule.forward`](model.py#L552)、[`GatedFusionBlock.forward`](model.py#L511) | 先分别编码历史风、热力状态与地貌。以风速 token 为 Q，以 `concat(热力 token, 地貌 token)` 为 K/V 做 cross-attention，将条件信息按当前风场相关性读入。静态地貌不被虚构为额外观测时间序列。 |
| **三模态门控融合机制** | [`GatedFusionBlock`](model.py#L470)，[双门控](model.py#L503)，[`AttentionResidual`](model.py#L243) | 三个模态各自全局池化后拼接，分别经两支 MLP+sigmoid 产生逐通道 `g_attn` 与 `g_ffn`，调节跨模态注意力和 FFN 的注入强度。残差支路还有逐头 sigmoid 门与 ReZero 系数。这里是**双分支逐通道门控**，不是对三个模态施加归一化 softmax 权重。 |
| **垂直层间注意力** | [`VerticalInterLayerAttention`](model.py#L581)，[`EncoderBlock`](model.py#L613) | 将 `(B,T×H,d)` 重排为 `(B×T,H,d)`，在同一时刻的六个高度之间单独执行多头注意力；加入可学习的每头高度对偏置。与覆盖整个时高序列的自注意力互补。 |
| **时间–高度旋转编码机制** | [`TimeHeightRoPE`](model.py#L160)，[`RoPEMultiheadAttention`](model.py#L268)，[高度位置构造](model.py#L882)，[`_wind_positions`](model.py#L912) | 将每个注意力头的特征子空间分给时间轴与高度轴，对 Q/K 分别旋转。时间取历史索引；高度使用真实米数归一化后的相对位置，因此 10→80 m 与 80→100 m 不会被视为等间距。用于风速自注意力与主编码器；跨模态注意力及独立垂直注意力没有套用该 RoPE。 |
| **面向多步预测的多时效自适应输出机制** | [`CrossAttnHorizonOutputHead`](model.py#L741)，[`MultiHorizonOutputHead`](model.py#L671)，[`build_output_head`](model.py#L845) | t+1 主结果关联配置采用 `cross_attn`：每个未来时效拥有 query 与 horizon embedding，分别读取各高度完整历史；共享可残差深堆的 MLP 主干，再接每时效独立头。`delta` 模式输出最后观测锚点加预测增量。另保留先时间池化的 `pooled` 版本与消融用简单输出头。 |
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

`shear_loss` 目前比较相邻高度层差分，**没有除以物理层间距**，不能称为严格的 `∂u/∂z` 约束。强风阈值在归一化尺度上计算；`WIND_SCALE=20` 时阈值 `0.6` 约等于 12 m/s。t+1 主结果关联配置的四项辅助系数均为 `0.01`、频谱子系数 `0.01`、时效权重 `horizon_alpha=-0.8`；负值表示近期权重更高，不能按注释泛称该次训练“远期加权更高”。详见 [从权重提取的配置](configs/best_t1.yaml)。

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

## 下载模型权重

[t+1 主结果关联模型已发布至 Hugging Face](https://huggingface.co/sdfwasdf/thermo-terrain-guided-low-altitude-wind-foundation-model)。提供约 **2.13 GB** 的 `model.safetensors`、模型配置、原生 PyTorch 加载代码和 SHA256 校验信息。全部 **531,743,306** 个参数以原始 float32 精度导出，逐张量数值与原 checkpoint 完全一致；不包含优化器状态。

```bash
pip install huggingface_hub safetensors
hf download sdfwasdf/thermo-terrain-guided-low-altitude-wind-foundation-model --local-dir ./wind-model
cd wind-model
python -c "from load_model import load_model; model = load_model('.'); print(sum(p.numel() for p in model.parameters()))"
```

完整输入示例见 [模型说明与加载示例](https://huggingface.co/sdfwasdf/thermo-terrain-guided-low-altitude-wind-foundation-model#下载与加载)。这份权重是成都预训练模型，局地微调结果对应另一份权重。

## 使用

建议 Python 3.10+。先安装适合本机 CPU/CUDA 的 PyTorch，再安装其余依赖；本次核心 CPU 检查环境为 PyTorch 2.10.0。`configs/default.yaml` 是便于试运行的小型配置，**不是上述 5.317 亿参数模型**。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke_test.py
python scripts/build_t1_results.py
python scripts/plot_results.py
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
python evaluate.py --config configs/best_t1.yaml \
  --checkpoint /path/to/checkpoints_fusion_large_qres_tin12/best.pth \
  --split test

# 从 t+1 主结果关联配置重新训练：需自行准备足够资源与数据
# torchrun --standalone --nproc_per_node=8 train.py --config configs/best_t1.yaml

# 仅 CPU 元信息、参数数目和结构核验，不运行推理
CUDA_VISIBLE_DEVICES='' python scripts/audit_checkpoint.py \
  /path/to/checkpoints_fusion_large_qres_tin12/best.pth
```

只加载可信来源的旧 checkpoint；其序列化包含 `ModelConfig` 对象，需要 `weights_only=False`。恢复模型时保留 checkpoint 内的输出头与残差开关；擅自打开 query/KV residual 会改变前向行为。

## 仓库内容与核验范围

```text
model.py / losses.py             模型与损失：九项设计的主索引
train.py / evaluate.py           原始训练和评估入口
config.py / configs/             配置解析、小模型及现存最优实验配置
*dataset.py / *loader.py         风廓线、热力条件与地形数据接口
scripts/                        CPU 冒烟、权重结构核验、历史分数汇总
results/                        t+1 汇总、基线对比和局地微调结果
assets/                         架构、预测曲线与结果图
baselines/ / baselines_advanced/ 对比模型源码
finetune_region/                局地微调、预训练评估与微调评估源码
docs/                           背景、实验结果、checkpoint 核验说明
evidence/                       源文件清单、历史 CSV、核验 JSON
```

已通过核心小模型 CPU 前向/反向、各模态梯度和条件敏感性检查，两份关键权重的结构与参数计数核验，以及历史 RMSE 汇总交叉检查。没有重训、重跑全量评估或修改原训练任务。源码来源与 SHA256 见 [source_manifest.json](evidence/source_manifest.json)；[smoke_test.json](evidence/smoke_test.json) 只验证代码链路，不代表模型预测精度。
