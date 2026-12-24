# 单条 OD 流量预测中的连续频谱校准

**一项贡献，一个消融。** 固定同一套时域预测权重，仅加入连续频谱校准模块后，Abilene、GÉANT 两条流的平均聚合 NMAE 从 0.51024 降到 0.50273，相对下降 1.47%。聚合 NRMSE 下降 0.97%。每个起点单独评分时，NMAE 改善很小，NRMSE 略有上升。

## 论文贡献表述

> 针对单条网络流量中波动的持续性随历史片段和预测距离变化、固定校准强度难以兼顾单次预测与滚动预测的问题，我们提出基于谱相关的连续校准模块。该模块从同一份历史频谱提取带方向的快慢波动，估计目标步长对应的时滞相关强度，并据此连续调整时域预测的修正量。所有预测步长共享一套参数，无需划分流量状态或设置开关阈值。

~~~mermaid
flowchart LR
    X["单条流的历史观测"] --> T["时域预测 TQD"]
    Q["预测步长 h"] --> T
    X --> S["连续频谱校准"]
    Q --> S
    T -->|"基准 B"| S
    T -->|"基准 B"| P(("＋"))
    S -->|"修正量 Δ"| P
    P --> Y["非负流量预测"]
~~~

[时域预测](layers/TemporalQueryDecoder.py) 和 [连续频谱校准](layers/ContinuousLASC.py) 各自封装。论文主图保留这两个模块。校准模块的输入是历史流量、观测掩码、时域基准和目标步长，输出只有一个用于预测的修正量。模型直接预测流量水平，全程不做相邻时间差分。

## 为什么同一个步长也能有不同修正

历史流量在某个滞后下相关性强，表示当前窗口在这一距离上存在比较明显的结构。模块用这种强度平衡两项误差目标。以 Abilene 的第 5 步为例，测试窗口中该权重的第 10、第 50 和第 90 百分位分别为 0.005、0.080 和 0.268。即便预测距离相同，权重也随历史变化。它不表示预测正确的概率。

令 \(C_k\) 表示去均值历史的非直流 DCT-II 系数。对原采样间隔上的第 \(h\) 步，\(\omega_k=\pi k/L\)。模块使用下式计算谱相关权重和预测值。

\[
w_h=\left(\frac{\sum_{k>0}C_k^2\cos(\omega_k h)}{\sum_{k>0}C_k^2}\right)^2,\quad
\Delta_h=(1-w_h)d^{\mathrm{单次}}_h+w_h d^{\mathrm{聚合}}_h,\quad
\widehat y_{t+h}=\mu\max(0,B_h+\Delta_h).
\]

两项修正由同一个 \(6\times2\) 系数矩阵算出。第一列拟合每次发出预测时的误差，第二列拟合把同一目标时刻的多次预测平均后的误差。推理只需当前窗口。\(w_h\) 由当前频谱直接计算，越接近 1 越侧重聚合修正，越接近 0 越侧重单次修正。两个方向均可正可负，也可以互相抵消。常量历史的修正为零。

## 主实验

同一数据集只使用一条 OD 序列。Abilene 取列索引 12，GÉANT 取 1，从 0 开始。历史 96 步，统一训练到 20 步，按 5、10、15、20 步评分。原始 3,000 点依时间划为 2,100 / 300 / 600 点。每条流使用 2026–2030 五个种子的原纯时域权重。校准仅拟合训练段，时域权重固定。比较单位为数据集、预测长度和种子的组合，取等权平均。

| 方法 | 聚合 NMAE ↓ | 聚合 NRMSE ↓ | COS ↑ | 窗口 NMAE ↓ | 窗口 NRMSE ↓ |
|---|---:|---:|---:|---:|---:|
| 纯时域 TQD | 0.510236 | 0.615809 | 0.545448 | 0.540574 | 0.653916 |
| TQD + 连续频谱校准 | **0.502729** | **0.609859** | **0.561839** | **0.539817** | 0.654870 |

聚合口径把不同起点指向同一时刻的有效预测取平均，再计算误差。平均前的单次预测则按窗口评分。40 组配对的两项聚合误差均降低，逐窗口 NMAE 有 28 组降低，逐窗口 NRMSE 有 13 组降低。只取各预测长度的最后一步，NMAE 从 0.612649 降至 0.610607，NRMSE 从 0.719292 升至 0.719761。结论主要适用于会重复更新同一目标时刻预测的场景。

| 流 | 长度 | 基准 NMAE | 加模块 NMAE | 相对降低 | 基准 NRMSE | 加模块 NRMSE |
|---|---:|---:|---:|---:|---:|---:|
| Abilene | 5 | 0.50429 | 0.49181 | 2.47% | 0.57482 | 0.56271 |
| Abilene | 10 | 0.57445 | 0.56584 | 1.50% | 0.65615 | 0.64828 |
| Abilene | 15 | 0.61210 | 0.60502 | 1.16% | 0.69666 | 0.69112 |
| Abilene | 20 | 0.64162 | 0.63498 | 1.03% | 0.72179 | 0.71759 |
| GÉANT | 5 | 0.39421 | 0.38672 | 1.90% | 0.51737 | 0.51065 |
| GÉANT | 10 | 0.43372 | 0.42696 | 1.56% | 0.56662 | 0.56153 |
| GÉANT | 15 | 0.45425 | 0.44832 | 1.31% | 0.59020 | 0.58649 |
| GÉANT | 20 | 0.46725 | 0.46217 | 1.09% | 0.60286 | 0.60051 |

**跨时段复核。** 冻结权重和缩放量，在同一条 Abilene 流的 X06–X20 这 15 周中，聚合 NMAE 从 0.63457 降至 0.62472，X22–X24 另 3 周从 0.49807 降至 0.49021。18 周均低于对应的时域结果。主测试和这些时段在先前版本中已被观察过，属于重复基准和跨时段复核。选择方法时比较过多项验证集方案，未用本轮测试结果重新调参。

[主表](results/continuous_lasc_single/test_macro.csv) · [分流结果](results/continuous_lasc_single/test_per_flow.csv) · [分长度结果](results/continuous_lasc_single/test_per_horizon.csv) · [逐种子记录](results/continuous_lasc_single/test_per_seed.csv) · [跨时段](results/continuous_lasc_single/external_periods.csv) · [逐周](results/continuous_lasc_single/external_weeks.csv)

## 附录 · 实现、局限与复现

**实现细节。** 历史按训练段正值均值 \(\mu\) 缩放，缺失在窗口内按上一个观测值填补。最后一个点缺失或观测少于两个时，保留基准。取慢频响应 \(1/(1+q\omega_k^2)\) 和其互补快频响应，各自重建到历史末端得到两个带方向的数值。再与对数预测距离、末次流量相对时域基准的偏离分别相乘，构成六项特征。距离使用训练跨度作尺度，与这次一共查询多少步无关。每列系数采用平滑绝对误差和岭正则，以迭代重加权最小二乘拟合。单项修正上限是归一化量 \(0.15(B_h+0.1)\)。新版本允许修正第一步。实现中的谱权重对应历史序列偶延拓后的时滞相关系数平方，负相关也可能获得高权重。零能量时作数值保护。

**内部对照。** 固定各取一半的权重时，聚合 NMAE 为 0.500821，窗口 NMAE 为 0.540736。只用聚合目标时，聚合 NMAE 更低，达到 0.493640，但窗口 NMAE 退化至 0.546576。上一版八状态的两项数值为 0.499280 和 0.540572。连续方案取消了离散分组，逐窗口 NMAE 略好于上一版，聚合 NMAE 略差。当前证据支持整个模块相对纯时域的聚合改善，尚不足以主张连续加权本身最优。

**不确定性。** 用长度 48 的循环时间块进行 4,000 次配对重采样。每条流内各模型、预测长度和种子使用相同的时间索引。纯时域减完整模块的聚合 NMAE 差为 0.00751，95% 百分位区间为 [0.00524, 0.01016]。若只把连续权重替换成各步训练均值，差值为 0.00051，区间 [−0.00041, 0.00127]。同一测试集上不同长度和种子共享真实值，不宜将 40 组视为独立数据。详见[配对重采样](results/continuous_lasc_single/block_bootstrap.csv)。

**贡献边界。** [Autoformer，NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/bcc0d400288793e8bdcd7c19a8ac0c2b-Abstract.html) 已利用自相关建模子序列依赖，[FilterNet，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6323d96f79d5d49e0d3fc88835c082cd-Abstract-Conference.html) 已研究上下文相关的频率滤波，[EPOC 预印本](https://arxiv.org/abs/2609.30929) 已用先前误差块的 DCT 表示进行在线修正。本工作的候选差异是用当前输入的同一份频谱同时提取带方向的末端响应和目标步长相关强度，后者连续协调单次与同目标聚合两种误差。检索未证明首创性。

**入口。** [run_train.py](run_train.py) 支持直接训练和复用纯时域权重。未传入既有权重时，按 Memo 模板用验证末步 MAE 选取时域权重。复现实验使用原先按四个预测长度的聚合 RMSE 选出的纯时域权重。各运行目录保存配置、训练缩放量、模型、十二项系数和预测记录。旧版代码和结果继续保留，用于复核。

~~~powershell
Set-Location E:\Memo
$py = 'D:/Anaconda3/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$ref = 'C:/Users/ASUS/Documents/ChatGPT/网络流量时序预测/OD流量时频预测/DATP对照实验/自适应时频V4'
$matrix = 'C:/Users/ASUS/Documents/ChatGPT/网络流量时序预测/AbileneTM/derived/Abilene_realOD_24weeks.npz'
$out = 'results/continuous_lasc_single'
$run = "$out/runs/20261218-152336-abilene-continuous_lasc-seed2026-L96-H20-none-df17942f"

# 用保存的 Abilene 单流模型查询多个提前量
& $py -m script.predict_v4 --run-dir $run --origin 2399 --leads 1 5 10 15 20

# 单次拟合连续频谱校准模块
& $py run_train.py --mode train --variant continuous_lasc --dataset abilene --history 96 --horizon 20 --hidden-size 256 --batch-size 32 --seed 2026 --zero-is-missing --device cpu --time-checkpoint "$ref/runs/time/Abilene/2026/best.pt"

# 在新目录复现两条流的五种子对照和跨时段结果
$new = 'results/continuous_replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
& $py -m script.compare_continuous_lasc --reference-dir $ref --output-dir $new
& $py -m script.evaluate_lasc_periods --output-dir $new --matrix $matrix
& $py -m unittest discover -s tests -p test_continuous_lasc.py -v
~~~

[校准拟合](exp/exp_continuous_lasc.py) · [实验脚本](script/compare_continuous_lasc.py) · [复核脚本](script/evaluate_lasc_periods.py) · [权重清单](results/continuous_lasc_single/manifest.json) · [测试](tests/test_continuous_lasc.py)
