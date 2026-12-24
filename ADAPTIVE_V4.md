# V4 单条 OD 流量预测

当前单流版本使用 `--variant continuous_lasc`，见[连续频谱校准与整模块对照](CONTINUOUS_LASC.md)。

后续的 `--variant selective_lasc` 见[选择性校准方法、实验和复现命令](SELECTIVE_LASC.md)。以下命令继续用于原 V4。

论文中的两个模块、框架图和单流消融结果见[方法与实验总结](ADAPTIVE_V4_SUMMARY.md)。

V4 接入 Memo 的 [run_train.py](run_train.py)，模型名称为 `adaptive_v4`。默认入口仍是原来的数据检查模式和 `dual_full_attention`。训练时同时指定 `--mode train --variant adaptive_v4`。无需加载项目以外的代码或数据。

## 训练与复核

以下两次训练各自只使用一条源到目的节点的流量序列。内置 Abilene 与 GÉANT 文件的默认列索引分别为 12 和 1，从 0 开始，与 DATP-Net 的单流对照对应。Abilene 文件存储的是原始值，所选列除以 3,000,000,000 后与原单列数据对应。

~~~powershell
Set-Location E:\Memo
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$common = @('--mode', 'train', '--variant', 'adaptive_v4', '--history', '96', '--horizon', '20', '--hidden-size', '256', '--batch-size', '32', '--epochs', '200', '--patience', '40', '--zero-is-missing', '--seed', '2026', '--device', 'cpu', '--output-dir', 'results/v4_integration')
& 'D:/Anaconda3/python.exe' run_train.py @common --dataset abilene
& 'D:/Anaconda3/python.exe' run_train.py @common --dataset geant
~~~

上述默认选列只对 `adaptive_v4` 的内置 Abilene（含 `abilene_raw`）和 GÉANT 生效。若要更换单条流，用 `--target-cols 3` 显式指定列。自定义 `--data-path` 沿用原模板的列设置，文件含多列时需指定一个列索引才能做单流实验。单列文件可直接读取。

模板默认将零值计为有效观测。命令中的 `--zero-is-missing` 沿用原 V4 的数据约定。可以增加 `--rounds 5` 连续运行 5 个种子。只检查数据时可用 `--mode audit` 替换 `--mode train`，输出的 `selected_variables` 应为 1。

### 改变步长和采样间隔

训练后使用同一组权重即可指定连续长度或任意正整数提前量。下面两条路径指向本次已完成的单列训练。若重新训练，替换为新生成的目录。

~~~powershell
$abileneRun = 'results/v4_integration/20261216-213006-abilene-adaptive_v4-seed2026-L96-H20-none-bdeaa60a'
$geantRun = 'results/v4_integration/20261216-213114-geant-adaptive_v4-seed2026-L96-H20-none-6846fc73'
& 'D:/Anaconda3/python.exe' -m script.predict_v4 --run-dir $abileneRun --origin 2399 --horizon 13
& 'D:/Anaconda3/python.exe' -m script.predict_v4 --run-dir $geantRun --leads 1 5 7 13 20 30 --save results/v4_future.npz
& 'D:/Anaconda3/python.exe' -m script.predict_v4 --run-dir $abileneRun --origin 2399 --interval-ratio 2 --leads 3 6 9
& 'D:/Anaconda3/python.exe' run_train.py --mode evaluate --predictions "$abileneRun/predictions.npz"
& 'D:/Anaconda3/python.exe' -m script.verify_hmm --runs $abileneRun $geantRun --output-dir results/v4_recheck
& 'D:/Anaconda3/python.exe' -m unittest discover -s tests -p test_adaptive_v4.py -k SingleFlowV4Test -v
~~~

- `--origin` 指定最后一个已知时间点，默认使用文件最后一行。原测试集首个起点为 2399。推理只使用起点及以前的历史。恢复时读取该次训练的配置、模型权重、训练集缩放值和列顺序。
- `--interval-ratio` 是当前采样周期与训练周期之比。原文件上使用 2 表示以起点为锚，每两点取一次。使用 `--data-path` 提供已重新采样的文件时，直接按新文件的行号读取。必须保持原始列顺序、宽度和流量单位。如果训练时提供了时间戳或掩码文件，替换输入时也需指定对应文件。
- `--save` 仅新建文件，已存在时会报错。结果包含 `prediction`、`target_indices`、`native_steps`、`extrapolated` 和列索引。超出训练覆盖距离的预测属于外推，检查外推标记后再使用。
- 比较两个同数据、同预测长度的运行时，使用 `run_train.py --mode compare --reference-predictions <固定阈值基线的 predictions.npz> --predictions <候选的 predictions.npz>`。原有 `script.verify_hmm --runs` 能复核所有固定阈值运行的通用指标。

## 模块与实验设置

| 文件 | 功能 |
|---|---|
| [configs/DualBranchConfig.py](configs/DualBranchConfig.py) | 沿用数据集路径、窗口参数和分区配置，声明 V4 对照版本 |
| [data_provider/DS_multivariate_level.py](data_provider/DS_multivariate_level.py) | 共用分区、观测掩码和历史特征，V4 依所选流训练段有效流量均值缩放，窗口开头缺失填 0 |
| [modules/AdaptiveTrafficForecast.py](modules/AdaptiveTrafficForecast.py) | 负责调用两个模块、相加、非负约束和兼容旧权重 |
| [layers/TemporalQueryDecoder.py](layers/TemporalQueryDecoder.py) | 共享时间查询解码模块，输出时域基准和历史表示 |
| [layers/LeadAwareSpectralCalibration.py](layers/LeadAwareSpectralCalibration.py) | 步长感知频谱校准模块，输出有界修正量和窗口统计 |
| [exp/exp_dual_branch.py](exp/exp_dual_branch.py) | 训练、早停、保存最佳模型与评测结果 |
| [script/predict_v4.py](script/predict_v4.py) | 从 Memo 保存目录加载预测，支持不同提前量和采样间隔 |
| [tests/test_adaptive_v4.py](tests/test_adaptive_v4.py) | 数据泄漏、查询一致性、梯度、消融、端到端训练与回放检查 |

单流输入形状为 `[B, L, 1, 6]`，输出为 `[B, H, 1]`。6 是模板的特征通道数，预测只读取历史流量和观测掩码。模型直接预测流量水平，无需相邻时刻差分或递推还原。阈值沿用模板的评估和样本筛选逻辑，不输入预测网络。

| `--ablation` | 模型 |
|---|---|
| none | 完整 V4，默认 |
| fixed | 固定时间常数 3、10、32 |
| global | 所有历史共享三个可学习时间常数 |
| time | 仅共享时域解码器 |
| spread | 用时间加权均方根和平均绝对偏差替代 DCT 频带 |
| fixedband | 保留自适应窗口，冻结分频参数，仍按预测步长分频 |

V4 使用掩码 L1、Adam、权重衰减 0.0001、dropout 0.3、梯度裁剪 1.0 和平台期学习率衰减。`--flow-loss` 仅供 HMM 模型使用。Memo 原模板默认历史 36、输出 6、隐藏维度 32。上一轮独立版使用 96、20、256，复核命令已显式指定。按 Memo 模板以验证集末步 MAE 选择最佳权重，并按原始单位逐步评价。独立版使用 4 个预测长度的平均聚合 RMSE 选权重。两种训练结果应按各自评价口径解释。

每次训练生成 `config.json`、`training_statistics.npz`、`best.pt`、`validation.csv`、`metrics.csv`、`predictions.npz`，固定阈值时另有 `early_warning.csv`。带频域分支的运行还在预测文件中保留原单位的 `baseline`、`correction` 以及各窗口的 `tau`、`effective_samples`。预测值等于基准加校准量后做非负截断。

## 单流验证

- [单列结果](results/v4_integration/comparison.csv) 使用种子 2026，两个数据集各 581 个测试窗口。Abilene 第 28 轮、GÉANT 第 1 轮取得最小验证末步 MAE。
- [回放记录](results/v4_integration/replay_checks.json) 核对了两个数据集、六种模型、三种采样间隔下的独立版权重，训练均值单位下最大绝对偏差约为 1.43 × 10⁻⁶。
- 拆分模块后，使用上述两份旧版 `best.pt` 回放全部 1,162 个窗口，原始单位的 23,240 个预测值与留存的 `predictions.npz` 逐项相同。两条流均通过默认选列、单轮训练、保存和加载检查。单轮训练仅用于验证程序。
- 在单流输入上，完整模型和五个消融版本均通过拆分前后的前向输出与梯度一致性检查，覆盖原采样间隔及其 0.5 倍、2 倍。
