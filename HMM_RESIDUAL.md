# HMM 与预测残差双分支流量矩阵预测

## 训练

在 PowerShell 中切换到项目根目录。本机带有 CUDA 版 PyTorch 的解释器是 `D:\Anaconda3\python.exe`。默认的 Python 3.12 没有安装 PyTorch。本次使用 Python 3.8.5、PyTorch 2.4.1+cu121、NumPy 1.23.5、tqdm 和一张 GTX 1650 Ti。

```powershell
Set-Location E:\Memo
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& D:\Anaconda3\python.exe run_train.py --mode train --dataset abilene --variant hmm_residual --epochs 20 --patience 5 --progress on
& D:\Anaconda3\python.exe run_train.py --mode train --dataset geant --variant hmm_residual --epochs 20 --patience 5 --progress on
```

原入口保留了默认的 `audit` 模式和 `dual_full_attention` 模型。训练新方案须指定 `--mode train --variant hmm_residual`。单次训练默认写入 `results/dual_branch` 下的独立目录。用 `--output-dir` 修改目录。先检查数据时把 `train` 改为 `audit`。若机器无 GPU，使用 `--device cpu`。

### 使用 Abilene 官方实测原值

`--dataset abilene` 和兼容别名 `--dataset abilene_raw` 均读取 [Abilene_12_12_3000.csv](datasets/Abilene/Abilene_12_12_3000.csv)。文件来自 [AbileneTM](https://www.cs.utexas.edu/~yzhang/research/AbileneTM/) 的 X01 全部 2016 步和 X02 前 984 步，每组 5 列只取第一列实测值。文件无表头，形状为 3000 × 144，每 5 分钟一行，每单位对应 100 字节。第 12×s+d 列表示从 s 到 d，索引从 0 开始。

```powershell
& D:\Anaconda3\python.exe run_train.py --mode train --dataset abilene_raw --variant hmm_residual --epochs 20 --patience 5 --progress on
```

**旧版兼容性**　该路径此前存放 GB/s 版本。原值文件的 SHA-256 为 `60c45ee480f2f12eb8c3638f62de7b7458f630f414c25c7595b436bd46c8762a`。使用新数据时请选择[原值实验](results/abilene_raw_20261215/)训练的权重和缩放参数。旧版 `hmm_validation` 的 Abilene 权重与当前文件的列序和单位不匹配，历史指标仍可从归档的 `predictions.npz` 复核。将原值每行恢复为 12 × 12 矩阵，转置后除以 3,000,000,000 即可得到旧版的数值和列序。原值的 MAE 和 RMSE 除以 375 即可换算为 kbps。

### 复现原有对照实验

用一条命令复现两套数据的完整对照实验，包括持续值、原模型、新模型以及去残差消融。每次训练创建独立目录，根目录下两份汇总 CSV 按本次实验更新。

```powershell
& D:\Anaconda3\python.exe -m script.verify_hmm --with-ablation --output-dir results\hmm_reproduction
```

只复核指定的历史结果时，用 `--runs` 传入各次实验的目录，无须重训。脚本检查数据文件哈希、OD 列顺序、真实目标、有效掩码、起点、固定阈值、六步指标、概率递推与融合公式。

```powershell
$runs = Get-ChildItem -LiteralPath results\hmm_validation -Directory | Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'predictions.npz') } | Select-Object -ExpandProperty FullName
& D:\Anaconda3\python.exe -m script.verify_hmm --runs $runs --output-dir results\hmm_recheck
& D:\Anaconda3\python.exe -m unittest discover -s tests -p test_hmm_residual.py -v
```

## 直接使用已训练的模型

以下命令读取已保存的 HMM、归一化参数、两路 GRU、转移预测头和外部概率校准系数。默认使用数据文件的最后一行作为预测起点。以第 3000 行为起点，得到对第 3001 至 3006 行的预测，这些未来行没有可用的真实标签。复核第一个测试窗口时加 `--origin 2399`，这里的索引从 0 开始。历史文件追加新观测后可使用 `--data-path` 指定包含完整历史的文件，须保持原有列序。

```powershell
$run = 'results\abilene_raw_20261215\20261215-154625-abilene-hmm_residual-seed17-huber-none-8cd59af8'
& D:\Anaconda3\python.exe -m script.predict_hmm --run-dir $run --save results\abilene_future.npz
& D:\Anaconda3\python.exe run_train.py --mode evaluate --predictions "$run\predictions.npz"
$run = 'results\hmm_validation\20261215-144220-geant-hmm_residual-seed17-huber-none-27a5382b'
& D:\Anaconda3\python.exe -m script.predict_hmm --run-dir $run --save results\geant_future.npz
```

`--save` 只创建新文件。再次保存时请选择新文件名。预测文件的 `matrix` 为 `[1,H,V,V]`，默认分别是 `[1,6,12,12]` 和 `[1,6,23,23]`。`prediction` 是同一结果展开后的 `[1,H,M]`。若只选择部分列，用 `columns` 定位各个 OD，没有完整矩阵输出。按 CSV 原始列序重排，节点编号和物理单位以原始数据说明为准。

## 模型和数据流

1. `data_provider/DS_multivariate_level.py` 复用原始接口，按时间划分 2100、300、600 步。默认历史 L=36，预测 H=6，步长为 1，共 2059、295、595 个窗口。验证和测试可以读取过去的观测，但预测目标全部落在本分区内。零值默认视为实际流量，空值有独立掩码。
2. `data_provider/hmm_features.py` 只用训练段拟合每个 OD 的两状态等方差高斯 HMM。以该列训练期正数中位数 s 缩放，取 u=log(1+x/s)。无正值时用其余有效列的尺度中位数，常数序列只使用常规状态。EM 可使用训练段后向递推，网络输入只使用前向滤波。观测缺失时按先验递推，历史流量沿用上一个有效值。时间段断开后重新初始化。
3. `modules/HMMResidualForecast.py` 输入 `[B,L,M,5]`。常规分支读取 u、观测标记 o、历史高负载概率 γ。高负载分支还读取正残差 r 与对数变化量 Δu。r 使用更新前的指数移动均值计算。注意力分数由末状态与历史状态的缩放点积，以及 γ、r、Δu 的可学习偏置相加得到，缺失位置权重为零。两路各自编码，在 OD 间共享参数。当前实现不显式建模跨 OD 空间关系。
4. 两路输出非负条件流量 μN 和 μH，联合预测逐步进入概率 a 和维持概率 b。以最后一个历史滤波概率初始化 p，递推 `p(h)=(1-p(h-1))*a(h)+p(h-1)*b(h)`。融合值为 `s*((1-p)*μN+p*μH)`。条件于起点常规，首次进入分布 `first_entry(h)=a(h)*prod(1-a(j), j<h)`，与 `no_entry` 相加共为 1。流量融合使用 p。
5. `exp/exp_dual_branch.py` 使用 AdamW、学习率 0.001、梯度裁剪 1.0。总损失为融合回归、两路条件回归的加权平均、状态交叉熵和成对转移交叉熵之和。条件回归分别由目标时刻的 1−γ、γ 加权。转移软标签取相邻状态对给定截至目标时刻观测的后验。未来软标签只进入训练损失。测试仅加载验证段末步 MAE 最低的权重。
6. `exp/hmm_alerts.py` 把潜在状态和外部告警分开。模型输入不含 P95。验证段前半用当前流量比、预测流量比、起点状态、当步状态概率及累计进入概率做逐步逻辑校准，后半以 F1 选告警线，跨越边界的目标窗口不参与这两项拟合。早停使用整段验证集。P95 为零的列在活动事件中单独评价。若验证段不足以校准，则只报告回归与风险排序。

## 参数和产物

| 参数 | 用途 |
|---|---|
| `--history 36 --horizon 6` | 历史与预测长度 |
| `--hmm-iterations 30 --ewma-alpha 0.2` | HMM 拟合轮数和均值更新系数 |
| `--flow-loss huber` | 默认使用 Smooth L1，切换为 `mse` 可复现平方损失版本 |
| `--ablation no_residual` | 在高负载编码和前兆偏置中同步置零正残差，保留 Δu |
| `--ablation no_bias` | 只移除可学习的注意力偏置 |
| `--ablation no_soft` | 移除分支条件回归损失，保留融合、状态与转移监督 |
| `--rounds 3 --seed 17` | 单独训练时连续使用 17、18、19 三个种子 |
| `--variant dual_full_attention --threshold-mode rolling` | 原滚动阈值对照，HMM 使用固定外部评价阈值 |

- `best.pt`、`training_statistics.npz`、`hmm.npz` 和 `calibration.npz` 保存推理所需的参数。`config.json` 保存数据来源、切分、哈希及运行配置。
- `predictions.npz` 保存逐窗口预测、真实流量、掩码、条件流量、状态概率、进入与维持概率，以及校准后的告警概率。`state_probability` 与 `probability` 分别对应隐状态和外部越阈事件。
- `metrics.csv` 每个预测步一行，训练控制台最后打印的是末步结果。`early_warning.csv` 比较窗口级排序与事件级召回。统一比较用未来最大预测流量除以该列训练 P95 的分数。
- `comparison.csv` 中 `all_mae`、`all_rmse` 汇总全部有效窗口、预测步和 OD。`last_mae` 只统计第 H 步。`warning_comparison.csv` 中的 `offline_topk` 使用同等告警数量的离线排名，实际部署参考 `early_warning.csv` 中验证段定线的 `validation_gate`，测试告警率可能变化。
