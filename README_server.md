# LeadSpec 服务器实验

本地与服务器可以通过 GitHub 同步代码，无需打包。默认运行从两条原始流量序列重新训练全部论文模型，仅在同一次运行内部共享相同预测。无需另装 DATP-Net 工程。

## 同步代码和检查输入

本地提交并推送代码后，在服务器已有仓库中执行以下命令。

```bash
cd ~/mkw/LeadSpec
git pull --ff-only
git log -1 --oneline
ls -l datasets/LeadSpecReplay/{abilene,geant}.csv datasets/LeadSpecPaper/abilene_later.npz
```

仓库的 `.gitignore` 排除了数据集。上面三份文件已存在且通过预检时，后续只需拉取代码。若服务器缺少文件，请从本地 `E:\Memo` 按相同相对路径单独复制缺少的文件，保留原始字节。无需复制历史预测和训练日志。

如果服务器尚未放置任何输入，可在本地 PowerShell 中使用下面的命令。将第一行改为平时登录服务器使用的 SSH 目标。已有文件时先检查，避免覆盖。

```powershell
$server = 'xuke@CUDA12-1-T640-GPU1'
Set-Location -LiteralPath 'E:\Memo'
ssh $server 'cd ~/mkw/LeadSpec && mkdir -p datasets/LeadSpecReplay datasets/LeadSpecPaper'
scp ./datasets/LeadSpecReplay/abilene.csv ./datasets/LeadSpecReplay/geant.csv "${server}:mkw/LeadSpec/datasets/LeadSpecReplay/"
scp ./datasets/LeadSpecPaper/abilene_later.npz "${server}:mkw/LeadSpec/datasets/LeadSpecPaper/"
```

## 在 Linux 服务器运行

建议 Python 3.10 或 3.11，先激活装有 CUDA 版 PyTorch 的环境。建议预留 45 GB 磁盘。若环境中已有配套的 CUDA 版 PyTorch，安装以下依赖会沿用符合条件的版本。

```bash
cd ~/mkw/LeadSpec
export PYTHON="$(type -P python3 || type -P python)"
"$PYTHON" -m pip install -r requirements_server.txt
bash run_all.sh --device cuda:0 --plan
```

脚本优先使用显式指定的 `PYTHON`，否则依次查找当前虚拟环境、已激活的 Conda 环境、`python3`、`python`。控制台首行记录实际解释器路径。若当前环境没有安装 PyTorch，先激活服务器上已有的训练环境再检查。可以将 `PYTHON` 设为该环境的 Python 绝对路径。预检成功会显示 GPU 名称、任务总数和 `Data and imports OK`，不会创建训练目录。

若旧版入口提示 `exec: python: not found`，可在原目录执行 `export PYTHON=python3`，再执行上面的预检。若只有 `python` 命令，请先激活对应环境，改为 `export PYTHON=python`。切换环境后需要重新设置 `PYTHON`，也可用 `unset PYTHON` 让新版脚本自动查找。若只发生解释器找不到的错误，训练尚未开始，可以继续使用原定的新目录。

开始正式实验。以下命令会在断开 SSH 后继续运行。目录名 `results/full_01` 必须尚未使用。脚本会自动创建该目录。每次重新从头运行时给一个新的目录名。前台运行可直接执行 `bash run_all.sh --device cuda:0 --run-dir results/full_01`。二选一即可。

```bash
nohup bash run_all.sh --device cuda:0 --run-dir results/full_01 > full_01.console.log 2>&1 &
echo $!
```

查看进度、各次训练和阶段指标。

```bash
tail -f full_01.console.log
cat results/full_01/progress.json
tail -n 30 results/full_01/logs/01_main.log
ls results/full_01/tables/
```

同一运行中断后使用下面的命令。暂停前已写完且校验通过的训练分区会跳过，中断时尚未写完的那次训练将从该分区的第一轮开始。程序会锁定输出目录以避免两个进程并行写入。同一目录续跑时不重复传入模型列表或训练参数，保持代码、数据和运行环境版本一致。

```bash
nohup bash run_all.sh --device cuda:0 --resume results/full_01 >> full_01.console.log 2>&1 &
```

完成以 `SUCCESS.json` 中的 `status=COMPLETE`、`profile=FULL`、`jobs=560` 为准。某个任务报错时其余独立任务继续，最后返回非零状态，错误见 `progress.json` 与 `logs/00_run.log`。全部任务成功才生成整套汇总。若在创建运行配置前报错，检查控制台并换新目录启动。可用独立的逐目标循环复核全部原始窗口和主指标。

```bash
cat results/full_01/SUCCESS.json
cat results/full_01/tables/table_II_III_check.json
"${PYTHON:-python3}" -B tests/verify_paper_results.py results/full_01
```

## 选项

- `bash run_all.sh --device cuda:0 --smoke` 跑通真实数据流。覆盖全部主干、两个网络和两种长度，每次训练仅 1 个种子、1 个批次，TimesNet 缩小到 16 维、前馈层 32 维，错位实验减少排列数。验证集、测试集与后续时段仍完整读取。标记为 `SMOKE_NOT_FOR_PAPER`，不能用作论文结果。
- `--compact` 适合磁盘有限的服务器，保留全部预测、校准系数及 TQD 主模型最佳权重，其余模型会在内存中恢复最佳状态后输出预测。默认保存每个训练分区的最佳权重。按参数量估计完整权重约 30 GB，另需预留预测与输出空间。
- `--device cuda:0` 明确使用第一个可见 GPU。若 GPU 不可用，直接报错。可在命令前设置 `CUDA_VISIBLE_DEVICES=2` 选择物理 GPU 2。默认 `auto` 自动选择 GPU 或 CPU。全量实验建议使用 GPU。若只做调试，可选 `--models TQD PatchTST`，只会生成对应实验，单独标记为子集。
- 脚本在项目根目录运行。等价 Python 入口是 `python3 -B -u run_train.py --mode leadspec-paper --device cuda:0`，其余选项通用。完整 Memo 工程中的旧训练模式继续保留。
- `--plan` 仅检查数据校验值、依赖和任务规模。未指定目录时，正式实验与自检分别创建 `results/leadspec_server/run_时间戳` 和 `results/leadspec_server/smoke_时间戳`。

## 固定实验方案

- 数据为 DATP-Net 主表使用的 Abilene 和 GEANT 各 3,000 个采样值。历史长度 96，预测长度 5、20。按零基下标区间 [0,2100)、[2100,2400)、[2400,3000) 划分训练、验证、测试。主实验为 clean 条件。输入按训练前缀的正观测均值缩放，缺失历史仅用窗口内过去观测前向填补，训练仅用有效标签，输出截为非负。
- 基础模型有 TQD、DLinear、PatchTST、NLinear、iTransformer、HMformer、PMDformer、FeTS、FEDformer、WPMixer、P-sLSTM、xLSTMTime、xLSTM-Mixer、TimesNet。前七个主干做配对校准。所有模型默认使用种子 2026 到 2035。通用主干 d_model 取 256。TQD 隐层为 256，Dropout 为 0.3。线性模型没有隐藏宽度，xLSTMTime 与 xLSTM-Mixer 使用模型自带的 256 维结构。逐模型参数、实际运行环境和输入文件签名记录在 protocol.json。
- Adam 初始学习率 0.0005，权重衰减 0.0001，批大小 32，训练有效目标 L1，梯度裁剪 1，验证集按目标时刻对齐后的 RMSE 用于调度和早停。调度耐心值 8、衰减因子 0.5，最多 200 轮，连续 40 轮无改善早停。每次改进都会克隆最佳状态，预测前重新载入，不使用最后一轮替代。
- 14 个主干 × 2 个网络 × 2 种长度 × 10 个种子 = 560 个主任务。前七个主干另在训练段 [900,1300)、[1300,1700)、[1700,2100) 做样本外预测，每个区间只使用此前的历史训练辅助模型，并留出前缀末尾 150 个点验证。共 840 次辅助训练，总计 1,400 次拟合。主表和跨主干表复用完全相同的主干初值。
- 保留共享频域参照和四系数非对称残差校准。各折单独拟合再均值，参数顺序为水平截距、局部截距、水平斜率、局部斜率。论文模型固定 c=2、λ=0.0003、M=3。另存验证网格排名，若新排名改变，也不会自动修改定版设置。
- 主评价先在每个网络、预测长度、种子内，将指向同一真实目标时刻的全部可用滚动预测等权平均，再计算原始流量尺度的 NMAE、NRMSE、去均值 COS。NMAE 与 NRMSE 分别使用误差 L1、L2 范数除以真值对应范数。COS 先将两条对齐曲线分别去均值。各分母加 1e-8。5 步与 20 步分别有 596 和 581 个测试窗口，各计 600 个目标。网络内先平均各种子指标，再取两网络等权均值，误差降幅使用未舍入数值计算。
- 跨时段只使用冻结的 Abilene 模型。数据包保存 X02 到 X24 所需的原始流量列与去重后的周内起点。每周单独构造历史、对齐目标。周内历史零值沿用原输入处理，真实零流量目标均参与评测。尾段 1,032 个目标，后续各周合计 41,472 个目标。先合并同一时段的逐周对齐结果，再计算种子指标。

## 日志和结果

所有文件都在本次运行目录内。每个实验单独写入日志，含逐种子运行记录及最终汇总。CSV 保存完整精度。

| 日志 | 主要结果文件 | 内容 |
| --- | --- | --- |
| logs/00_run.log | protocol.json、progress.json、SUCCESS.json | 配置、总进度、报错 |
| logs/train/模型名.log | jobs/模型/网络/H长度/seed种子/各训练分区/ | 训练损失、验证 RMSE、早停、最佳权重和预测 |
| logs/01_main.log | tables/main_by_network.csv、main.csv | 主预测，含基础模型与定版 LeadSpec |
| logs/02_transfer.log | tables/transfer.csv、table_II_III_check.json | 七个主干配对结果、误差降幅及两表逐种子一致性 |
| logs/03_cross_period.log | tables/later.csv、weekly.csv | 后续时段验证、逐周结果 |
| logs/04_ablation.log | tables/ablation.csv | 组件消融 |
| logs/05_step_weights.log | tables/weights.csv、curves_by_network.csv | 步长权重组合与权重曲线 |
| logs/06_misalignment.log | tables/order.csv、permutations.csv、运行根目录 orders.csv | 错位后保留系数及重新拟合 |
| logs/07_sensitivity.log | tables/sensitivity.csv、subsets.csv | c、λ、M，按种子配对重采样 10,000 次 |
| logs/08_diagnostics.log | tables/diagnostic.csv、fixed_lead.csv | NMAE 抵消量分解和单独标注的固定提前量诊断 |
| logs/09_validation.log | tables/validation_ranking.csv、validation.csv | 仅使用验证集的网格核查 |

每项还会生成 `*_per_seed.csv` 和 `*_by_network.csv`。错位实验先对每个排列计算网络等权均值，再在排列之间统计均值和总体标准差。5 步覆盖全部 119 个非原序排列及其中 23 个首步不动排列。20 步抽取 200 个随机排列和 50 个首步不动排列，另加逆序与左移。

每个任务的 `aligned.npz` 保存原始尺度的预测窗口、目标时刻、覆盖次数、真值、主干初值与适用的校准输出。TQD 的 `readouts.json` 存储组件消融的系数。分区下 `pred.npz` 保存归一化预测、验证序列、缩放因子和训练曲线。CSV 的 `fixed_lead` 只用于诊断。主表与跨主干表一致性检查不通过时，程序会报错并停止发布完整标记。
