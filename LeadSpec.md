# LeadSpec 网络流量预测

LeadSpec 使用时域查询解码器 TQD 生成基准预测，再通过步长感知频域平滑与双残差校准得到最终预测。项目统一从 [run_train.py](run_train.py) 启动。此次更名保留了旧版的权重、数据划分、预处理和评价方法。

## 在本机运行

本机的 Anaconda 环境已安装 PyTorch。以下 PowerShell 命令从项目根目录执行。

```powershell
Set-Location -LiteralPath 'E:\Memo'
$python = 'D:\Anaconda3\python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'

# 查看论文任务和默认配置
& $python -B -X utf8 run_train.py --mode leadspec --study-stage plan

# 只读回放历史网络实验，核对正常输入和连续缺失两种条件
& $python -B -X utf8 run_train.py --mode leadspec --study-stage archive

# 单个任务，载入 TQD 并重新拟合校准系数
& $python -B -X utf8 run_train.py --mode train --variant LeadSpec --dataset abilene --horizon 5 --seed 2026

# 运行论文的主预测、消融、超参数分析、独立评分及报告导出
& $python -B -X utf8 run_train.py --mode leadspec --study-stage full
```

原有的共享入口 `--mode lasc-study --study-stage leadspec-full` 仍可使用。只运行其中一种全量命令即可。单独执行 `run_train.py` 时保留项目原有的审计默认值。旧命令里的 `pgsc4-*` 是兼容别名，调用当前两张网络的 LeadSpec 流程。

## 论文配置

| 设置 | 数值 |
| --- | --- |
| 数据集 | Abilene 和 GÉANT |
| 训练、验证、测试长度 | 2,100、300、600 |
| 历史长度与预测长度 | L = 96，H ∈ {5, 20} |
| TQD 隐层宽度 | 256 |
| 校准超参数 | 频率响应系数 4，正则系数 0.03，训练段内 3 个前向校准区间 |
| 随机种子 | 2026 至 2035，共 40 组网络实验 |

`--mode train` 默认选择 Abilene、H = 5、种子 2026。可以用 `--rounds` 从指定种子起连续运行，种子需落在已有检查点范围内。TQD 保持冻结，仅拟合四个校准系数。全量模式还会对各消融和超参数变体分别拟合。

原始数据与独立评分代码来自本机 `D:\DATP-Net`，可以用环境变量 `DATP_ROOT` 指向同一份数据和代码。TQD 检查点位于 `results/lasc_datp_main/checkpoints`，训练段校准用的检查点位于 `results/pgsc_datp_main/folds`。六系数变体的对照记录位于 `results/pgsc6_full`。

## 结果位置

| 路径 | 内容 |
| --- | --- |
| [results/leadspec_verified](results/leadspec_verified/README_zh.md) | 此次更名后独立复核的网络实验，含 [主表](results/leadspec_verified/main_tables.csv)、[消融](results/leadspec_verified/ablation.csv)、[敏感性](results/leadspec_verified/network_sensitivity.csv) 和 [LaTeX 表格](results/leadspec_verified/comparison_zh.tex) |
| `results/leadspec/<数据集>_H<长度>_seed<种子>/` | 后续单任务运行的完整模型 best.pt、逐窗口预测 predictions.npz、拟合系数 fit.json 和评分 metrics.json |
| `results/leadspec_full/` | 后续论文全量实验的默认目录 |
| [results/pgsc4_full](results/pgsc4_full/README_zh.md) | 原始归档，保留所有网络和水文实验的标签、权重、逐窗口预测及校验记录 |

已有单任务或全量结果时，用 `--output-dir results/leadspec_run02` 指定新的目录即可。分阶段运行时对同一轮使用相同的输出目录，顺序为 `fit`、`test`、`collect`、`validation`、`verify`、`report`。全量运行已包含这些阶段。

## 代码位置

- [configs/LeadSpecConfig.py](configs/LeadSpecConfig.py) 管理默认参数、数据集、种子、输出路径和命令行别名。
- [modules/LeadSpec.py](modules/LeadSpec.py) 组合 TQD 和校准层。输入为按训练均值归一化的历史、观测掩码与正数提前量，输出为同尺度预测。
- [layers/LeadSpec.py](layers/LeadSpec.py) 实现 DCT 末端重构及两项残差校准。校准权重按 `a1, a2, b1, b2` 排列。
- [exp/exp_leadspec.py](exp/exp_leadspec.py) 组织数据读取、校准和预测。[只读回放](exp/exp_leadspec_archive.py) 负责检验旧标签与新实现的对应关系。
- 原来的 `layers/PGSC4.py` 和 `exp/exp_pgsc4.py` 的文件哈希已写入历史 `fit.json`。保留这些文件用于旧实验校验。新模型的训练和预测路径使用 LeadSpec 实现。

## 加载单任务权重

```python
import torch
from configs.LeadSpecConfig import LeadSpecConfig
from modules.LeadSpec import LeadSpec

record = torch.load("results/leadspec/abilene_H5_seed2026/best.pt",
                    map_location="cpu", weights_only=True)
model = LeadSpec(LeadSpecConfig(**record["config"])).eval()
model.load_state_dict(record["state_dict"], strict=True)
leads = torch.arange(1, record["horizon"] + 1, dtype=torch.float32)

# flow 和 seen 均为 [批量大小, 96] 的 float32 张量。
# flow 已按原流程前向填充并除以 record["scale"]，seen 保存原始观测掩码。
with torch.no_grad():
    prediction = model(flow, seen, leads) * record["scale"]
```

[测试文件](tests/test_leadspec.py) 覆盖旧权重兼容、数值一致性、缺失回退、命令行默认值和归档保护。
