# SASC 频谱稳定性感知校准

SASC 是独立实验模型。默认 LeadSpec、TQD、双残差定义和历史结果均保留。新增模块只调整频率响应。研究结果见 [全量实验报告](results/sasc_full/README_zh.md)。

## 计算

对归一化流量做 log1p，原来的全窗 DCT 仍负责提供带符号的端点贡献。对长度 96 的历史，使用起点为 0、16、32、48 的四个 48 点子窗。每段独立去均值，按全窗的余弦基投影，相当于在段尾补零至 96 后做 DCT-II。所有子窗的频率索引都对应同一角频率。补零统一网格，不会增加短窗的实际频率分辨率。

令 $A_{m,k}$ 为第 $m$ 段第 $k$ 个余弦系数的绝对值，$\mu_k$ 和 $\sigma_k$ 分别为这四个值的均值和总体标准差。响应为

$$
R_k=\frac{\mu_k}{\mu_k+\sigma_k+10^{-8}},\qquad
G_{k,h}=\frac{1}{1+[ch\omega_k/(1+\beta R_k)]^2},\qquad
\omega_k=\pi k/L.
$$

$R_k$ 仅衡量局部 DCT 幅度的一致性，仍会受相位及窗边界影响。稳定性高时减弱对应频率的衰减。$\beta=0$ 时恢复 LeadSpec。默认 $\beta=1$ 是固定超参数，未添加可学习层。校准层复用原来的四个系数、双残差、观测掩码、非负截断与训练段内三个前向区间上的回归目标。各新特征组合独立重估回归系数，TQD 保持冻结。

## 运行

在 E:\Memo 下使用项目的 Anaconda 环境。默认实验已经完成，已有结果可直接读取。

```powershell
Set-Location -LiteralPath 'E:\Memo'
$python = 'D:\Anaconda3\python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $python -B -X utf8 run_train.py --mode sasc --study-stage plan
& $python -B -X utf8 run_train.py --mode sasc --study-stage verify
& $python -B -X utf8 run_train.py --mode sasc --study-stage report
```

全量入口为 `run_train.py --mode sasc --study-stage full`，写入 `results/sasc_full`。已有结果受保护，另一次全量运行可指定新的 `--output-dir`。单任务使用 `run_train.py --mode train --variant SASC --dataset abilene --horizon 5 --seed 2026 --sasc-beta 1 --sasc-c 4`。单任务不自动扫描超参数。训练入口只拟合新增校准器，依赖与 LeadSpec 一样的原始数据、训练前缀缓存、冻结主干和已复核的对照归档。

默认模型以单独的 `.pt` 文件保存在 checkpoints 中。测试窗口保存在 windows 中。选择其他 $c$ 时需要同步更换校准系数。以下示例直接从存档加载默认或验证集选参版本。

```python
from pathlib import Path
import json
import torch
from modules.SASC import SASC
from configs.SASCConfig import SASCConfig

root = Path("results/sasc_full")
tag = "abilene_H5_seed2026"
ck = torch.load(root / "checkpoints" / (tag + ".pt"), map_location="cpu", weights_only=True)
model = SASC(SASCConfig(**ck["config"])).eval()
model.load_state_dict(ck["state_dict"], strict=True)
# 如需加载验证集所选 c，再执行下列步骤。
c = json.loads((root/"selection.json").read_text())[str(ck["horizon"])]["c"]
key = "SASC" if c == 4 else f"c{c:g}"
coef = json.loads((root/"fit.json").read_text())["jobs"][tag]["weights"][key]
model.calibration.c.fill_(c)
model.set_coefficients(coef)
```

输入为按训练均值归一化、按原流程填充的历史和原始掩码，形状均为批量大小乘 96。步长向量为从 1 到 H 的浮点数。将输出乘以 ck["scale"] 恢复原始量纲。

## 代码和检查

- [配置](configs/SASCConfig.py) 管理全量范围及超参数。
- [频域模块](layers/SASC.py) 继承 LeadSpecCalibration，只改变平滑端点的计算。
- [模型组合](modules/SASC.py) 继承 LeadSpec 的预测过程。
- [实验入口](exp/exp_sasc.py) 和 [配对报告](exp/exp_sasc_report.py) 负责拟合、验证集选参、测试及独立打分。
- [单元测试](tests/test_sasc.py) 检查补零 DCT 参考计算、零强度退化、掩码回退、权重重载、选参和历史保护。运行 `python -B -m unittest discover -s tests -p "test_sasc.py"`。
