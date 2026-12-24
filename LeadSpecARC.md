# LeadSpec 的非对称残差校准版本

论文中 LeadSpec 表示新版。为复现定版对照，项目中原名称和旧入口保持不变。

| 版本 | 单任务标识 | 研究入口 | 主要记录 |
| --- | --- | --- | --- |
| 新版，非对称估计 | LeadSpec-ARC，别名 LeadSpec-v2 | --mode leadspec-arc | results/leadspec_arc |
| 原版，两项联合估计 | LeadSpec | --mode leadspec | results/leadspec_verified 为本文复用的已核验快照 |

主表文件 main_tables.csv 使用论文名称。其余消融和分析 CSV 以 LeadSpec-ARC 表示新版，以 LeadSpec 表示原版。为保留历史记录，不要将新任务的输出指向原版目录。

## 从 run_train.py 开始

在 E:\Memo 目录下使用有 PyTorch、NumPy 和项目依赖的环境。本次运行使用 D:\Anaconda3\python.exe。以下为 PowerShell 命令。

~~~powershell
Set-Location -LiteralPath 'E:\Memo'
& 'D:/Anaconda3/python.exe' -B -X utf8 run_train.py --mode leadspec-arc --study-stage plan
& 'D:/Anaconda3/python.exe' -B -X utf8 run_train.py --mode leadspec-arc --study-stage verify
~~~

plan 列出冻结的设定。verify 读取现有窗口和汇总，核验输入指纹、逐项数值及历史结果。已完成的研究可用下列入口复核并更新汇总，遇到已有 evaluation.json 会直接校验复用。正常使用无须重跑。

~~~powershell
& 'D:/Anaconda3/python.exe' -B -X utf8 run_train.py --mode leadspec-arc --study-stage full
~~~

只生成汇总及复核可用 --study-stage report。另存一轮研究时在 full 命令后指定新的空目录，如 --output-dir results/arc_study_02。也可单独导出已验证主干与非对称校准系数合成的检查点。缺省路径已有 Abilene 五步、种子 2026 的成品，下例写入另一目录。

~~~powershell
& 'D:/Anaconda3/python.exe' -B -X utf8 run_train.py --mode train --variant LeadSpec-ARC --dataset abilene --horizon 5 --seed 2026 --output-dir results/arc_export_02
~~~

该单任务入口装配冻结权重并重放测试集，不重新优化 TQD。若同名目标目录已存在会停止，以保护旧记录。单任务支持 abilene 和 geant、5 和 20、随机种子 2026 至 2035。本次已导出的结果位于 results/leadspec_arc/single/abilene_H5_seed2026，含 best.pt、预测与真值、四个系数和评价指标。

## 实现与复用范围

1. run_train.py 选择配置 configs/LeadSpecARCConfig.py 和实验 exp/exp_leadspec_arc.py。原版入口备份在 results/leadspec_arc_reference/run_train_pre_arc.py.txt。
2. modules/LeadSpecARC.py 复用原版 TQD 和 layers/LeadSpec.py。设预测为 T，平滑参照为 S，最新观测为 x。水平项为 S−T，局部项为 x−S。每项系数为 a+b/h，h 为预测步长。
3. 用同一训练期前向预测误差分别拟合仅水平回归和联合回归。水平项取前者的两个系数，局部项取后者的两个系数。两次回归均以原始时域误差为目标。部署只存四个系数，顺序为水平截距、局部截距、水平倒数项、局部倒数项。
4. 原有时域权重、前向校准预测、已拟合的回归、已有主表及验证记录来自原工程归档。results/leadspec_arc_reference 下的输入清单与原版快照用于核验。缺失的配套水平系数才执行拟合。已有误差保留原值，补齐 COS、消融、敏感性、逐步和缺失场景所需的结果。验证集缺少时域窗口时共用冻结主干的一次前向计算。
5. exp/exp_leadspec_arc_report.py 汇总并重算指标。script/describe_leadspec_arc.py 从已保存窗口计算同目标预测的误差抵消量，单独输出 analysis/aggregation.csv。
6. 从头生成全部研究记录需要原 Memo 工程的数据、results/leadspec_verified、原有 TQD 和前向校准缓存。交付的增量包只包含本次代码、记录和输入索引，不能替代原项目。

## 加载已导出的模型

下列函数的 flow 是按训练均值归一化的非负历史流量，seen 是相同形状的观测标记，二者维度均为 [批量大小, 96]。缺失位置按原版预处理填充，标记为 0。输出恢复原始流量单位。

~~~python
import torch
from modules.LeadSpecARC import LeadSpecARC

ck = torch.load("results/leadspec_arc/single/abilene_H5_seed2026/best.pt",
                map_location="cpu", weights_only=True)
model = LeadSpecARC().eval()
model.load_state_dict(ck["state_dict"], strict=True)

@torch.no_grad()
def predict(flow, seen):
    leads = torch.arange(1, ck["horizon"] + 1, dtype=torch.float32)
    return model(flow.float().cpu(), seen.float().cpu(), leads) * ck["scale"]
~~~

## 复查

~~~powershell
& 'D:/Anaconda3/python.exe' -B -X utf8 -m unittest discover -s tests -p 'test_leadspec*.py'
& 'D:/Anaconda3/python.exe' -B -X utf8 script/describe_leadspec_arc.py
~~~

结果及解释见 [研究记录](results/leadspec_arc/README_zh.md)。主表按同一目标取均值后计分。若需在固定提前量做决策，请查 lead_summary.csv。若每次发出的预测都需要单独评价，请查 direct_summary.csv。
