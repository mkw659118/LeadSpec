# LeadSpec 表 IV 的复核和共享参照候选

原版 LeadSpec 和非对称 LeadSpec-ARC 的默认配置、权重、运行入口与原论文均未变动。这里的“原 LeadSpec”指上次论文中的非对称版本，即工程中的 LeadSpec-ARC。脚本字段 published_config 沿用原稿配置的含义，不表示论文已经发表。

## 运行入口

本次仅使用项目已经训练好的 TQD 及前向校准记录，训练、验证和测试按 2100、300、600 点切分，历史长度为 96，预测长度分别为 5 和 20。在每个网络上使用 2026 到 2035 的配对种子。默认从 E:\Memo 启动。使用支持项目依赖的 Python 环境，本次为 D:\Anaconda3\python.exe。

~~~powershell
Set-Location -LiteralPath 'E:\Memo'
& 'D:/Anaconda3/python.exe' -B -X utf8 run_train.py --mode leadspec-response --study-stage verify
& 'D:/Anaconda3/python.exe' -B -X utf8 run_train.py --mode leadspec-shared --study-stage verify
& 'D:/Anaconda3/python.exe' -B -X utf8 run_train.py --mode leadspec-shared --study-stage guard
& 'D:/Anaconda3/python.exe' -B -X utf8 -m unittest discover -s tests -p 'test_leadspec*.py'
~~~

两轮的阶段顺序均为 plan、validate、lock、full、verify。validate 只在训练段拟合并在验证段选择参数。第一轮需执行 lock，第二轮 validate 会同时锁定。full 读取锁定配置以及已完成的缓存，不训练 TQD。第一轮复用既有 ARC 和原定版的预测与前向回归，第二轮复用第一轮的验证集输出和匹配的已拟合系数。第二轮依赖第一轮默认目录中的验证缓存与锁定文件。完成后可以调用 script/describe_leadspec_shared.py，由保存的预测计算误差分解，并按周配对重采样。

增量包需要原 Memo 工程和相应归档，不能单独训练。时间外复核读取之前保存的 Abilene_realOD_24weeks.npz，路径可通过 ABILENE_FILE 环境变量指定。已有文件必须与记录的来源指纹一致。单独导入共享模型可以使用下列代码。

~~~python
from modules.LeadSpecShared import load_shared
import torch

model = load_shared("abilene", 20, seed=2026)
# x 是按训练段均值归一化的流量，seen 是同形状的观测掩码，均为 [batch,96]。
with torch.no_grad():
    forecast = model(x.float(), seen.float(), torch.arange(1., 21.))
~~~

历史缺失位置沿用原工程的因果填充。输出与输入使用相同尺度。正式部署若只请求一部分步长，共享参照仍在拟合时的完整预测长度上计算。

## 两轮试验

1. results/leadspec_response 记录频率响应的验证搜索。先考察原线性尺度、平方根尺度和局部高频衰减，再根据验证观察增加三种平均尺度及一种组合。每种形式包括动态和按频率跨步长取平均的固定对照。所有任务共享一套参数。初步候选为几何尺度逐步响应，c = 2、λ = 0.003。它改善了原聚合结果，但与同配置下的共享响应相比，其两种长度的两项聚合误差均更高。
2. results/leadspec_shared 为探索性跟进。第一轮的测试与后续时段结果影响了方向选择。保持原 TQD、双残差、非对称估计和四个部署系数，改为同窗口共享一个当前流量参照，并直接约束各步实际使用的权重。为隔离效应，同一验证网格也用于逐步响应和原系数正则。所有训练、验证与已选定配置记录保留。
3. 先对每个种子、网络、预测长度分别用原稿验证集的 NMAE、NRMSE 对应值作分母，再对全部误差比取算术平均。COS 不参与选择。最小验证目标对应原线性尺度响应的跨步长均值，c = 2、λ = 0.0003。λ 已在搜索下界。平滑响应的平均方式与上版“固定频率响应”相同。新方案的变化集中在正则项和超参数，不能把所有降幅归给引入共享响应。
4. 在每个区间的回归中将 1/h 标准化，使惩罚恰等于实际步长权重的均方值。回归后换回 a+b/h 的系数。以原系数正则、相同共享参照、相同平滑和正则强度为对照，5 步、20 步的聚合 NMAE 与 NRMSE 分别改善 0.73%、0.79% 和 1.10%、1.44%。20 步的 GÉANT 单网结果略差。扩展比较中，几何尺度下另有配置在五步指标或二十步 NRMSE 上更好。
5. Abilene X03 至 X24 的 19 个有效周用于复核，早期已看过这些时段的前一版结果。单独保留的 X02 后段为零起始下标 [3000,4032)，用本周已知历史建窗，去掉无效目标后有 694 个有效时刻。它未参与本次选择，来自同一条序列，不能视为新网络。
6. 事后把首步与逐窗口误差纳入筛选。guard 复用验证记录，比较限幅前后，并要求每个预测长度的首步和逐窗口 NMAE、NRMSE 均不超过原稿。560 个配置中有 131 个满足限制，其中原稿验证聚合误差最低。该诊断没有修改主研究锁定文件，亦未以此重做 X02 检验。

## 结果说明

下列字段以 results/leadspec_shared 为准，第一轮的同名字段指其自己的候选。guard 子目录有单独的 selection.json。

| 名称 | 说明 |
| --- | --- |
| candidate | 基于验证误差选择的共享响应与权重正则 |
| published_config、old_fixed | 原稿 LeadSpec-ARC 和原固定响应对照 |
| dynamic、coef、dynamic_coef | 同样 c 与 λ，分别采用逐步响应、系数正则，或同时采用这两项 |
| level_only、local_only | 分别重新拟合的单项回归 |
| flat、fixed_flat | 使用恒定校准权重，前者共享响应，后者逐步响应。后者的字段名来自复用的对照程序 |
| last、moving | 最近观测直接校准、对数域最近 min(4h,96) 个采样点的均值参照 |
| joint、separate、reverse | 两项联合估计、两项分别估计、水平联合且局部单独估计 |
| weight_*、coefficient_* | 每种形式单独选参后的扩展对照。arc 为线性尺度，geometric 为几何尺度 |

scores.csv 是两网络等权汇总，per_dataset.csv 是单网络结果，direct.csv 对每个窗口逐项打分，lead.csv 只评分指定步长。future.csv 和 tail.csv 是 Abilene 后续时段与 X02 末段。对应的 *_contrasts.csv 正值表示相对降幅或 COS 差值有利于候选。decomposition.csv 计算同一目标先后取绝对值的差异。weekly_ci.csv 按周重采样 10,000 次，区间为描述性逐项区间。

主表按目标汇总后有改善，但直接预测的性能下降，特别是二十步窗口的第一步。若保留原论文研究问题，建议采用 Table_IV_original.tex 和对应讨论。使用共享候选时需要同步调整论文的研究问题、模型图、主表、摘要与结论。
