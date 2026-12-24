# LeadSpec 跨主干实验

完整入口为 `run_train.py`。目录内的两个网络数据与 TQD 历史预测已准备好，无需访问其他盘符。压缩包是此项实验专用的项目子集，主项目的其他训练模式仍在原 Memo 工程中。

## 一次跑完

建议使用原有的 PyTorch 环境。新服务器先安装与 GPU 匹配的 PyTorch，再在解压出的 `LeadSpec_backbones` 目录执行以下命令。已装好依赖时直接运行第二行即可。

```bash
python -m pip install -r requirements_backbones.txt
python -u run_train.py --mode leadspec-backbones --device auto
```

默认优先使用 CUDA。指定 `--device cuda` 可在没有可用 GPU 时立即报错，避免意外转用 CPU。Linux 服务器也可使用以下单条命令，自动写入日志并在终端退出后继续执行。

```bash
nohup bash script/run_leadspec_backbones.sh > backbone_console.log 2>&1 &
```

在原工作站的 PowerShell 中运行同一实验。

```powershell
Set-Location -LiteralPath E:\Memo
& D:\Anaconda3\python.exe -u run_train.py --mode leadspec-backbones --device auto
```

中断后使用相同命令即可续跑。每个完整时间区间保存一次，未完成区间从该区间的第一轮开始。不要让两个进程同时运行同一个分片。不同分片共用同一输出根目录。切勿把压缩包重复解压到正在运行的项目中。

## 预检与多卡

- `python run_train.py --mode leadspec-backbones --study-stage plan` 检查输入和实验规模。
- `python -u run_train.py --mode leadspec-backbones --study-stage smoke --device auto` 用首个种子、每个训练区间一轮两批次走完全部模型、数据集、预测长度和制表路径。结果只写入 smoke 子目录，不能作论文结论。
- `python -m unittest discover -s tests -p test_leadspec_backbones.py -v` 检验目标聚合、时间顺序、评价分母和全部 TQD 配对结果。
- CPU 可指定 `--device cpu --workers 4`，并行进程数按实际内存设置。单个 GPU 使用一个进程。
- 有两张 GPU 时，可以在同一台机器的两个终端分别运行以下前两行，或者让它们并发执行。两条训练命令都成功后再运行最后一行。分片只负责训练，汇总会检查实验是否完整。

```bash
python -u run_train.py --mode leadspec-backbones --device cuda:0 --study-shard 0/2
python -u run_train.py --mode leadspec-backbones --device cuda:1 --study-shard 1/2
python run_train.py --mode leadspec-backbones --study-stage report
```

若使用多机，先汇集每台机器上相同配置的 full/jobs 目录及 protocol.json，再运行 report。所有命令均可加 `--output-dir 路径` 来指定新的实验根目录。程序会在根目录下区分 full 与 smoke，并拒绝混入不同训练协议。通过 `--study-stage verify` 只核验已有全量记录。

## 实验设计

- 主表采用同一份 Abilene 和 GÉANT 数据。连续 3,000 个点按时间分为 2,100、300、600 个点。输入长度 96，预测长度 5、20，种子 2026 至 2035。主表 clean 测试集在两个网络中都覆盖全部 600 个目标。每次试验只使用给定网络预先指定的流量序列。
- 主表新增未经校准的 TQD，配套报告 TQD + LeadSpec 与重新训练的 DLinear、PatchTST、iTransformer、FEDformer。模型直接使用 Memo 的 baselines 实现。DLinear 使用 25 点移动均值，PatchTST 使用长度 16、步幅 8 的 patch。三个 Transformer 的模型维度 64，前馈维度 512，4 个注意力头，2 层编码器，丢弃率 0.1。FEDformer 使用 Fourier 分支、默认 32 个随机模式和一层解码器。iTransformer 的输入只有一个变量，结论限于这一设置。
- 统一历史窗口、数据切分、训练均值缩放、窗口内向前填充、随机种子和训练预算。TQD 按定版机制另用历史有效标记，通用主干使用相同填充后的流量，不提供未来标签或未来时间特征。各模型保留自身的内部归一化。输出均非负。用有效目标上的 MAE 训练，Adam 初始学习率 0.0005、权重衰减 0.0001、批量 32、梯度裁剪 1。按滚动聚合后的验证 RMSE 选择权重，最多 200 轮，连续 40 轮无改善早停。
- 插件表提前指定 DLinear 与 PatchTST。原模型和校准模型共用同一个冻结主干的完全相同的测试窗口预测。替换 TQD 后，频域共享参照和双残差非对称估计保持不变。平滑强度为 2，正则强度为 0.0003。针对每个主干、网络、长度、种子单独拟合四个实数，顺序为 a1、a2、b1、b2。不会把 TQD 的回归系数直接移给其他预测器。
- 校准只使用训练段的三个前向区间 [900,1300)、[1300,1700)、[1700,2100)。每个辅助主干只见该区间之前的数据，预留最后 150 个点作内部早停，均值缩放也只读取更早的训练数据。先对每个区间独立拟合四系数，再取均值。外层验证和测试真值均不用于拟合校准器。
- 每个模型在原始流量尺度上先对同一目标时刻的预测取均值，再计算 NMAE、NRMSE 和中心化 COS。先逐网络平均种子指标，再按两个网络等权平均。误差降幅等于 100 × (1 − 校准后均值 / 基础均值)，正值表示改善。COS 越高越好。配对重采样使用相同的种子索引，区间只刻画随机种子波动。
- 共 200 个网络、长度、种子、主干任务。40 个 TQD 任务复算已验证的折外预测与测试预测，并逐项核对定版系数和指标。其余 160 个任务训练 160 个外层主干，另训练 240 个仅用于前向校准的辅助主干，共 400 次拟合。未使用历史汇总值填补新主表。

## 结果

所有正式输出位于 `results/leadspec_backbones/full/`。成功结束时终端显示 Verified output。

| 文件 | 内容 |
| --- | --- |
| Table_II.tex | 可替换论文主表的双栏 LaTeX 表格，含 TQD 与 TQD + LeadSpec |
| Table_Plug_and_Play.tex | 两个外部主干校准前后的配对结果，含真实增减幅度 |
| scores.csv | 各网络及等权平均的三项指标和种子间标准差 |
| paired.csv | 各主干和预测长度的配对降幅、COS 差值、胜出种子数、误差降幅的 95% 配对自助区间 |
| per_seed.csv、coefficients.csv | 逐种子指标与校准系数 |
| protocol.json、verified.json | 输入标识、训练配置与全量核验状态 |
| jobs | 每个任务的预测窗口、对齐序列、每折权重和训练记录 |

论文使用 booktabs 与 graphicx 宏包。Table_II.tex 使用 tab:main 标签，插入时请替换原主表。Table_Plug_and_Play.tex 使用 tab:plug_and_play 标签。结果为负时如实保留，不能仅根据一个种子判断跨主干有效性。

## 数据来源与归档

完整 Memo 工作站上的 `python run_train.py --mode leadspec-backbones --study-stage prepare` 仅负责从已核验的历史档案导出两份原始序列、TQD 前向预测和参考值。服务器包已含导出文件，跳过该阶段。完整工程中的 `python script/pack_leadspec_backbones.py` 可重新生成服务器包。项目仅写入新增实验的目录，不覆盖原 LeadSpec 记录。
