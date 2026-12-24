% !TeX program = xelatex
% 本文件为可直接 \input 的中文实验正文。独立编译请使用 main.tex。
% 依赖 amsmath, amssymb, booktabs, multirow, graphicx, tikz 和中文字体支持。
% 文献条目见 references_zh.tex。图表数据均内嵌，无需额外图像文件。
\definecolor{pSixBlue}{HTML}{005C94}
\definecolor{pSixOrange}{HTML}{C35619}
\section{实验与分析}\label{sec:pgsc6exp}

本文在两个骨干网络和三个水文监测站上评估 PGSC-6。
实验首先考察不同预测长度下的点预测精度和趋势一致性，
再通过固定时域预测器的配对实验，区分频率响应和校准权重各自的作用。
考虑到同一时刻可能收到多个预测值，我们同时报告按目标时刻聚合的结果和各提前量的结果。
最后，本文考察历史观测缺失、容量预留、参数敏感性和推理开销。

@@SHORT@@

@@LONG@@

\subsection{实验设置}
\noindent\textbf{网络流量数据。}
Abilene~\cite{abilene} 和 G\'EANT~\cite{geantdata} 的采样间隔分别为 5 和 15 分钟。
每个网络使用主实验文件中全部 3\,000 个连续采样点，依时间顺序将前 2\,100 个点用于训练，
其后 300 个点用于验证，最后 600 个点用于测试。历史长度 $L=96$，
预测长度 $H\in\{5,20\}$，滑动步幅为 1。
预测窗口的全部标签必须落在当前数据分区，窗口的历史部分可以延伸至前一分区。
因此，两个预测长度分别对应 596 和 581 个完整测试窗口，均覆盖 600 个目标时刻。
相同的五步预测分别覆盖未来 25 分钟和 75 分钟。

\noindent\textbf{跨领域数据。}
为检验频域校准对不同动态特征的适应性，选用加利福尼亚州圣克拉拉县的
Almaden、Coyote 和 Lexington 三条小时级水库蓄水量记录。
观测从 1991 年 7 月 1 日 23 时 30 分开始。
验证期和测试期分别自 2017 年和 2018 年 7 月 1 日 00 时 30 分开始，
测试期截至 2019 年 7 月 1 日 00 时 30 分之前，时间均为 UTC。
训练、验证和测试段分别含 227\,905、8\,760 和 8\,760 个小时。
取 $L=360$、$H\in\{8,72\}$，相邻起点相隔 $H$ 小时。
为与历史基线对齐，测试起点数按 $\lfloor(8760-H)/H\rfloor$ 计算，
得到 1\,094 个 8 步窗口和 120 个 72 步窗口，分别评价 8\,752 和 8\,640 个目标值。

\noindent\textbf{对比方法。}
历史对照包括 PMDformer、HMformer、FeTS、TimesNet、iTransformer、
FEDformer、PatchTST、WPMixer、P-sLSTM、xLSTMTime 和 xLSTM-Mixer。
表~\ref{tab:p6short}、表~\ref{tab:p6long} 和表~\ref{tab:p6missing} 的这 11 行来自已有实验记录，
保留原有四位小数，本轮未重新训练。各列按展示精度排名，数值相同的模型共享同一名次。
由于历史记录缺少完整的逐种子配对信息，其排名只作描述性比较。
模块贡献通过同一数据、时域权重和预测起点下的纯 TQD 与各校准版本比较。

\noindent\textbf{模型训练。}
对每个数据集的每种预测长度运行 10 次，种子为 2026 至 2035。
TQD 的隐藏维度为 256，丢弃率为 0.3。输入按训练段有效观测的均值缩放，直接预测原序列水平。
采用 Adam 优化器和绝对误差损失，批量大小为 32，初始学习率为 $5\times10^{-4}$，
权重衰减为 $10^{-4}$，梯度范数上限为 1。最多训练 200 轮，
依据验证集 RMSE 调整学习率，连续 40 轮无改善时停止，恢复验证误差最低的参数。
网络任务复用已训练的 TQD 权重，水文任务采用 PyTorch 2.4.1 在 GTX 1650 Ti 上重新训练。
时域编码器的统计量最多使用最近 96 个观测，频域模块使用完整的 $L$ 点历史。

\noindent\textbf{校准系数的估计。}
先冻结 TQD。设 $T_h$ 为其输出，$S_h$ 为恢复日周期后的平滑候选，
$R_h$ 为按衰减权重汇总的频谱均方根幅度。令 $x_t$ 为最近观测，预测为
\begin{equation}
\begin{aligned}
\mathbf u_h&=(S_h-T_h,\;x_t-S_h,\;R_h)^\top,\\
\hat y_{t+h}&=\big[T_h+(\mathbf a+\mathbf b/h)^\top\mathbf u_h\big]_+ .
\end{aligned}\label{eq:p6read}
\end{equation}
其中 $[z]_+=\max(0,z)$。频率响应取
$G_{k,h}=[1+(c h\omega_k)^2]^{-1}$，$\omega_k=\pi k/L$，$c=4$。
日周期按采样间隔分别取 288、96 和 24 点，均拟合三对正余弦系数。

为避免使用同一批数据同时训练预测器和估计其样本外误差，
将训练段长度的 $9/21$、$13/21$、$17/21$ 和末端作为三个连续校准区间的边界，取最近整数。
每一段均使用该段之前的历史拟合辅助 TQD，并从前缀末端留出验证段，
网络取 150 点，水文取 8\,760 点。各段独立估计归一化因子和日周期项。
用辅助模型在后续区间的预测误差拟合式~\eqref{eq:p6read}，
将按时刻和按提前量计算的相对损失各赋一半权重。
绝对误差采用平滑尺度 0.04，与平方误差等权组合，
以 $\lambda=0.03$ 作二次正则化，迭代重加权最小二乘求解 10 次。
最后对三组读出系数取均值，部署时仅使用一组 $(\mathbf a,\mathbf b)$。

\noindent\textbf{评价指标。}
以 $y$ 和 $\hat y$ 表示真实序列及其预测，使用
\begin{equation}
\mathrm{NMAE}=\frac{\|\hat y-y\|_1}{\|y\|_1},\qquad
\mathrm{NRMSE}=\frac{\|\hat y-y\|_2}{\|y\|_2}.
\end{equation}
趋势一致性采用去均值余弦相似度
\begin{equation}
\mathrm{COS}=\frac{\langle y-\bar y,\hat y-\bar{\hat y}\rangle}
{\|y-\bar y\|_2\,\|\hat y-\bar{\hat y}\|_2+\varepsilon},
\quad\varepsilon=10^{-8}.
\end{equation}
网络任务先对指向同一时刻的预测取均值，再对整段序列计分，
误差指标的分母也加 $\varepsilon$。水文任务汇总所有窗口的误差，
COS 在各窗口内分别去均值后求平均。两类任务的 COS 具有不同的时间尺度，
因此只在同一任务内部比较。所有指标先逐种子计算，再报告算术平均值。

\subsection{短期和长期预测}
\noindent\textbf{网络流量。}
表~\ref{tab:p6short} 和表~\ref{tab:p6long} 显示，
在两个网络、两种预测长度的 12 个指标中，PGSC-6 均优于表内的历史基线。
五步预测时，Abilene 的最低基线 NMAE 和 NRMSE 分别来自 xLSTM-Mixer 和 PMDformer。
PGSC-6 将两项误差从 0.6272 和 0.6745 降至 0.4809 和 0.5451，
分别降低 23.33\% 和 19.18\%。
在 G\'EANT 上，PatchTST 的三项指标均居历史基线之首。
与其相比，PGSC-6 的两项误差分别降低 10.80\% 和 5.92\%，COS 提高 0.0718。
预测长度增至 20 步时，两个网络的 COS 分别为 0.4376 和 0.5094，
较各自最强历史基线高 0.2095 和 0.1286。

@@ROBUST@@

\begin{figure}[!t]
\centering
\resizebox{.97\columnwidth}{!}{%
\begin{tikzpicture}[x=1cm,y=1cm,font=\scriptsize,line join=round]
\draw[black!70] (1.45,2.59)--(2.07,2.59) node[right,text=black]{观测值};
\draw[pSixOrange,dashed,line width=.8pt] (3.50,2.59)--(4.12,2.59) node[right,text=black]{TQD};
\draw[pSixBlue,line width=.85pt] (5.37,2.59)--(5.99,2.59) node[right,text=black]{PGSC-6};
@@TRACES@@
\end{tikzpicture}}
\caption{五步聚合预测在测试段前 96 个时刻的表现。横轴为测试时刻，纵轴为流量与整个测试段真实均值之比。预测曲线对 10 个种子取均值，仅用于展示。}
\label{fig:p6trend}
\end{figure}

\noindent\textbf{跨领域预测。}
水文任务中，PGSC-6 未在任一指标上超过全部历史基线。
例如，Lexington 的八步 NMAE 为 0.0028，与 PMDformer 并列次优，
但 COS 仅为 0.3530，低于 iTransformer 的 0.3822。
在 72 步预测中，三个站点的 COS 均低于各自最优基线。
因此，网络上的优势并未在水文数据上普遍重现。

\begin{table}[!t]
\centering
\caption{PGSC-6 相对同一 TQD 的配对结果。前两列变化为误差降幅（\%），第三列为 COS 增量，正值均表示改善。末列为两项误差同时降低的种子数。}
\label{tab:p6paired}
\setlength{\tabcolsep}{4.1pt}\renewcommand{\arraystretch}{1.13}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrc}
\toprule
数据集 & $H$ & NMAE & NRMSE & $\Delta$COS & 双指标胜出 \\
\midrule
@@RELATIVE@@
\bottomrule
\end{tabular}}
\end{table}

\noindent\textbf{相同预测器下的增益。}
表~\ref{tab:p6paired} 将完整系统与同一时域预测器配对。
五步任务中，两个网络均有 10 个种子在三项指标上同时改善。
按网络等权计算，NMAE 从 0.44717 降至 0.43507，NRMSE 从 0.54450 降至 0.52617，
相对降幅分别为 2.71\% 和 3.37\%。
二十步任务中，Abilene 的两项误差继续下降，G\'EANT 的 NMAE 却升高 0.81\%。
八步水文预测中，Almaden 与 Coyote 的两项误差均降低，
而 Lexington 的 COS 由 0.2518 提高至 0.3530，NRMSE 却增加 8.31\%。
这说明更准确地跟随窗口内的变化方向，有时仍会伴随误差幅度增加。

\subsection{历史观测缺失下的鲁棒性}
在保持训练参数、预测起点和未来标签不变的条件下，本文设置两类测试扰动。
随机缺失按原始时间索引以 5\% 的概率遮蔽历史观测，同一观测在不同窗口中共享掩码。
连续缺失在每个历史窗口中随机遮蔽长度为 $\mathrm{round}(0.2L)$ 的连续区间，
网络和水文分别为 19 和 72 个点。缺失值用窗口内此前最近的有效观测填充，
起始空缺填零，原始掩码仍传给 TQD。若最后一个位置缺失或窗口有效观测少于两个，
校准向量置零，输出回退至 TQD。

表~\ref{tab:p6missing} 给出网络短期结果。
历史基线的缺失掩码无法逐一恢复，故以共享掩码的 TQD 对照判断模块收益。
随机缺失下，Abilene 的 NRMSE 由 0.5777 降至 0.5494，
G\'EANT 由 0.5178 降至 0.5106。
连续缺失下，两者分别从 0.5779 和 0.5140 降至 0.5483 和 0.5067。
在这四种组合中，各 10 个种子均同时改善三项指标。
与完整输入相比，Abilene 的 NMAE 分别增加 0.68\% 和 0.89\%。
这些结果反映固定模型遇到输入缺失时的表现，不能据此推断其他缺失过程的影响。

\subsection{频域校准的消融实验}
\begin{table}[!t]
\centering
\caption{网络流量的配对消融。每个分组按列加粗最优结果。改变频域特征时重新拟合剩余读出参数，所有变体共享 TQD。}
\label{tab:p6ablation}
\setlength{\tabcolsep}{3.6pt}\renewcommand{\arraystretch}{1.11}
\resizebox{\columnwidth}{!}{%
@@ABLATION@@}
\end{table}

\noindent\textbf{频率响应是否需要随提前量变化。}
表~\ref{tab:p6ablation} 中的固定频率响应取
$\bar G_k=H^{-1}\sum_{h=1}^{H}G_{k,h}$。
该对照在每个频率处保留平均响应，同时保留分步读出。
在五步预测中，PGSC-6 的 NMAE 相对固定响应在 Abilene 和 G\'EANT 上
分别降低 0.52\% 和 0.26\%，NRMSE 分别降低 0.43\% 和 0.33\%。
两组各 10 个种子的三项指标均改善。
当 $H=20$ 时，固定响应在 G\'EANT 上的三项指标更好，
在 Abilene 上也取得略低的 NRMSE。因此，频率响应随提前量变化的证据主要来自短期任务。

\noindent\textbf{读出权重是否需要随提前量变化。}
令 $\mathbf b=\mathbf 0$ 并重新估计 $\mathbf a$，
保留随 $h$ 变化的频率响应。相对该对照，完整读出在两个网络上的五步 NMAE
分别降低 2.94\% 和 2.23\%，且在二十步任务中仍同时降低两项误差。
与固定频率响应的消融相比，移除 $1/h$ 项引起的短期误差变化更大。
这一结果支持将步长信息同时用于候选生成和校准读出，其中读出项的贡献更稳定。

\noindent\textbf{三个校准量与日周期。}
去掉 $x_t-S_h$ 后，两个网络的五步 NMAE 均上升。
去掉 $R_h$ 后，Abilene 的五步 NRMSE 反而由 0.5451 降至 0.5444，
G\'EANT 的 NMAE 也略有下降。
去掉日周期项后，两个网络的五步三项指标均进一步改善，
但 Abilene 二十步 COS 从 0.4376 降至 0.4258。
各输入量的贡献随预测长度变化，不能将完整模型的总体收益归因于每个分量都不可缺少。

\subsection{不同提前量与重叠预测的影响}
\begin{table}[!t]
\centering
\caption{五步预测中按提前量 $h$ 独立计分的结果。每列使用相同的 596 个预测起点。}
\label{tab:p6lead}
\setlength{\tabcolsep}{3.3pt}\renewcommand{\arraystretch}{1.10}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lc|cc|cc|cc}
\toprule
数据集 & $h$ & \multicolumn{2}{c|}{NMAE} & \multicolumn{2}{c|}{NRMSE} & \multicolumn{2}{c}{COS}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
 & & TQD & PGSC-6 & TQD & PGSC-6 & TQD & PGSC-6 \\
\midrule
@@LEAD@@
\bottomrule
\end{tabular}}
\end{table}

图~\ref{fig:p6trend} 展示同一时刻收到的多次预测取均值后的轨迹。
表~\ref{tab:p6lead} 进一步考察不同起点发出的原始预测。
Abilene 在第 2 至第 4 步的两项误差均降低，但第 1 步的 NMAE、NRMSE
分别增加 2.71\% 和 3.30\%。G\'EANT 的五个提前量均未降低 NMAE。
直接对所有窗口展开计分时，两网平均 NMAE 从 0.47715 升至 0.47799，
NRMSE 从 0.58819 降至 0.58638。

为解释逐步结果与主表的差异，令 $\mathcal I_t$ 为指向时刻 $t$ 的预测集合，
$\bar p_t$ 为集合内均值，$m_t=|\mathcal I_t|$。有
\begin{equation}
\begin{aligned}
\frac{1}{m_t}\sum_{p\in\mathcal I_t}(p-y_t)^2
={}&(\bar p_t-y_t)^2\\
&+\frac{1}{m_t}\sum_{p\in\mathcal I_t}(p-\bar p_t)^2 .
\end{aligned}\label{eq:p6decomp}
\end{equation}
对各项按时刻求和并除以 $\sum_t y_t^2$，
G\'EANT 五步预测的左侧由 0.29561 升至 0.29612，
右侧第二项由 0.03111 增至 0.03882，
因而均值预测的归一化平方误差从 0.26450 降至 0.25730。
这表明来自不同起点的误差在聚合时部分抵消。
若业务只采用固定提前量的预测，应直接使用表~\ref{tab:p6lead} 对应的结果。

\subsection{参数敏感性}
\begin{figure}[!t]
\centering
\resizebox{.99\columnwidth}{!}{%
\begin{tikzpicture}[x=1cm,y=1cm,font=\scriptsize]
@@SENSITIVITY@@
\end{tikzpicture}}
\caption{五步 NMAE 对频率响应系数、正则系数和校准段数的敏感性。橙色点为预先固定的主实验配置。每次仅改变一个因素。}
\label{fig:p6sens}
\end{figure}
图~\ref{fig:p6sens} 分别改变频率响应系数 $c$、二次正则系数 $\lambda$
和参与拟合的历史区间数量。校准区间从最近一段逐次向前扩展至三段。
在 Abilene 上，$c=4$ 时五步 NMAE 最低，G\'EANT 在更强平滑下仍有小幅改善。
$\lambda$ 从 0.03 减至 0.003 时，两组 NMAE 分别降至 0.4756 和 0.3855。
只使用最近一段在 G\'EANT 上降低了 NMAE，却使 Abilene 的 NMAE 升至 0.4922。
主表始终采用同一默认设置，未用敏感性实验中的最优测试值替换主结果。

\subsection{容量预留与计算开销}
\begin{table}[!t]
\centering
\caption{不同违约率上限下的最小归一化闲置容量。每组比较中较小值加粗。}
\label{tab:p6cost}
\setlength{\tabcolsep}{3.6pt}\renewcommand{\arraystretch}{1.13}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lc|cc|cc|cc}
\toprule
数据集 & $H$ & \multicolumn{2}{c|}{10\%} & \multicolumn{2}{c|}{15\%} & \multicolumn{2}{c}{20\%}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
& & TQD & PGSC-6 & TQD & PGSC-6 & TQD & PGSC-6 \\
\midrule
@@COSTS@@
\bottomrule
\end{tabular}}
\end{table}
基于网络流量的聚合预测，令预留容量 $C_t=(1+\alpha)\bar p_t$。
以 0.01 为步长在 $[0,3]$ 内扫描 $\alpha$，
记录需求超过 $C_t$ 的时刻占比和归一化闲置容量
$\sum_t[C_t-y_t]_+/\sum_t y_t$。
表~\ref{tab:p6cost} 先对每个种子取满足违约率上限的最低成本，再对种子求均值。
在 10\% 上限下，两个网络的五步成本分别降低 1.10\% 和 5.49\%。
Abilene 的二十步成本却从 1.4269 提高至 1.5289。
该实验描述测试段的离线成本曲线，实际部署仍需用独立验证段确定容量裕度。

TQD 含 15\,128 个可训练参数，PGSC-6 增加 6 个读出系数和 6 个日周期系数。
按 CPU 单线程、每批 32 个窗口测量，预热 12 次后重复 11 轮，每轮 30 次，
取各轮批次平均时延的中位数。两个网络五步预测的平均批次时延从 1.62 毫秒增至 2.96 毫秒。
该统计不含输入读取和离线训练。构造校准样本仍需三次按时间向前的辅助训练，
推理阶段只执行一次 TQD 与一次频域校准。

\subsection{跨种子稳定性与适用范围}
\begin{table}[!t]
\centering
\caption{PGSC-6 在完整输入下的均值与样本标准差。各项均基于十次独立初始化，保留五位小数以区分水文数据上的微小差异。}
\label{tab:p6stability}
\setlength{\tabcolsep}{3.3pt}\renewcommand{\arraystretch}{1.14}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
数据集 & $H$ & NMAE & NRMSE & COS \\
\midrule
@@STABILITY@@
\bottomrule
\end{tabular}}
\end{table}
表~\ref{tab:p6stability} 给出各任务的跨种子波动。
在五步预测中，Abilene 的 NRMSE 标准差为 0.00187，
G\'EANT 为 0.00749。由于后者的波动与校准带来的平均降幅接近，
我们在相同初始化下逐一比较，避免用两组独立均值推断每次训练的收益。

本文的主要证据集中在网络流量的短期聚合预测。
水文任务、长期固定频率对照和首步预测均显示出收益的边界。
各随机种子共享测试时段，配对胜出次数反映训练随机性的影响。
网络测试段在早期结构探索中曾被多次使用，独立时间段上的泛化能力仍需验证。
