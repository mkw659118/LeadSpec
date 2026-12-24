"""Chinese comparison report and paper-ready tables for the locked PGSC-4 study."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT/"results/pgsc4_full"
NAMES = {"abilene":"Abilene","geant":"GÉANT","almaden":"Almaden","coyote":"Coyote","lexington":"Lexington"}
K = ["NMAE","NRMSE","COS"]
METHODS = ["TQD","PGSC-6","PGSC-4"]
V = {"TQD":"纯 TQD","PGSC-6":"PGSC-6","6_no_energy":"PGSC-4 加日周期","6_no_phase":"PGSC-4 加能量项",
     "PGSC-4":"PGSC-4","fixed_band":"固定频率响应","no_inverse":"固定读出权重",
     "fixed_no_inverse":"同时固定响应和权重","no_level":"去掉候选与 TQD 之差",
     "no_anchor":"去掉最近观测与候选之差","last_only":"仅用最近观测与 TQD 之差","time_mean":"四系数滑动平均对照"}
S = {"response_c":"响应系数 c","ridge":"正则系数 λ","blocks":"校准段数"}
BEST = "PGSC-4"


def read(name):
    with (D/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def line(row):
    return " | ".join(["",*map(str,row),""])+"\n"


def table(header,rows):
    return line(header)+line(["---"]+["---:"]*(len(header)-1))+"".join(line(r) for r in rows)+"\n"


def triplet(row):
    return [("%.5f"%float(row[k])) for k in K]


def find(data,**kwargs):
    rows = [r for r in data if all(r[k]==str(v) for k,v in kwargs.items())]
    if len(rows)!=1:
        raise KeyError(kwargs)
    return rows[0]


def report():
    verified = json.loads((D/"verified.json").read_text(encoding="utf8"))
    assert verified["status"]=="pass"
    assert hashlib.sha256((D/"per_seed.csv").read_bytes()).hexdigest()==verified["scores"]
    data,net = read("prediction"),read("network_mean")
    params,valid = read("network_sensitivity"),read("network_validation_sensitivity")
    paired = read("paired")
    def network(m,h,score="main"):
        return triplet(find(net,horizon=h,variant=m,score=score))
    predictions = []
    for ds in NAMES:
        for h in ([5,20] if ds in ["abilene","geant"] else [8,72]):
            scores = [triplet(find(data,dataset=ds,horizon=h,variant=m)) for m in METHODS]
            p = find(paired,dataset=ds,horizon=h,condition="clean",reference="PGSC-6")
            predictions.append([NAMES[ds],h,*[" / ".join(cols) for cols in scores],p["all_wins"]+"/10"])
    rows = [[str(h),m,*network(m,h),*network(m,h,"direct") ] for h in [5,20] for m in METHODS]
    abl = [[name,*network(k,5),*network(k,20)] for k,name in V.items()]
    masks = [[V[k],*network(k,5,"block"),*network(k,20,"block")] for k in V]
    grids = {}
    for h in [5,20]:
        curves = []
        for key in S:
            for r in params:
                if r["parameter"]!=key or r["model"]!=BEST or int(r["horizon"])!=h:
                    continue
                args = dict(horizon=h,parameter=key,value=r["value"])
                compare = find(params,model="PGSC-6",**args)
                dev = find(valid,model=BEST,**args)
                label = "%g"%float(r["value"])
                if r["default"]=="True":
                    label += "（默认）"
                curves.append([S[key],label,*triplet(r),*triplet(compare),*triplet(dev)])
        grids[h] = curves

    doc = """# PGSC-4 与 PGSC-6 配对实验

**五步网络预测推荐 PGSC-4，二十步需按指标选择。** PGSC-4 仅用四个读出系数，去掉了日周期拟合及频谱能量项。默认设置下，相对 PGSC-6，网络五步的两项聚合误差分别下降 0.14% 和 0.43%，COS 提高 0.00256。二十步的 NMAE 上升 1.99%，NRMSE 下降 0.31%，COS 降低 0.00611。两项误差的相对降幅均先在每个网络上平均十个种子，再对网络等权平均后计算。

## 一　预测实验

每格按 NMAE / NRMSE / COS 排列。前两项越低越好，最后一项越高越好。末列为 PGSC-4 相对 PGSC-6 同时改善三项指标的种子数。每组使用同一个 TQD 权重和相同起点。
 
"""
    doc += table(["数据集","H",*METHODS,"三项胜出"],predictions)
    doc += """五步的两组网络任务合计 20 个配对，PGSC-4 相对 TQD 有 20 次三项同时改善，相对 PGSC-6 有 16 次。水文数据中，Coyote 八步三项均值改善，其余五个任务各有取舍。原稿 11 个基线沿用存档，排除未发表模型后，PGSC-4 在四项网络任务的 12 个指标中都排第一。这个排名未纳入 TQD 和 PGSC-6 两个内部对照。

### 网络主表与逐窗口计分

"""
    doc += table(["H","模型","聚合 NMAE","聚合 NRMSE","聚合 COS","逐窗 NMAE","逐窗 NRMSE","逐窗 COS"],rows)
    doc += """主表先对同一目标时刻的所有预测取平均，再对全段计分。逐窗指标直接保留每次预测，因而起点和提前量的权重不同。直接计分时，五步 NMAE 相对 TQD 上升 0.46%，NRMSE 下降 0.30%。以 Abilene 的第一步为例，PGSC-4 的 NMAE 为 0.37552，TQD 为 0.36304。聚合收益无法等同于任一固定提前量的收益。

## 二　消融实验

所有候选使用相同训练段滚动预测重新拟合各自的系数。两个加回项直接使用已复核的 PGSC-6 对照。固定频率响应时，对每个频率取所有预测步的平均响应。固定读出时将 b 置零，仅拟合 a。滑动平均对照在 log(1+x) 上平均最近 min(L, 4h) 个点，变换回水平量，保留四个读出系数。仅用最近观测与 TQD 之差相当于约束两项校准权重相等，频域候选相消。

"""
    heads = ["变体","5 步 NMAE","5 步 NRMSE","5 步 COS","20 步 NMAE","20 步 NRMSE","20 步 COS"]
    doc += table(heads,abl)
    doc += """- **步长读出最稳定。** 完整模型相对固定读出在 40 个网络任务与种子的组合中全部同时改善三项指标。五步两个误差下降 2.18% 和 2.49%，二十步下降 0.64% 和 0.92%。
- **频率分解的作用取决于预测长度。** 五步相对固定响应，两项误差下降 0.21% 和 0.44%，20 个组合三项全胜。二十步则在 20 个组合中三项均落后。相对四系数滑动平均，五步两项误差下降 0.60% 和 0.81%。
- **两个输入的作用不同。** 去掉最近观测与平滑候选之差后，四项网络任务的两项平均误差均上升。去掉候选与 TQD 之差却让 Abilene 五步三项更好，同时令 GÉANT 五步 NRMSE 从 0.50497 升到 0.51532。保留两项有利于兼顾两个网络。
- **限制。** 不同消融间存在交互，降幅不能相加。网络测试时段曾参与结构探索，种子胜出数衡量同一个时段的训练波动，不等同于独立时段上的显著性。

### 连续缺失的配对消融

每个测试窗口随机遮蔽一段约 20% 的历史，按时间向前填充，掩码与上一轮相同。观测不足或最后一点缺失时回退至 TQD。

"""
    doc += table(heads,masks)
    doc += """## 三　超参数敏感性

每次仅改变一个参数，两种模型用同一网格。默认响应系数为 4，二次正则系数为 0.03，取最近三段。表中验证段用于核对趋势，未替换主表的预设配置。每段独立拟合后平均读出系数。
 
"""
    for h in [5,20]:
        doc += "### 两网络等权平均，H = %d\n\n"%h
        doc += table(["参数","取值","4 测试 NMAE","4 测试 NRMSE","4 测试 COS","6 测试 NMAE","6 测试 NRMSE","6 测试 COS",
                      "4 验证 NMAE","4 验证 NRMSE","4 验证 COS"],grids[h])
    doc += """五步验证集上 c=4 的三项均值最优，测试集 c=8 略好。正则减至 0.003 时，PGSC-4 五步测试集三项均值更好，验证段 NRMSE 和 COS 也改善，但验证 NMAE 变差。以相同的 0.003 比较，PGSC-6 的测试 NMAE 更好，PGSC-4 的 NRMSE 与 COS 更好。三段在五步误差上优于一段和两段。二十步更强的平滑在验证和测试上均有利。以上为单因素扫描，未验证不同参数同时改变的效果。

## 评估协议与文件

- Abilene、GÉANT 采用 3,000 个采样点，顺序划分 2,100 / 300 / 600，历史 96，起点步幅 1。验证阶段剔除不可用标签，两个网络分别有 272 和 300 个有效时刻。测试段均为完整的 600 个时刻。
- Almaden、Coyote、Lexington 沿用前次水文任务的 1991 至 2019 年时间范围，历史 360，步幅 H。沿用原起点规则，8 步和 72 步对应 1,094 和 120 个窗口。归一化误差汇总所有目标，COS 在每个窗口内去均值计算后平均。不同领域的 COS 不作跨域平均。
- 复用上轮 TQD 主模型与训练段滚动检查点。PGSC-4 不使用日周期或频谱能量。先在完整的 10 个任务上锁定各读出，再回放测试集。全部 4,400 行、13,200 个主实验和对照指标通过原始评分函数核验。验证集另计，曾用于 TQD 早停。
- prediction.csv 为三模型的十个任务，main_tables.csv 为与历史基线的长表。ablation.csv、paired.csv 和 sensitivity.csv 为消融、配对和敏感性明细，validation_sensitivity.csv 为验证段。network_ 前缀为网络等权汇总。lead_summary.csv 和 direct_summary.csv 为逐提前量和展开窗口结果。
- fit.json 记录四系数模型与各对照的拟合系数。完整模型顺序为 a1、a2、b1、b2。windows 目录保存逐窗口预测。per_seed.csv 中 6_ 开头的对照使用上一轮的已核验档案。verified.json 给出独立评分的复核结果。
- 在现有 E:/Memo 环境下运行以下命令。原始数据、TQD 权重及 PGSC-6 归档保留在项目原路径。备份未重复包含这些文件。

~~~powershell
Set-Location -LiteralPath 'E:\\Memo'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
& 'D:/Anaconda3/python.exe' -B -X utf8 run_train.py --mode lasc-study --study-stage pgsc4-full
& 'D:/Anaconda3/python.exe' -B -X utf8 script/verify_pgsc4.py
& 'D:/Anaconda3/python.exe' -B -X utf8 -m exp.exp_pgsc4_validation
& 'D:/Anaconda3/python.exe' -B -X utf8 script/report_pgsc4.py
~~~
"""
    (D/"README_zh.md").write_text(doc,encoding="utf8")

    def tex_table(caption,tag,head,body,cols):
        lines = [r"\begin{table*}[t]",r"\centering",r"\caption{"+caption+r"}\label{tab:pgfour"+tag+"}",
                 r"\resizebox{\textwidth}{!}{%",r"\begin{tabular}{"+cols+"}",r"\toprule",
                 " & ".join(head)+r" \\",r"\midrule"]
        for row in body:
            lines.append(" & ".join(str(v).replace("GÉANT",r"G\'EANT").replace("λ",r"$\lambda$") for v in row)+r" \\")
        return "\n".join(lines+[r"\bottomrule",r"\end{tabular}}",r"\end{table*}"])+"\n\n"

    tex = r"""% !TeX program = xelatex
% 在支持中文的论文中引入，依赖 graphicx 和 booktabs。
\subsection{PGSC-4 的预测结果}
将日周期拟合与频谱能量项同时移除后，保留两个校准量和四个读出系数。
对所有变体复用同一时域模型的权重，分别以训练段内向前滚动得到的预测拟合校准量。
每项任务使用相同的十个随机种子。网络任务采用按目标时刻聚合的预测，水文任务按不重叠窗口评估。
"""
    tex += tex_table(r"预测结果。每格依次为 NMAE、NRMSE 与 COS。末列为 PGSC-4 相对 PGSC-6 三项同时改善的种子数。",
                     "main",["数据集","$H$",*METHODS,"胜出次数"],predictions,"lc|ccc|c")
    tex += r"""表~\ref{tab:pgfourmain} 中，两个网络等权平均后，PGSC-4 在五步预测上的 NMAE 与 NRMSE
较 TQD 分别降低 2.84\% 和 3.78\%，较 PGSC-6 分别降低 0.14\% 和 0.43\%。
若逐窗口计分，其 NMAE 较 TQD 升高 0.46\%。二十步聚合预测中，
PGSC-4 相对 PGSC-6 的 NRMSE 降低 0.31\%，NMAE 却升高 1.99\%。
在六项水文任务中，只有 Coyote 八步的三项均值同时优于 PGSC-6。
 
\subsection{配对消融}
"""
    tex += tex_table(r"两网络等权平均的消融结果。每个对照重新拟合其读出系数。","abl",heads,abl,"l|ccc|ccc")
    tex += r"""表~\ref{tab:pgfourabl} 中，固定频率响应使用所有提前量的平均响应，
固定读出令 $1/h$ 项系数为零。滑动平均对照在对数域使用最近 $\min(L,4h)$ 个观测的均值，
保留四个读出系数。完整模型相对固定读出在两个网络、两种预测长度的 40 组配对中均同时改善三项指标。
动态频率响应相对固定响应在五步任务中三项均占优，在二十步任务则均落后。
去掉候选与 TQD 之差可以降低五步平均 NMAE，但同时提高 NRMSE。
 
\subsection{超参数敏感性}
"""
    gridrows = [[*x[:5],*y[2:5]] for x,y in zip(grids[5],grids[20])]
    tex += tex_table(r"PGSC-4 在两网络上的单因素敏感性实验。未改变的参数保持默认值。",
                     "grid",["参数","取值",*heads[1:]],gridrows,"lc|ccc|ccc")
    tex += r"""表~\ref{tab:pgfourgrid} 中，响应系数 $c=4$ 在五步验证集上的三项均值最优，
测试集则以 $c=8$ 略优。减小正则系数可降低五步测试误差，但验证集 NMAE 没有同步降低。
保留三个校准段可降低五步平均误差。主实验统一使用 $c=4$、$\lambda=0.03$ 和三个校准段，
未以测试集最优值替换默认值。由于同一网络测试时段曾用于结构探索，此处仅报告配对差异。
"""
    (D/"comparison_zh.tex").write_text(tex,encoding="utf8")
    print("Report ready",len(doc),len(tex))


if __name__=="__main__":
    report()
