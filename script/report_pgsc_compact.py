"""Generate a compact Chinese experiment report from the verified PGSC run."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results/pgsc_compact_datp_main"
OUT = ROOT/"output/pdf/PGSC_compact_zh.pdf"
OUT.parent.mkdir(parents=True,exist_ok=True)
proof = json.loads((DATA/"verified.json").read_text(encoding="utf8"))
assert proof["status"]=="passed"
for name,digest in proof["files"].items():
    assert sha256((DATA/name).read_bytes()).hexdigest()==digest


def read(stem):
    with (DATA/(stem+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


for name,file in [("C","msyh.ttc"),("B","msyhbd.ttc"),("R","arial.ttf"),("D","arialbd.ttf")]:
    pdfmetrics.registerFont(TTFont(name,"C:/Windows/Fonts/"+file,subfontIndex=0))
w,H=A4
L,R=37.,w-37.
ink,muted,teal,red="#152F46","#495F70","#006859","#AE452F"
tint,gray,edge="#E6F5F0","#EFF3F7","#CFD8DF"
c=Canvas(str(OUT),pagesize=A4)
c.setTitle("PGSC 简化实验 | DATP-Net 主表配置下的网络流量预测")
c.setAuthor("Memo")


def label(x,y,text,size=9.5,font="C",color=ink,align="l"):
    width=pdfmetrics.stringWidth(text,font,size)
    start=x-{"l":0,"r":width,"c":width/2}[align]
    assert start>=L-1 and start+width<=R+1,(text,width)
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    c.drawString(start,H-y,text)


def rule(y,color=edge,width=.55):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(L,H-y,R,H-y)


def rect(y,ht,color):
    c.setFillColor(HexColor(color))
    c.rect(L,H-y-ht,R-L,ht,fill=1,stroke=0)


def page(i,title,sub):
    label(L,32,"MEMO    /    NETWORK TRAFFIC FORECASTING",8.7,"D",teal)
    label(R,32,"PGSC    /    简化实验",9,"C",muted,"r")
    rule(43,ink,1)
    label(L,78,title,21,"B")
    label(L,101,sub,9.7,"C",muted)
    rule(795)
    label(L,814,"预测增益感知频域校准    /    Abilene 与 GÉANT    /    10 个配对随机种子",8.3,"C",muted)
    label(R,814,f"{i:02d}   /   02",9,"D",muted,"r")


from statistics import mean

networks = {"abilene":"Abilene","geant":"GÉANT"}
methods = ["TQD","LASC","PGSC","PGSC-Lite","PGSC-9","PGSC-6"]
metrics = ["NMAE","NRMSE","COS"]
main = {(r["dataset"],int(r["horizon"]),r["model"],r["level"]):r for r in read("summary")}
leads = {(r["dataset"],int(r["lead"]),r["model"]):r for r in read("by_lead") if r["horizon"]=="5"}
timing = read("diagnostic/timing")
assert len(main)==48 and len(leads)==60 and len(timing)==32


def val(d,h,m,k,level="aggregate"):
    return float(main[d,h,m,level][k])


def best(d,h,m,k):
    v = [val(d,h,n,k) for n in methods]
    return val(d,h,m,k)==(max(v) if k=="COS" else min(v))


def head(y,xs,items):
    rect(y,22,gray)
    for x,s in zip(xs,items):
        label(x,y+15,s,9.2,"B",ink,"c")


def grid(y,h):
    label(L,y,("01   5 步预测" if h==5 else "02   20 步预测"),12.4,"B")
    label(R,y,"10 次实验均值    /    每列最优值加粗",8.6,"C",muted,"r")
    xx=[168,239,310,381,452,523]
    rect(y+11,37,gray)
    label(L+7,y+36,"模型",9.4,"B")
    for d,x in zip(networks,[239,452]):
        label(x,y+25,networks[d],9.9,"D",ink,"c")
    for x,t in zip(xx,["NMAE ↓","NRMSE ↓","COS ↑"]*2):
        label(x,y+41,t,8.5,"B",muted,"c")
    for j,m in enumerate(methods):
        yy=y+63+j*20
        if m=="PGSC-6":
            rect(yy-14.5,20,tint)
        if j==3:
            rule(yy-14.5)
        label(L+7,yy, "PGSC-Lite (2)" if j==3 else m,9.7,"D" if j in (2,5) else "R",teal if j==5 else ink)
        for x,(d,k) in zip(xx,[(d,k) for d in networks for k in metrics]):
            win=best(d,h,m,k)
            label(x,yy,"%.5f"%val(d,h,m,k),9.6,"D" if win else "R",teal if win else ink,"c")
    rule(y+169,ink,.65)


def first():
    page(1,"六系数 PGSC 保住了 5 步主表优势","冻结同一批 TQD 权重，按 DATP-Net 表 V、VI 的网络流量设置比较。LASC 行使用上一版单门融合。")
    rect(119,65,tint)
    label(L+11,140,"两组网络共 20 次配对，两项误差均低于纯 TQD 和旧 LASC",12.5,"B",teal)
    label(L+11,160,"5 步预测按数据集等权平均，PGSC-6 相对 TQD 的 NMAE 降低 2.71%，NRMSE 降低 3.37%。",9.5)
    label(L+11,177,"相对原 PGSC，平均降幅为 0.55% 和 0.64%。改善来自 Abilene，GÉANT 的两项误差略有上升。",9.5)
    grid(211,5)
    label(L,398,"相对原 PGSC，Abilene 的两项误差分别下降 1.05% 和 1.31%，GÉANT 上升 0.09% 和 0.10%。",9.2)
    grid(430,20)
    label(L,617,"20 步下，PGSC-6 在 Abilene 的两项误差均优于原 PGSC。GÉANT 的 NMAE 比纯 TQD 高 0.81%。",9.2)
    label(L,653,"03   如何理解主表",12.4,"B")
    notes=[
      "输入 96 步，训练、验证、测试各含 2,100、300、600 个时刻。两个网络各按 5 步、20 步分别拟合。",
      "步幅为 1，5 步和 20 步分别得到 596、581 个完整窗口。对同一时刻的多次预测先取均值，再计算指标。",
      "每个设置使用 2026 至 2035 共 10 个种子。两项误差越低越好，去均值余弦相似度 COS 越高越好。",
      "先评估两系数版，再补充六系数与九系数对照。各数据集均采用同一结构，未按测试结果逐项拼接。",
      "本轮复用了此前的测试时间段。这里报告的是探索性配对结果，独立时间段的效果仍需验证。"]
    for i,s in enumerate(notes):
        label(L,674+i*22,s,9.25,"C",muted)
    c.showPage()


def second():
    page(2,"短期预测的收益和取舍","5 步主表对多个预测取平均。以下分开报告每个提前量和全部窗口的误差。")
    label(L,133,"01   PGSC-6 相对纯 TQD 的逐步误差降幅",12.4,"B")
    label(R,133,"正值表示改善",8.8,"C",muted,"r")
    xs=[77,144,219,294,369,444,519]
    head(145,xs,["网络","指标"]+[f"第 {i} 步" for i in range(1,6)])
    for i,(d,k) in enumerate((d,k) for d in networks for k in metrics[:2]):
        y=183+i*22
        if i%2==0:
            label(xs[0],y,networks[d],9.7,"D",ink,"c")
        label(xs[1],y,k,9,"D",muted,"c")
        for j in range(1,6):
            change=100*(1-float(leads[d,j,"PGSC-6"][k])/float(leads[d,j,"TQD"][k]))
            label(xs[1+j],y,"%+.2f%%"%change,9.9,"D",teal if change>0 else red,"c")
        rule(y+6)
    label(L,275,"只看第 1 步，Abilene 的 NMAE 和 NRMSE 分别上升 2.71% 和 3.30%。GÉANT 的 NRMSE 降低 0.47%。",9.1)
    label(L,307,"02   逐窗口计分，保留全部 2,980 个预测值",12.4,"B")
    xs=[92,211,311,414,514]
    head(319,xs,["模型","Abilene NMAE","Abilene NRMSE","GÉANT NMAE","GÉANT NRMSE"])
    for j,m in enumerate(["TQD","PGSC","PGSC-6"]):
        y=357+j*21
        if m=="PGSC-6":
            rect(y-15,21,tint)
        label(xs[0],y,m,9.6,"D",ink,"c")
        for x,(d,k) in zip(xs[1:],[(d,k) for d in networks for k in metrics[:2]]):
            label(x,y,"%.5f"%val(d,5,m,k,"direct"),9.6,"R",ink,"c")
    rule(405)
    label(L,425,"逐窗口计分时，PGSC-6 相对 TQD 的两组平均 NMAE 上升 0.18%，NRMSE 降低 0.31%。",9.25)
    label(L,458,"03   简化了哪些部分",12.4,"B")
    xs=[89,178,348,507]
    head(470,xs,["版本","校准系数","推理结构","5 步耗时"])
    detail=["三路校准与一致性门控","无日周期拟合，两个偏差项","合并为一次投影，保留能量占比","合并为一次投影，去掉能量占比"]
    for j,m in enumerate(methods[2:]):
        y=508+22*j
        if j==3:
            rect(y-15,21,tint)
        label(xs[0],y,m,9.6,"D",teal if j==3 else ink,"c")
        label(xs[1],y,["27","2","9","6"][j],10,"R",ink,"c")
        label(xs[2],y,detail[j],9.1,"C",ink,"c")
        cost=mean(float(r["median_us"]) for r in timing if r["mode"]=="end_to_end" and r["horizon"]=="5" and r["model"]==m)
        label(xs[3],y,"%.3f ms"%(cost/1000),9.5,"R",ink,"c")
    rule(580)
    notes=[
      "系数只计校准读出。原 PGSC、九系数版与六系数版均保留 6 个日周期谐波系数。三段滚动样本仍用于离线拟合。",
      "单线程 CPU，批量 32，包含 TQD 前向和校准。每轮 50 次，共 12 轮，对两组中位耗时取均值，不含数据加载。"]
    for i,s in enumerate(notes):
        label(L,598+17*i,s,8.7,"C",muted)
    label(L,652,"04   六系数版如何得到预测",12.4,"B")
    for i,s in enumerate([
      "频域分支先提取平滑预测 S，再计算三个量，即 S 与 TQD 之差、最新流量与 S 之差、被削弱频带的均方根。",
      "每个量的权重均按 a + b / h 计算，h 表示实际提前量。三项各用两个系数，乘积求和后加回 TQD 预测。",
      "三轮历史拟合得到的系数提前取平均，推理时只需一次线性校准。权重随步长连续变化，没有固定切换点。",
      "九系数版等价于上一版将门控完全打开的对照。两系数版同时简化了时频特征，在 GÉANT 上未能超过 TQD。"]):
        label(L,675+i*23,s,9.25,"C",muted)
    c.showPage()


def tex():
    lines = [r"% 中文文档需加载 booktabs 和 graphicx。数据为 10 个种子的均值和样本标准差。"]
    for h in (5,20):
        lines.extend([r"\begin{table*}[t]",r"\centering\small",r"\caption{"+str(h)+r" 步预测结果。按目标时刻聚合重叠预测后计分，加粗表示最优。}",
                      r"\label{tab:pgsc-compact-"+str(h)+"}",r"\resizebox{\linewidth}{!}{%",r"\begin{tabular}{lrrrrrr}",r"\toprule",
                      r"模型 & \multicolumn{3}{c}{Abilene} & \multicolumn{3}{c}{G\'EANT} \\",
                      r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                      r" & NMAE$\downarrow$ & NRMSE$\downarrow$ & COS$\uparrow$ & NMAE$\downarrow$ & NRMSE$\downarrow$ & COS$\uparrow$ \\",r"\midrule"])
        for m in methods:
            nums=[]
            for d in networks:
                for k in metrics:
                    v=r"%.5f \pm %.5f"%(val(d,h,m,k),val(d,h,m,k+"_std"))
                    nums.append("$"+(r"\mathbf{"+v+"}" if best(d,h,m,k) else v)+"$")
            lines.append((m if m=="TQD" else "TQD + "+m)+" & "+" & ".join(nums)+r" \\")
            if m=="PGSC":
                lines.append(r"\midrule")
        lines.extend([r"\bottomrule",r"\end{tabular}%","}",r"\end{table*}",""])
    (DATA/"main_table.tex").write_text("\n".join(lines),encoding="utf8")


tex()
first()
second()
c.save()
print(OUT)
