"""Format verified DATP-Net main-table results as a Chinese PDF and a booktabs fragment."""
from pathlib import Path
import csv
import json
import hashlib

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/lasc_datp_main"
OUT = ROOT / "output/pdf/DATP_main_comparison_zh.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
proof = json.loads((DATA/"verified.json").read_text(encoding="utf8"))
assert proof["status"] == "passed"
for name, sha in proof["sha256"].items():
    assert hashlib.sha256((DATA/name).read_bytes()).hexdigest() == sha


def read(name):
    with (DATA / (name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


ds = {"abilene":"Abilene", "geant":"GÉANT"}
keys = ["NMAE","NRMSE","COS"]
pairs = [(d,h) for h in (5,20) for d in ds]
ours = "TQD + LASC + Single-Gate"
ref = "DATP-Net"
rows = read("main_table")
table = {(r["dataset"],int(r["horizon"]),r["model"]):r for r in rows}
methods = [ours] + list(dict.fromkeys(r["model"] for r in rows if r["source"]=="paper"))
comparisons = {(r["dataset"],int(r["horizon"]),r["metric"]):r for r in read("comparisons")}
assert len(table)==56 and len(methods)==13 and len(comparisons)==12
assert sum(float(r["gain_over_DATP"])>0 for r in comparisons.values())==7


def value(d,h,m,k):
    return float(table[d,h,m][k])


def ranked(h,m):
    for d in ds:
        for k in keys:
            order = sorted(set(round(value(d,h,n,k),4) for n in methods),reverse=(k=="COS"))
            score = value(d,h,m,k)
            yield "%.4f"%score, order.index(round(score,4))+1


def tex():
    parts = [r"% 内部实验对照。中文文档需要 booktabs、graphicx 和中文字体支持。",
             r"% 原稿表 V、VI 的网络流量列为历史报告值。TQD 消融单列，不参与主表排名。"]
    for h in (5,20):
        parts.extend([r"\begin{table*}[t]", r"\centering", r"\small",
                      r"\caption{"+str(h)+r" 步网络流量预测结果。粗体与下划线分别表示最优和次优。}",
                      r"\label{tab:datp-main-"+str(h)+"}",
                      r"\resizebox{\linewidth}{!}{%",
                      r"\begin{tabular}{lrrrrrr}",r"\toprule",
                      r"模型 & \multicolumn{3}{c}{Abilene} & \multicolumn{3}{c}{G\'EANT} \\",
                      r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                      " & "+ " & ".join([r"NMAE$\downarrow$",r"NRMSE$\downarrow$",r"COS$\uparrow$"]*2)+r" \\",
                      r"\midrule"])
        for m in methods:
            formatted = [{1:r"\textbf{%s}",2:r"\underline{%s}"}.get(rank,"%s")%num for num,rank in ranked(h,m)]
            parts.append(m + " & " + " & ".join(formatted) + r" \\")
            if m==ours:
                parts.append(r"\midrule")
        parts.extend([r"\bottomrule",r"\end{tabular}%",r"}\par",
                      r"\vspace{3pt}\begin{minipage}{\linewidth}\footnotesize",
                      r"单门模型为本次 10 次独立训练的均值。其余模型取自 DATP-Net 稿件表 "+
                      ("V" if h==5 else "VI")+r"。每个测试时刻先对重叠预测取平均，再计算指标。",
                      r"\end{minipage}",r"\end{table*}",""])
    parts.extend([r"\begin{table*}[t]",r"\centering\small",
                  r"\caption{冻结同一 TQD 后加入 LASC 与单门融合的配对消融。数值为 10 次实验的均值和样本标准差。}",
                  r"\label{tab:datp-tqd-gate}",r"\resizebox{\linewidth}{!}{%",
                  r"\begin{tabular}{lrlrrr}",r"\toprule",
                  r"数据集 & 步长 & 模型 & NMAE$\downarrow$ & NRMSE$\downarrow$ & COS$\uparrow$ \\"])
    for d,h in pairs:
        parts.append(r"\midrule")
        for m in ("TQD",ours):
            vals = ["$%.4f" % value(d,h,m,k) + r" \pm %.4f$"%float(table[d,h,m][k+"_std"]) for k in keys]
            name = "Abilene" if d=="abilene" else r"G\'EANT"
            parts.append(f"{name} & {h} & {m} & " + " & ".join(vals)+r" \\")
    parts.extend([r"\bottomrule",r"\end{tabular}%",r"}",r"\end{table*}"])
    (DATA/"main_table.tex").write_text("\n".join(parts)+"\n", encoding="utf8")


for n, f in (("C","msyh.ttc"),("B","msyhbd.ttc"),("R","arial.ttf"),("D","arialbd.ttf")):
    pdfmetrics.registerFont(TTFont(n,"C:/Windows/Fonts/"+f,subfontIndex=0))
w, height = A4
c = Canvas(str(OUT), pagesize=A4)
c.setTitle("网络流量预测实验 | DATP-Net 主表对照")
c.setAuthor("Memo")
ink, muted, teal, red = "#132B40","#4B6072","#006E62","#A94730"
tint, gray, light = "#E5F5F1","#F0F4F7","#CEDAE1"
L,R = 38, w-38


def txt(x,y,s,size=10,font="C",color=ink,align="l",span=None):
    length = pdfmetrics.stringWidth(s,font,size)
    if span is not None and length>span:
        raise ValueError((s,length,span))
    x = x-{"l":0,"r":length,"c":length/2}[align]
    if x<L-1 or x+length>R+1:
        raise ValueError(("overflow",s,x,x+length))
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    c.drawString(x,height-y,s)
    return length


def line(y,x=L,xx=R,color=light,th=.55):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(th)
    c.line(x,height-y,xx,height-y)


def fill(y,hh,color):
    c.setFillColor(HexColor(color))
    c.rect(L,height-y-hh,R-L,hh,fill=1,stroke=0)


def page(no,title):
    txt(L,34,"MEMO   /   NETWORK TRAFFIC FORECASTING",8.5,"D",teal)
    txt(R,34,"内部实验记录     /     主表对照",8.5,"C",muted,"r")
    line(44,color=ink,th=1)
    txt(L,78,title,21,"B")
    line(796)
    txt(L,814,"DATP-Net 稿件第 10 页，表 V、VI  ·  仅列网络流量数据",8.4,"C",muted)
    txt(R,814,f"{no:02d}   /   02",9,"D",muted,"r")


def result():
    page(1,"单门时频模型与 DATP-Net 的预测表现")
    txt(L,102,"TQD + LASC + Single-Gate Fusion",11,"D",teal)
    txt(R,102,"历史窗口 96 步   /   每个设置 10 个种子",9,"C",muted,"r")
    fill(119,65,tint)
    txt(L+12,142,"单门模型在 12 项对比中有 7 项优于 DATP-Net",13,"B",teal)
    txt(L+12,161,"Abilene 5 步与 GÉANT 20 步的三项指标均领先。Abilene 20 步的 NMAE 降幅最大，达到 10.98%。",9.6)
    txt(L+12,176,"四个设置等权平均后，NMAE 降低 5.06%，NRMSE 降低 0.04%，COS 提高 0.0098。",9.6)
    txt(L,211,"01    与历史主表逐项对照",12.5,"B")
    txt(R,211,"绿色粗体为两种模型中的较优值",8.5,"C",muted,"r")
    xs = [203,263,334,394,465,525]
    line(223,color=ink,th=.85)
    for j,t in enumerate(("NMAE ↓","NRMSE ↓","COS ↑")):
        x = (xs[2*j]+xs[2*j+1])/2
        txt(x,239,t,9.5,"B",ink,"c")
        line(245,x-59,x+59)
    for x,t in [(L+6,"数据集"),(134,"步长")]:
        txt(x,260,t,9.2,"B",muted,"l")
    for x,t in zip(xs,["DATP-Net","单门模型"]*3):
        txt(x,260,t,8.7,"C",muted,"c")
    line(267)
    for i,(d,h) in enumerate(pairs+[("avg",0)]):
        yy=284+23*i
        if i==4:
            fill(yy-16,23,gray)
            txt(L+6,yy,"四组均值",9.8,"B")
        else:
            txt(L+6,yy,ds[d],10,"D")
            txt(144,yy,str(h),10,"R",ink,"c")
        for j,k in enumerate(keys):
            nums=[value(d,h,m,k) if h else sum(value(a,b,m,k) for a,b in pairs)/4 for m in (ref,ours)]
            for o,num in enumerate(nums):
                win=(num>nums[1-o]) if k=="COS" else (num<nums[1-o])
                txt(xs[2*j+o],yy,"%.4f"%num,10.2,"D" if win else "R",teal if win else ink,"c")
        line(yy+7)
    txt(L,405,"两项误差越低越好，COS 为去均值余弦相似度，越高越好。均值用未舍入的新实验结果计算。",8.8,"C",muted)
    txt(L,438,"02    单门时频模块带来了多少改善",12.5,"B")
    txt(L,458,"每组比较同一次训练的纯 TQD 与加入 LASC、单门融合后的结果。正数表示改善，括号内为胜出的种子数。",9.1,"C",muted)
    xx=[224,354,488]
    fill(471,23,gray)
    txt(L+6,487,"测试设置",9.3,"B")
    for x,t in zip(xx,["NMAE 降低量","NRMSE 降低量","COS 提高量"]):
        txt(x,487,t,9.3,"B",ink,"c")
    for i,(d,h) in enumerate(pairs):
        yy=510+i*23
        txt(L+6,yy,ds[d]+"   /   "+str(h)+" 步",9.6,"B")
        for x,k in zip(xx,keys):
            r=comparisons[d,h,k]
            gain=float(r["gain_over_TQD"])
            txt(x-5,yy,"%+.4f"%gain,10,"D",teal if gain>0 else red,"r")
            txt(x+2,yy,"(%s/10)"%r["paired_TQD_wins"],9.2,"R",muted)
        line(yy+7)
    txt(L,609,"Abilene 20 步的改善最稳定，10 次实验中三项指标均优于纯 TQD。两个数据集在 5 步下均由纯 TQD 领先。",9.2)
    txt(L,626,"GÉANT 20 步仅 NRMSE 均值改善，10 次中有 5 次胜出。这个结果不足以支持模块在各场景都有效。",9.2)
    txt(L,661,"03    实验口径",12.5,"B")
    notes=[
        "训练、验证、测试各含 2,100、300、600 个时刻。5 步和 20 步分别训练，使用 2026 至 2035 共 10 个种子。",
        "TQD 使用 Adam，初始学习率 0.0005，批量 32，最多 200 轮。早停耐心值为 40，按验证集 RMSE 选权重。",
        "冻结 TQD 后拟合频域分支，单门沿用 Adam 全批量训练，学习率 0.01。模型选择只用训练集和验证集。",
        "5 步和 20 步分别产生 596 和 581 个完整窗口。先对同一时刻的重叠预测取均值，再按种子计分并取均值。",
        "DATP-Net 与其余 11 种基线取自原表，未重训。原表仅提供四位小数的均值，无法进行配对显著性检验。"]
    for i,s in enumerate(notes):
        txt(L,682+i*20,s,9.1,"C",muted)
    c.showPage()


def full():
    page(2,"短期与长期预测主表")
    txt(L,102,"单门模型与原表 12 种方法共同排名。每列最优值用绿色粗体表示，次优值加下划线。",9.6,"C",muted)
    for start,h in [(130,5),(457,20)]:
        txt(L,start,("表 V    短期预测" if h==5 else "表 VI    长期预测")+"   /   "+str(h)+" 步",12.2,"B")
        cols=[194,259,324,389,454,519]
        line(start+11,color=ink,th=1)
        for x,t in [(259,"Abilene"),(454,"GÉANT")]:
            txt(x,start+25,t,10,"D",ink,"c")
            line(start+30,x-93,x+93)
        txt(L+6,start+44,"方法",9.4,"B",muted)
        for x,k in zip(cols,["NMAE ↓","NRMSE ↓","COS ↑"]*2):
            txt(x,start+44,k,8.6,"B",muted,"c")
        line(start+50,color=ink,th=.65)
        for i,m in enumerate(methods):
            yy=start+63+i*17.5
            if i==0:
                fill(yy-12.5,17.5,tint)
            if i==1:
                fill(yy-12.5,17.5,gray)
            if i==2:
                line(yy-12.5)
            name="TQD + LASC + 单门" if m==ours else m
            txt(L+6,yy,name,9.4,"B" if i<2 else "R",teal if i==0 else ink,span=117)
            for x,(num,rank) in zip(cols,ranked(h,m)):
                length=txt(x,yy,num,9.6,"D" if rank==1 else "R",teal if rank==1 else ink,"c")
                if rank==2:
                    line(yy+1.7,x-length/2,x+length/2,ink,.5)
        line(start+280,color=ink,th=.85)
    txt(L,760,"与原表中除 DATP-Net 外的 11 种基线相比，单门模型在四个设置的全部 12 项指标上均领先。",9.2)
    txt(L,777,"纯 TQD 为同一模型的消融对照，其结果见第 1 页，不纳入本页排名。",9,"C",muted)
    c.showPage()


tex()
result()
full()
c.save()
print(OUT)
