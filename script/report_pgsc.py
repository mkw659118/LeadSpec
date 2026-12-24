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
DATA = ROOT/"results/pgsc_datp_main"
OUT = ROOT/"output/pdf/PGSC_DATP_main_zh.pdf"
OUT.parent.mkdir(parents=True,exist_ok=True)
proof = json.loads((DATA/"verified.json").read_text(encoding="utf8"))
assert proof["status"]=="passed"
for name,digest in proof["files"].items():
    assert sha256((DATA/name).read_bytes()).hexdigest()==digest


def read(stem):
    with (DATA/(stem+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


ds = {"abilene":"Abilene","geant":"GÉANT"}
models = ("TQD","LASC","PGSC")
keys = ("NMAE","NRMSE","COS")
pairs = [(d,h) for h in (5,20) for d in ds]
data = {(r["dataset"],int(r["horizon"]),r["model"],r["level"]):r for r in read("summary")}
lead = {(r["dataset"],int(r["lead"]),r["model"]):r for r in read("by_lead") if r["horizon"]=="5"}
gate = read("diagnostic/gate")


def value(d,h,m,k,level="aggregate"):
    return float(data[d,h,m,level][k])


def result(d,h,m,k):
    return "%.4f ± %.4f"%(value(d,h,m,k),value(d,h,m,k+"_std"))


def best(d,h,m,k):
    score = [value(d,h,n,k) for n in models]
    return value(d,h,m,k)==(max(score) if k=="COS" else min(score))


def gain(d,h,k,ref):
    return (1-value(d,h,"PGSC",k)/value(d,h,ref,k))*100


def tex():
    lines = [r"% 需要中文环境以及 booktabs、graphicx。均值 ± 样本标准差。",
             r"\begin{table*}[t]",r"\centering\small",
             r"\caption{相同 TQD 权重下的频域校准对比。每个设置重复 10 次，先按目标时刻聚合重叠预测再计分。}",
             r"\label{tab:pgsc-datp}",r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{llrrr}",r"\toprule",
             r"数据集与步长 & 模型 & NMAE$\downarrow$ & NRMSE$\downarrow$ & COS$\uparrow$ \\"]
    for d,h in pairs:
        lines.append(r"\midrule")
        for m,model in zip(models,("TQD","TQD + LASC + Single-Gate","TQD + PGSC")):
            vals = []
            for k in keys:
                term = result(d,h,m,k).replace("±",r"\pm")
                if best(d,h,m,k):
                    term = r"\mathbf{"+term+"}"
                vals.append("$"+term+"$")
            tag = ("Abilene" if d=="abilene" else r"G\'EANT")+f" ({h})" if m=="TQD" else ""
            lines.append(tag+" & "+model+" & "+" & ".join(vals)+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}%","}",r"\end{table*}"])
    (DATA/"main_table.tex").write_text("\n".join(lines)+"\n",encoding="utf8")


for name,file in [("C","msyh.ttc"),("B","msyhbd.ttc"),("R","arial.ttf"),("D","arialbd.ttf")]:
    pdfmetrics.registerFont(TTFont(name,"C:/Windows/Fonts/"+file,subfontIndex=0))
w,H=A4
L,R=37.,w-37.
ink,muted,teal,red="#152F46","#495F70","#006859","#AE452F"
tint,gray,edge="#E6F5F0","#EFF3F7","#CFD8DF"
c=Canvas(str(OUT),pagesize=A4)
c.setTitle("PGSC 频域校准 | DATP-Net 主表配置下的网络流量预测")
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
    label(R,32,"PGSC    /    实验记录",9,"C",muted,"r")
    rule(43,ink,1)
    label(L,78,title,21,"B")
    label(L,101,sub,9.7,"C",muted)
    rule(795)
    label(L,814,"预测增益感知频域校准    /    Abilene 与 GÉANT    /    10 个配对随机种子",8.3,"C",muted)
    label(R,814,f"{i:02d}   /   02",9,"D",muted,"r")


def main():
    page(1,"PGSC 改善了两组 5 步预测的主表结果","同一组 TQD 权重，分别接入上一版 LASC 单门融合与 PGSC。每个设置独立训练 10 次。")
    rect(119,67,tint)
    label(L+11,141,"5 步预测    /    20 组配对中，两项误差均低于纯 TQD 和上一版 LASC",12.4,"B",teal)
    label(L+11,162,"两组数据集等权平均后，相对纯 TQD，NMAE 降低 2.17%，NRMSE 降低 2.75%。",9.8)
    label(L+11,178,"相对上一版 LASC，NMAE 降低 3.13%，NRMSE 降低 4.07%。未经时间聚合的结果见第 2 页。",9.8)
    label(L,213,"01   预测误差与趋势一致性",12.5,"B")
    label(R,213,"均值 ± 样本标准差    /    每组最优值加粗",8.8,"C",muted,"r")
    xs=[265,382,500]
    rect(226,24,gray)
    label(L+6,242,"测试设置",9.2,"B")
    label(147,242,"模型",9.2,"B",ink,"c")
    for x,name in zip(xs,["NMAE ↓","NRMSE ↓","COS ↑"]):
        label(x,242,name,9.4,"B",ink,"c")
    for j,(d,h) in enumerate(pairs):
        top=250+63*j
        rule(top)
        for i,m in enumerate(models):
            y=top+14.5+i*21
            if m=="PGSC":
                rect(y-14.5,21,tint)
            if i==0:
                label(L+6,y,ds[d],9.7,"D")
            if i==1:
                label(L+6,y,f"{h} 步",9,"C",muted)
            label(147,y,["TQD","TQD + LASC","TQD + PGSC"][i],9.4,"D" if i==2 else "R",teal if i==2 else ink,"c")
            for x,k in zip(xs,keys):
                mark=best(d,h,m,k)
                label(x,y,result(d,h,m,k),9.6,"D" if mark else "R",teal if mark else ink,"c")
    rule(502,ink,.8)
    label(L,520,"LASC 行包含上一版单门融合。NMAE、NRMSE 越低越好，去均值余弦相似度 COS 越高越好。",9,"C",muted)
    label(L,552,"02   PGSC 对两种参照模型的相对降幅",12.5,"B")
    rect(565,23,gray)
    label(L+6,580,"测试设置",9.2,"B")
    label(250,580,"相对 TQD",9.2,"B",ink,"c")
    label(448,580,"相对 LASC",9.2,"B",ink,"c")
    for x,k in zip((204,296,402,494),("NMAE","NRMSE")*2):
        label(x,602,k,9,"D",muted,"c")
    rule(608)
    for j,(d,h) in enumerate(pairs):
        y=624+j*21
        label(L+6,y,ds[d]+f"   /   {h} 步",9.5,"B")
        for x,(m,k) in zip((204,296,402,494),[(m,k) for m in models[:2] for k in keys[:2]]):
            g=gain(d,h,k,m)
            label(x,y,"%+.2f%%"%g,10,"D",teal if g>0 else red,"c")
        rule(y+6)
    label(L,714,"20 步时，Abilene 的两项误差均改善。GÉANT 的 NMAE 比纯 TQD 高 0.17%，NRMSE 低 0.64%。",9.3)
    label(L,741,"主表按 DATP-Net 的原始评估代码计分。输入长度 96，5 步和 20 步分别使用 596、581 个完整窗口。",9.1,"C",muted)
    label(L,758,"先将同一时刻来自不同窗口的预测取平均，再对 600 个目标时刻计算指标。配对种子取 2026 至 2035。",9.1,"C",muted)
    label(L,775,"主表、逐窗口两套结果共核验 720 个指标。旧模型的预测与归档逐点一致。",9.1,"C",muted)
    c.showPage()


def details():
    page(2,"5 步预测的改善来自哪些提前量","以下直接对每个窗口计分，保留相同的 596 个起点。正数代表误差降低，负数代表误差上升。")
    label(L,137,"01   逐步对比纯 TQD",12.6,"B")
    label(R,137,"每一列只评估指定提前量",8.8,"C",muted,"r")
    rect(149,24,gray)
    label(L+6,165,"数据集",9.2,"B")
    label(143,165,"指标",9.2,"B",ink,"c")
    for j in range(5):
        label(211+j*76,165,f"第 {j+1} 步",9.2,"B",ink,"c")
    for idx,(d,k) in enumerate((d,k) for d in ds for k in keys[:2]):
        y=189+idx*23
        if idx%2==0:
            label(L+6,y,ds[d],9.8,"D")
        label(143,y,k,9.3,"D",muted,"c")
        for j in range(5):
            a=float(lead[d,j+1,"TQD"][k])
            b=float(lead[d,j+1,"PGSC"][k])
            g=100*(1-b/a)
            label(211+j*76,y,"%+.2f%%"%g,10,"D",teal if g>0 else red,"c")
        rule(y+7)
    label(L,285,"Abilene 第 1 步两项误差上升，第 2 至 5 步均下降。GÉANT 的第 1 步两项误差都下降，第 3 步都上升。",9.2)
    label(L,316,"02   保留每个窗口的全部 5 个预测值",12.6,"B")
    rect(330,22,gray)
    for x,n in zip((79,181,294,405,505),["数据集","模型","NMAE ↓","NRMSE ↓","COS ↑"]):
        label(x,345,n,9.2,"B",ink,"c")
    for i,(d,m) in enumerate((d,m) for d in ds for m in models):
        y=368+21*i
        if i%3==0:
            label(79,y,ds[d],9.7,"D",ink,"c")
        if m=="PGSC":
            rect(y-14.5,21,tint)
        label(181,y,["TQD","TQD + LASC","TQD + PGSC"][i%3],9.5,"D" if m=="PGSC" else "R",ink,"c")
        for x,k in zip((294,405,505),keys):
            label(x,y,"%.5f"%value(d,5,m,k,"direct"),9.8,"R",ink,"c")
        if i%3==2:
            rule(y+6.5)
    label(L,500,"逐窗口 NRMSE 在两组都优于两个参照模型。NMAE 在 Abilene 略优于 TQD，在 GÉANT 略差于 TQD。",9.1)
    label(L,531,"03   单独检查门控的贡献",12.6,"B")
    label(L,550,"固定三组校准系数，将门强制全开。下表按第 1 页主表口径比较，门值为测试窗口内均值。",9.1,"C",muted)
    rect(562,23,gray)
    for x,n in zip((79,170,293,469),["数据集","平均门值","全开  NMAE / NRMSE","自适应  NMAE / NRMSE"]):
        label(x,577,n,9.1,"B",ink,"c")
    for i,d in enumerate(ds):
        y=601+i*23
        label(79,y,ds[d],9.6,"D",ink,"c")
        for x,name in [(293,"force_open"),(469,"PGSC")]:
            a=[r for r in gate if r["dataset"]==d and r["model"]==name and r["horizon"]=="5" and r["level"]=="aggregate"]
            assert len(a)==10
            if name=="PGSC":
                label(170,y,"%.3f"%mean(float(r["mean_gate"]) for r in a),9.7,"R",ink,"c")
            label(x,y,"  /  ".join("%.5f"%mean(float(r[k]) for r in a) for k in keys[:2]),9.7,"R",ink,"c")
        rule(y+6)
    label(L,651,"Abilene 的全开结果更好，GÉANT 的自适应门更好。模型总体的改善不能全部归因于门控。",9.4)
    label(L,684,"04   校准如何工作",12.6,"B")
    notes=["TQD 保持冻结。每次预测从历史窗口提取频域平滑值、最新观测与平滑值的偏差及被削弱频带的能量。",
           "训练段内进行三轮向前验证，每轮拟合 9 个校准系数。预测时，三轮建议方向越一致，门值通常越大。",
           "优化同时考虑重叠预测聚合误差和各提前量的误差。全局强度由验证集选定，两个数据集和步长共用。",
           "该测试段在此前的模型探索中已经使用。结果反映相同数据上的配对比较，跨时间段表现仍需验证。"]
    for j,s in enumerate(notes):
        label(L,706+j*20,s,9.1,"C",muted)
    c.showPage()


tex()
main()
details()
c.save()
print(OUT)
