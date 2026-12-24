"""Render measured data as editable LaTeX tables and TikZ figures."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"results/pgsc6_full"
DEST = ROOT/"output/pdf/PGSC6_full"
DS = ("abilene","geant","almaden","coyote","lexington")
NAMES = dict(zip(DS,["Abilene",r"G\'EANT","Almaden","Coyote","Lexington"]))
KEYS = ["NMAE","NRMSE","COS"]
LABEL = "PGSC-6"
CITES = dict(zip(["PMDformer","HMformer","FeTS","TimesNet","iTransformer","FEDformer",
    "PatchTST","WPMixer","P-sLSTM","xLSTMTime","xLSTM-Mixer"],
    "pmd hm fets timesnet itrans fedformer patchtst wpmixer pslstm xltime xlmix".split()))
VAR = {LABEL:"PGSC-6","TQD":"TQD","no_phase":"去日周期","fixed_band":"固定频率响应",
       "no_inverse":r"去 $1/h$ 读出","no_energy":r"去 $R_h$","no_anchor":r"去 $x_t-S_h$",
       "no_level":r"去 $S_h-T_h$"}
TAB = "\\\\\n"


def rows(stem):
    with (SRC/(stem+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def match(data,**params):
    a = [r for r in data if all(r[k]==str(value) for k,value in params.items())]
    if len(a)!=1:
        raise KeyError(params)
    return a[0]


def fd(x,n=4):
    return ("%.*f"%(n,float(x)))


def cell(r,k):
    text = fd(r[k])
    rank = int(r[k+"_rank"])
    if rank==1:
        return r"\textbf{"+text+"}"
    if rank==2:
        return r"\underline{"+text+"}"
    return text


def head(ds,left="Model"):
    n = len(ds)
    cols = "l"+"|ccc"*n
    header = [r"\multirow{2}{*}{"+left+"}"]+[
       r"\multicolumn{3}{"+("c|" if i<n-1 else "c")+"}{"+NAMES[dataset]+"}" for i,dataset in enumerate(ds)]
    return (r"\begin{tabular}{"+cols+"}\n"+r"\toprule"+"\n"+" & ".join(header)+TAB+
       "".join(r"\cmidrule(lr){%d-%d}"%(2+3*j,4+3*j) for j in range(n))+"\n"+
       " & ".join([""]+KEYS*n)+TAB+r"\midrule"+"\n")


def body(data,ds,tag):
    out = ""
    for name in [LABEL,*CITES]:
        label = r"\textbf{PGSC-6}" if name==LABEL else name+r"~\cite{"+CITES[name]+"}"
        vals = [cell(match(data,panel=tag,dataset=d,model=name),k) for d in ds for k in KEYS]
        out += " & ".join([label,*vals])+TAB
    return out


def table(tag):
    hs = ("短期",5,8,"short") if tag=="V" else ("长期",20,72,"long")
    data = rows("main_tables")
    return (r"""\begin{table*}[!t]
\centering
\caption{%s预测结果。网络流量预测 %d 步，水文预测 %d 步。NMAE、NRMSE 越低越好，COS 越高越好。各列最优值加粗，次优值加下划线。}
\label{tab:p6%s}
\setlength{\tabcolsep}{4.1pt}\renewcommand{\arraystretch}{1.06}
\resizebox{\textwidth}{!}{%%
"""%hs+head(DS)+body(data,DS,tag)+r"""\bottomrule
\end{tabular}}
\end{table*}""")


def robust():
    data = rows("robustness_tables")
    txt = r"""\begin{table}[!t]
\centering
\caption{历史观测缺失时的五步预测。历史基线采用线性插值，PGSC-6 使用观测掩码和前向填充。}
\label{tab:p6missing}
\setlength{\tabcolsep}{3.7pt}\renewcommand{\arraystretch}{1.04}
\resizebox{\columnwidth}{!}{%
"""+head(DS[:2])
    for tag,title in [("VII-random",r"随机缺失（5\%）"),("VII-block",r"连续缺失（窗口的 20\%）")]:
        if tag=="VII-block":
            txt+=r"\midrule"+"\n"
        txt+=r"\multicolumn{7}{c}{\textbf{"+title+"}}"+TAB+r"\midrule"+"\n"
        txt+=body(data,DS[:2],tag)
    return txt+r"""\bottomrule
\end{tabular}}
\end{table}"""


def relative():
    data = rows("paired")
    out = ""
    for d in DS:
        for j,h in enumerate((5,20) if d in DS[:2] else (8,72)):
            r = match(data,dataset=d,horizon=h,reference="TQD",condition="clean")
            out += " & ".join([NAMES[d] if not j else "",str(h),*["%+.2f"%float(r[x])
                 for x in ("NMAE_drop","NRMSE_drop")],"%+.4f"%float(r["COS_gain"]),r["error_wins"]+"/10"])+TAB
        if d=="geant":
            out += "\\midrule\n"
    return out


def ablation():
    a = rows("summary")
    out = head(DS[:2],"Variant")
    for h,c,caption in [(5,"clean","完整输入，5 步"),(20,"clean","完整输入，20 步"),(5,"block","连续缺失，5 步")]:
        if h!=5 or c!="clean":
            out += "\\midrule\n"
        out+=r"\multicolumn{7}{c}{\textbf{"+caption+"}}"+TAB+"\\midrule\n"
        values = [[fd(match(a,dataset=d,horizon=h,variant=m,condition=c)[k]) for d in DS[:2] for k in KEYS] for m in VAR]
        for m,cols in zip(VAR,values):
            cells = []
            for j,x in enumerate(cols):
                best = (max if j%3==2 else min)(r[j] for r in values)
                cells.append(r"\textbf{"+x+"}" if x==best else x)
            out+=" & ".join([VAR[m],*cells])+TAB
    return out+r"""\bottomrule
\end{tabular}"""


def lead():
    lead = rows("lead_summary")
    out = ""
    for d in DS[:2]:
        for i in range(1,6):
            part = [match(lead,dataset=d,horizon=5,lead=i,variant=m) for m in ("TQD",LABEL)]
            out+=" & ".join([NAMES[d] if i==1 else "",str(i)]+[fd(r[k]) for k in KEYS for r in part])+TAB
        if d=="abilene":
            out+="\\midrule\n"
    return out


def costs():
    data = rows("sla_targets_summary")
    out = ""
    for d in DS[:2]:
        for j,h in enumerate([5,20]):
            cells = []
            for target in [.1,.15,.2]:
                vals = [fd(match(data,dataset=d,variant=m,target=target,horizon=h)["cost"]) for m in ["TQD",LABEL]]
                cells += [r"\textbf{"+x+"}" if x==min(vals) else x for x in vals]
            out+=" & ".join([NAMES[d] if not j else "",str(h),*cells])+TAB
        if d=="abilene":
            out+="\\midrule\n"
    return out


def stability():
    data = rows("summary")
    out = ""
    for d in DS:
        for j,h in enumerate((5,20) if d in DS[:2] else (8,72)):
            r = match(data,dataset=d,horizon=h,condition="clean",variant=LABEL)
            cells = ["$"+fd(r[k],5)+r"\pm"+fd(r[k+"_std"],5)+"$" for k in KEYS]
            out += " & ".join([NAMES[d] if j==0 else "",str(h),*cells])+TAB
        if d=="geant":
            out += "\\midrule\n"
    return out


def sensitivity():
    data = rows("summary")
    out = ""
    for row,(d,lo,hi) in enumerate([("abilene",.47,.50),("geant",.38,.40)]):
        for col,(labels,keys,title) in enumerate([
             (["1","2","4","8","16"],["c1","c2",LABEL,"c8","c16"],r"响应系数 $c$"),
             ([".003",".01",".03",".1",".3"],["r003","r01",LABEL,"r10","r30"],r"正则系数 $\lambda$"),
             (["1","2","3"],["last1","last2",LABEL],"校准段数")]):
            series = [float(match(data,dataset=d,variant=k,horizon=5,condition="clean")["NMAE"]) for k in keys]
            assert min(series)>=lo and max(series)<=hi
            x = np.linspace(.1,2.4,len(keys))
            y = (np.asarray(series)-lo)/(hi-lo)*1.37
            out+="\\begin{scope}[shift={(%.2f,%.2f)}]\n"%(col*2.94,-row*2.15)
            if col==0:
                out+="\\node[rotate=90] at (-.92,.7) {"+NAMES[d]+"};\n"
            for t in [0,.5,1]:
                out+="\\draw[black!20,line width=.25pt] (0,%.3f)--(2.5,%.3f);\n"%(t*1.37,t*1.37)
                if col==0:
                    out+="\\node[left,inner sep=1pt] at (0,%.3f) {%.3f};\n"%(t*1.37,lo+t*(hi-lo))
            out+=r"\draw[black!70] (0,1.37)--(0,0)--(2.5,0);"+"\n"
            out+=r"\draw[pSixBlue,line width=.8pt] "+"--".join("(%.4f,%.4f)"%xy for xy in zip(x,y))+";\n"
            for j,(a,b) in enumerate(zip(x,y)):
                out+="\\node[below,inner sep=2pt] at (%.4f,0) {%s};\n"%(a,labels[j])
                color = "pSixOrange" if keys[j]==LABEL else "pSixBlue"
                out+="\\fill[%s] (%.4f,%.4f) circle (%.1fpt);\n"%(color,a,b,2 if keys[j]==LABEL else 1.25)
            if row:
                out+="\\node at (1.25,-.65) {"+title+"};\n"
            out+="\\end{scope}\n"
    return out


def traces():
    code = ""
    for j,d in enumerate(DS[:2]):
        all_runs = []
        for seed in range(2026,2036):
            with np.load(SRC/"runs"/(d+"_H5")/("seed%d.npz"%seed)) as a:
                def agg(z):
                    ids = (np.arange(len(z))[:,None]+np.arange(5)).ravel()
                    return np.bincount(ids,weights=z.ravel())/np.bincount(ids)
                all_runs.append([agg(a[k]) for k in ["truth","TQD",LABEL]])
        z = np.mean(all_runs,0)
        z = z[:,:96]/z[0].mean()
        top = int(np.ceil(z.max()/2.)*2)
        code+="\\begin{scope}[shift={(0,%.2f)}]\n"%(-j*2.47)
        for t in (0,top/2,top):
            code+="\\draw[black!20,line width=.25pt] (0,%.4f)--(7.9,%.4f);\n"%(t/top*1.83,t/top*1.83)
            code+="\\node[left] at (0,%.4f) {%.0f};\n"%(t/top*1.83,t)
        code+=r"\draw (0,1.83)--(0,0)--(7.9,0);"+"\n"
        code+="\\node[anchor=south west,inner sep=1pt] at (0,1.85) {"+NAMES[d]+"};\n"
        for i in (1,24,48,72,96):
            code+="\\node[below,inner sep=1pt] at (%.4f,0) {%d};\n"%((i-1)*7.9/95,i)
        for label,series in zip(["black!70,line width=.57pt","pSixOrange,dashed,line width=.73pt","pSixBlue,line width=.79pt"],z):
            code+="\\draw["+label+"] "+"--".join("(%.4f,%.4f)"%(i*7.9/95,y/top*1.83) for i,y in enumerate(series))+";\n"
        code+="\\end{scope}\n"
    return code


def run():
    content = (ROOT/"script/pgsc6_experiments_zh.tpl").read_text(encoding="utf8")
    for name,table_text in [("SHORT",table("V")),("LONG",table("VI")),("ROBUST",robust()),
        ("RELATIVE",relative()),("ABLATION",ablation()),("LEAD",lead()),
        ("STABILITY",stability()),("COSTS",costs()),("SENSITIVITY",sensitivity()),("TRACES",traces())]:
        marker = "@@"+name+"@@"
        if content.count(marker)!=1:
            raise ValueError(marker)
        content = content.replace(marker,table_text)
    assert "@@" not in content and "datp" not in content.lower()
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/"experiments_zh.tex").write_text(content,encoding="utf8")
    print("Generated",len(content),"characters")


if __name__=="__main__":
    run()
