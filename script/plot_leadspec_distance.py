"""Generate reusable Chinese scientific figures from the signed lead-study tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

H = (5,10,15,20)
BLUE,ORANGE,NAVY,ACCENT = "#16679D","#C05526","#18344D","#14836C"


def layout(title,subtitle,cols,legend=None):
    fig,axs = plt.subplots(2,2,figsize=(10.1,6.15))
    fig.subplots_adjust(top=.777,bottom=.118,left=.085,right=.966,wspace=.235,hspace=.46)
    fig.text(.055,.921,title,size=17,color=NAVY,fontweight="bold")
    fig.text(.056,.862,subtitle,size=10.2,color="#405A70")
    if legend is None:
        legend = [Line2D([0],[0],color=c,lw=2,marker=mk,markersize=5,ls=ls,label=label)
                  for c,mk,ls,label in zip((BLUE,ORANGE),("o","s"),("-","--"),cols)]
    fig.legend(handles=legend,ncol=len(legend),loc="upper right",bbox_to_anchor=(.98,.968),
               frameon=False,columnspacing=1.2,handlelength=2.4,fontsize=10.5)
    for i,(ax,h) in enumerate(zip(axs.flat,H)):
        ax.set_title("("+chr(97+i)+")   H = "+str(h),loc="left",fontsize=11.5,color=NAVY,fontweight="bold",pad=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("left","bottom"):
            ax.spines[side].set_color("#9CAFBF")
            ax.spines[side].set_linewidth(.7)
        ax.tick_params(length=3,color="#92A6B7",labelcolor=NAVY,labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y",lw=.65,color="#E1E9F0")
        ax.set_axisbelow(True)
        ax.axhline(0,color="#748A9A",lw=.95)
    return fig,axs


def write(f,fig,pdf):
    pdf.savefig(fig)
    fig.savefig(f.with_suffix(".pdf"))
    fig.savefig(f.with_suffix(".png"),dpi=180)
    plt.close(fig)


def run(out):
    for p in [Path("C:/Windows/Fonts/msyh.ttc"),Path("C:/Windows/Fonts/msyhbd.ttc")]:
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "pdf.fonttype":42,"axes.unicode_minus":False,"axes.labelcolor":NAVY,"text.color":NAVY})
    figures = out/"figures"
    figures.mkdir(exist_ok=True)
    df = pd.read_csv(out/"intervals.csv")
    curves = pd.read_csv(out/"shift_curve.csv")
    with PdfPages(figures/"LeadSpec_lead_diagnostics.pdf") as pdf:
        for k,label in (("constant","固定校准权重"),("fixed","固定频率响应")):
            fig,axs = layout("不同预测步的误差降幅","原 LeadSpec 相对"+label+"，两网络等权平均。阴影表示 95% 逐点时间分块区间，正值表示改善。",
                             ["NMAE","NRMSE"])
            part = df[(df.dataset=="mean")&(df.scope=="lead")&(df.control==k)&(df.block==96)]
            for pos,(ax,h) in enumerate(zip(axs.flat,H)):
                g = part[part.horizon==h].sort_values("lead")
                x = g.lead.to_numpy()
                for field,c,mk,ls in (("NMAE",BLUE,"o","-"),("NRMSE",ORANGE,"s","--")):
                    ax.fill_between(x,g[field+"_lo"].to_numpy(),g[field+"_hi"].to_numpy(),color=c,alpha=.12,lw=0)
                    ax.plot(x,g[field+"_pct"].to_numpy(),color=c,marker=mk,ms=4,lw=1.6,ls=ls)
                ax.set_xticks([1,2,3,4,5] if h==5 else [1,2,4,6,8,10] if h==10 else [1,3,6,9,12,15] if h==15 else [1,4,8,12,16,20])
                if pos%2==0:
                    ax.set_ylabel("相对降幅（%）")
                if pos>=2:
                    ax.set_xlabel("窗口内预测步 h")
            write(figures/("lead_vs_"+k),fig,pdf)
        fig,axs = layout("校准权重错位后的误差变化","只循环移动权重的步长索引，每种错位都重新拟合四个系数。纵轴为主表误差相对正确顺序的增幅。",
                         ["NMAE","NRMSE"])
        for pos,(ax,h) in enumerate(zip(axs.flat,H)):
            g = curves[(curves.dataset=="mean")&(curves.scope=="aggregate")&
                       (curves.fit=="fit")&(curves.horizon==h)].sort_values("shift")
            for field,c,mk,ls in (("NMAE",BLUE,"o","-"),("NRMSE",ORANGE,"s","--")):
                ax.plot(np.arange(h),np.r_[0.,g[field+"_rise"].values],color=c,marker=mk,lw=1.6,ls=ls,ms=4)
            ax.set_xticks([0,1,2,3,4] if h==5 else [0,2,4,6,8,9] if h==10 else [0,3,6,9,12,14] if h==15 else [0,4,8,12,16,19])
            if pos%2==0:
                ax.set_ylabel("误差增幅（%）")
            if pos>=2:
                ax.set_xlabel("循环右移步数")
        write(figures/"lead_shift",fig,pdf)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parents[1]/"results"/"leadspec_lead_study")
    run(parser.parse_args().output_dir)
