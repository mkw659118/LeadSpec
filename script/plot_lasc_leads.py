"""Publication figures from the saved CSVs. No inference or training."""
import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.ticker import MaxNLocator

DIR = Path(__file__).resolve().parents[1] / "results" / "lasc_simple_leads"
FONT = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DengXian")
             if n in {f.name for f in fm.fontManager.ttflist}), "DejaVu Sans")
INK, MUTED, RULE, BLUE = "#132d41", "#486277", "#dbe3ea", "#0068a5"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"],
                     "axes.unicode_minus": False, "font.size": 10, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlecolor": INK, "svg.fonttype": "path", "svg.hashsalt": "lasc"})


def read(name):
    with (DIR / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(DIR / (name + ".png"), dpi=170, facecolor="white")
    fig.savefig(DIR / (name + ".svg"), facecolor="white", metadata={"Date": None})
    plt.close(fig)


def panel(ax, title):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", pad=12, fontweight="bold", fontsize=12)


def lead_plot():
    data = read("by_lead")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.3))
    fig.subplots_adjust(left=.074, right=.978, wspace=.16, top=.73, bottom=.23)
    fig.text(.044, .907, "不同预测步长下，哪种分解的误差更低？", fontsize=16, weight="bold")
    fig.text(.044, .847, r"各对照的 NMAE 减去简化版 LASC 的 NMAE（$\times 10^{-4}$）"
             "    ·    零线上方表示 LASC 误差更低", color=MUTED, fontsize=10)
    styles = [("fixed1", "Fixed-1", "#b05c1d", "--", "s"),
              ("fixed5", "Fixed-5", "#168778", "-.", "v"),
              ("fixed10", "Fixed-10", "#7856a2", ":", "D"),
              ("reverse", "反向步长", "#85929d", "--", "x"),
              ("fixed20", "Fixed-20（验证集选定）", BLUE, "-", "o")]
    for ax, ds, title in zip(axes, ("abilene", "geant"), ("a   Abilene", "b   GÉANT")):
        panel(ax, title)
        rows = [r for r in data if r["case"]=="all" and r["ds"]==ds and r["metric"]=="NMAE"]
        x = np.array([int(r["lead"]) for r in rows])
        ax.grid(axis="y", color=RULE, linewidth=.7)
        ax.axhline(0, color=INK, lw=1.2)
        for method, label, color, style, marker in styles:
            gain = [(float(r[method])-float(r["spectral6"]))*1.e4 for r in rows]
            highlight = method == "fixed20"
            ax.plot(x, gain, label=label, color=color, ls=style, marker=marker, clip_on=False,
                    lw=2.35 if highlight else 1.45, ms=4 if highlight else 3.2, zorder=4 if highlight else 2)
        ax.set_xlim(.8, 20.2)
        if ds=="abilene":
            ax.set_ylim(-5.6, 6.4)
            ax.set_yticks(np.arange(-4, 7, 2))
        else:
            ax.set_ylim(-10.2, 25.2)
            ax.set_yticks(np.arange(-10, 26, 5))
        ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
        ax.set_xlabel("预测步长 h", labelpad=6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5,.065), ncol=5, frameon=False,
               columnspacing=2.3, handlelength=2.65)
    fig.text(.044,.031,"每条路径的 20 个步长共用同一组有效目标时刻。两幅图的纵轴刻度不同。",color=MUTED,fontsize=9)
    save(fig, "lead_comparison")


def interval_plot():
    data = {(r["case"], r["reference"]):r for r in read("paired_gain")
            if r["ds"]=="all" and r["metric"]=="NMAE" and r["horizon"] in ("all","held")}
    groups = [
        ("a   分解方式", [("fixed1","Fixed-1"),("fixed5","Fixed-5"),("fixed10","Fixed-10"),
                        ("fixed20","Fixed-20"),("fixed_network","分网络选择"),("reverse","反向步长")]),
        ("b   频率响应函数", [("p1","p = 1"),("p1.5","p = 1.5"),("p3","p = 3"),
                               ("p4","p = 4"),("hard","硬分解")]),
    ]
    fig, axes = plt.subplots(1,2,figsize=(11.6,4.9))
    fig.subplots_adjust(left=.13,right=.975,top=.71,bottom=.235,wspace=.35)
    fig.text(.041,.902,"简化版 LASC 与各分解方法的配对差值",fontsize=16,weight="bold")
    fig.text(.041,.832,r"对照 NMAE 减去 LASC NMAE（$\times 10^{-4}$）"
             "    ·    点为 20 条路径均值，线段为 95% 配对区间",color=MUTED,fontsize=10)
    for ax,(title,items) in zip(axes,groups):
        panel(ax,title)
        ax.grid(axis="x",color=RULE,lw=.7)
        ax.axvline(0,color=INK,lw=1.1,ls=(0,(4,3)))
        for i,(method,name) in enumerate(items):
            r=data["all",method]
            center,lo,hi=[1.e4*float(r[k]) for k in ("gain","ci_low","ci_high")]
            color = BLUE if method=="fixed20" else "#547388"
            ax.plot([lo,hi],[i,i],lw=1.9,color=color)
            ax.plot([lo,hi],[i,i],marker="|",ls="",ms=7,mew=1.6,color=color)
            ax.plot(center,i,marker="D" if method=="fixed20" else "o",color=color,
                    ms=7.5 if method=="fixed20" else 6.2)
        ax.set_yticks(range(len(items)),labels=[label for _,label in items])
        ax.set_xlim(-4.5,4.5)
        ax.set_xticks([-4,-2,0,2,4])
        ax.set_ylim(len(items)-.55,-.55)
        ax.set_xlabel("← 对照误差更低                         LASC 误差更低 →",fontsize=9.2,labelpad=8)
    fig.text(.041,.045,"按网络分层，对整条路径重采样 10,000 次。LASC 使用 p = 2。分网络选择采用 Abilene 的 Fixed-5 和 GÉANT 的 Fixed-20。",color=MUTED,fontsize=9)
    save(fig,"paired_comparison")


if __name__ == "__main__":
    lead_plot()
    interval_plot()
