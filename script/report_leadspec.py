"""Generate tables from the verified LeadSpec run, without hard-coded scores."""
import json

from exp.exp_leadspec import LABEL, BASE, SEEDS, sign
from exp.exp_leadspec_collect import K, SIX, read

DISPLAY = {SIX: "六系数变体", "6_no_energy": "加入日周期", "6_no_phase": "加入能量项",
           "fixed_band": "固定频率响应", "no_inverse": "固定校准权重",
           "fixed_no_inverse": "固定响应和权重", "no_level": "去掉水平偏差",
           "no_anchor": "去掉局部偏差", "last_only": "只用最近观测修正", "time_mean": "滑动平均"}
PARAM = {"response_c": "响应系数", "ridge": "正则系数", "blocks": "校准段数"}
NETWORK = {"abilene": "Abilene", "geant": "GÉANT"}


def triplet(row):
    return " / ".join(f"{row[k]:.5f}" for k in K)


def report(out):
    status = json.loads((out / "verified.json").read_text(encoding="utf8"))
    if (status["status"] != "pass" or status["model"] != LABEL
            or sign(out / "per_seed.csv") != status["scores"] or sign(out / "fit.json") != status["fit"]):
        raise ValueError("Verify this LeadSpec run before reporting it")
    title = f"{LABEL} 网络流量预测实验"
    intro = (f"每种设置使用 {len(SEEDS)} 个相同的随机种子。指标依次为 NMAE、NRMSE 和 COS。"
             "前两项越低越好，最后一项越高越好。测试集按目标时刻聚合预测。")
    md = [f"# {title}", intro]
    tex = [r"% !TeX program = xelatex", r"% 需要 graphicx 和 booktabs。", r"\subsection{" + title + "}", intro]

    def table(caption, headers, rows):
        md.extend(["## " + caption, "\n".join(" | ".join(row) for row in
                   [headers, ["---"] * len(headers), *rows])])
        tex.extend([r"\begin{table*}[t]", r"\centering", r"\caption{" + caption + "}",
                    r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "c" * (len(headers) - 1) + "}",
                    r"\toprule", " & ".join(headers) + r" \\", r"\midrule"])
        tex.extend(" & ".join(row) + r" \\" for row in rows)
        tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])

    data = read(out, "prediction")
    rows = []
    for (ds, h), group in data.groupby(["dataset", "horizon"], sort=False):
        values = group.set_index("variant")
        rows.append([NETWORK[ds], str(h)] + [triplet(values.loc[k]) for k in BASE])
    table("主预测结果", ["网络", "预测长度"] + [DISPLAY.get(k, k) for k in BASE], rows)

    data = read(out, "network_mean")
    data = data[data.score == "main"]
    variants = ["TQD", *DISPLAY, LABEL]
    columns = [(str(h), z.set_index("variant")) for h, z in data.groupby("horizon")]
    table("消融实验与对照实验（两网络等权平均）", ["模型"] + ["H = " + h for h, _ in columns],
          [[DISPLAY.get(v, v)] + [triplet(z.loc[v]) for _, z in columns] for v in variants])

    test = read(out, "network_sensitivity")
    valid = read(out, "network_validation_sensitivity")
    keys = ["horizon", "parameter", "value"]
    valid = valid[valid.model == LABEL].set_index(keys)
    rows = []
    for _, row in test[test.model == LABEL].iterrows():
        v = valid.loc[tuple(row[key] for key in keys)]
        value = f"{row.value:g}" + ("（默认）" if row.default else "")
        rows.append([str(row.horizon), PARAM[row.parameter], value, triplet(v), triplet(row)])
    table("超参数敏感性分析（两网络等权平均）", ["预测长度", "参数", "取值", "验证集", "测试集"], rows)
    (out / "README_zh.md").write_text("\n\n".join(md) + "\n", encoding="utf8")
    (out / "comparison_zh.tex").write_text("\n".join(tex) + "\n", encoding="utf8")
    print("LeadSpec tables written to", out)
