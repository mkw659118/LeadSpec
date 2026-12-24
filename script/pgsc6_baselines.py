"""Extract only the 11 historical baseline rows from each panel, with provenance."""
import csv
from pathlib import Path
import re
import hashlib
import json
import sys
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/pgsc6_full"
DATASETS = ("abilene","geant","almaden","coyote","lexington")
BASELINES = ("PMDformer","HMformer","FeTS","TimesNet","iTransformer","FEDformer",
             "PatchTST","WPMixer","P-sLSTM","xLSTMTime","xLSTM-Mixer")
METRICS = ("NMAE","NRMSE","COS")


def read(pdf):
    page = PdfReader(str(pdf)).pages[9].extract_text()
    sec = page.split("TABLE V\n")[1]
    short,next_section = sec.split("TABLE VI\n")
    long,robust = next_section.split("TABLE VII\n")
    random,block = robust.split("Block Missingness")
    rows = []
    with (ROOT/"script/datp_main_network.csv").open(encoding="utf-8-sig") as f:
        network = {(r["model"],r["dataset"],int(r["horizon"])):[r[m] for m in METRICS] for r in csv.DictReader(f)}
    for tag,section,num,horizons in (("V",short,5,(5,5,8,8,8)),("VI",long,5,(20,20,72,72,72)),
                                   ("VII-random",random,2,(5,5)),("VII-block",block,2,(5,5))):
        for name in BASELINES:
            line = next(r for r in section.splitlines() if r.startswith(name+" ["))
            numbers = re.findall(r"-?\d+\.\d{4}",line)
            assert len(numbers)==3*num,(tag,line,numbers)
            for i,h in enumerate(horizons):
                scores = numbers[3*i:3*i+3]
                if num==5 and i<2:
                    assert network[(name,DATASETS[i],h)]==scores
                rows.append(dict(panel=tag,dataset=DATASETS[i],horizon=h,model=name,
                                 **dict(zip(METRICS,scores)),source="archived table, p. 10"))
    assert len(rows)==154
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"baselines.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    source = dict(filename=pdf.name,page=10,sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        scores=len(rows)*3,file_sha256=hashlib.sha256((OUT/"baselines.csv").read_bytes()).hexdigest())
    (OUT/"baseline_source.json").write_text(json.dumps(source,indent=2),encoding="utf8")
    print(source)


if __name__=="__main__":
    read(Path(sys.argv[1]))
