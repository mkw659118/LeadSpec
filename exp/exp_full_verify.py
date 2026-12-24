"""Independently replay the selected TQD validation objective on CPU for the census."""
import time
import torch
import numpy as np
from exp import exp_lasc_supplement as base
from exp.exp_lasc_full import model_file, save_csv


@torch.no_grad()
def verify(jobs, prefix):
    rows = []
    remaining = list(jobs)
    last_progress = time.monotonic()
    while remaining:
        missing = []
        for task, cohort in remaining:
            file = model_file(task,cohort)
            if not file.is_file():
                missing.append((task,cohort))
                continue
            raw = torch.load(file, map_location="cpu", weights_only=True)
            net = base.newnet("TQD").eval()
            net.load_state_dict(raw["state"],strict=True)
            w = base.stream(*task[:4])
            x, flags, truth, mask = base.windows(w,"val")
            pred = base.predict(net,x,flags).numpy()
            metric = base.valobj(truth,mask,base.known("TQD"))(pred)
            best = min(raw["score"])
            assert raw["best"] == int(np.argmin(raw["score"]))+1
            np.testing.assert_allclose(metric,best,atol=1.e-6,rtol=2.e-5,err_msg=str(task))
            rows.append(dict(ds=task[0],col=task[1],seed=task[-1],epoch=raw["best"],
                             recorded=best,replayed=metric,absolute_gap=abs(metric-best),
                             normalized_gap=abs(metric-best)/max(abs(best),1.e-8)))
            last_progress = time.monotonic()
            if len(rows) % 500 == 0:
                print("CPU replay checked",len(rows),flush=True)
        remaining = missing
        if remaining:
            if time.monotonic()-last_progress>240:
                raise TimeoutError("Resume verification after TQD training completes")
            time.sleep(3)
    save_csv(prefix+"cpu_check",rows)
    print("Rechecked",len(rows),"TQD fits, maximum normalized difference",
          max(row["normalized_gap"] for row in rows),flush=True)
