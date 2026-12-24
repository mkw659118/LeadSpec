"""Optional. Re-score the prior frozen 5-seed study on the two main-table horizons."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp import exp_lasc_gate as prior
from exp import exp_lasc_single_gate as single
from exp.exp_datp_main import dataset, fit_phase, newnet, signature
from exp.exp_datp_main_report import aggregate, KEYS, OURS, PAIRS, reference, write
from exp.exp_lasc_supplement import MAIN, stream
from script.compare_selective_lasc import metrics


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    old = ROOT / "results/lasc_single_full"
    with (old/"manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        checkpoints = [r for r in csv.DictReader(f) if r["cohort"] == "main2"]
    if len(checkpoints) != 10:
        raise ValueError("Expected two paths and five seeds")
    _, history = reference()
    measurements = []
    for row in checkpoints:
        ds, col, seed = row["ds"], int(row["col"]), int(row["seed"])
        assert col == MAIN[ds]
        tqd, gate = ROOT/row["tqd_path"], ROOT/row["gate_path"]
        arr = old/"cases"/(gate.stem+".npz")
        for path, key in [(tqd, "tqd"), (gate, "gate"), (arr, "predictions")]:
            if signature(path) != row[key+"_sha256"]:
                raise ValueError(str(path))
        w = stream(ds, col)
        net = newnet("TQD").eval()
        net.load_state_dict(torch.load(tqd, map_location="cpu", weights_only=True)["state"])
        obj = prior.checked(gate, (ds, col, 96, 100, "TQD", seed), single.stamp())
        assert obj["tqd"] == signature(tqd)
        a, args, _ = prior.batch(w, net, fit_phase(w, ds, 2100), "test")
        pred = single.restore(obj)(*args)["prediction"].numpy()
        with np.load(arr) as ref:
            np.testing.assert_array_equal(a["m"], ref["mask"])
            for key, data in (("temporal", a["b"]), ("single_gate", pred), ("truth", a["y"])):
                np.testing.assert_allclose(data, ref[key], rtol=0, atol=1.e-12)
        for h in (5, 20):
            assert a["m"][:601-h, :h].all()
            y = dataset(ds, h).values[2400:,0].astype("f")
            for model, value in [("TQD", a["b"]), (OURS, pred)]:
                p = aggregate((value[:601-h, :h]*w.factor).astype("f"))
                measurements.append(dict(dataset=ds, horizon=h, model=model, seed=seed,
                                         **dict(zip(KEYS, metrics(y,p)))))
    table = []
    for ds,h in PAIRS:
        for model in ("DATP-Net", "TQD", OURS):
            if model == "DATP-Net":
                scores = history[ds,h,model]
            else:
                rows = [r for r in measurements if (r["dataset"], r["horizon"], r["model"]) == (ds,h,model)]
                assert sorted(r["seed"] for r in rows) == list(range(2026,2031))
                scores = np.mean([[r[k] for k in KEYS] for r in rows], axis=0)
            table.append(dict(dataset=ds, horizon=h, model=model,
                              setting="paper" if model=="DATP-Net" else "shared_H20_5seeds",
                              **dict(zip(KEYS, scores))))
            if model==OURS:
                print(ds, h, scores)
    write("shared_5seeds", table)
    write("shared_per_seed", measurements)


if __name__ == "__main__":
    run()
