"""Measure prediction cost separately from training, using one CPU thread."""
import time
import platform
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from torch.multiprocessing.reductions import StorageWeakRef
from exp.exp_lasc_measure import (BACK, OUT, Q, MAIN, stream, old, ckpt, newnet, predict, split, write, windows,
                                  ContinuousLASC, AdaptiveTrafficForecast, spectrum, calibrate)


class Live(TorchDispatchMode):
    """Upper envelope of live tensor storage at operator boundaries. Aliases counted once."""

    def __init__(self):
        super().__init__()
        self.live = {}
        self.peak = 0

    def mark(self, tree):
        self.live = {k: v for k, v in self.live.items() if not k.expired()}
        for a in tree_flatten(tree)[0]:
            if isinstance(a, torch.Tensor):
                st = a.untyped_storage()
                self.live[StorageWeakRef(st)] = st.nbytes()
        self.peak = max(self.peak, sum(self.live.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        value = func(*args, **(kwargs or {}))
        self.mark((args, kwargs, value))
        return value


def profile():
    rows = []
    for ds, col in MAIN.items():
        w = stream(ds, col)
        x, s, _, _ = windows(w, "test")
        # Use an actual single-window slice, not a view into a batch storage in the memory profile.
        xx = x[:1].clone()
        ss = s[:1].clone()
        for name in ("TQD",)+BACK:
            if name == "TQD":
                full = AdaptiveTrafficForecast(20, 256, continuous=True).eval()
                full.load_state_dict(torch.load(old(ds, 2026)/"best.pt",
                                                map_location="cpu", weights_only=True))
                net = full.temporal
            else:
                net = newnet(name)
                net.load_state_dict(torch.load(ckpt((ds, col, 96, 100, name, 2026)),
                                               map_location="cpu", weights_only=True)["state"])
                net.eval()
            layer = ContinuousLASC(20).eval()
            tr = split(w, net, "train")

            def fitted():
                spectrum(tr)
                return calibrate(tr)
            layer.coef.copy_(torch.from_numpy(fitted()))
            layer.fitted.fill_(True)
            t = []
            for _ in range(5):
                start = time.perf_counter()
                fitted()
                t.append(time.perf_counter()-start)

            def f(on):
                b = predict(net, xx, ss)
                if on:
                    b = (b+layer(xx, ss, b, Q)["correction"]).relu()
                return b

            def memory(on):
                tracker = Live()
                objects = [xx, ss, Q, list(net.parameters()), list(net.buffers())]
                if on:
                    objects.append(list(layer.buffers()))
                tracker.mark(objects)
                with tracker:
                    f(on)
                return tracker.peak
            for _ in range(20):
                f(False)
                f(True)
            timing = [[], []]
            for i in range(21):
                for on in ([0, 1] if i % 2 == 0 else [1, 0]):
                    start = time.perf_counter_ns()
                    for rep in range(40):
                        f(on)
                    timing[on].append((time.perf_counter_ns()-start)/40000)
            for on in (0, 1):
                row = dict(ds=ds, seed=2026, backbone=name, lasc=on,
                           params=sum(z.numel() for z in net.parameters())+12*on,
                           state_bytes=sum(z.numel()*z.element_size()
                                           for z in list(net.parameters())+list(net.buffers()))+97*on,
                           peak_bytes=memory(on), median_us=np.median(timing[on]),
                           p25_us=np.percentile(timing[on], 25), p75_us=np.percentile(timing[on], 75),
                           calibration_ms=on*np.median(t)*1000, torch=str(torch.__version__), cpu=platform.processor())
                rows.append(row)
                print(name, on, round(row['median_us'], 2), row['peak_bytes'], flush=True)
    write("latency", rows)
