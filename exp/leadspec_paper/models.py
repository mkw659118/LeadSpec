"""Locked traffic predictors. All adapters see history only."""
from __future__ import annotations

import importlib
import random
from types import SimpleNamespace

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as cfg
from configs.LeadSpecTemporalConfig import OPTIONS
from layers.TemporalQueryDecoder import TemporalQueryDecoder
from modules.LeadSpecTemporal import NLinear

TRANSFER = ("TQD", "DLinear", "PatchTST", "NLinear", "iTransformer", "HMformer", "PMDformer")
MAIN = ("PMDformer", "HMformer", "FeTS", "TimesNet", "iTransformer", "FEDformer",
        "PatchTST", "WPMixer", "P-sLSTM", "xLSTMTime", "xLSTM-Mixer")
MODELS = tuple(dict.fromkeys((*TRANSFER, *MAIN)))
EXTRA = {
    **OPTIONS,
    "FeTS": dict(ffn_ratio=2, head_dropout=.1, affine=0, individual=False, patch_size=8,
                 patch_stride=4, p_degree=2, degree=2, subtract_last=0, revin=True),
    "TimesNet": dict(top_k=5, num_kernels=6),
    "WPMixer": dict(patch_len=16, use_amp=False),
    "P-sLSTM": dict(channel=1, patch_size=16, stride=1, patch_stride=8, slstm_backend="vanilla",
                    num_heads=4, conv1d_kernel_size=4, num_blocks=2),
}
ENTRY = {"P-sLSTM": ("P_sLSTM", "Model"), "HMformer": ("HMformer", "HMformer"),
         "xLSTMTime": ("xLSTMTime", "xLSTMTime"), "xLSTM-Mixer": ("xlstm_mixer", "xLSTMMixer")}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def options(name, h, width, batch):
    if name == "TQD":
        return dict(hidden_size=256)
    if name in ("xLSTMTime", "xLSTM-Mixer"):
        args = dict(pred_len=h, seq_len=cfg.HISTORY, enc_in=1)
        args.update(dict(n2=256) if name == "xLSTMTime" else dict(slstm_backend="vanilla"))
        return args
    args = dict(cfg.MODEL_CONFIG, pred_len=h, d_model=width)
    args.update(EXTRA.get(name, {}))
    if name == "TimesNet" and width == 16:  # explicitly reduced smoke profile only
        args.update(d_ff=32)
    if name == "P-sLSTM":
        args.update(embedding_dim=width)
    if name == "WPMixer":
        args.update(bs=batch)
    return args


def construct(name, h, width, batch, device):
    args = options(name, h, width, batch)
    if name == "TQD":
        return TemporalQueryDecoder(**args).to(device)
    if name == "NLinear":
        return NLinear(SimpleNamespace(**args)).to(device)
    mod, attr = ENTRY.get(name, (name, "Model"))
    cls = getattr(importlib.import_module("baselines." + mod), attr)
    if name in ("xLSTMTime", "xLSTM-Mixer"):
        return cls(**args).to(device)
    return cls(SimpleNamespace(device=device, **args)).to(device)


def predict(net, x, seen, q):
    if isinstance(net, TemporalQueryDecoder):
        out = net(x, seen, q)[0]
    else:
        out = net(x.unsqueeze(-1), None, None, None)
        if out.shape != (len(x), len(q), 1):
            raise ValueError(f"Bad {type(net)} output {out.shape}")
        out = out[..., 0]
    return out.clamp_min(0.)
