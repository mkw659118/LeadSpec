"""Frozen protocol for the LeadSpec cross-backbone experiment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODE = "leadspec-backbones"
INPUT = ROOT / "datasets" / "LeadSpecReplay"
OUTPUT = ROOT / "results" / "leadspec_backbones"
DATASETS = ("abilene", "geant")
HORIZONS = (5, 20)
SEEDS = tuple(range(2026, 2036))
HISTORY = 96
SPLITS = (2100, 2400, 3000)
FOLDS = ((900, 1300), (1300, 1700), (1700, 2100))
VALID_LENGTH = 150
C, RIDGE = 2., .0003
BACKBONES = ("TQD", "DLinear", "PatchTST", "iTransformer", "FEDformer")
TRANSFER = ("DLinear", "PatchTST")
CALIBRATED = ("TQD", *TRANSFER)
METRICS = ("NMAE", "NRMSE", "COS")
DATA_HASH = dict(abilene="cf19ae44226eed9eedfc00dbda45155f4bf68dc02abd1f3ca4e3e212cff5f74e",
                 geant="2edefda3f6e004e44f546bbf33c8fe7c84e7c5bf0592b5bb7bc75744920cdc55")
MODEL_CONFIG = dict(seq_len=96, label_len=48, enc_in=1, dec_in=1, c_out=1,
                    task_name="long_term_forecast", moving_avg=25,
                    d_model=64, d_ff=512, n_heads=4, e_layers=2, d_layers=1,
                    factor=3, dropout=.1, activation="gelu", embed="timeF", freq="t")
TRAIN = dict(epochs=200, patience=40, batch_size=32, lr=.0005, weight_decay=.0001,
             grad_clip=1., lr_patience=8, lr_decay=.5)
