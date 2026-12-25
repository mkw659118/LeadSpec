"""Additional time-domain baselines. The signed backbone study stays unchanged."""
from configs.LeadSpecBackbonesConfig import ROOT

OUTPUT = ROOT / "results" / "leadspec_temporal"
# The published paper table is populated only from completed runs.
EXISTING = ("DLinear", "PatchTST", "iTransformer")
OPTIONS = {
    "NLinear": {"individual": False},
    "PMDformer": {"patch_size": 24, "v_layers": 2, "revin": True},
    "HMformer": {"patch_size": 24, "stride": 1, "fusion": 1, "ifatten": 0},
}
MODELS = tuple(OPTIONS)
