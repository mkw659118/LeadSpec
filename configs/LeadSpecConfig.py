"""LeadSpec paper settings and command-line names. Loading the config needs no torch."""
from dataclasses import dataclass
from pathlib import Path

from configs.DualBranchConfig import PROJECT_ROOT

NAME = "LeadSpec"
DATASETS = ("abilene", "geant")
HORIZONS = (5, 20)
SEEDS = tuple(range(2026, 2036))
TASKS = tuple((ds, h) for h in HORIZONS for ds in DATASETS)
STAGES = ("plan", "archive", "fit", "test", "collect", "validation", "verify", "report", "full")
STUDY_DIR = PROJECT_ROOT / "results" / "leadspec_full"
RUN_DIR = PROJECT_ROOT / "results" / "leadspec"
RESPONSE_GRID = {"c1": 1., "c2": 2., "c8": 8., "c16": 16.}
RIDGE_GRID = {"r003": .003, "r01": .01, "r10": .1, "r30": .3}


@dataclass(frozen=True)
class LeadSpecConfig:
    """Frozen TQD and paired calibration protocol for the network traffic paper."""
    history: int = 96
    hidden_size: int = 256
    c: float = 4.
    ridge: float = .03
    folds: int = 3


DEFAULTS = LeadSpecConfig()


def stage_name(value):
    """Accept the shared study entry point as well as the short LeadSpec mode."""
    stage = value.lower()
    for prefix in ("leadspec-", "pgsc4-"):
        if stage.startswith(prefix):
            stage = stage[len(prefix):]
            break
    if stage not in STAGES:
        raise ValueError(f"Unknown LeadSpec stage {value!r}. Choose from {', '.join(STAGES)}")
    return stage


def normalize_args(args, supplied):
    """Apply paper defaults only to LeadSpec. Other model defaults stay unchanged."""
    study = args.mode == "leadspec" or (
        args.mode == "lasc-study" and args.study_stage.lower().startswith(("leadspec-", "pgsc4-"))
    )
    selected = args.variant.lower() in ("leadspec", "pgsc4", "pgsc-4")
    if not (study or selected):
        return args
    if study and "--variant" in supplied and not selected:
        raise ValueError("LeadSpec study stages cannot select a different --variant")
    if not study and args.mode not in ("train", "audit"):
        raise ValueError("Use --mode train or audit with --variant LeadSpec, or --mode leadspec")
    if args.study_shard != "0/1":
        raise ValueError("LeadSpec evaluates paired seeds together. Use --study-shard 0/1")
    common = {"--mode", "--task", "--variant", "--output-dir", "--study-stage", "--study-shard"}
    if not study:
        common.update(("--dataset", "--horizon", "--seed", "--rounds", "--history", "--hidden-size"))
    unsupported = supplied - common
    if unsupported:
        raise ValueError("Unsupported options for the fixed LeadSpec protocol: " + ", ".join(sorted(unsupported)))
    args.variant = NAME
    if study:
        args.mode = "leadspec"
        args.study_stage = stage_name(args.study_stage)
    elif "--study-stage" in supplied:
        raise ValueError("Use --mode leadspec with --study-stage")
    for key, value in (("history", DEFAULTS.history), ("hidden_size", DEFAULTS.hidden_size),
                       ("horizon", HORIZONS[0]), ("seed", SEEDS[0])):
        if "--" + key.replace("_", "-") not in supplied:
            setattr(args, key, value)
    if args.history != DEFAULTS.history or args.hidden_size != DEFAULTS.hidden_size:
        raise ValueError("Saved TQD weights require --history 96 and --hidden-size 256 for this protocol")
    if (args.dataset, args.horizon) not in TASKS:
        raise ValueError("LeadSpec checkpoints cover abilene/geant and horizons 5/20")
    if args.rounds < 1 or args.seed not in SEEDS or args.seed + args.rounds - 1 > SEEDS[-1]:
        raise ValueError("LeadSpec needs positive --rounds and seeds within 2026..2035")
    if "--output-dir" not in supplied:
        args.output_dir = STUDY_DIR if study else RUN_DIR
    args.output_dir = Path(args.output_dir).resolve()
    return args
