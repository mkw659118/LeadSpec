"""SASC paper runs share all LeadSpec settings except the frequency response."""
import math
from dataclasses import dataclass

from configs.LeadSpecConfig import LeadSpecConfig, PROJECT_ROOT, SEEDS, TASKS

NAME = "SASC"
ARCHIVE = PROJECT_ROOT / "results" / "leadspec_verified"
STUDY_DIR = PROJECT_ROOT / "results" / "sasc_full"
RUN_DIR = PROJECT_ROOT / "results" / "sasc"
C_GRID = (1., 2., 4., 8., 16.)
BETA_GRID = (.25, .5, 1., 2., 4.)


@dataclass(frozen=True)
class SASCConfig(LeadSpecConfig):
    beta: float = 1.


DEFAULTS = SASCConfig()


def normalize_sasc(args, supplied):
    study = args.mode == "sasc"
    allowed = {"--mode", "--variant", "--output-dir"}
    if study:
        allowed.add("--study-stage")
        if args.study_stage not in ("plan", "full", "verify", "report"):
            raise ValueError("SASC stages: plan, full, verify, report")
        if "--variant" in supplied and args.variant.lower() != "sasc":
            raise ValueError("--mode sasc requires --variant SASC")
    elif args.mode in ("train", "audit"):
        allowed.update(("--seed", "--rounds", "--history", "--horizon", "--dataset",
                        "--hidden-size", "--sasc-beta", "--sasc-c"))
    else:
        raise ValueError("Use --mode sasc or --mode train --variant SASC")
    if supplied - allowed:
        raise ValueError("Unsupported SASC arguments: " + ", ".join(sorted(supplied - allowed)))
    args.variant = NAME
    for name, val in (("history", DEFAULTS.history), ("hidden_size", DEFAULTS.hidden_size),
                      ("seed", SEEDS[0]), ("horizon", 5)):
        if "--" + name.replace("_", "-") not in supplied:
            setattr(args, name, val)
    if (args.history, args.hidden_size) != (DEFAULTS.history, DEFAULTS.hidden_size):
        raise ValueError("Frozen TQD requires history=96, hidden_size=256")
    if (args.dataset, args.horizon) not in TASKS or args.seed not in SEEDS or not (
            1 <= args.rounds <= SEEDS[-1] + 1 - args.seed):
        raise ValueError("SASC needs abilene/geant, H=5/20 and seeds in 2026..2035")
    if not all(math.isfinite(z) and z > 0 for z in (args.sasc_c, args.sasc_beta)):
        raise ValueError("Use positive c and beta. beta=0 is already archived as LeadSpec.")
    if "--output-dir" not in supplied:
        args.output_dir = STUDY_DIR if study else RUN_DIR
    args.output_dir = args.output_dir.resolve()
    return args
