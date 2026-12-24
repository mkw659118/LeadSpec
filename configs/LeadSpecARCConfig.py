"""Separate entry point for LeadSpec with asymmetric residual calibration."""
from pathlib import Path
from configs.LeadSpecConfig import (DEFAULTS, SEEDS, TASKS, PROJECT_ROOT, RESPONSE_GRID,
                                    RIDGE_GRID, normalize_args)
NAME = "LeadSpec-ARC"
MODE = "leadspec-arc"
VARIANTS = ("leadspec-arc", "leadspecarc", "leadspec-v2")
OUT = PROJECT_ROOT / "results" / "leadspec_arc"
OLD = PROJECT_ROOT / "results" / "leadspec_verified"
REFERENCE = PROJECT_ROOT / "results" / "leadspec_arc_reference"
STAGES = ("plan", "full", "verify", "report")


def normalize_arc(args, supplied):
    study = args.mode == MODE
    if study and "--variant" in supplied and args.variant.lower() not in VARIANTS:
        raise ValueError("--mode leadspec-arc requires --variant LeadSpec-ARC")
    if not study and args.mode not in ("train", "audit"):
        raise ValueError("Use --mode train --variant LeadSpec-ARC, or --mode leadspec-arc")
    stage = args.study_stage.lower()
    if study and stage not in STAGES:
        raise ValueError("LeadSpec-ARC stages: " + ", ".join(STAGES))
    # Reuse all paper constraints without changing the verified V1 configuration.
    if study:
        args.mode = "leadspec"
    args.variant = "LeadSpec"
    normalize_args(args, supplied)
    args.variant = NAME
    if study:
        args.mode, args.study_stage = MODE, stage
    if "--output-dir" not in supplied:
        args.output_dir = OUT if study else OUT / "single"
    args.output_dir = Path(args.output_dir).resolve()
    for ref in (OLD, REFERENCE, PROJECT_ROOT / "results" / "leadspec_full",
                PROJECT_ROOT / "results" / "leadspec", PROJECT_ROOT / "results" / "pgsc4_full"):
        if args.output_dir == ref or ref in args.output_dir.parents:
            raise ValueError("Refusing to change archived results: " + str(ref))
    return args
