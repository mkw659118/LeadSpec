"""Fixed basis library for the isolated LeadSpec weight study."""
from configs.LeadSpecConfig import PROJECT_ROOT

CALIBRATION = PROJECT_ROOT/"results"/"calibration_study"
SCHEDULE = CALIBRATION/"schedule"

SHARED = ("log", "sqrt", "rational", "exponential", "early", "late", "cosine")
BASIS = ("inverse","linear",*SHARED)
CANDIDATES = {k:(k,k) for k in SHARED}
CANDIDATES.update(linear_inverse=("linear","inverse"), inverse_linear=("inverse","linear"))
PRIMARY = ("inverse","linear")
OLD = ("TQD","inverse","linear","reverse","constant","only_bg_inverse","only_loc_inverse","last_only")
ARCHIVE_KEYS = dict(TQD="TQD", inverse="LeadSpec", linear="LeadSpec_linear_weight",
                    reverse="LeadSpec_reverse_weight", constant="no_inverse",
                    only_bg_inverse="no_anchor", only_loc_inverse="no_level",last_only="last_only")

# Four slots in [a_bg, a_loc, b_bg, b_loc] order. Delete columns before fitting.
FULL = (0,1,2,3)
MODELS = {k:(bg,loc,FULL) for k,(bg,loc) in CANDIDATES.items()}
for k in BASIS:
    MODELS["vary_bg_"+k] = (k,k,(0,1,2))
    MODELS["vary_loc_"+k] = (k,k,(0,1,3))
    if k!="inverse":
        MODELS["only_bg_"+k] = (k,k,(0,2))
        MODELS["only_loc_"+k] = (k,k,(1,3))
NEW = tuple(MODELS)
ALL = (*OLD,*NEW)
SHAPES = {**{k:(k,k) for k in PRIMARY}, **CANDIDATES}


def ablations(name):
    bg,loc = SHAPES[name]
    return {"constant":"constant", "freeze_local":"vary_bg_"+bg,
            "freeze_background":"vary_loc_"+loc, "remove_local":"only_bg_"+bg,
            "remove_background":"only_loc_"+loc}
