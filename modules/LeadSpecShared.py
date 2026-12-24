"""Optional shared spectral reference for the LeadSpec rolling-mean experiment."""
import torch
from layers.LeadSpec import LeadSpecCalibration
from modules.LeadSpec import LeadSpec


class SharedCalibration(LeadSpecCalibration):
    """One filtered endpoint per history. Always form it over the entire fitted horizon."""
    def __init__(self, horizon, c=2., history=96):
        super().__init__(history,c)
        if int(horizon)!=horizon or horizon<2:
            raise ValueError("Expected a fitted horizon of at least two")
        self.register_buffer("span",torch.arange(1,int(horizon)+1,dtype=torch.double))

    def smooth(self, flow, leads, fixed=True):
        q=self.grid(leads)
        if flow.ndim!=2 or flow.shape[1]!=self.endpoint.shape[0]:
            raise ValueError("Bad history length")
        if (q>self.span.numel()).any() or (q!=q.round()).any():
            raise ValueError("Choose integer steps in the fitted horizon")
        if not fixed:
            raise ValueError("SharedCalibration uses a shared endpoint")
        g=(1+torch.outer(self.omega,self.c*self.span).square()).reciprocal().mean(1,keepdim=True)
        log=flow.to(self.omega).log1p()
        mu=log.mean(1,keepdim=True)
        ref=(mu+(log-mu)@(self.endpoint@g)).expm1().clamp_min(0.)
        return ref.expand(-1,len(q))


class LeadSpecShared(LeadSpec):
    """The four raw coefficients multiply level, local, level/h and local/h."""
    def __init__(self, horizon, c=2., *, tqd=None):
        super().__init__(tqd=tqd)
        self.calibration=SharedCalibration(horizon,c)


def load_shared(dataset,horizon,seed=2026,folder=None):
    """Load one locked shared model from the original TQD and fitted readouts."""
    from pathlib import Path
    from exp import exp_leadspec_arc as arc
    from configs.LeadSpecARCConfig import PROJECT_ROOT, SEEDS, TASKS
    if (dataset,horizon) not in TASKS or seed not in SEEDS:
        raise ValueError("Unknown network, horizon or seed")
    out=PROJECT_ROOT/'results'/'leadspec_shared' if folder is None else Path(folder)
    penalty,kind,fixed,c,_=arc.read(out/'locked.json')['chosen']['candidate']
    if (penalty,kind,fixed)!=('weight','arc',True):
        raise ValueError("Checkpoint belongs to another architecture")
    weights=arc.read(out/('weights_'+dataset+'_H'+str(horizon)+'.json'))['candidate'][SEEDS.index(seed)]
    path=arc.old.backbone.path_for((dataset,horizon,seed))
    arc.assert_hash(path,{r["checkpoint"]:r["sha256"] for r in arc.table(arc.REFERENCE/'valid_backbones.csv')})
    ck=torch.load(path,weights_only=True,map_location='cpu')
    if ck['job']!=(dataset,horizon,seed):
        raise ValueError("Wrong checkpoint")
    model=LeadSpecShared(horizon,c)
    model.tqd.load_state_dict(ck['tqd'])
    return model.set_coefficients(weights).eval()

