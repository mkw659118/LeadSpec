"""Only the two coefficient curves vary. Inherit the original LeadSpec DCT and masks."""
import numpy as np
import torch

from configs.LeadSpecConfig import DEFAULTS
from layers.LeadSpec import LeadSpecCalibration


def bases(horizon):
    """Evaluate on the full training horizon once. Never renormalize a query subset."""
    if int(horizon)!=horizon or horizon<2:
        raise ValueError("Expected an integer horizon >= 2")
    q = np.arange(1.,horizon+1.)
    z = (q-1.)/(horizon-1.)
    inv = 1./q
    source = dict(linear=-q, log=-np.log(q), sqrt=-np.sqrt(q),
                  rational=horizon/(horizon+q-1.), exponential=np.exp(-(q-1.)/np.sqrt(horizon)),
                  early=(1.-z)**2, late=1.-z**2, cosine=np.cos(np.pi*z))
    # Match the previous linear control exactly. Fit the sign of each slope freely.
    result = {"inverse": inv}
    for key,x in source.items():
        result[key] = inv.mean()+(x-x.mean())*inv.std()/x.std()
    return result


class LeadWeightCalibration(LeadSpecCalibration):
    def __init__(self,horizon,background,local,config=DEFAULTS):
        super().__init__(config.history,config.c)
        bank = bases(horizon)
        if background not in bank or local not in bank:
            raise ValueError("Unknown weight basis")
        self.register_buffer("basis", torch.from_numpy(np.stack([bank[background],bank[local]],axis=1)))

    def forward(self,flow,seen,base,leads):
        q = self.grid(leads)
        if (q!=q.long()).any() or (q>len(self.basis)).any():
            raise ValueError("Expected fitted integer leads")
        residuals = self.features(flow,seen,base,self.smooth(flow,q))
        w = self.coef[0]+self.coef[1]*self.basis[q.long()-1]
        return (base+(residuals*w).sum(-1)).clamp_min(0.).to(base.dtype)
