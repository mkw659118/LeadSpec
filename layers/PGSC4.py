"""Four-coefficient forecast calibration without a seasonal model or a power feature."""
import math
import torch
from torch import nn


class PGSC4(nn.Module):
    """Inputs are training-mean levels. The first lead is 1. TQD is external.
    The fitted coefficients are [[a1,a2],[b1,b2]]. Zero initialization returns TQD.
    """

    def __init__(self, history=96, c=4.0):
        super().__init__()
        if history<2 or int(history)!=history or not math.isfinite(c) or c<=0:
            raise ValueError("Positive response scale and at least two samples required")
        j = torch.arange(history,dtype=torch.float64)
        omega = j[1:]*(math.pi/history)
        dct = torch.outer(j+.5,omega).cos()*math.sqrt(2./history)
        self.register_buffer("omega",omega,persistent=False)
        self.register_buffer("endpoint",dct*dct[-1],persistent=False)
        self.register_buffer("coef",torch.zeros(2,2,dtype=j.dtype))
        self.register_buffer("c",torch.tensor(float(c),dtype=j.dtype))

    def grid(self,leads):
        q = torch.as_tensor(leads,device=self.omega.device,dtype=self.omega.dtype)
        if q.ndim!=1 or not len(q) or not torch.isfinite(q).all() or (q<=0).any():
            raise ValueError("Leads must be a vector of positive finite numbers")
        return q

    def smooth(self,flow,leads,fixed=False):
        """Evaluate the last sample of the filtered log trajectory without reconstructing it."""
        if flow.ndim!=2 or flow.size(1)!=len(self.endpoint):
            raise ValueError("Unexpected history dimension")
        q = self.grid(leads)
        g = (1+torch.outer(self.omega,self.c*q).square()).reciprocal()
        if fixed:
            g = g.mean(dim=1,keepdim=True).expand_as(g)
        x = flow.to(self.omega).log1p()
        mu = x.mean(1,keepdim=True)
        return (mu+(x-mu)@(self.endpoint@g)).expm1().clamp_min(0.)

    @staticmethod
    def features(flow,seen,base,slow):
        if flow.shape!=seen.shape or base.shape!=slow.shape or len(base)!=len(flow):
            raise ValueError("Inconsistent history, mask or forecast shapes")
        valid = (seen[:,-1:]>0)&((seen>0).sum(1,keepdim=True)>=2)
        u = torch.stack((slow-base,flow[:,-1:]-slow),dim=-1)
        return u.masked_fill(~valid.unsqueeze(-1),0.)

    def forward(self,flow,seen,base,leads):
        q = self.grid(leads)
        z = self.features(flow,seen,base,self.smooth(flow,q))
        w = self.coef[0]+self.coef[1]/q[:,None]
        return (base+(z*w).sum(-1)).clamp_min(0.).to(base.dtype)
