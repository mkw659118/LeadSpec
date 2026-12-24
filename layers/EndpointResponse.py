"""Matched fixed-response ablation and three candidate damping laws, with the last point held out."""
import torch

from layers.SpectralAlternatives import SpectralFilter

LAWS = ("fixed_loo", "heat", "cumulative", "sum_penalty")


class EndpointResponse(SpectralFilter):
    def __init__(self, law, c=4., history=96):
        if law not in LAWS:
            raise ValueError("Unknown response law")
        super().__init__("leave_last", history=history, c=c)
        self.law = law

    def smooth(self, flow, leads, fixed=False):
        if self.law == "fixed_loo":
            return super().smooth(flow, leads, fixed=True)
        if flow.ndim != 2 or flow.size(1) != len(self.endpoint):
            raise ValueError("Unexpected history dimension")
        h = self.grid(leads)
        freq = (self.omega * self.c)[:, None]
        if self.law == "heat":
            response = torch.exp(-(freq * h).square())
        elif self.law == "sum_penalty":
            # Sum of squared lead times, evaluated without a loop.
            response = (1 + freq.square() * (h*(h+1)*(2*h+1)/6)).reciprocal()
        else:
            if not torch.equal(h, h.round()):
                raise ValueError("Repeated filtering requires positive integer lead times")
            t = torch.arange(1, int(h.max())+1, device=h.device, dtype=h.dtype)
            steps = (1 + (freq*t).square()).reciprocal()
            response = steps.cumprod(1)[:, h.long()-1]
        if fixed:
            response = response.mean(1, keepdim=True).expand_as(response)
        weights = 1. / flow.shape[1] + self.endpoint[:-1] @ response
        past = flow[:, :-1].to(self.omega).log1p()
        return (past @ (weights/weights.sum(0, keepdim=True))).expm1().clamp_min(0.)
