"""Additive MIL for survival: every patch gets a score and the patient's risk is their sum.

Gated attention weights scale each patch embedding *before* a per-patch scoring head, so the risk is
exactly the sum of the patch contributions (Javed et al., NeurIPS 2022, "Additive MIL"). Those
contributions are the heat map.
"""

import numpy as np
import torch
from torch import nn


class AdditiveMIL(nn.Module):
    def __init__(self, in_dim=1536, hidden=256, dropout=0.25):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.att_v = nn.Linear(hidden, hidden // 2)
        self.att_u = nn.Linear(hidden, hidden // 2)
        self.att_w = nn.Linear(hidden // 2, 1)
        self.score = nn.Sequential(nn.Linear(hidden, hidden // 4), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(hidden // 4, 1))

    def forward(self, x, mask=None):
        """x: (batch, patches, in_dim); mask: (batch, patches) True for real patches.
        Returns risk (batch,) and patch contributions (batch, patches), 0 on padding."""
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        h = self.embed(x)
        logits = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)
        att = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=1)
        n = mask.sum(1, keepdim=True).clamp(min=1)
        # attention sums to 1, so att * n is ~1 on average and the head sees embeddings at their usual scale
        contrib = self.score(att.unsqueeze(-1) * h * n.unsqueeze(-1)).squeeze(-1) / n
        contrib = contrib.masked_fill(~mask, 0.0)
        return contrib.sum(1), contrib


def cox_loss(risk, time, event):
    """Negative Cox partial log-likelihood with Breslow ties, averaged over the events in the batch.

    The risk set of a patient is everyone with a time >= theirs, so patients with the same time share
    the same risk set whatever their order.
    """
    order = torch.argsort(time, descending=True)
    risk, event, time = risk[order], event[order], time[order]
    cumulative = torch.logcumsumexp(risk, dim=0)
    # for each patient, the last position (in descending time) of their tie group
    _, counts = torch.unique_consecutive(time, return_counts=True)
    group_end = torch.repeat_interleave(torch.cumsum(counts, 0) - 1, counts)
    log_risk_set = cumulative[group_end]
    n_events = event.sum()
    if n_events == 0:
        return risk.sum() * 0.0
    return -((risk - log_risk_set) * event).sum() / n_events


class Ensemble(nn.Module):
    """Mean of several additive models, each divided by the spread of its training risks so they weigh
    the same. Still additive: the risk is the sum of the averaged patch contributions."""

    def __init__(self, members, scales):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.register_buffer("scales", torch.as_tensor(scales, dtype=torch.float32))

    def forward(self, x, mask=None):
        risk, contrib = 0, 0
        for m, s in zip(self.members, self.scales):
            r, c = m(x, mask)
            risk, contrib = risk + r / s, contrib + c / s
        return risk / len(self.members), contrib / len(self.members)


def load_model(path, device="cpu"):
    """A model saved by train_mil.py (one network or an ensemble of seeds), ready for inference,
    and its sorted training risks."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    a = ckpt["args"]
    states = ckpt.get("state_dicts", [ckpt.get("state_dict")])
    members = []
    for state in states:
        m = AdditiveMIL(ckpt["in_dim"], a["hidden"], a["dropout"])
        m.load_state_dict(state)
        members.append(m)
    model = members[0] if "state_dicts" not in ckpt else Ensemble(members, ckpt["scales"])
    return model.to(device).eval(), ckpt["train_risks"]


@torch.no_grad()
def contributions(model, feats, device="cpu"):
    """Risk and per-patch contributions of one case, from all its patches (feats: patches x dim)."""
    x = torch.as_tensor(feats, dtype=torch.float32, device=device).unsqueeze(0)
    risk, contrib = model(x)
    return float(risk), contrib[0].cpu().numpy()


def importance(contrib):
    """How much each patch moves the risk away from a typical patch of the same slide (>= 0).
    Used for the heat map and the faithfulness test."""
    return np.abs(contrib - np.median(contrib))
