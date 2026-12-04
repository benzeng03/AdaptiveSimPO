"""Preference losses on reward gaps r_i (adaptive_simpo/rewards.py): fixed SimPO and Z0.

r_i > 0 means the pair is ranked correctly. Each loss is a sum of per-pair terms, so its gradient
is -w_i * grad r_i with a per-pair weight w_i in (0, 1):

fixed      softplus(gamma - r_i)                                 w_i = sigmoid(gamma - r_i)    (SimPO)
zeroparam  sigma0 * softplus(1 - r_i / sigma0)                   w_i = sigmoid(1 - r_i / sigma0)  (Z0)

Z0 (Zero-Parameter SimPO) is the fixed SimPO loss in the units of the starting model's own gap
scale: with r the plain mean log-probability difference (beta = 1) and sigma0 the standard
deviation of the starting model's gaps over the training set (computed once before training,
train.py), the logit r_i / sigma0 - 1 is SimPO with beta' = 1 / sigma0 and gamma' / beta' = sigma0.
Any beta cancels in r / sigma0; the factor sigma0 (a constant) puts the gradient weights on the same
scale as the fixed rule. The name "zeroparam-sd-inner" (sigma0 = the base SD, no outer weight) matches
the earlier runs that explored other choices (see the git history before the trim to Z0).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch.nn import functional as F

KINDS = ("fixed", "zeroparam")
Z0_NAME = "zeroparam-sd-inner"


@dataclass(frozen=True)
class MarginConfig:
    kind: str = "fixed"
    gamma: float = 0.5  # fixed margin (reward units)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not math.isfinite(self.gamma) or self.gamma < 0:
            raise ValueError("gamma must be finite and >= 0")

    @property
    def name(self) -> str:
        return f"fixed-g{self.gamma:g}" if self.kind == "fixed" else Z0_NAME

    def to_dict(self):
        return asdict(self) if self.kind == "fixed" else {"kind": self.kind}  # Z0 has no gamma


def pair_losses(scores: torch.Tensor, cfg: MarginConfig, sigma0: float | None = None) -> torch.Tensor:
    """Per-pair loss terms (differentiable through the scores); sigma0 is required exactly for zeroparam."""
    if (sigma0 is not None) != (cfg.kind == "zeroparam"):
        raise ValueError("pass sigma0 exactly for the zeroparam loss")
    r = scores.float()
    if cfg.kind == "fixed":
        return F.softplus(cfg.gamma - r)
    if not (math.isfinite(sigma0) and sigma0 > 0):
        raise ValueError("sigma0 must be positive and finite")
    return sigma0 * F.softplus(1 - r / sigma0)


def margin_loss(scores: torch.Tensor, cfg: MarginConfig, sigma0: float | None = None):
    """Mean of pair_losses over a batch of reward gaps.

    Returns (loss, detached scores, gamma, stats): gamma_i is the margin in reward units (gamma, or
    sigma0 for zeroparam); stats report the batch's gap mean and SD, the misranked share, and the
    gradient weights w_i: their mean and the share of their sum on misranked pairs."""
    if scores.ndim != 1 or scores.numel() == 0:
        raise ValueError("expected a nonempty vector of reward gaps")
    if not torch.isfinite(scores.detach()).all():
        raise ValueError("expected finite reward gaps")
    losses = pair_losses(scores, cfg, sigma0)
    rd = scores.detach().double()
    with torch.no_grad():
        if cfg.kind == "fixed":
            margin, w = cfg.gamma, torch.sigmoid(cfg.gamma - rd)
        else:
            margin, w = sigma0, torch.sigmoid(1 - rd / sigma0)
        std, mean = torch.std_mean(rd, correction=0)
        gamma = torch.full_like(rd, margin).float()
        stats = dict(batch_mean=mean.item(), batch_std=std.item(), misranked=(rd < 0).double().mean().item(),
                     gamma_mean=margin, active=float(margin > 0), weight_mean=w.mean().item(),
                     weight_share_misranked=(w * (rd < 0)).sum().item() / max(w.sum().item(), 1e-30))
        if cfg.kind == "zeroparam":
            stats.update(zp_sigma0=sigma0, zp_nll=(losses.detach().double() / sigma0).mean().item())
    return losses.mean(), scores.detach(), gamma, stats


def simpo_loss(chosen_logps, rejected_logps, beta, cfg: MarginConfig, sigma0: float | None = None):
    """margin_loss on r_i = beta * (chosen_logps - rejected_logps), the length-normalised (mean
    per-token) log-probabilities of a batch of pairs."""
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    if chosen_logps.shape != rejected_logps.shape:
        raise ValueError("expected paired chosen/rejected log probabilities")
    return margin_loss(beta * (chosen_logps.float() - rejected_logps.float()), cfg, sigma0)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta):
    """Mean DPO loss (Rafailov et al., 2023) on summed log probabilities.

    r_i = beta * ((log pi(y_w|x) - log ref(y_w|x)) - (log pi(y_l|x) - log ref(y_l|x))),
    L_i = softplus(-r_i): margin_loss with the zero fixed margin.
    """
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    shapes = {t.shape for t in (policy_chosen, policy_rejected, ref_chosen, ref_rejected)}
    if len(shapes) != 1:
        raise ValueError("expected paired policy/reference log probabilities")
    ref = (ref_chosen.detach().float() - ref_rejected.detach().float())
    scores = beta * (policy_chosen.float() - policy_rejected.float() - ref)
    return margin_loss(scores, MarginConfig("fixed", 0.0))
