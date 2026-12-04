"""Reward gaps r_i = s(y_w) - s(y_l) for the losses in margins.py.

With S(y) = sum_t log pi(y_t | x, y_<t), |y| the number of answer tokens and S_ref the same under
the frozen reference (starting) model:

simpo  beta * (S(y_w)/|y_w| - S(y_l)/|y_l|)                 (SimPO, length-normalised)
dpo    beta * ((S - S_ref)(y_w) - (S - S_ref)(y_l))         (DPO)
"""
from __future__ import annotations

REWARDS = ("simpo", "dpo")
NEEDS_REFERENCE = frozenset({"dpo"})
DEFAULT_BETA = {"simpo": 2.0, "dpo": 0.1}


def reward_gap(reward, beta, chosen_sum, rejected_sum, chosen_len, rejected_len,
               ref_chosen_sum=None, ref_rejected_sum=None):
    """Per-pair reward gap r_i (float32, differentiable through the policy log-probabilities)."""
    if reward not in REWARDS:
        raise ValueError(f"reward must be one of {REWARDS}")
    if not beta > 0:
        raise ValueError("beta must be positive")
    if (ref_chosen_sum is None) != (reward not in NEEDS_REFERENCE) or (ref_rejected_sum is None) != (ref_chosen_sum is None):
        raise ValueError(f"reward {reward} {'needs' if reward in NEEDS_REFERENCE else 'takes no'} reference log-probabilities")
    cs, rs = chosen_sum.float(), rejected_sum.float()
    if reward == "simpo":
        return beta * (cs / chosen_len.to(cs.dtype) - rs / rejected_len.to(cs.dtype))
    return beta * (cs - rs - (ref_chosen_sum.detach().float() - ref_rejected_sum.detach().float()))
