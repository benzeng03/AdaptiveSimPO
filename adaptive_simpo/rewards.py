"""The SimPO reward gap r_i for the losses in margins.py.

With S(y) = sum_t log pi(y_t | x, y_<t) and |y| the number of answer tokens,

    r_i = beta * (S(y_w)/|y_w| - S(y_l)/|y_l|)        (length-normalised, SimPO)

r_i > 0 means the pair is ranked correctly.
"""
from __future__ import annotations


def reward_gap(beta, chosen_sum, rejected_sum, chosen_len, rejected_len):
    """Per-pair reward gap r_i (float32, differentiable through the log-probabilities)."""
    if not beta > 0:
        raise ValueError("beta must be positive")
    cs, rs = chosen_sum.float(), rejected_sum.float()
    return beta * (cs / chosen_len.to(cs.dtype) - rs / rejected_len.to(cs.dtype))
