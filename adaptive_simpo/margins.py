"""Per-pair SimPO target margins: the fixed SimPO margin and the calibrated margin.

All quantities are in beta-scaled reward units:

    r_i = beta * (mean_logp(y_w|x) - mean_logp(y_l|x)),   L_i = softplus(gamma_i - r_i).

r_i > 0 means the pair is ranked correctly. Margins are computed from detached reward gaps,
so dL_i/dr_i = -sigmoid(gamma_i - r_i) and no gradient flows through gamma_i: a margin acts
only as a per-pair gradient weight w_i = sigmoid(gamma_i - r_i).

Rules
-----
fixed       gamma_i = gamma                       (SimPO)
calibrated  gamma_i = (1 - k) * r_i               (README, "Calibrated margins")
median      gamma_i = median of the batch's gaps  (one shared margin that follows the gap scale)

The calibrated margin maximises the calibrated likelihood sum_i log sigmoid(k r_i) with k held
fixed while the policy is updated. k is the slope of the logistic calibration curve
P(r > 0 | |r|) = sigmoid(k |r|). For normal gaps N(mu, sigma^2) this curve is exact with
k = 2 mu / sigma^2, which is estimated from the mean and (population) variance of the current
batch's gaps as k = 2 mean / (var + VAR_EPS), VAR_EPS = 1e-3 (it keeps k finite when the gaps barely
differ), with lower bound K_MIN (used when the batch mean is nonpositive or tiny); k_min=None drops
the bound, so a batch whose gaps are negative on average gets k < 0 and weights sigmoid(-k r_i) that
grow with r_i.
With k_ema = beta > 0 the mean and second moment are instead exponential moving averages over
micro-batches (MomentEMA, Adam-style bias correction, current batch included), so k varies less
from step to step and stays defined for micro-batches of one pair; k_ema = 0 is the per-batch rule.
With gamma_i = (1 - k) r_i the weight is
sigmoid(gamma_i - r_i) = sigmoid(-k r_i), the calibrated residual, and the forward loss is
-log sigmoid(k r_i). k = 1 means no temperature correction and the margin vanishes; k < 1
(over-confident gaps) gives margins that grow with the gap and negative margins for misranked pairs.

family = "logistic" replaces the normal reference by a logistic location model r = mu + s L
(L standard logistic), estimated from the same two moments: mu = mean, s = sqrt(3 var) / pi. Its
calibration logit log f(r)/f(-r) = 2 log cosh((r + mu)/2s) - 2 log cosh((r - mu)/2s) is odd, rises
with slope k = (2/s) tanh(mu/2s) at 0 and saturates at c = 2 mu / s, so confidently ranked pairs
agree with their labels with probability at most sigmoid(c). The margin is gamma_i = r_i - g(r_i),
the weight sigmoid(-g(r_i)) and the forward loss -log sigmoid(g(r_i)). When k would fall below
K_MIN (nonpositive mean or a tiny slope) the rule falls back to the linear k = K_MIN. The variance
here is also var + VAR_EPS.

k_het = lam > 0 (normal family) gives each pair its own slope k_i = k / (1 + lam (u_i / mean(u) - 1)),
u_i = 1/L_w + 1/L_l from the two answer lengths: the per-token mean log-probability of a short answer is
noisier, so its gap gets a higher temperature (a measurement-error model with gap variance growing with u).
The margin is gamma_i = (1 - k_i) r_i and the weight sigmoid(-k_i r_i); the denominator is kept >= 0.05.

k_center = "median" (normal family, detached k) centres the calibrated logit at the batch median m of the
gaps: gamma_i = r_i - k (r_i - m) = (1 - k) r_i + k m, weight sigmoid(-k (r_i - m)), forward loss
-log sigmoid(k (r_i - m)); k is still 2 mean / (var + VAR_EPS) of the uncentred gaps.

median: gamma_i = m, the median of the batch's detached gaps, the same for every pair: weights
sigmoid(m - r_i), exactly half the batch above 1/2; the loss depends only on r_i - m.

Differentiable batch statistics (cfg.differentiable; margin_loss then needs scores that carry gradients
and returns the loss with the batch statistics inside the graph):
k_grad    the calibrated loss -log sigmoid(k r_i) with k = 2 mean / (var + VAR_EPS) NOT detached. As
          k(a r) = k(r) / a (up to VAR_EPS), the loss is unchanged when every gap is scaled by the same
          factor, so its gradient has no component along that direction (sum_j r_j dL/dr_j = 0): it cannot
          lower the loss by inflating the gap scale. At the lower bound (mean <= 0 or k < k_min) k is the
          constant k_min, as in the detached rule.
          k_center = "median" uses the logit k (r_i - m), m the batch median of the gaps (detached; k is
          still 2 mean / (var + VAR_EPS) of the uncentred gaps, not detached). The loss is again unchanged
          by a common scaling of the gaps, but with m detached the gradient keeps a small scale component,
          sum_j r_j dL/dr_j = -m dL/dm.
zscore    -log sigmoid(z_i), z_i = (r_i - mean) / sqrt(var + VAR_EPS), mean and variance not detached: the
          loss is unchanged by a common shift or scale of the gaps (sum_j dL/dr_j = 0 and
          sum_j r_j dL/dr_j = 0), so it only reshapes the gaps relative to each other.

zeroparam (Zero-Param Batch-SimPO) sigma0 * mean_i w_i softplus(1 - r_i / sigma0): a fixed SimPO margin with
          beta' = 1/sigma0 and gamma = sigma0, where sigma0 is a frozen gap scale (ZeroParamScale): the
          cumulative mean of the batch gap SDs over the first `warmup` updates, then frozen (zp_sigma="warmup"),
          or 1.4826 MAD (zp_sigma="mad") or the SD (zp_sigma="sd") of the base model's gaps over the training
          set. With zp_margin = p the logit is r_i / sigma0 - Phi^-1(p), i.e. the margin is the p-quantile
          sigma0 Phi^-1(p) of a mean-0 normal with SD sigma0 (zp_margin_offset), or, with zp_margin_empirical
          (a base-model sigma0 only), the p-quantile Q_p of the base gaps themselves, logit r_i / sigma0 - Q_p / sigma0;
          otherwise r_i / sigma0 - 1. The detached outer
          weight is w_i = 1 (zp_weight="none"), or w_i = max(0, 1 - alpha z_i) with z_i the batch z-score
          (zp_weight="moment") or the rank normal score Phi^-1((rank_i + 1/2) / B) (zp_weight="rank");
          alpha = exp(sign * g1 / sqrt(g2)), g1 = mean z^3, g2 = mean z^4 of the moment z-scores (|g1| <= sqrt(g2)
          by Cauchy-Schwarz, so alpha is in [1/e, e]), or the normal-CDF gate w_i = 2 Phi(z_i^len),
          z_i^len = (r_i - c) / sqrt(var + VAR_EPS) * sqrt(L_eff,i / mean L_eff), L_eff,i = 2 / u_i the harmonic
          mean of the two answer lengths, c = 0 (zp_weight="phi0": Phi is the flat-prior posterior probability
          that the pair's true gap is > 0 when its noise variance is var * mean L_eff / L_eff,i) or c = the
          batch mean (zp_weight="phimu": ... above the batch mean). The factor sigma0 (detached) puts the gradient weights
          w_i sigmoid(1 - r_i / sigma0) on the scale of the other rules; the unscaled loss is reported as zp_nll.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch.nn import functional as F

KINDS = ("fixed", "calibrated", "median", "zscore", "zeroparam")
FAMILIES = ("normal", "logistic")  # calibrated: reference distribution of the gaps
K_MIN = 0.01                   # lower bound of the calibration slope
CENTERS = ("zero", "median")   # calibrated, normal family: where the logit k (r - c) is centred
VAR_EPS = 1e-3                 # added to every gap variance: k = 2 mean / (var + VAR_EPS)
ZP_SIGMAS = ("warmup", "mad", "sd")        # zeroparam: how sigma0 is estimated
ZP_WEIGHTS = ("none", "moment", "rank", "phi0", "phimu")  # zeroparam: outer weight
MAD_TO_SD = 1.4826                         # MAD of a normal sample times this estimates its SD


@dataclass(frozen=True)
class MarginConfig:
    kind: str = "fixed"
    gamma: float = 0.5           # fixed margin
    k_ema: float = 0.0           # calibrated: EMA decay of the gap moments (0 = current batch only)
    family: str = "normal"       # calibrated: normal (linear logit 2 mu r / var) or logistic (saturating)
    k_min: float | None = K_MIN  # calibrated, normal family: lower bound of k; None = no bound (k may be <= 0)
    k_het: float = 0.0           # calibrated, normal family: per-pair slope k / (1 + k_het (u_i / mean u - 1))
    k_grad: bool = False         # calibrated, normal family: gradients flow through k (see the module doc)
    k_center: str = "zero"       # calibrated, normal: logit k (r_i - c), c = 0 or the batch median (detached)
    zp_sigma: str = "warmup"     # zeroparam: sigma0 from the warmup batches or the base model's gaps (MAD)
    zp_weight: str = "moment"    # zeroparam: outer weight (none, moment z-score, rank normal score)
    zp_sign: int = 1             # zeroparam: alpha = exp(sign * skew / sqrt(kurtosis)); +1 = anti-noise mode
    zp_margin: float | None = None  # zeroparam: margin = sigma0 Phi^-1(p) (None = sigma0, i.e. logit r/sigma0 - 1)
    zp_margin_empirical: bool = False  # zeroparam: margin = the base gaps' own p-quantile instead of sigma0 Phi^-1(p)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not math.isfinite(self.gamma) or self.gamma < 0:
            raise ValueError("gamma must be finite and >= 0")
        if not 0 <= self.k_ema < 1:
            raise ValueError("k_ema must be in [0, 1)")
        if self.k_ema and self.kind != "calibrated":
            raise ValueError("k_ema applies only to the calibrated margin")
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        if self.family != "normal" and self.kind != "calibrated":
            raise ValueError("family applies only to the calibrated margin")
        if self.k_min != K_MIN:
            if self.kind != "calibrated" or self.family != "normal":
                raise ValueError("k_min applies only to the calibrated margin with the normal family")
            if self.k_min is not None and not math.isfinite(self.k_min):
                raise ValueError("k_min must be finite or None")
        if self.k_het:
            if self.kind != "calibrated" or self.family != "normal":
                raise ValueError("k_het applies only to the calibrated margin with the normal family")
            if not (math.isfinite(self.k_het) and self.k_het > 0):
                raise ValueError("k_het must be finite and >= 0")
        if self.k_grad and (self.kind != "calibrated" or self.family != "normal" or self.k_ema or self.k_het):
            raise ValueError("k_grad applies only to the per-batch calibrated margin (normal family, "
                             "no k_ema, no k_het)")
        if self.k_center not in CENTERS:
            raise ValueError(f"k_center must be one of {CENTERS}")
        if self.k_center != "zero" and (self.kind != "calibrated" or self.family != "normal"):
            raise ValueError("k_center applies only to the calibrated margin with the normal family")
        if self.zp_sigma not in ZP_SIGMAS or self.zp_weight not in ZP_WEIGHTS or self.zp_sign not in (1, -1):
            raise ValueError(f"zp_sigma must be one of {ZP_SIGMAS}, zp_weight one of {ZP_WEIGHTS}, zp_sign +-1")
        if (self.zp_sigma, self.zp_weight, self.zp_sign) != ("warmup", "moment", 1) and self.kind != "zeroparam":
            raise ValueError("zp_sigma, zp_weight and zp_sign apply only to the zeroparam loss")
        if self.zp_margin is not None:
            if self.kind != "zeroparam":
                raise ValueError("zp_margin applies only to the zeroparam loss")
            if not 0 < self.zp_margin < 1:
                raise ValueError("zp_margin is a quantile level in (0, 1)")
        if self.zp_margin_empirical and (self.zp_margin is None or self.zp_sigma == "warmup"):
            raise ValueError("zp_margin_empirical needs zp_margin and a base-model sigma0 (zp_sigma mad or sd)")

    @property
    def differentiable(self) -> bool:
        """The batch statistics stay in the graph (k_grad, zscore): see margin_loss."""
        return self.k_grad or self.kind in ("zscore", "zeroparam")

    @property
    def zp_margin_offset(self) -> float:
        """The zeroparam logit's margin term: Phi^-1(zp_margin) for a normal-quantile margin, else 1."""
        if self.zp_margin is None:
            return 1.0
        return torch.special.ndtri(torch.tensor(self.zp_margin, dtype=torch.float64)).item()

    @property
    def needs_lengths(self) -> bool:
        """margin_loss needs u_i = 1/L_w + 1/L_l (k_het, the zeroparam normal-CDF gates)."""
        return bool(self.k_het) or (self.kind == "zeroparam" and self.zp_weight.startswith("phi"))

    @property
    def name(self) -> str:
        if self.kind == "fixed":
            return f"fixed-g{self.gamma:g}"
        if self.kind in ("median", "zscore"):
            return self.kind
        if self.kind == "zeroparam":
            return ("zeroparam" + {"warmup": "", "mad": "-mad", "sd": "-sd"}[self.zp_sigma]
                    + {"none": "-inner", "moment": "", "rank": "-rank", "phi0": "-phi0", "phimu": "-phimu"}[self.zp_weight]
                    + ((f"-eq{self.zp_margin:g}" if self.zp_margin_empirical else f"-q{self.zp_margin:g}")
                       if self.zp_margin is not None else "")
                    + ("-minus" if self.zp_sign < 0 else ""))
        name = "calibrated" + ("-logistic" if self.family == "logistic" else "")
        name += f"-ema{self.k_ema:g}" if self.k_ema else ""
        if self.k_min != K_MIN:
            name += "-nokmin" if self.k_min is None else f"-kmin{self.k_min:g}"
        name += f"-het{self.k_het:g}" if self.k_het else ""
        name += "-kgrad" if self.k_grad else ""
        name += f"-{self.k_center}" if self.k_center != "zero" else ""
        return name

    def to_dict(self):
        return asdict(self)


def calibration_slope(r: torch.Tensor, lo: float | None = K_MIN) -> float:
    """Normal-reference slope k = 2 mean / (var + VAR_EPS) of the gaps r (population variance), at
    least lo; a nonpositive mean gives lo. VAR_EPS keeps k finite when the gaps barely differ (a batch
    of one pair, or the first step of a reward with a reference, where every gap is ~0).
    lo=None: no bound, so a nonpositive mean gives k <= 0."""
    r = r.detach().double().flatten()
    var, mean = torch.var_mean(r, correction=0)
    return slope_from_moments(mean.item(), var.item() + mean.item() ** 2, lo)


def slope_from_moments(mean: float, second: float, lo: float | None = K_MIN) -> float:
    """k = 2 mean / (second - mean^2 + VAR_EPS), at least lo; lo for a nonpositive mean (lo=None: unbounded)."""
    k = 2 * mean / (max(second - mean * mean, 0.0) + VAR_EPS)
    if lo is None:
        return k
    return lo if mean <= 0 else max(k, lo)


def logistic_location(mean: float, second: float):
    """(mu, s) of the logistic location model with this mean and second moment (variance + VAR_EPS)."""
    return mean, math.sqrt(3 * (max(second - mean * mean, 0.0) + VAR_EPS)) / math.pi


def _logcosh(x: torch.Tensor) -> torch.Tensor:
    return torch.logaddexp(x, -x) - math.log(2)


def logistic_logit(r: torch.Tensor, mu: float, s: float) -> torch.Tensor:
    """log f(r)/f(-r) of the logistic location density: odd, slope (2/s) tanh(mu/2s) at 0, limit 2 mu/s."""
    return 2 * (_logcosh((r + mu) / (2 * s)) - _logcosh((r - mu) / (2 * s)))


class MomentEMA:
    """Exponential moving averages of the mean and second moment of the reward gaps.

    update(r) folds in one micro-batch (each micro-batch counts once, whatever its size);
    mean / second are bias-corrected by 1 - beta^t as in Adam. state_dict() is JSON-serialisable
    so a resumable checkpoint can carry it.
    """

    def __init__(self, beta: float):
        if not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")
        self.beta, self.m1, self.m2, self.count = float(beta), 0.0, 0.0, 0

    def update(self, r: torch.Tensor):
        r = r.detach().double().flatten()
        b = self.beta
        self.m1 = b * self.m1 + (1 - b) * r.mean().item()
        self.m2 = b * self.m2 + (1 - b) * (r * r).mean().item()
        self.count += 1

    def moments(self):
        if not self.count:
            raise RuntimeError("MomentEMA has no data yet")
        c = 1 - self.beta ** self.count
        return self.m1 / c, self.m2 / c

    def slope(self, lo: float | None = K_MIN) -> float:
        return slope_from_moments(*self.moments(), lo=lo)

    def state_dict(self):
        return dict(beta=self.beta, m1=self.m1, m2=self.m2, count=self.count)

    def load_state_dict(self, state):
        if float(state["beta"]) != self.beta:
            raise ValueError(f"EMA decay {state['beta']} in the state, {self.beta} configured")
        self.m1, self.m2, self.count = float(state["m1"]), float(state["m2"]), int(state["count"])


@torch.no_grad()
def compute_margins(scores: torch.Tensor, cfg: MarginConfig, ema: MomentEMA | None = None,
                    u: torch.Tensor | None = None):
    """Return (gamma, stats) for a 1-D tensor of reward gaps r_i (one batch).

    For the calibrated rule stats also report the slope ``calib_k`` (and, for the logistic family,
    the ceiling ``calib_c``, None on the linear fallback): fitted on this batch, or,
    when cfg.k_ema > 0, from ``ema`` after this batch is folded in (stats then add ``ema_mean`` and
    ``ema_std``). ``ema`` is required exactly when cfg.k_ema > 0 and is updated in place.
    ``u`` (1/L_w + 1/L_l per pair) is required exactly when cfg.k_het > 0; stats then add the mean,
    minimum and maximum of the per-pair slopes.
    """
    if cfg.kind == "zeroparam":
        raise ValueError("zeroparam has no detached margin: use margin_loss")
    if (u is not None) != bool(cfg.k_het):
        raise ValueError("pass u exactly when the calibrated margin has k_het > 0")
    if (ema is not None) != (cfg.kind == "calibrated" and cfg.k_ema > 0):
        raise ValueError("pass a MomentEMA exactly when the calibrated margin has k_ema > 0")
    if ema is not None and ema.beta != cfg.k_ema:
        raise ValueError("MomentEMA decay differs from cfg.k_ema")
    r = scores.detach().double()
    if r.ndim != 1 or r.numel() == 0 or not torch.isfinite(r).all():
        raise ValueError("expected a finite, nonempty vector of reward gaps")
    std, mean = torch.std_mean(r, correction=0)
    stats = dict(batch_mean=mean.item(), batch_std=std.item(), misranked=(r < 0).double().mean().item())
    if cfg.kind == "fixed":
        gamma = torch.full_like(r, cfg.gamma)
    elif cfg.kind == "median":
        m = torch.quantile(r, 0.5).item()
        gamma = torch.full_like(r, m)
        stats.update(median=m)
    elif cfg.kind == "zscore":
        gamma = r - (r - mean) / (std * std + VAR_EPS).sqrt()  # softplus(gamma - r) = -log sigmoid(z)
    else:
        if ema is None:
            m1, m2 = mean.item(), (r * r).mean().item()
        else:
            ema.update(r)
            m1, m2 = ema.moments()
            stats.update(ema_mean=m1, ema_std=max(m2 - m1 * m1, 0.0) ** 0.5)
        if cfg.family == "normal":
            k = calibration_slope(r, cfg.k_min) if ema is None else ema.slope(cfg.k_min)
            c = 0.0  # centre of the logit k (r - c): 0, or the batch median (k still from the uncentred gaps)
            if cfg.k_center == "median":
                c = torch.quantile(r, 0.5).item()
                stats.update(median=c)
            if cfg.k_het:
                uu = u.detach().double().flatten().to(r.device)
                if uu.shape != r.shape or not torch.isfinite(uu).all() or (uu <= 0).any():
                    raise ValueError("u must be positive and finite, one value per gap")
                k_pair = k / (1 + cfg.k_het * (uu / uu.mean() - 1)).clamp(min=0.05)
                gamma = r - k_pair * (r - c)
                stats.update(calib_k_pair_mean=k_pair.mean().item(), calib_k_pair_min=k_pair.min().item(),
                             calib_k_pair_max=k_pair.max().item())
            else:
                gamma = r - k * (r - c)  # = (1 - k) r + k c: weight sigmoid(-k (r - c))
        else:
            loc = logistic_location(m1, m2)
            k = 2 / loc[1] * math.tanh(loc[0] / (2 * loc[1]))
            if loc[0] <= 0 or k < K_MIN:
                k, c = K_MIN, None  # linear fallback: no ceiling
                gamma = (1 - k) * r
            else:
                c = 2 * loc[0] / loc[1]
                gamma = r - logistic_logit(r, *loc)
            stats.update(calib_c=c)
        stats.update(calib_k=k)
    stats.update(gamma_mean=gamma.mean().item(), active=(gamma > 0).double().mean().item())
    return gamma.to(scores.dtype if scores.is_floating_point() else torch.float32), stats


class ZeroParamScale:
    """sigma0 of the zeroparam loss. With warmup = K > 0, update(batch_sd) folds the batch SDs of the first K
    calls into their running mean (the cumulative moving average t/(t+1) sigma + 1/(t+1) sd) and then keeps
    it frozen; with sigma given (and warmup 0) it is fixed from the start. offset is the logit's margin term
    (logit r / sigma - offset; 1 by default, Phi^-1(p) for a normal-quantile margin). state_dict() is
    JSON-serialisable (the offset is not in it: it is rebuilt from the configuration)."""

    def __init__(self, warmup: int = 0, sigma: float | None = None, offset: float = 1.0):
        if (sigma is None) == (warmup < 1):
            raise ValueError("give either warmup >= 1 or a fixed sigma")
        if sigma is not None and not (math.isfinite(sigma) and sigma > 0):
            raise ValueError("sigma must be positive and finite")
        if not math.isfinite(offset):
            raise ValueError("offset must be finite")
        self.warmup, self.sigma, self.count, self.offset = int(warmup), sigma, 0, float(offset)

    def update(self, batch_sd: float) -> float:
        if self.count < self.warmup:
            self.count += 1
            prev = 0.0 if self.sigma is None else self.sigma
            self.sigma = prev + (batch_sd - prev) / self.count
        return self.sigma

    @property
    def frozen(self) -> bool:
        return self.count >= self.warmup

    def state_dict(self):
        return dict(warmup=self.warmup, sigma=self.sigma, count=self.count)

    def load_state_dict(self, state):
        if int(state["warmup"]) != self.warmup:
            raise ValueError(f"warmup {state['warmup']} in the state, {self.warmup} configured")
        self.sigma, self.count = state["sigma"], int(state["count"])


def zeroparam_weights(r: torch.Tensor, cfg: MarginConfig, u: torch.Tensor | None = None):
    """Detached outer weights w_i (see the module doc) and their statistics. u_i = 1/L_w + 1/L_l is needed
    by the normal-CDF gates (phi0, phimu) only."""
    r = r.detach().double()
    if cfg.zp_weight == "none":
        return torch.ones_like(r), {}
    var, mean = torch.var_mean(r, correction=0)
    if cfg.zp_weight.startswith("phi"):
        if u is None:
            raise ValueError("the normal-CDF gates need the answer lengths u = 1/L_w + 1/L_l")
        leff = 2 / u.detach().double().to(r.device)
        centre = 0.0 if cfg.zp_weight == "phi0" else mean
        z = (r - centre) / (var + VAR_EPS).sqrt() * (leff / leff.mean()).sqrt()
        w = 2 * torch.special.ndtr(z)
        return w, dict(zp_w_mean=w.mean().item(), zp_w_max=w.max().item(), zp_w_min=w.min().item(),
                       zp_w_low=(w < 0.1).double().mean().item())
    z = (r - mean) / (var + VAR_EPS).sqrt()
    g1, g2 = (z ** 3).mean(), (z ** 4).mean()
    alpha = math.exp(cfg.zp_sign * g1.item() / (g2.sqrt().item() + 1e-12))
    if cfg.zp_weight == "rank":
        ranks = torch.empty_like(r)
        ranks[torch.argsort(r)] = torch.arange(r.numel(), dtype=r.dtype, device=r.device)
        z = torch.special.ndtri((ranks + 0.5) / r.numel())
    w = (1 - alpha * z).clamp(min=0)
    return w, dict(zp_alpha=alpha, zp_skew=g1.item(), zp_kurt=g2.item(), zp_w_mean=w.mean().item(),
                   zp_w_max=w.max().item(), zp_w_zero=(w == 0).double().mean().item())


def _zeroparam_loss(scores: torch.Tensor, cfg: MarginConfig, zp: ZeroParamScale, u: torch.Tensor | None = None):
    r = scores.double()
    rd = r.detach()
    var, mean = torch.var_mean(rd, correction=0)
    sigma = zp.update(math.sqrt(var.item() + VAR_EPS))
    w, stats = zeroparam_weights(rd, cfg, u)
    logits = r / sigma - zp.offset
    nll = (w * F.softplus(-logits)).mean()
    loss = nll * sigma  # dL/dr_i = -w_i sigmoid(1 - r_i / sigma) / B
    with torch.no_grad():
        eff = w * torch.sigmoid(-logits.detach())
        stats.update(batch_mean=mean.item(), batch_std=var.sqrt().item(), misranked=(rd < 0).double().mean().item(),
                     zp_sigma0=sigma, zp_frozen=zp.frozen, zp_nll=nll.item(), gamma_mean=sigma * zp.offset, active=1.0,
                     weight_mean=eff.mean().item(),
                     weight_share_misranked=(eff * (rd < 0)).sum().item() / max(eff.sum().item(), 1e-30))
        gamma = torch.full_like(rd, sigma * zp.offset).float()  # the margin in reward units
    return loss.float(), scores.detach(), gamma, stats


def margin_loss(scores: torch.Tensor, cfg: MarginConfig, ema: MomentEMA | None = None,
                u: torch.Tensor | None = None, zp: ZeroParamScale | None = None):
    """Mean softplus(gamma_i - r_i) for reward gaps r_i of any definition (adaptive_simpo.rewards),
    with detached margins gamma_i from compute_margins.

    Returns (loss, scores, gamma, stats); stats also reports the gradient weights
    w_i = sigmoid(gamma_i - r_i): their mean and the share of their sum that falls on misranked pairs.
    """
    if scores.ndim != 1:
        raise ValueError("expected a vector of reward gaps")
    scores = scores.float()
    if (zp is not None) != (cfg.kind == "zeroparam"):
        raise ValueError("pass a ZeroParamScale exactly for the zeroparam loss")
    if cfg.kind == "zeroparam":
        return _zeroparam_loss(scores, cfg, zp, u)
    if cfg.differentiable:
        return _differentiable_loss(scores, cfg)
    gamma, stats = compute_margins(scores, cfg, ema, u)
    with torch.no_grad():
        w = torch.sigmoid(gamma - scores.detach())
        stats.update(weight_mean=w.mean().item(),
                     weight_share_misranked=(w * (scores.detach() < 0)).sum().item() / max(w.sum().item(), 1e-30))
    loss = F.softplus(gamma.detach() - scores).mean()
    return loss, scores.detach(), gamma.detach(), stats


def _differentiable_loss(scores: torch.Tensor, cfg: MarginConfig):
    """k_grad / zscore: mean -log sigmoid(logit_i) with the batch mean and variance inside the graph.
    The loss is that NLL times a detached factor (1/k, or the gap scale for zscore) so that its gradient
    weights are on the scale of the detached rule (sigmoid(-k r_i) at the lower bound); stats report the
    NLL itself as calib_nll. gamma_i = r_i - logit_i (detached) is reported for the margin statistics; the
    weights are the exact gradient weights -B dL/dr_i (they can fall outside (0, 1))."""
    r = scores.double()
    var, mean = torch.var_mean(r, correction=0)
    stats = dict(batch_mean=mean.item(), batch_std=var.item() ** 0.5, misranked=(r < 0).double().mean().item())
    if cfg.kind == "zscore":
        scale = (var + VAR_EPS).sqrt()
        logits = (r - mean) / scale
        norm = scale.detach()  # dL/dr_i carries 1/scale; undo it so the weights are on the usual (0, 1) scale
    else:
        k = 2 * mean / (var + VAR_EPS)
        lo = cfg.k_min
        if lo is not None and (mean.item() <= 0 or k.item() < lo):
            k = torch.tensor(lo, dtype=r.dtype, device=r.device)  # at the bound: a constant, as detached
        if cfg.k_center == "median":
            m = torch.quantile(r.detach(), 0.5)
            logits = k * (r - m)
            stats.update(median=m.item())
        else:
            logits = k * r
        norm = 1 / k.detach()  # the detached rule's gradient sigmoid(-k r) lacks the factor k; match it
        stats.update(calib_k=k.item())
    nll = F.softplus(-logits).mean()
    loss = nll * norm  # a detached positive factor: the same gradient direction, so the invariances hold
    stats.update(calib_nll=nll.item())
    with torch.no_grad():
        gamma = (r - logits).float()
        if scores.requires_grad:
            grad, = torch.autograd.grad(loss, scores, retain_graph=True)
            w = -grad.double() * r.numel()
        else:
            w = torch.sigmoid(-logits)
        pos = w.clamp(min=0)
        stats.update(gamma_mean=gamma.mean().item(), active=(gamma > 0).double().mean().item(),
                     weight_mean=w.mean().item(), weight_min=w.min().item(),
                     weight_share_misranked=(pos * (r < 0)).sum().item() / max(pos.sum().item(), 1e-30),
                     scale_push=(w * r).mean().item())
    return loss.float(), scores.detach(), gamma.detach(), stats


ANCHORS = ("none", "mean", "eos", "both")  # train.py --anchor


def anchor_margins(drift: torch.Tensor, ema: MomentEMA | None = None):
    """Calibrated margins for the base anchor: (gamma, stats) for the chosen answers' drifts
    d_i = beta * (a_i - a_i0) from the base model (a = mean log-probability or closing-EOS log-probability).

    The event "the chosen answer is not below the base" is calibrated like the preference event:
    P(d > 0 | |d|) = sigmoid(k d) with k = 2 mean(d) / (var(d) + VAR_EPS) (or the MomentEMA moments),
    lower bound K_MIN. The margin is gamma_i = (1 - k) d_i, so the term softplus(gamma_i - d_i) has the
    forward value -log sigmoid(k d_i) and the gradient weight sigmoid(-k d_i) on grad d_i. A
    nonpositive mean (the chosen answers falling below the base on average) gives k = K_MIN and
    weights near 1/2: a plain pull on the chosen log-probability; with a positive mean, answers
    far above the base get weights near 0. At the first step the policy is the base model and the
    drifts are float noise around 0; VAR_EPS keeps k from blowing up there."""
    cfg = MarginConfig("calibrated", k_ema=0.0 if ema is None else ema.beta)
    gamma, stats = compute_margins(drift, cfg, ema)
    d = drift.detach().double()
    out = dict(k=stats["calib_k"], mean=stats["batch_mean"], std=stats["batch_std"],
               below=(d < 0).double().mean().item(),
               weight_mean=torch.sigmoid(gamma.double() - d).mean().item())
    return gamma, out


def anchor_loss(drift: torch.Tensor, ema: MomentEMA | None = None, total: int | None = None):
    """sum_i softplus(gamma_i - d_i) / total (default: the number of drifts), gamma from anchor_margins.
    Returns (loss, gamma, stats)."""
    gamma, stats = anchor_margins(drift, ema)
    loss = F.softplus(gamma.detach() - drift.float()).sum() / (total or drift.numel())
    return loss, gamma.detach(), stats


def simpo_loss(chosen_logps, rejected_logps, beta, cfg: MarginConfig, ema: MomentEMA | None = None):
    """Mean SimPO loss with per-pair detached margins.

    chosen_logps / rejected_logps are length-normalised (mean per-token) log probabilities;
    ema is the running gap moments for a calibrated margin with k_ema > 0 (see compute_margins).
    Returns (loss, scores, gamma, stats) as margin_loss.
    """
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    if chosen_logps.shape != rejected_logps.shape:
        raise ValueError("expected paired chosen/rejected log probabilities")
    return margin_loss(beta * (chosen_logps.float() - rejected_logps.float()), cfg, ema)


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
