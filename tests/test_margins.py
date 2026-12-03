import math
import unittest

import torch
from torch.nn import functional as F

from adaptive_simpo.margins import (K_MIN, VAR_EPS, MarginConfig, MomentEMA, calibration_slope, compute_margins, dpo_loss,
                                    logistic_location, logistic_logit,
                                    simpo_loss, slope_from_moments)

CALIBRATED = MarginConfig(kind="calibrated")


class FixedTests(unittest.TestCase):
    def test_fixed(self):
        g, s = compute_margins(torch.tensor([-2.0, 0.0, 0.0, 6.0]), MarginConfig(kind="fixed", gamma=0.75))
        torch.testing.assert_close(g, torch.full((4,), 0.75))
        self.assertEqual(s["active"], 1.0)
        self.assertAlmostEqual(s["batch_mean"], 1.0)
        self.assertAlmostEqual(s["batch_std"], 3.0)
        self.assertAlmostEqual(s["misranked"], 0.25)
        self.assertNotIn("calib_k", s)


class CalibrationSlopeTests(unittest.TestCase):
    def test_two_mean_over_var(self):
        r = torch.tensor([-2.0, 0.0, 0.0, 6.0])          # mean 1, population variance 9
        self.assertAlmostEqual(calibration_slope(r), 2 / (9 + VAR_EPS))

    def test_normal_gaps_give_k_two_mu_over_var(self):
        torch.manual_seed(0)
        for mu, sd in ((0.5, 2.0), (0.8, 1.6), (1.5, math.sqrt(3.0))):
            r = mu + sd * torch.randn(200000, dtype=torch.float64)
            self.assertAlmostEqual(calibration_slope(r), 2 * mu / sd ** 2, delta=0.01, msg=(mu, sd))

    def test_normal_gaps_balance_the_weights(self):
        # For normal gaps sigmoid(k r) with k = 2 mu / sigma^2 is the exact calibration curve, so the
        # weighted mean gap is zero and half of the weight falls on misranked pairs.
        torch.manual_seed(1)
        r = 0.5 + 2.3 * torch.randn(400000, dtype=torch.float64)
        g, s = compute_margins(r, CALIBRATED)
        w = torch.sigmoid(g.double() - r)
        self.assertLess(abs((w * r).sum().item()) / w.sum().item(), 0.01)
        self.assertAlmostEqual((w * (r < 0)).sum().item() / w.sum().item(), 0.5, delta=0.01)

    def test_calibrated_gaps_need_no_margin(self):
        torch.manual_seed(2)
        r = 1.5 + math.sqrt(3.0) * torch.randn(200000, dtype=torch.float64)   # mu = sigma^2 / 2
        g, s = compute_margins(r, CALIBRATED)
        self.assertAlmostEqual(s["calib_k"], 1.0, delta=0.02)
        self.assertLess(g.abs().mean().item(), 0.05)

    def test_bounds(self):
        self.assertEqual(calibration_slope(torch.tensor([-1.0, -2.0, 0.5])), K_MIN)    # mean <= 0
        self.assertEqual(calibration_slope(torch.zeros(4)), K_MIN)
        self.assertAlmostEqual(calibration_slope(torch.full((4,), 2.0)), 4 / VAR_EPS)  # zero variance: finite
        self.assertEqual(calibration_slope(torch.tensor([0.01, -3.0, 3.02])), K_MIN)    # tiny slope -> lower bound
        r = torch.tensor([10.0, 10.1, 9.9])                                            # no upper bound
        self.assertAlmostEqual(calibration_slope(r),
                               2 * r.double().mean().item() / (r.double().var(correction=0).item() + VAR_EPS))

    def test_uses_the_current_batch_only(self):
        compute_margins(torch.tensor([-9.0, 9.0, 8.0, -7.0]), CALIBRATED)
        b = torch.tensor([-1.0, 2.0, 0.5, 3.0])
        _, s = compute_margins(b, CALIBRATED)
        self.assertAlmostEqual(s["calib_k"], calibration_slope(b), places=12)


class CalibratedMarginTests(unittest.TestCase):
    def test_margin_is_linear_and_tempers_the_weights(self):
        r = torch.tensor([-3.0, -1.0, 0.5, 1.0, 2.0, 4.0])
        g, s = compute_margins(r, CALIBRATED)
        k = s["calib_k"]
        self.assertAlmostEqual(k, calibration_slope(r))
        torch.testing.assert_close(g, (1 - k) * r)
        torch.testing.assert_close(torch.sigmoid(g - r), torch.sigmoid(-k * r))

    def test_finite_on_hard_batches(self):
        for r in (torch.tensor([-3.0]), torch.zeros(8), torch.full((8,), -2.0), torch.randn(64) * 30):
            g, s = compute_margins(r, CALIBRATED)
            self.assertTrue(torch.isfinite(g).all())
            self.assertTrue(K_MIN <= s["calib_k"] < float("inf"))

    def test_forward_loss_is_calibrated_likelihood(self):
        # With gamma = (1 - k) r the forward loss is -log sigmoid(k r).
        chosen = torch.tensor([-1.0, 0.0, 0.5, 3.0])
        loss, scores, _, s = simpo_loss(chosen, torch.zeros(4), 2.0, CALIBRATED)
        torch.testing.assert_close(loss, F.softplus(-s["calib_k"] * scores).mean())

    def test_loss_gradient(self):
        chosen = torch.tensor([-1.0, 0.0, 0.5, 3.0], requires_grad=True)
        loss, scores, gamma, s = simpo_loss(chosen, torch.zeros(4), 2.0, CALIBRATED)
        loss.backward()
        w = torch.sigmoid(-s["calib_k"] * scores)
        torch.testing.assert_close(chosen.grad, -2 * w / 4)


class LogisticFamilyTests(unittest.TestCase):
    CFG = MarginConfig(kind="calibrated", family="logistic")

    def test_logit_shape(self):
        mu, s = 1.5, 2.0
        r = torch.linspace(-30, 30, 2001, dtype=torch.float64)
        g = logistic_logit(r, mu, s)
        torch.testing.assert_close(g, -logistic_logit(-r, mu, s))           # odd
        slope = (logistic_logit(torch.tensor([1e-4], dtype=torch.float64), mu, s) / 1e-4).item()
        self.assertAlmostEqual(slope, 2 / s * math.tanh(mu / (2 * s)), places=5)
        self.assertAlmostEqual(g[-1].item(), 2 * mu / s, places=4)          # ceiling c = 2 mu / s
        self.assertTrue((g.diff() >= 0).all())                              # monotone
        # it is log f(r)/f(-r) of the logistic location density
        logf = lambda x: -(x - mu) / s - 2 * F.softplus(-(x - mu) / s)
        torch.testing.assert_close(g, logf(r) - logf(-r))

    def test_moments(self):
        mu, s = logistic_location(2.0, 2.0 ** 2 + 9.0)
        self.assertEqual(mu, 2.0)
        self.assertAlmostEqual(s, math.sqrt(3 * (9 + VAR_EPS)) / math.pi)
        self.assertAlmostEqual(logistic_location(1.0, 1.0)[1], math.sqrt(3 * VAR_EPS) / math.pi)  # zero variance

    def test_margin_weight_and_loss(self):
        r = torch.tensor([3.0, -1.0, 0.5, 8.0, 2.0, -4.0], dtype=torch.float64)
        gamma, stats = compute_margins(r, self.CFG)
        var, mean = torch.var_mean(r, correction=0)
        mu, s = mean.item(), math.sqrt(3 * (var.item() + VAR_EPS)) / math.pi
        g = logistic_logit(r, mu, s)
        torch.testing.assert_close(gamma, r - g)
        torch.testing.assert_close(torch.sigmoid(gamma - r), torch.sigmoid(-g))   # weight sigma(-g)
        torch.testing.assert_close(F.softplus(gamma - r), -F.logsigmoid(g))       # forward loss
        self.assertAlmostEqual(stats["calib_c"], 2 * mu / s)
        self.assertAlmostEqual(stats["calib_k"], 2 / s * math.tanh(mu / (2 * s)))
        # near 0 the logistic slope is pi^2/6 times the normal one when mu / s is small
        r2 = torch.randn(4000, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 3 + 0.2
        _, st2 = compute_margins(r2, self.CFG)
        self.assertAlmostEqual(st2["calib_k"] / calibration_slope(r2), math.pi ** 2 / 6, delta=0.02)

    def test_fallback(self):
        r = torch.tensor([-1.0, 0.5, -2.0])                                     # mean <= 0
        gamma, stats = compute_margins(r, self.CFG)
        torch.testing.assert_close(gamma, (1 - K_MIN) * r)
        self.assertEqual(stats["calib_k"], K_MIN)
        self.assertIsNone(stats["calib_c"])
        # zero variance no longer falls back: the variance is VAR_EPS
        _, stats = compute_margins(torch.tensor([2.0, 2.0]), self.CFG)
        self.assertAlmostEqual(stats["calib_c"], 2 * 2.0 / (math.sqrt(3 * VAR_EPS) / math.pi), places=3)

    def test_scale_free(self):
        r = torch.tensor([3.0, -1.0, 0.5, 8.0, 2.0, -4.0], dtype=torch.float64)
        g1 = r - compute_margins(r, self.CFG)[0]
        g5 = 5 * r - compute_margins(5 * r, self.CFG)[0]
        # exact without VAR_EPS; with it the variance is off by VAR_EPS / var (here 1e-4 relative)
        torch.testing.assert_close(g1, g5, rtol=1e-3, atol=1e-3)

    def test_with_ema(self):
        cfg = MarginConfig(kind="calibrated", family="logistic", k_ema=0.9)
        ema = MomentEMA(0.9)
        for value in (2.0, -1.0, 3.0, 1.0, 4.0):
            gamma, stats = compute_margins(torch.tensor([value]), cfg, ema)
        m1, m2 = ema.moments()
        mu, s = logistic_location(m1, m2)
        torch.testing.assert_close(gamma, torch.tensor([4.0]) - logistic_logit(torch.tensor([4.0], dtype=torch.float64), mu, s).float())
        self.assertAlmostEqual(stats["calib_c"], 2 * mu / s)


class MomentEMATests(unittest.TestCase):
    def test_one_batch_equals_the_batch_slope(self):
        r = torch.tensor([2.0, -1.0, 3.0, 0.5])
        for beta in (0.0, 0.5, 0.99):  # bias correction makes the first estimate the batch itself
            ema = MomentEMA(beta)
            ema.update(r)
            self.assertAlmostEqual(ema.slope(), calibration_slope(r), places=12)

    def test_beta_zero_is_the_per_batch_rule(self):
        torch.manual_seed(0)
        ema = MomentEMA(0.0)
        for _ in range(5):
            r = torch.randn(16) * 2 + 0.5
            ema.update(r)
            self.assertAlmostEqual(ema.slope(), calibration_slope(r), places=12)

    def test_bias_corrected_average(self):
        a, b = torch.tensor([1.0, 3.0]), torch.tensor([0.0, 4.0])
        ema = MomentEMA(0.5)
        ema.update(a)
        ema.update(b)
        # weights (1 - beta) beta and (1 - beta), normalised by 1 - beta^2: 1/3 and 2/3
        m1, m2 = ema.moments()
        self.assertAlmostEqual(m1, (2.0 + 2 * 2.0) / 3)
        self.assertAlmostEqual(m2, (5.0 + 2 * 8.0) / 3)
        self.assertAlmostEqual(ema.slope(), slope_from_moments(m1, m2))
        self.assertAlmostEqual(ema.slope(), 2 * 2.0 / (7.0 - 4.0 + VAR_EPS))

    def test_single_pair_batches(self):
        # one pair per micro-batch: the batch variance is 0, but the moving average is not
        cfg = MarginConfig(kind="calibrated", k_ema=0.9)
        ema = MomentEMA(0.9)
        ks = []
        for value in (2.0, -1.0, 3.0, 1.0):
            gamma, stats = compute_margins(torch.tensor([value]), cfg, ema)
            ks.append(stats["calib_k"])
            self.assertAlmostEqual(gamma.item(), (1 - stats["calib_k"]) * value, places=5)
            self.assertIn("ema_std", stats)
        self.assertAlmostEqual(ks[0], 2 * 2.0 / VAR_EPS)  # one pair: variance 0, k = 2 mean / VAR_EPS
        self.assertGreater(ks[-1], K_MIN)
        self.assertAlmostEqual(calibration_slope(torch.tensor([3.0])), 6 / VAR_EPS)

    def test_state_round_trip(self):
        ema = MomentEMA(0.8)
        for r in (torch.tensor([1.0, 2.0]), torch.tensor([-1.0, 4.0])):
            ema.update(r)
        other = MomentEMA(0.8)
        other.load_state_dict(ema.state_dict())
        self.assertEqual(other.moments(), ema.moments())
        with self.assertRaises(ValueError):
            MomentEMA(0.9).load_state_dict(ema.state_dict())
        with self.assertRaises(RuntimeError):
            MomentEMA(0.8).slope()

    def test_ema_must_match_the_config(self):
        r = torch.tensor([1.0, 2.0])
        with self.assertRaises(ValueError):
            compute_margins(r, MarginConfig(kind="calibrated", k_ema=0.9))
        with self.assertRaises(ValueError):
            compute_margins(r, CALIBRATED, MomentEMA(0.9))
        with self.assertRaises(ValueError):
            compute_margins(r, MarginConfig(kind="calibrated", k_ema=0.9), MomentEMA(0.5))


class NoLowerBoundTests(unittest.TestCase):
    def test_k_follows_the_moments_below_zero(self):
        from adaptive_simpo.margins import margin_loss
        r = torch.tensor([-1.0, -3.0, 0.5, -0.5])
        var, mean = torch.var_mean(r.double(), correction=0)
        k = 2 * mean.item() / (var.item() + VAR_EPS)
        self.assertLess(k, 0)
        cfg = MarginConfig(kind="calibrated", k_min=None)
        gamma, stats = compute_margins(r, cfg)
        self.assertAlmostEqual(stats["calib_k"], k, places=6)
        torch.testing.assert_close(gamma, ((1 - k) * r.double()).float())
        # k < 0: the weight sigmoid(-k r) now grows with r (confident pairs pushed hardest)
        w_stats = margin_loss(r, cfg)[-1]
        self.assertLess(w_stats["weight_share_misranked"], 0.5)
        # with the bound the same batch sits at K_MIN; a positive-mean batch is unchanged
        self.assertEqual(compute_margins(r, CALIBRATED)[1]["calib_k"], K_MIN)
        pos = torch.tensor([1.0, 3.0, -0.5, 2.0])
        self.assertAlmostEqual(compute_margins(pos, cfg)[1]["calib_k"], compute_margins(pos, CALIBRATED)[1]["calib_k"])
        # an explicit bound still works, and EMA moments follow the same rule
        self.assertEqual(compute_margins(r, MarginConfig(kind="calibrated", k_min=-0.05))[1]["calib_k"], max(k, -0.05))
        ema_cfg = MarginConfig(kind="calibrated", k_ema=0.5, k_min=None)
        self.assertAlmostEqual(compute_margins(r, ema_cfg, MomentEMA(0.5))[1]["calib_k"], k, places=6)

    def test_config(self):
        self.assertEqual(MarginConfig(kind="calibrated", k_min=None).name, "calibrated-nokmin")
        self.assertEqual(MarginConfig(kind="calibrated", k_min=0.05).name, "calibrated-kmin0.05")
        for kw in (dict(kind="fixed", k_min=None), dict(kind="calibrated", family="logistic", k_min=None),
                   dict(kind="calibrated", k_min=float("-inf"))):
            with self.assertRaises(ValueError):
                MarginConfig(**kw)


class MedianAndHetTests(unittest.TestCase):
    def test_median_margin(self):
        from adaptive_simpo.margins import margin_loss
        r = torch.tensor([-3.0, 0.5, 1.0, 2.0, 40.0])
        cfg = MarginConfig(kind="median")
        self.assertEqual(cfg.name, "median")
        gamma, stats = compute_margins(r, cfg)
        self.assertTrue(torch.equal(gamma, torch.full_like(r, 1.0)))
        self.assertAlmostEqual(stats["median"], 1.0)
        # even count: the average of the two middle gaps; the loss only sees r - median
        g, _ = compute_margins(torch.tensor([0.0, 1.0, 3.0, 10.0]), cfg)
        self.assertTrue(torch.allclose(g, torch.full((4,), 2.0)))
        l1 = margin_loss(r, cfg)[0]
        l2 = margin_loss(r + 7.0, cfg)[0]
        self.assertAlmostEqual(l1.item(), l2.item(), places=5)

    def test_het_slopes(self):
        r = torch.tensor([1.0, -1.0, 2.0, 0.5])
        u = torch.tensor([0.02, 0.02, 1.0, 0.1])
        lam = 0.3
        cfg = MarginConfig(kind="calibrated", k_het=lam)
        self.assertEqual(cfg.name, "calibrated-het0.3")
        gamma, stats = compute_margins(r, cfg, u=u)
        k = calibration_slope(r)
        k_pair = k / (1 + lam * (u / u.mean() - 1))
        self.assertTrue(torch.allclose(gamma, (1 - k_pair) * r, atol=1e-6))
        self.assertAlmostEqual(stats["calib_k"], k)
        self.assertAlmostEqual(stats["calib_k_pair_max"], k_pair.max().item(), places=5)
        self.assertLess(k_pair[2].item(), k)  # the pair with the shortest answers gets the smallest slope
        # equal noise scales reduce to the batch slope; the denominator is floored at 0.05
        g_eq, _ = compute_margins(r, cfg, u=torch.full((4,), 0.3))
        self.assertTrue(torch.allclose(g_eq, compute_margins(r, CALIBRATED)[0], atol=1e-6))
        big = MarginConfig(kind="calibrated", k_het=10.0)
        _, s = compute_margins(r, big, u=u)
        self.assertLessEqual(s["calib_k_pair_max"], k / 0.05 + 1e-9)
        with self.assertRaises(ValueError):
            compute_margins(r, cfg)  # u missing
        with self.assertRaises(ValueError):
            compute_margins(r, CALIBRATED, u=u)  # u given without k_het
        for bad in (dict(kind="fixed", k_het=0.3), dict(kind="calibrated", family="logistic", k_het=0.3),
                    dict(kind="calibrated", k_het=-1.0)):
            with self.assertRaises(ValueError):
                MarginConfig(**bad)


class DifferentiableStatsTests(unittest.TestCase):
    def grads(self, cfg, r):
        from adaptive_simpo.margins import margin_loss
        r = r.clone().requires_grad_(True)
        loss, _, gamma, stats = margin_loss(r, cfg)
        g, = torch.autograd.grad(loss, r)
        return loss, g, gamma, stats

    def test_k_grad_is_scale_invariant(self):
        torch.manual_seed(0)
        r = torch.randn(64, dtype=torch.float64) * 3 + 1  # variance >> VAR_EPS
        cfg = MarginConfig(kind="calibrated", k_grad=True)
        self.assertEqual(cfg.name, "calibrated-kgrad")
        loss, g, gamma, stats = self.grads(cfg, r)
        k = calibration_slope(r)
        self.assertAlmostEqual(stats["calib_k"], k, places=6)
        self.assertAlmostEqual(stats["calib_nll"], F.softplus(-k * r).mean().item(), places=5)
        self.assertAlmostEqual(loss.item(), stats["calib_nll"] / k, places=4)  # weights on the detached scale
        self.assertAlmostEqual(stats["calib_nll"], F.softplus(gamma.double() - r).mean().item(), places=5)
        # Euler: no gradient along r -> a r
        self.assertLess(abs((g * r).sum().item()), 1e-4 * (g.abs() * r.abs()).sum().item())
        self.assertAlmostEqual(stats["scale_push"], -(g * r).sum().item(), places=4)  # w = -B dL/dr
        # the detached rule pushes the scale up (sum w r > 0 for these gaps)
        from adaptive_simpo.margins import margin_loss
        rd = r.clone().requires_grad_(True)
        gd, = torch.autograd.grad(margin_loss(rd, CALIBRATED)[0], rd)
        self.assertGreater(-(gd * r).sum().item(), 0)
        # at the lower bound k is a constant: the same gradient as the detached rule
        neg = r - 5
        _, g_neg, _, s_neg = self.grads(cfg, neg)
        nd = neg.clone().requires_grad_(True)
        g_det, = torch.autograd.grad(margin_loss(nd, CALIBRATED)[0], nd)
        self.assertEqual(s_neg["calib_k"], K_MIN)
        self.assertTrue(torch.allclose(g_neg, g_det, rtol=1e-4, atol=1e-7))

    def test_k_grad_median_center(self):
        torch.manual_seed(2)
        r = torch.randn(64, dtype=torch.float64) * 3 + 1
        cfg = MarginConfig(kind="calibrated", k_grad=True, k_center="median")
        self.assertEqual(cfg.name, "calibrated-kgrad-median")
        loss, g, gamma, stats = self.grads(cfg, r)
        k, m = calibration_slope(r), torch.quantile(r, 0.5).item()
        self.assertAlmostEqual(stats["calib_k"], k, places=6)
        self.assertAlmostEqual(stats["median"], m, places=6)
        self.assertAlmostEqual(stats["calib_nll"], F.softplus(-k * (r - m)).mean().item(), places=5)
        self.assertAlmostEqual(loss.item(), stats["calib_nll"] / k, places=4)
        # the loss is unchanged by a common scaling (k(a r) = k(r) / a, m(a r) = a m(r)), up to VAR_EPS
        from adaptive_simpo.margins import margin_loss
        self.assertAlmostEqual(margin_loss(3 * r, cfg)[3]["calib_nll"], stats["calib_nll"], places=4)
        # m detached: sum_j r_j dL/dr_j = -m dL/dm = -m mean(sigmoid(-logit)) (small, not zero)
        logit = k * (r - m)
        expected = m * torch.sigmoid(-logit).mean().item()  # scale_push = -sum_j r_j dL/dr_j
        self.assertAlmostEqual(-(g * r).sum().item(), expected, delta=1e-3 * (g.abs() * r.abs()).sum().item())
        # at the lower bound: k is the constant k_min, logit k_min (r - m)
        _, _, _, s_neg = self.grads(cfg, r - 5)
        self.assertEqual(s_neg["calib_k"], K_MIN)

    def test_detached_median_center(self):
        """k_center=median without k_grad: gamma = r - k (r - m), weight sigmoid(-k (r - m)), k detached."""
        from adaptive_simpo.margins import margin_loss
        torch.manual_seed(3)
        r = torch.randn(64, dtype=torch.float64) * 3 + 1
        cfg = MarginConfig(kind="calibrated", k_center="median")
        self.assertEqual(cfg.name, "calibrated-median")
        self.assertFalse(cfg.differentiable)
        gamma, stats = compute_margins(r, cfg)
        k, m = calibration_slope(r), torch.quantile(r, 0.5).item()
        self.assertAlmostEqual(stats["calib_k"], k, places=10)
        self.assertAlmostEqual(stats["median"], m, places=10)
        self.assertTrue(torch.allclose(gamma.double(), (1 - k) * r + k * m, atol=1e-10))
        rr = r.clone().float().requires_grad_(True)
        loss, _, _, st = margin_loss(rr, cfg)
        self.assertAlmostEqual(loss.item(), F.softplus(-k * (r - m)).mean().item(), places=5)
        g, = torch.autograd.grad(loss, rr)
        self.assertTrue(torch.allclose(-g.double() * r.numel(), torch.sigmoid(-k * (r - m)), atol=1e-5))
        self.assertAlmostEqual(st["weight_mean"], torch.sigmoid(-k * (r - m)).mean().item(), places=5)
        # at the lower bound: logit k_min (r - m); with the EMA: k from the EMA, m from this batch
        _, s_neg = compute_margins(r - 5, cfg)
        self.assertEqual(s_neg["calib_k"], K_MIN)
        cfg_ema = MarginConfig(kind="calibrated", k_center="median", k_ema=0.5)
        self.assertEqual(cfg_ema.name, "calibrated-ema0.5-median")
        g2, s2 = compute_margins(r, cfg_ema, MomentEMA(0.5))
        self.assertTrue(torch.allclose(g2.double(), r - s2["calib_k"] * (r - m), atol=1e-10))

    def test_zscore_is_shift_and_scale_invariant(self):
        torch.manual_seed(1)
        r = torch.randn(64, dtype=torch.float64) * 2 + 0.5
        cfg = MarginConfig(kind="zscore")
        self.assertEqual(cfg.name, "zscore")
        loss, g, gamma, stats = self.grads(cfg, r)
        z = (r - r.mean()) / (r.var(unbiased=False) + VAR_EPS).sqrt()
        self.assertAlmostEqual(stats["calib_nll"], F.softplus(-z).mean().item(), places=5)
        self.assertLess(abs(g.sum().item()), 1e-6)
        # exact up to VAR_EPS / var (~2.5e-4 here) and float32 rounding
        self.assertLess(abs((g * r).sum().item()), 1e-2 * (g.abs() * r.abs()).sum().item())
        g_cmp, _ = compute_margins(r, cfg)
        self.assertTrue(torch.allclose(g_cmp.double(), gamma.double(), atol=1e-5))

    def test_config(self):
        for bad in (dict(kind="fixed", k_grad=True), dict(kind="calibrated", k_grad=True, k_ema=0.9),
                    dict(kind="calibrated", k_grad=True, k_het=0.3),
                    dict(kind="median", k_center="median"),
                    dict(kind="calibrated", family="logistic", k_center="median"),
                    dict(kind="calibrated", k_grad=True, k_center="mean")):
            with self.assertRaises(ValueError):
                MarginConfig(**bad)
        self.assertTrue(MarginConfig(kind="zscore").differentiable)
        self.assertFalse(CALIBRATED.differentiable)


class ConfigTests(unittest.TestCase):
    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            compute_margins(torch.tensor([float("nan")]), MarginConfig())
        for kw in (dict(kind="percentile"), dict(gamma=-1.0), dict(gamma=float("inf")),
                   dict(kind="calibrated", k_ema=1.0), dict(kind="calibrated", k_ema=-0.1),
                   dict(kind="fixed", k_ema=0.9), dict(kind="fixed", family="logistic"),
                   dict(kind="calibrated", family="t")):
            with self.assertRaises(ValueError):
                MarginConfig(**kw)
        with self.assertRaises(ValueError):
            simpo_loss(torch.zeros(2), torch.zeros(2), 0.0, MarginConfig())

    def test_names(self):
        self.assertEqual(MarginConfig(kind="fixed", gamma=0.75).name, "fixed-g0.75")
        self.assertEqual(MarginConfig(kind="fixed", gamma=2).name, "fixed-g2")
        self.assertEqual(CALIBRATED.name, "calibrated")
        self.assertEqual(MarginConfig(kind="calibrated", k_ema=0.9).name, "calibrated-ema0.9")
        self.assertEqual(MarginConfig(kind="calibrated", family="logistic").name, "calibrated-logistic")
        self.assertEqual(MarginConfig(kind="calibrated", family="logistic", k_ema=0.9).name,
                         "calibrated-logistic-ema0.9")


class LossTests(unittest.TestCase):
    def test_loss_and_stopgrad_gradient(self):
        chosen = torch.tensor([-1.0, 0.0, 0.0, 3.0], requires_grad=True)
        loss, scores, gamma, s = simpo_loss(chosen, torch.zeros(4), 2.0, MarginConfig(kind="fixed", gamma=1.0))
        torch.testing.assert_close(loss, F.softplus(gamma - scores).mean())
        loss.backward()
        # dL/dchosen_i = beta * (-sigmoid(gamma_i - r_i)) / B; gamma contributes no gradient.
        w = torch.sigmoid(gamma - scores)
        torch.testing.assert_close(chosen.grad, -2 * w / 4)
        self.assertAlmostEqual(s["weight_mean"], w.mean().item(), places=6)
        self.assertAlmostEqual(s["weight_share_misranked"], (w[0] / w.sum()).item(), places=6)

    def test_zero_margin_still_trains(self):
        chosen = torch.tensor([5.0, 6.0], requires_grad=True)
        loss, _, gamma, _ = simpo_loss(chosen, torch.zeros(2), 1.0, MarginConfig(kind="fixed", gamma=0.0))
        loss.backward()
        self.assertEqual(gamma.tolist(), [0.0, 0.0])
        self.assertTrue((chosen.grad < 0).all())


class DPOTests(unittest.TestCase):
    def test_loss_and_gradient(self):
        pc = torch.tensor([-10.0, -20.0, -5.0], requires_grad=True)
        pr = torch.tensor([-12.0, -15.0, -5.0], requires_grad=True)
        rc, rr = torch.tensor([-11.0, -19.0, -6.0]), torch.tensor([-11.0, -16.0, -4.0])
        loss, scores, gamma, s = dpo_loss(pc, pr, rc, rr, 0.1)
        r = 0.1 * ((pc - rc) - (pr - rr)).detach()
        torch.testing.assert_close(scores, r)
        torch.testing.assert_close(loss, F.softplus(-r).mean())
        self.assertEqual(gamma.tolist(), [0.0, 0.0, 0.0])
        loss.backward()
        w = torch.sigmoid(-r)
        torch.testing.assert_close(pc.grad, -0.1 * w / 3)
        torch.testing.assert_close(pr.grad, 0.1 * w / 3)
        self.assertAlmostEqual(s["weight_share_misranked"], (w * (r < 0)).sum().item() / w.sum().item(), places=6)

    def test_policy_equal_to_reference_gives_log2(self):
        x = torch.tensor([-3.0, -7.0])
        loss, _, _, _ = dpo_loss(x, x + 1, x, x + 1, 0.5)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            dpo_loss(torch.zeros(2), torch.zeros(2), torch.zeros(3), torch.zeros(2), 0.1)
        with self.assertRaises(ValueError):
            dpo_loss(torch.zeros(2), torch.zeros(2), torch.zeros(2), torch.zeros(2), 0.0)


if __name__ == "__main__":
    unittest.main()
