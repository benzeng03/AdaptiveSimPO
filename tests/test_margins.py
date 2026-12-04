import math
import unittest

import torch
from torch.nn import functional as F

from adaptive_simpo.margins import MarginConfig, dpo_loss, margin_loss, pair_losses, simpo_loss

Z0 = MarginConfig(kind="zeroparam")


class ConfigTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(MarginConfig(kind="fixed", gamma=0.75).name, "fixed-g0.75")
        self.assertEqual(MarginConfig(kind="fixed", gamma=2).name, "fixed-g2")
        self.assertEqual(Z0.name, "zeroparam-sd-inner")

    def test_rejects_bad_input(self):
        for kw in (dict(kind="calibrated"), dict(gamma=-1.0), dict(gamma=float("inf"))):
            with self.assertRaises(ValueError, msg=kw):
                MarginConfig(**kw)
        with self.assertRaises(ValueError):
            margin_loss(torch.tensor([float("nan")]), MarginConfig())
        with self.assertRaises(ValueError):
            margin_loss(torch.tensor([]), MarginConfig())
        with self.assertRaises(ValueError):
            simpo_loss(torch.zeros(2), torch.zeros(2), 0.0, MarginConfig())
        with self.assertRaises(ValueError):  # Z0 needs sigma0, fixed must not get one
            margin_loss(torch.tensor([1.0, 2.0]), Z0)
        with self.assertRaises(ValueError):
            margin_loss(torch.tensor([1.0, 2.0]), MarginConfig(), sigma0=1.0)
        for bad in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                margin_loss(torch.tensor([1.0, 2.0]), Z0, sigma0=bad)


class FixedTests(unittest.TestCase):
    def test_loss_and_gradient(self):
        chosen = torch.tensor([-1.0, 0.0, 0.0, 3.0], requires_grad=True)
        loss, scores, gamma, s = simpo_loss(chosen, torch.zeros(4), 2.0, MarginConfig(kind="fixed", gamma=1.0))
        torch.testing.assert_close(loss, F.softplus(gamma - scores).mean())
        loss.backward()
        # dL/dchosen_i = beta * (-sigmoid(gamma - r_i)) / B
        w = torch.sigmoid(gamma - scores)
        torch.testing.assert_close(chosen.grad, -2 * w / 4)
        self.assertEqual(gamma.tolist(), [1.0] * 4)
        self.assertAlmostEqual(s["weight_mean"], w.mean().item(), places=6)
        self.assertAlmostEqual(s["weight_share_misranked"], (w[0] / w.sum()).item(), places=6)
        self.assertAlmostEqual(s["misranked"], 0.25)
        self.assertEqual((s["gamma_mean"], s["active"]), (1.0, 1.0))

    def test_zero_margin_still_trains(self):
        chosen = torch.tensor([5.0, 6.0], requires_grad=True)
        loss, _, gamma, s = simpo_loss(chosen, torch.zeros(2), 1.0, MarginConfig(kind="fixed", gamma=0.0))
        loss.backward()
        self.assertEqual(gamma.tolist(), [0.0, 0.0])
        self.assertEqual(s["active"], 0.0)
        self.assertTrue((chosen.grad < 0).all())


class Z0Tests(unittest.TestCase):
    def test_loss_and_gradient(self):
        r = torch.tensor([-3.0, -0.2, 0.1, 0.5, 2.0, 8.0], requires_grad=True)
        loss, _, gamma, stats = margin_loss(r, Z0, sigma0=0.5)
        rd = r.detach()
        self.assertAlmostEqual(loss.item(), 0.5 * F.softplus(1 - rd / 0.5).mean().item(), places=5)
        g, = torch.autograd.grad(loss, r)
        torch.testing.assert_close(g, -torch.sigmoid(1 - rd / 0.5) / 6)  # weight sigmoid(1 - r / sigma0)
        torch.testing.assert_close(gamma, torch.full_like(rd, 0.5))  # the margin in reward units is sigma0
        self.assertAlmostEqual(stats["weight_mean"], torch.sigmoid(1 - rd / 0.5).mean().item(), places=5)
        self.assertAlmostEqual(stats["zp_nll"], F.softplus(1 - rd / 0.5).mean().item(), places=5)
        self.assertEqual(stats["zp_sigma0"], 0.5)

    def test_scale_invariance(self):
        # r / sigma0 is unchanged when the gaps and sigma0 are scaled together (any beta): same weights,
        # the loss and gradient scale with the factor
        r = torch.tensor([-1.0, 0.2, 0.7, 3.0])
        a = margin_loss(r, Z0, sigma0=0.4)
        b = margin_loss(5 * r, Z0, sigma0=2.0)
        self.assertAlmostEqual(b[3]["weight_mean"], a[3]["weight_mean"], places=6)
        self.assertAlmostEqual(b[3]["zp_nll"], a[3]["zp_nll"], places=6)
        self.assertAlmostEqual(b[0].item(), 5 * a[0].item(), places=5)

    def test_is_fixed_simpo_in_sigma0_units(self):
        # sigma0 softplus(1 - r / sigma0) = sigma0 * (SimPO with beta' = 1/sigma0, gamma' = 1 on r)
        r = torch.tensor([-2.0, 0.0, 0.3, 1.5])
        torch.testing.assert_close(pair_losses(r, Z0, 0.3), 0.3 * pair_losses(r / 0.3, MarginConfig(gamma=1.0)))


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
