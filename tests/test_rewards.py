import unittest

import torch

from adaptive_simpo.margins import MarginConfig, margin_loss, simpo_loss
from adaptive_simpo.rewards import reward_gap

CS, RS = torch.tensor([-20.0, -6.0]), torch.tensor([-12.0, -9.0])   # summed log-probabilities
CL, RL = torch.tensor([10, 3]), torch.tensor([4, 6])                 # answer lengths


class RewardGapTests(unittest.TestCase):
    def test_formula(self):
        b = 0.5
        torch.testing.assert_close(reward_gap(b, CS, RS, CL, RL), b * (CS / CL - RS / RL))
        with self.assertRaises(ValueError):
            reward_gap(0.0, CS, RS, CL, RL)

    def test_gradients(self):
        cs, rs = CS.clone().requires_grad_(), RS.clone().requires_grad_()
        reward_gap(2.0, cs, rs, CL, RL).sum().backward()
        torch.testing.assert_close(cs.grad, 2.0 / CL.float())
        torch.testing.assert_close(rs.grad, -2.0 / RL.float())

    def test_margin_loss_matches_simpo_loss(self):
        for cfg, sigma0 in ((MarginConfig(kind="fixed", gamma=1.0), None), (MarginConfig(kind="zeroparam"), 0.3)):
            a = simpo_loss(CS / CL, RS / RL, 2.0, cfg, sigma0)
            b = margin_loss(reward_gap(2.0, CS, RS, CL, RL), cfg, sigma0)
            self.assertAlmostEqual(a[0].item(), b[0].item(), places=6)
            self.assertEqual(a[3], b[3])


if __name__ == "__main__":
    unittest.main()
