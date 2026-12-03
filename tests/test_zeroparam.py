"""--margin zeroparam (Zero-Param Batch-SimPO): frozen gap scale sigma0, inner loss softplus(1 - r / sigma0),
outer weights max(0, 1 - alpha z)."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from adaptive_simpo.margins import VAR_EPS, MarginConfig, ZeroParamScale, compute_margins, margin_loss, zeroparam_weights
from tests.test_sft_adapt import ROWS, TOKENIZER, tiny

Z = dict(kind="zeroparam")


class ConfigTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(MarginConfig(**Z).name, "zeroparam")
        self.assertEqual(MarginConfig(**Z, zp_weight="none").name, "zeroparam-inner")
        self.assertEqual(MarginConfig(**Z, zp_sigma="mad", zp_weight="none").name, "zeroparam-mad-inner")
        self.assertEqual(MarginConfig(**Z, zp_sigma="mad", zp_weight="rank").name, "zeroparam-mad-rank")
        self.assertEqual(MarginConfig(**Z, zp_sign=-1).name, "zeroparam-minus")
        self.assertEqual(MarginConfig(**Z, zp_weight="phi0").name, "zeroparam-phi0")
        self.assertEqual(MarginConfig(**Z, zp_weight="phimu").name, "zeroparam-phimu")
        self.assertEqual(MarginConfig(**Z, zp_sigma="sd", zp_weight="none", zp_margin=0.95).name,
                         "zeroparam-sd-inner-q0.95")
        self.assertEqual(MarginConfig(**Z, zp_sigma="sd", zp_weight="none", zp_margin=0.9, zp_margin_empirical=True).name,
                         "zeroparam-sd-inner-eq0.9")
        self.assertTrue(MarginConfig(**Z, zp_weight="phi0").needs_lengths)
        self.assertFalse(MarginConfig(**Z, zp_weight="none").needs_lengths)

    def test_invalid(self):
        for bad in (dict(kind="fixed", zp_weight="none"), dict(kind="calibrated", zp_sigma="mad"),
                    dict(Z, zp_weight="x"), dict(Z, zp_sign=0), dict(Z, k_ema=0.9),
                    dict(Z, zp_sigma="sd", zp_margin=1.0),
                    dict(kind="fixed", zp_margin=0.5), dict(Z, zp_margin=0.9, zp_margin_empirical=True),
                    dict(Z, zp_sigma="sd", zp_margin_empirical=True)):
            with self.assertRaises(ValueError, msg=bad):
                MarginConfig(**bad)
        with self.assertRaises(ValueError):
            compute_margins(torch.tensor([1.0, 2.0]), MarginConfig(**Z))
        with self.assertRaises(ValueError):  # zeroparam needs the scale, other rules must not get one
            margin_loss(torch.tensor([1.0, 2.0]), MarginConfig(**Z))
        with self.assertRaises(ValueError):
            margin_loss(torch.tensor([1.0, 2.0]), MarginConfig(kind="fixed"), zp=ZeroParamScale(sigma=1.0))


class ScaleTests(unittest.TestCase):
    def test_cumulative_mean_then_frozen(self):
        zp = ZeroParamScale(warmup=3)
        self.assertEqual(zp.update(1.0), 1.0)
        self.assertAlmostEqual(zp.update(2.0), 1.5)
        self.assertFalse(zp.frozen)
        self.assertAlmostEqual(zp.update(6.0), 3.0)
        self.assertTrue(zp.frozen)
        self.assertAlmostEqual(zp.update(100.0), 3.0)
        other = ZeroParamScale(warmup=3)
        other.load_state_dict(json.loads(json.dumps(zp.state_dict())))
        self.assertAlmostEqual(other.update(50.0), 3.0)
        with self.assertRaises(ValueError):
            ZeroParamScale(warmup=2).load_state_dict(zp.state_dict())

    def test_fixed(self):
        zp = ZeroParamScale(sigma=0.4)
        self.assertTrue(zp.frozen)
        self.assertEqual(zp.update(9.0), 0.4)
        for bad in (dict(), dict(warmup=2, sigma=1.0), dict(sigma=0.0)):
            with self.assertRaises(ValueError, msg=bad):
                ZeroParamScale(**bad)


class LossTests(unittest.TestCase):
    def grad(self, r, cfg, zp):
        x = r.clone().requires_grad_(True)
        loss, _, gamma, stats = margin_loss(x, cfg, zp=zp)
        g, = torch.autograd.grad(loss, x)
        return loss, g, gamma, stats

    def test_inner_only(self):
        r = torch.tensor([-3.0, -0.2, 0.1, 0.5, 2.0, 8.0])
        cfg = MarginConfig(**Z, zp_weight="none")
        loss, g, gamma, stats = self.grad(r, cfg, ZeroParamScale(sigma=0.5))
        self.assertAlmostEqual(loss.item(), 0.5 * F.softplus(1 - r / 0.5).mean().item(), places=5)
        torch.testing.assert_close(g, -torch.sigmoid(1 - r / 0.5) / r.numel())
        torch.testing.assert_close(gamma, torch.full_like(r, 0.5))
        self.assertAlmostEqual(stats["weight_mean"], torch.sigmoid(1 - r / 0.5).mean().item(), places=5)
        self.assertAlmostEqual(stats["zp_nll"], F.softplus(1 - r / 0.5).mean().item(), places=5)
        # warmup: the first batch's SD (with VAR_EPS) is sigma0 for that step
        _, _, _, stats = self.grad(r, cfg, ZeroParamScale(warmup=2))
        self.assertAlmostEqual(stats["zp_sigma0"], math.sqrt(r.double().var(correction=0).item() + VAR_EPS), places=6)
        self.assertFalse(stats["zp_frozen"])

    def test_offset_margin(self):
        # logit r / sigma0 - offset: a fixed margin sigma0 * offset in reward units
        r = torch.tensor([-1.0, 0.1, 0.4, 2.0])
        cfg = MarginConfig(**Z, zp_sigma="sd", zp_weight="none", zp_margin=0.9)
        self.assertAlmostEqual(cfg.zp_margin_offset, 1.2815516, places=6)
        self.assertEqual(MarginConfig(**Z).zp_margin_offset, 1.0)
        loss, g, gamma, stats = self.grad(r, cfg, ZeroParamScale(sigma=0.4, offset=1.2))
        self.assertAlmostEqual(loss.item(), 0.4 * F.softplus(1.2 - r / 0.4).mean().item(), places=5)
        torch.testing.assert_close(g, -torch.sigmoid(1.2 - r / 0.4) / 4)
        torch.testing.assert_close(gamma, torch.full_like(r, 0.48))
        with self.assertRaises(ValueError):
            ZeroParamScale(sigma=0.4, offset=float("nan"))

    def test_moment_weights(self):
        torch.manual_seed(0)
        r = torch.randn(32).exp()  # right-skewed
        cfg = MarginConfig(**Z)
        loss, g, _, stats = self.grad(r, cfg, ZeroParamScale(sigma=0.7))
        rd = r.double()
        z = (rd - rd.mean()) / (rd.var(correction=0) + VAR_EPS).sqrt()
        alpha = math.exp((z ** 3).mean().item() / (z ** 4).mean().sqrt().item())
        self.assertGreater(alpha, 1)
        w = (1 - alpha * z).clamp(min=0)
        self.assertAlmostEqual(stats["zp_alpha"], alpha, places=6)
        torch.testing.assert_close(g.double(), -(w * torch.sigmoid(1 - rd / 0.7)) / 32, rtol=1e-4, atol=1e-7)
        self.assertAlmostEqual(stats["zp_w_zero"], (w == 0).double().mean().item())
        self.assertAlmostEqual(stats["zp_w_mean"], w.mean().item(), places=6)
        minus, _ = zeroparam_weights(r, MarginConfig(**Z, zp_sign=-1))
        torch.testing.assert_close(minus, (1 - z / alpha).clamp(min=0))

    def test_one_outlier(self):
        # B = 16, one pair at z = -sqrt(15) and the rest equal: alpha = exp(-0.963) in the anti-noise mode
        r = torch.full((16,), 1.0)
        r[0] = -20.0
        w, stats = zeroparam_weights(r, MarginConfig(**Z))
        self.assertAlmostEqual(stats["zp_skew"] / math.sqrt(stats["zp_kurt"]), -0.963, places=2)
        self.assertAlmostEqual(w[0].item(), 1 + math.exp(-0.963) * math.sqrt(15), delta=0.01)
        w, _ = zeroparam_weights(r, MarginConfig(**Z, zp_sign=-1))
        self.assertAlmostEqual(w[0].item(), 1 + math.exp(0.963) * math.sqrt(15), delta=0.05)
        w, _ = zeroparam_weights(-r, MarginConfig(**Z))  # a positive outlier gets weight 0
        self.assertEqual(w[0].item(), 0.0)

    def test_phi_gates(self):
        r = torch.tensor([-3.0, -0.4, 0.1, 0.5, 2.0, 6.0])
        cl = torch.tensor([2.0, 40.0, 100.0, 300.0, 20.0, 500.0])
        rl = torch.tensor([300.0, 60.0, 80.0, 250.0, 10.0, 700.0])
        u = 1 / cl + 1 / rl
        rd = r.double()
        sd = (rd.var(correction=0) + VAR_EPS).sqrt()
        leff = 2 * cl.double() * rl.double() / (cl + rl).double()
        scale = (leff / leff.mean()).sqrt()
        phi = lambda x: 0.5 * (1 + torch.erf(x / math.sqrt(2)))
        for weight, centre in (("phi0", 0.0), ("phimu", rd.mean())):
            cfg = MarginConfig(**Z, zp_weight=weight)
            w, stats = zeroparam_weights(r, cfg, u)
            torch.testing.assert_close(w, 2 * phi((rd - centre) / sd * scale))
            self.assertLess(w.max().item(), 2)
            self.assertAlmostEqual(stats["zp_w_mean"], w.mean().item(), places=6)
            # the gate multiplies the inner gradient sigmoid(1 - r / sigma0)
            x = r.clone().requires_grad_(True)
            loss, *_ = margin_loss(x, cfg, u=u, zp=ZeroParamScale(sigma=0.5))
            g, = torch.autograd.grad(loss, x)
            torch.testing.assert_close(g.double(), -(w * torch.sigmoid(1 - rd / 0.5)) / 6, rtol=1e-4, atol=1e-7)
            with self.assertRaises(ValueError):  # the gate needs the lengths
                margin_loss(r, cfg, zp=ZeroParamScale(sigma=0.5))
        # centred at 0 a pair with r > 0 is weighted above 1, centred at the mean only if r > mean
        w0, _ = zeroparam_weights(r, MarginConfig(**Z, zp_weight="phi0"), u)
        wm, _ = zeroparam_weights(r + 5, MarginConfig(**Z, zp_weight="phimu"), u)
        torch.testing.assert_close(wm, zeroparam_weights(r, MarginConfig(**Z, zp_weight="phimu"), u)[0])  # shift-free
        self.assertTrue(bool((w0[r > 0] > 1).all()) and bool((w0[r < 0] < 1).all()))

    def test_rank_weights(self):
        r = torch.tensor([5.0, -40.0, 0.3, 1.0])
        w, stats = zeroparam_weights(r, MarginConfig(**Z, zp_weight="rank"))
        ranks = torch.tensor([3.0, 0.0, 1.0, 2.0], dtype=torch.float64)
        z = torch.special.ndtri((ranks + 0.5) / 4)
        torch.testing.assert_close(w, (1 - stats["zp_alpha"] * z).clamp(min=0))
        self.assertLess(w.max().item(), 1 + math.e * 1.16)  # the outlier no longer dominates


@unittest.skipUnless((TOKENIZER / "tokenizer.json").exists(), "needs the Qwen3-0.6B tokenizer")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        import train
        self.train = train
        self.tmp = tempfile.TemporaryDirectory()
        tmp = Path(self.tmp.name)
        self.model_dir, _ = tiny(tmp)
        self.data = tmp / "train.jsonl"
        self.data.write_text("\n".join(ROWS.read_text(encoding="utf-8").splitlines()[:16]), encoding="utf-8")
        self.dir = tmp

    def tearDown(self):
        self.tmp.cleanup()

    def common(self, *extra):
        return ["--model", str(self.model_dir), "--data", str(self.data), "--device", "cpu", "--no-bf16",
                "--no-gradient-checkpointing", "--max-length", "256", "--max-prompt", "128", "--lr", "1e-3",
                "--margin", "zeroparam", *extra]

    def metrics(self, out):
        return [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]

    def test_micro_batch_matches_one_pass(self):
        W = ["--zp-sigma", "warmup"]
        for extra, variant in ((W + ["--zp-weight", "none"], "zeroparam-inner"), (W, "zeroparam"),
                               (["--zp-weight", "none"], "zeroparam-sd-inner"),  # sigma0 defaults to the base SD
                               (["--zp-sigma", "mad", "--zp-weight", "rank"], "zeroparam-mad-rank"),
                               (W + ["--zp-weight", "phi0"], "zeroparam-phi0"), (W + ["--zp-weight", "phimu"], "zeroparam-phimu"),
                               (["--zp-sigma", "sd", "--zp-weight", "none", "--zp-margin-quantile", "0.95"],
                                "zeroparam-sd-inner-q0.95"),
                               (["--zp-sigma", "sd", "--zp-weight", "none", "--zp-margin-quantile", "0.9",
                                 "--zp-margin-empirical"], "zeroparam-sd-inner-eq0.9")):
            one, two = self.dir / f"{variant}-1", self.dir / f"{variant}-2"
            base = self.common(*extra, "--batch-size", "8", "--checkpoint-every", "0")
            self.train.main(base + ["--output", str(one)])
            self.train.main(base + ["--micro-batch", "3", "--output", str(two)])
            summary = json.loads((one / "margin_stats.json").read_text())
            self.assertEqual(summary["variant"], variant)
            m1, m2 = self.metrics(one), self.metrics(two)
            self.assertEqual(len(m1), 2)
            for a, b in zip(m1, m2):
                for key in ("loss", "zp_sigma0", "weight_mean", "zp_nll", "grad_norm"):  # grad_norm: before clipping
                    self.assertTrue(math.isclose(a[key], b[key], rel_tol=1e-3, abs_tol=1e-4),
                                    f"{variant} {key}: {a[key]} vs {b[key]}")
            if "mad" in variant:
                self.assertTrue((one / "zp_base.pt").exists())
                self.assertEqual(m1[0]["zp_sigma0"], m1[1]["zp_sigma0"])
                self.assertAlmostEqual(summary["zp_sigma0"], 1.4826 * summary["zp_base_mad"], places=6)
            elif "-eq" in variant:  # sigma0 = base SD, margin = the base gaps' own 0.9-quantile
                base = torch.load(one / "zp_base.pt")
                q = torch.quantile(base["gaps"].double(), 0.9).item()
                self.assertAlmostEqual(summary["zp_sigma0"], summary["zp_base_sd"], places=6)
                self.assertAlmostEqual(summary["zp_offset"], q / summary["zp_base_sd"], places=5)
                self.assertAlmostEqual(m1[0]["gamma_mean"], q, places=5)
            elif "-sd" in variant:  # sigma0 = base SD, frozen from the first step
                self.assertAlmostEqual(summary["zp_sigma0"], summary["zp_base_sd"], places=6)
                self.assertEqual(m1[0]["zp_sigma0"], m1[1]["zp_sigma0"])
                # margin sigma0 Phi^-1(0.95) (mean-0 normal quantile), or sigma0 by default
                offset = 1.6448536 if "-q0.95" in variant else 1.0
                self.assertAlmostEqual(summary["zp_offset"], offset, places=6)
                self.assertAlmostEqual(m1[0]["gamma_mean"], offset * summary["zp_base_sd"], places=5)
            else:  # 2 updates -> warmup K = 1: sigma0 is the first batch's SD, then frozen
                self.assertAlmostEqual(m1[1]["zp_sigma0"], m1[0]["zp_sigma0"])
                self.assertTrue(m1[0]["zp_frozen"])

    def test_beta_cancels(self):
        # zeroparam's gap is the plain mean log-prob difference (beta 1 by default). With beta 2 every gap and
        # sigma0 double, r / sigma0 and the weights are unchanged, and the gradient (loss times detached sigma0)
        # doubles; once grad-norm clipping acts at both scales the updates are the same.
        args = self.common("--zp-weight", "none", "--batch-size", "4", "--schedule", "cosine",
                           "--checkpoint-every", "0", "--max-steps", "3")
        one, two = self.dir / "b1", self.dir / "b2"
        self.train.main(args + ["--output", str(one)])
        self.train.main(args + ["--beta", "2", "--output", str(two)])
        s1, s2 = (json.loads((d / "margin_stats.json").read_text()) for d in (one, two))
        self.assertEqual(s1["variant"], "zeroparam-sd-inner")
        self.assertEqual(s2["variant"], "simpo-b2-zeroparam-sd-inner")
        self.assertEqual(json.loads((one / "training_args.json").read_text())["beta"], 1.0)
        g1, g2 = (torch.load(d / "zp_base.pt")["gaps"] for d in (one, two))
        torch.testing.assert_close(g2, 2 * g1, rtol=1e-4, atol=1e-5)
        self.assertAlmostEqual(s2["zp_sigma0"], 2 * s1["zp_sigma0"], places=5)
        m1, m2 = self.metrics(one), self.metrics(two)
        self.assertTrue(math.isclose(m2[0]["grad_norm"], 2 * m1[0]["grad_norm"], rel_tol=1e-3))
        for a, b in zip(m1, m2):
            self.assertTrue(math.isclose(a["weight_mean"], b["weight_mean"], rel_tol=1e-3, abs_tol=1e-5))
            self.assertTrue(math.isclose(a["zp_nll"], b["zp_nll"], rel_tol=1e-3, abs_tol=1e-5))
            if a["grad_clipped"] and b["grad_clipped"]:
                self.assertTrue(math.isclose(b["grad_norm"], 2 * a["grad_norm"], rel_tol=1e-2))

    def test_resume_keeps_the_warmup_scale(self):
        # 2 epochs x 8 batches of 2 = 16 updates -> warmup K = 2; killed during step 2 (checkpoint at 1,
        # in the middle of the warmup)
        from unittest import mock
        base = self.common("--zp-sigma", "warmup", "--batch-size", "2", "--epochs", "2")
        full, cut = self.dir / "full", self.dir / "cut"
        self.train.main(base + ["--checkpoint-every", "0", "--output", str(full)])
        real, calls = self.train.batch_logp_sums, {"n": 0}

        def dies(*a, **k):
            calls["n"] += 1
            if calls["n"] == 2:  # one call per step (one pass, no base pre-pass)
                raise KeyboardInterrupt
            return real(*a, **k)

        with mock.patch.object(self.train, "batch_logp_sums", dies), self.assertRaises(KeyboardInterrupt):
            self.train.main(base + ["--checkpoint-every", "1", "--output", str(cut)])
        self.train.main(base + ["--checkpoint-every", "1", "--resume", "--output", str(cut)])
        mf, mc = self.metrics(full), self.metrics(cut)
        self.assertEqual(len(mf), 16)
        self.assertEqual(len(mc), 16)
        self.assertFalse(mf[0]["zp_frozen"])
        self.assertTrue(mf[1]["zp_frozen"])
        for a, b in zip(mf, mc):
            self.assertAlmostEqual(a["zp_sigma0"], b["zp_sigma0"], places=6)
            self.assertTrue(math.isclose(a["loss"], b["loss"], rel_tol=1e-3, abs_tol=1e-4), (a["step"], a["loss"], b["loss"]))

    def test_reference_rewards_are_refused(self):
        with self.assertRaises(SystemExit):
            self.train.main(self.common("--reward", "dpo", "--batch-size", "8", "--output", str(self.dir / "bad")))


if __name__ == "__main__":
    unittest.main()
