"""Calibrated base anchor (train.py --anchor): closing-EOS log-probabilities and the anchor term."""
import json
import math
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "models/Qwen3-0.6B"


class AnchorMarginTests(unittest.TestCase):
    def test_slope_weights_and_loss(self):
        from adaptive_simpo.margins import VAR_EPS, anchor_loss
        d = torch.tensor([0.3, -0.1, 0.5, 0.2, -0.4, 0.6], requires_grad=True)
        var, mean = torch.var_mean(d.detach().double(), correction=0)
        k = 2 * mean.item() / (var.item() + VAR_EPS)
        loss, gamma, stats = anchor_loss(d, total=8)
        self.assertAlmostEqual(stats["k"], k, places=6)
        torch.testing.assert_close(gamma, ((1 - k) * d.detach()).float())
        # forward value -log sigmoid(k d), summed and divided by `total`
        self.assertAlmostEqual(loss.item(), (-torch.nn.functional.logsigmoid(k * d.detach())).sum().item() / 8,
                               places=5)
        loss.backward()  # gradient weight sigmoid(-k d) on each drift (gamma is detached)
        torch.testing.assert_close(d.grad, -torch.sigmoid(-k * d.detach()) / 8)
        self.assertAlmostEqual(stats["below"], 2 / 6)

    def test_bounds(self):
        from adaptive_simpo.margins import K_MIN, VAR_EPS, anchor_margins
        _, falling = anchor_margins(torch.tensor([-0.5, -0.2, 0.1, -0.3]))  # chosen answers dropping
        self.assertEqual(falling["k"], K_MIN)
        self.assertAlmostEqual(falling["weight_mean"], 0.5, delta=0.01)  # a plain pull of about 1/2
        _, noise = anchor_margins(torch.tensor([1e-6, 2e-6, 1.5e-6]))  # first step: float noise
        self.assertEqual(noise["k"], K_MIN)  # 2 mean / (var + VAR_EPS) ~ 3e-3, not 2 mean / var ~ 1e7
        _, tight = anchor_margins(torch.tensor([0.05, 0.06, 0.04]))
        self.assertAlmostEqual(tight["k"], 2 * 0.05 / (torch.tensor([0.05, 0.06, 0.04]).double().var(correction=0).item()
                                                     + VAR_EPS), places=4)

    def test_ema(self):
        from adaptive_simpo.margins import VAR_EPS, MomentEMA, anchor_margins
        ema = MomentEMA(0.5)
        a, b = torch.tensor([0.2, 0.4, -0.1]), torch.tensor([0.1, 0.3, 0.5])
        anchor_margins(a, ema)
        _, stats = anchor_margins(b, ema)
        m1 = (0.5 * 0.5 * a.mean() + 0.5 * b.mean()) / (1 - 0.25)
        m2 = (0.5 * 0.5 * (a * a).mean() + 0.5 * (b * b).mean()) / (1 - 0.25)
        self.assertAlmostEqual(stats["k"], 2 * m1.item() / ((m2 - m1 * m1).item() + VAR_EPS), places=4)


@unittest.skipUnless((TOKENIZER / "tokenizer.json").exists(), "needs the Qwen3-0.6B tokenizer")
class EosLogpTests(unittest.TestCase):
    def setUp(self):
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        self.tok = AutoTokenizer.from_pretrained(TOKENIZER)
        cfg = Qwen3Config(vocab_size=len(self.tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                          tie_word_embeddings=True)
        torch.manual_seed(0)
        self.model = Qwen3ForCausalLM(cfg).eval()
        self.rows = [json.loads(l) for l in (ROOT / "data/uf_original_train.jsonl").read_text(encoding="utf-8")
                     .splitlines()[:6]]

    def test_with_eos(self):
        """with_eos returns the closing EOS log-probability (= the amount exclude_eos removes) and its flag."""
        from adaptive_simpo.modeling import batch_logp_sums, encode_pair
        eos = self.tok.eos_token_id
        args = (self.model, self.rows, self.tok, 96, 48, "cpu")
        with torch.no_grad():
            cs, rs, cl, rl, ce, re, ch, rh = batch_logp_sums(*args, truncation="simpo", with_eos=True)
            xcs, xrs, _, _ = batch_logp_sums(*args, truncation="simpo", exclude_eos=True)
            plain = batch_logp_sums(*args, truncation="simpo")
            # with exclude_eos the EOS is still scored for the anchor, and the sums match the plain path
            x2 = batch_logp_sums(*args, truncation="simpo", exclude_eos=True, with_eos=True)
        for a, b in zip(plain, (cs, rs, cl, rl)):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(x2[4], ce)
        for i, row in enumerate(self.rows):
            (_, c_lab), (_, r_lab) = encode_pair(row, self.tok, 96, 48, True, "simpo")
            self.assertEqual(bool(ch[i]), c_lab[-1] == eos)
            self.assertEqual(bool(rh[i]), r_lab[-1] == eos)
            self.assertAlmostEqual(ce[i].item(), (cs[i] - xcs[i]).item() if ch[i] else 0.0, places=4)
            self.assertAlmostEqual(re[i].item(), (rs[i] - xrs[i]).item() if rh[i] else 0.0, places=4)
        self.assertTrue(ch.any() and not ch.all(), "fixture should have answers with and without their EOS")


@unittest.skipUnless((TOKENIZER / "tokenizer.json").exists(), "needs the Qwen3-0.6B tokenizer")
class AnchorTrainingTests(unittest.TestCase):
    def test_train_and_micro_batch(self):
        """First step: the policy is the base, so every drift is ~0 and each anchor term is log 2
        (times the share of pairs it covers); --micro-batch reproduces the one-pass run."""
        import shutil
        import tempfile

        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        import train
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tok = AutoTokenizer.from_pretrained(TOKENIZER)
            cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                              num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                              max_position_embeddings=512, tie_word_embeddings=True)
            torch.manual_seed(0)
            model_dir = tmp / "tiny"
            Qwen3ForCausalLM(cfg).save_pretrained(model_dir)
            tok.save_pretrained(model_dir)
            train_file = tmp / "train.jsonl"
            train_file.write_text("\n".join((ROOT / "data/uf_original_train.jsonl").read_text(encoding="utf-8")
                                            .splitlines()[:16]), encoding="utf-8")
            common = ["--model", str(model_dir), "--data", str(train_file), "--device", "cpu", "--no-bf16",
                      "--no-gradient-checkpointing", "--batch-size", "8", "--max-length", "256",
                      "--max-prompt", "128", "--lr", "1e-3", "--checkpoint-every", "0", "--anchor", "both"]
            one, two = tmp / "one", tmp / "two"
            train.main(common + ["--output", str(one)])
            train.main(common + ["--micro-batch", "3", "--output", str(two)])
            stats = json.loads((one / "margin_stats.json").read_text())
            self.assertEqual(stats["variant"], "calibrated-anchor-both")
            self.assertTrue((one / "anchor_base.pt").exists())
            m1 = [json.loads(l) for l in (one / "metrics.jsonl").read_text().splitlines()]
            m2 = [json.loads(l) for l in (two / "metrics.jsonl").read_text().splitlines()]
            first = m1[0]
            self.assertAlmostEqual(first["anchor_mean_loss"], math.log(2), places=4)
            self.assertLess(abs(first["anchor_mean_mean"]), 1e-6)
            eos_share = first["anchor_eos_loss"] / math.log(2)
            self.assertTrue(0 < eos_share <= 1)
            self.assertAlmostEqual(first["loss"], first["pref_loss"] + first["anchor_mean_loss"]
                                   + first["anchor_eos_loss"], places=5)
            self.assertGreater(abs(m1[-1]["anchor_mean_mean"]), 1e-6)  # the policy moved
            for a, b in zip(m1, m2):
                for key in ("loss", "anchor_mean_loss", "anchor_eos_loss", "anchor_mean_k", "reward_gap"):
                    self.assertTrue(math.isclose(a[key], b[key], rel_tol=1e-3, abs_tol=1e-4), f"{key}: {a} vs {b}")
            shutil.rmtree(two)
            with self.assertRaises(SystemExit):  # --anchor-ema needs an anchor
                train.main(common[:-2] + ["--anchor-ema", "0.9", "--output", str(tmp / "bad")])

    def test_resume(self):
        """An interrupted anchored run resumes with the saved base values and EMA state."""
        import tempfile
        from unittest import mock

        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        import train
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tok = AutoTokenizer.from_pretrained(TOKENIZER)
            cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                              num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                              max_position_embeddings=512, tie_word_embeddings=True)
            torch.manual_seed(0)
            model_dir = tmp / "tiny"
            Qwen3ForCausalLM(cfg).save_pretrained(model_dir)
            tok.save_pretrained(model_dir)
            train_file = tmp / "train.jsonl"
            train_file.write_text("\n".join((ROOT / "data/uf_original_train.jsonl").read_text(encoding="utf-8")
                                            .splitlines()[:16]), encoding="utf-8")
            common = ["--model", str(model_dir), "--data", str(train_file), "--device", "cpu", "--no-bf16",
                      "--no-gradient-checkpointing", "--batch-size", "4", "--max-length", "256", "--max-prompt", "128",
                      "--lr", "1e-3", "--checkpoint-every", "2", "--anchor", "eos", "--anchor-ema", "0.8"]
            train.main(common + ["--output", str(tmp / "full")])
            real, calls = train.batch_logp_sums, {"n": 0}

            def dies(*a, **k):
                calls["n"] += 1
                if calls["n"] == 4 + 4:  # 4 base-value batches, then dies at training step 4
                    raise KeyboardInterrupt
                return real(*a, **k)

            with mock.patch.object(train, "batch_logp_sums", dies), self.assertRaises(KeyboardInterrupt):
                train.main(common + ["--output", str(tmp / "cut")])
            train.main(common + ["--output", str(tmp / "cut"), "--resume"])
            full = [json.loads(l) for l in (tmp / "full" / "metrics.jsonl").read_text().splitlines()]
            cut = [json.loads(l) for l in (tmp / "cut" / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(len(cut), 4)
            for a, b in zip(full, cut):
                self.assertAlmostEqual(a["loss"], b["loss"], places=5)
                self.assertEqual("anchor_eos_k" in a, "anchor_eos_k" in b)
                if "anchor_eos_k" in a:
                    self.assertAlmostEqual(a["anchor_eos_k"], b["anchor_eos_k"], places=6)
            self.assertEqual(json.loads((tmp / "cut" / "margin_stats.json").read_text())["variant"],
                             "calibrated-anchor-eos-ema0.8")


if __name__ == "__main__":
    unittest.main()
