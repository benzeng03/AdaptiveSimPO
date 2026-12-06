"""Z0 (--margin zeroparam) end to end: sigma0 = the starting model's training-set gap SD, computed once before
training and frozen; micro-batching, resuming and beta leave the run unchanged."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "models/Qwen3-0.6B"
ROWS = ROOT / "data/uf_original_train.jsonl"


def tiny(tmp):
    """A tiny random Qwen3 with the real tokenizer, saved under tmp/tiny."""
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                      tie_word_embeddings=True)
    torch.manual_seed(0)
    model_dir = tmp / "tiny"
    Qwen3ForCausalLM(cfg).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    return model_dir, tok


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
                "--lora", "--schedule", "constant", "--truncation", "always", "--micro-batch", "0", *extra]

    def metrics(self, out):
        return [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]

    def test_sigma0_is_the_base_sd_and_micro_batch_matches_one_pass(self):
        one, two = self.dir / "one", self.dir / "two"
        base = self.common("--batch-size", "8", "--checkpoint-every", "0")  # --margin zeroparam is the default
        self.train.main(base + ["--output", str(one)])
        self.train.main(base + ["--micro-batch", "3", "--output", str(two)])
        summary = json.loads((one / "margin_stats.json").read_text())
        self.assertEqual(summary["variant"], "zeroparam-sd-inner")
        gaps = torch.load(one / "zp_base.pt")["gaps"].double()
        self.assertEqual(gaps.numel(), 16)
        self.assertAlmostEqual(summary["zp_sigma0"], gaps.std(correction=0).item(), places=5)
        self.assertAlmostEqual(summary["zp_sigma0"], summary["zp_base_sd"], places=12)
        m1, m2 = self.metrics(one), self.metrics(two)
        self.assertEqual(len(m1), 2)
        for a, b in zip(m1, m2):
            self.assertEqual(a["zp_sigma0"], summary["zp_sigma0"])  # frozen from the first step
            self.assertAlmostEqual(a["gamma_mean"], summary["zp_sigma0"], places=12)
            for key in ("loss", "zp_sigma0", "weight_mean", "zp_nll", "grad_norm"):  # grad_norm: before clipping
                self.assertTrue(math.isclose(a[key], b[key], rel_tol=1e-3, abs_tol=1e-4), f"{key}: {a[key]} vs {b[key]}")

    def test_beta_cancels(self):
        # Z0's gap is the plain mean log-prob difference (beta 1 by default). With beta 2 every gap and sigma0
        # double, r / sigma0 and the weights are unchanged, and the gradient (loss times sigma0) doubles.
        args = self.common("--batch-size", "4", "--schedule", "cosine", "--checkpoint-every", "0", "--max-steps", "3")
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

    def test_resume_reuses_sigma0(self):
        # 2 epochs x 8 batches of 2 = 16 updates. The base pass takes 8 calls of 2 rows; killed during step 2
        # (call 10), after the checkpoint at step 1. The resumed run reads zp_base.pt instead of recomputing.
        from unittest import mock
        base = self.common("--batch-size", "2", "--epochs", "2")
        full, cut = self.dir / "full", self.dir / "cut"
        self.train.main(base + ["--checkpoint-every", "0", "--output", str(full)])
        real, calls = self.train.batch_logp_sums, {"n": 0}

        def dies(*a, **k):
            calls["n"] += 1
            if calls["n"] == 10:
                raise KeyboardInterrupt
            return real(*a, **k)

        with mock.patch.object(self.train, "batch_logp_sums", dies), self.assertRaises(KeyboardInterrupt):
            self.train.main(base + ["--checkpoint-every", "1", "--output", str(cut)])
        resumed = {"n": 0}

        def counts(*a, **k):
            resumed["n"] += 1
            return real(*a, **k)

        with mock.patch.object(self.train, "batch_logp_sums", counts):
            self.train.main(base + ["--checkpoint-every", "1", "--resume", "--output", str(cut)])
        self.assertEqual(resumed["n"], 15)  # one call per remaining step, none for the base gaps
        mf, mc = self.metrics(full), self.metrics(cut)
        self.assertEqual((len(mf), len(mc)), (16, 16))
        for a, b in zip(mf, mc):
            self.assertAlmostEqual(a["zp_sigma0"], b["zp_sigma0"], places=6)
            self.assertTrue(math.isclose(a["loss"], b["loss"], rel_tol=1e-3, abs_tol=1e-4), (a["step"], a["loss"], b["loss"]))

    def test_removed_reward_option_is_refused(self):
        with self.assertRaises(SystemExit):  # DPO and the --reward option were removed
            self.train.main(self.common("--reward", "dpo", "--batch-size", "8", "--output", str(self.dir / "bad")))


if __name__ == "__main__":
    unittest.main()
