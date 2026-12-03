"""--sft-adapt dual / project / ches: the chosen-NLL weight alpha set from the data at every step."""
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


def rows(n):
    return [json.loads(l) for l in ROWS.read_text(encoding="utf-8").splitlines()[:n]]


@unittest.skipUnless((TOKENIZER / "tokenizer.json").exists(), "needs the Qwen3-0.6B tokenizer")
class HiddenTests(unittest.TestCase):
    def test_mean_hidden_matches_model(self):
        from transformers import Qwen3ForCausalLM

        from adaptive_simpo.modeling import batch_logp_sums, encode_pair
        with tempfile.TemporaryDirectory() as tmp:
            model_dir, tok = tiny(Path(tmp))
            model = Qwen3ForCausalLM.from_pretrained(model_dir).eval()
            data = rows(4)
            with torch.no_grad():
                plain = batch_logp_sums(model, data, tok, 96, 48, "cpu", truncation="simpo", with_stop=True)
                out = batch_logp_sums(model, data, tok, 96, 48, "cpu", truncation="simpo", with_stop=True,
                                      with_hidden=True)
                for a, b in zip(plain, out[:6]):
                    torch.testing.assert_close(a, b)
                hidden = torch.cat(out[6:])
                pairs = [encode_pair(r, tok, 96, 48, True, "simpo") for r in data]
                seqs = [p[0] for p in pairs] + [p[1] for p in pairs]
                for i, (ids, labels) in enumerate(seqs):
                    h = model.model(torch.tensor([ids])).last_hidden_state[0]
                    pos = [t - 1 for t in range(1, len(ids)) if labels[t] != -100]
                    torch.testing.assert_close(hidden[i], h[pos].mean(0), rtol=1e-4, atol=1e-5)


@unittest.skipUnless((TOKENIZER / "tokenizer.json").exists(), "needs the Qwen3-0.6B tokenizer")
class SftAdaptTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_ctx = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmp_ctx.name)
        cls.model_dir, cls.tok = tiny(cls.tmp)
        cls.train_file = cls.tmp / "train.jsonl"
        cls.train_file.write_text("\n".join(ROWS.read_text(encoding="utf-8").splitlines()[:16]), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp_ctx.cleanup()

    def common(self, *extra, batch=16):
        return ["--model", str(self.model_dir), "--data", str(self.train_file), "--device", "cpu", "--no-bf16",
                "--no-gradient-checkpointing", "--batch-size", str(batch), "--max-length", "256",
                "--max-prompt", "128", "--lr", "1e-3", "--checkpoint-every", "0", "--micro-batch", "5", *extra]

    def metrics(self, out):
        return [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]

    def first_step_reference(self):
        """Gradients and hidden states of the whole 16-pair batch under the starting model."""
        from transformers import Qwen3ForCausalLM

        import train
        from adaptive_simpo.margins import margin_loss
        from adaptive_simpo.modeling import batch_logp_sums
        model = Qwen3ForCausalLM.from_pretrained(self.model_dir)
        params = [p for p in model.parameters() if p.requires_grad]
        cfg = train.margin_config(train.build_parser().parse_args(["--data", "x", "--output", "y"]))
        out = batch_logp_sums(model, rows(16), self.tok, 256, 128, "cpu", truncation="always", with_hidden=True)
        cs, rs, cl, rl, h_w, h_l = out
        gaps = 2.0 * (cs / cl - rs / rl)
        _, _, gamma, _ = margin_loss(gaps.detach().float(), cfg, None)
        pref = torch.nn.functional.softplus(gamma - gaps).mean()
        s = (cs / cl).mean()
        g_pref = torch.autograd.grad(pref, params, retain_graph=True)
        g_s = torch.autograd.grad(s, params)
        return dict(g_pref=g_pref, g_s=g_s, gamma=gamma.detach(), gaps=gaps.detach(), h_w=h_w, h_l=h_l)

    def test_project_alpha_matches_manual(self):
        import train
        out = self.tmp / "proj"
        train.main(self.common("--sft-adapt", "project", "--max-steps", "1", "--output", str(out)))
        ref = self.first_step_reference()
        dot = sum((a * b).sum() for a, b in zip(ref["g_pref"], ref["g_s"])).item()
        norm = sum((b * b).sum() for b in ref["g_s"]).item()
        m = self.metrics(out)[0]
        self.assertAlmostEqual(m["sft_alpha"], max(0.0, dot / norm), delta=1e-3 * max(1.0, abs(dot / norm)))
        self.assertAlmostEqual(m["loss"], m["pref_loss"] + m["sft_alpha"] * m["sft_nll"], places=4)
        stats = json.loads((out / "margin_stats.json").read_text())
        self.assertEqual(stats["variant"], "calibrated-sftproj")
        self.assertEqual(stats["sft_adapt"], "project")

    def test_ches_alpha_matches_manual(self):
        import train
        out = self.tmp / "ches"
        train.main(self.common("--sft-adapt", "ches", "--max-steps", "1", "--output", str(out)))
        ref = self.first_step_reference()
        ratio = (ref["h_w"] * ref["h_l"]).sum(-1) / (ref["h_w"] * ref["h_w"]).sum(-1)
        alphas = 2.0 * torch.sigmoid(ref["gamma"] - ref["gaps"]) * (ratio - 1).clamp(min=0)
        m = self.metrics(out)[0]
        self.assertAlmostEqual(m["sft_alpha"], alphas.mean().item(), places=4)
        self.assertAlmostEqual(m["sft_ches_ratio"], ratio.mean().item(), places=4)

    def test_dual_recursion_and_resume(self):
        import train
        args = ("--sft-adapt", "dual", "--sft-delta", "-0.5", "--sft-dual-lr", "2", "--epochs", "2")
        full, cut = self.tmp / "dual", self.tmp / "dual_cut"
        train.main(self.common(*args, "--output", str(full), batch=8))
        m = self.metrics(full)
        self.assertEqual(len(m), 4)
        self.assertAlmostEqual(m[0]["sft_drop"], 0.0, places=5)  # the batch is scored before its update
        alpha = 0.0
        for r in m:
            alpha = max(0.0, alpha + 2 * (r["sft_drop"] + 0.5))
            self.assertAlmostEqual(r["sft_alpha"], alpha, places=5)
            self.assertAlmostEqual(r["loss"], r["pref_loss"] + r["sft_alpha"] * r["sft_nll"], places=4)
        self.assertTrue((full / "anchor_base.pt").exists())
        # killed during step 3 (checkpoint at 2), resumed: same multiplier and losses
        from unittest import mock
        resumable = self.common(*args, batch=8)
        resumable[resumable.index("--checkpoint-every") + 1] = "2"
        real, calls = train.batch_logp_sums, {"n": 0}

        def dies(*a, **k):
            calls["n"] += 1
            if calls["n"] == 4 + 2 * 4 + 1:  # 4 base-value chunks, 4 calls per step (2 chunks x 2 passes)
                raise KeyboardInterrupt
            return real(*a, **k)

        with mock.patch.object(train, "batch_logp_sums", dies), self.assertRaises(KeyboardInterrupt):
            train.main(resumable + ["--output", str(cut)])
        train.main(resumable + ["--resume", "--output", str(cut)])
        cut_m = self.metrics(cut)
        self.assertEqual(len(cut_m), 4)
        for a, b in zip(m, cut_m):
            for key in ("loss", "sft_alpha", "sft_drop"):
                self.assertTrue(math.isclose(a[key], b[key], rel_tol=1e-4, abs_tol=1e-5), f"{key}: {a} vs {b}")

    def test_errors(self):
        import train
        common = self.common("--sft-adapt", "dual")
        no_micro = common[:common.index("--micro-batch")] + common[common.index("--micro-batch") + 2:]
        with self.assertRaises(SystemExit):
            train.main(no_micro + ["--output", str(self.tmp / "bad1")])
        with self.assertRaises(SystemExit):
            train.main(common + ["--sft-weight", "0.1", "--output", str(self.tmp / "bad2")])


if __name__ == "__main__":
    unittest.main()
