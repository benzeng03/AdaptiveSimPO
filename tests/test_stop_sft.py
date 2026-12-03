"""--stop-weight (stop-decision NLL of the chosen answers) and --sft-weight (their mean NLL)."""
import json
import math
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "models/Qwen3-0.6B"


class StopNllTests(unittest.TestCase):
    def test_values_and_saturation(self):
        from adaptive_simpo.modeling import stop_nll
        logits = torch.tensor([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 0.0, 60.0]])
        tokens = torch.tensor([2, 1, 0])  # eos = 2: stop at row 0, continue at rows 1 and 2
        p = torch.softmax(logits, -1)[:, 2]
        out = stop_nll(logits, tokens, eos=2)
        self.assertAlmostEqual(out[0].item(), -math.log(p[0].item()), places=5)
        self.assertAlmostEqual(out[1].item(), -math.log(1 - p[1].item()), places=5)
        # p(EOS) = 1 - 2e-26 in float32 would round to 1; the direct form stays finite and exact
        self.assertAlmostEqual(out[2].item(), 60 - math.log(2), places=3)


@unittest.skipUnless((TOKENIZER / "tokenizer.json").exists(), "needs the Qwen3-0.6B tokenizer")
class StopSumsTests(unittest.TestCase):
    def test_with_stop_matches_full_logits(self):
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        from adaptive_simpo.modeling import batch_logp_sums, encode_pair
        tok = AutoTokenizer.from_pretrained(TOKENIZER)
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                          tie_word_embeddings=True)
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(cfg).eval()
        rows = [json.loads(l) for l in (ROOT / "data/uf_original_train.jsonl").read_text(encoding="utf-8")
                .splitlines()[:6]]
        eos = tok.eos_token_id
        with torch.no_grad():
            out = batch_logp_sums(model, rows, tok, 96, 48, "cpu", truncation="simpo", with_eos=True, with_stop=True)
            plain = batch_logp_sums(model, rows, tok, 96, 48, "cpu", truncation="simpo")
            for a, b in zip(plain, out[:4]):
                torch.testing.assert_close(a, b)
            stops = torch.cat(out[-2:])
            pairs = [encode_pair(r, tok, 96, 48, True, "simpo") for r in rows]
            seqs = [p[0] for p in pairs] + [p[1] for p in pairs]
            truncated = 0
            for i, (ids, labels) in enumerate(seqs):
                logp = torch.log_softmax(model(torch.tensor([ids])).logits[0].float(), -1)
                expect = 0.0
                for t in range(1, len(ids)):
                    if labels[t] == -100:
                        continue
                    pe = logp[t - 1, eos].exp().item()
                    expect -= math.log(pe) if labels[t] == eos else math.log1p(-pe)
                truncated += labels[-1] != eos
                self.assertAlmostEqual(stops[i].item(), expect, places=3)
            self.assertGreater(truncated, 0, "fixture should include answers cut before their EOS")


@unittest.skipUnless((TOKENIZER / "tokenizer.json").exists(), "needs the Qwen3-0.6B tokenizer")
class StopSftTrainingTests(unittest.TestCase):
    def test_train_and_micro_batch(self):
        """loss = preference + w_sft * sft_nll + w_stop * stop_nll; --micro-batch reproduces the one-pass run."""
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
                      "--max-prompt", "128", "--lr", "1e-3", "--checkpoint-every", "0",
                      "--sft-weight", "0.1", "--stop-weight", "1"]
            one, two = tmp / "one", tmp / "two"
            train.main(common + ["--output", str(one)])
            train.main(common + ["--micro-batch", "3", "--output", str(two)])
            stats = json.loads((one / "margin_stats.json").read_text())
            self.assertEqual(stats["variant"], "calibrated-sft0.1-stop1")
            self.assertGreater(stats["stop_nll_avg"], 0)
            m1 = [json.loads(l) for l in (one / "metrics.jsonl").read_text().splitlines()]
            m2 = [json.loads(l) for l in (two / "metrics.jsonl").read_text().splitlines()]
            for r in m1:
                self.assertAlmostEqual(r["loss"], r["pref_loss"] + 0.1 * r["sft_nll"] + r["stop_nll"], places=4)
            for a, b in zip(m1, m2):
                for key in ("loss", "pref_loss", "sft_nll", "stop_nll", "reward_gap"):
                    self.assertTrue(math.isclose(a[key], b[key], rel_tol=1e-3, abs_tol=1e-4), f"{key}: {a} vs {b}")
            with self.assertRaises(SystemExit):  # orpo has its own chosen NLL
                train.main(common + ["--reward", "orpo", "--output", str(tmp / "bad")])
            with self.assertRaises(SystemExit):
                train.main(common[:-4] + ["--stop-weight", "-1", "--output", str(tmp / "bad2")])


if __name__ == "__main__":
    unittest.main()
