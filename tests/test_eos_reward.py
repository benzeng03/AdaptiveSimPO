import json
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "models/Qwen3-0.6B"


class ExcludeEosTests(unittest.TestCase):
    """batch_logp_sums(exclude_eos=True) drops exactly the closing EOS from sums and lengths."""

    def setUp(self):
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        self.tok = AutoTokenizer.from_pretrained(TOKENIZER)
        cfg = Qwen3Config(vocab_size=len(self.tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                          tie_word_embeddings=True)
        torch.manual_seed(0)
        self.model = Qwen3ForCausalLM(cfg).eval()
        self.rows = [json.loads(l) for l in (ROOT / "data/uf_original_train.jsonl").read_text(encoding="utf-8")
                     .splitlines()[:4]]

    def test_drops_closing_eos_only(self):
        from adaptive_simpo.modeling import batch_logp_sums, encode_pair
        eos = self.tok.eos_token_id
        args = (self.model, self.rows, self.tok, 96, 48, "cpu")
        with torch.no_grad():
            cs, rs, cl, rl = batch_logp_sums(*args, truncation="simpo")
            xcs, xrs, xcl, xrl = batch_logp_sums(*args, truncation="simpo", exclude_eos=True)
        ends = []
        for row in self.rows:
            pair = encode_pair(row, self.tok, 96, 48, True, "simpo")
            ends.append([[t for t in lab if t != -100][-1] == eos for _, lab in pair])
        for i, (c_end, r_end) in enumerate(ends):
            self.assertEqual(cl[i] - xcl[i], int(c_end))
            self.assertEqual(rl[i] - xrl[i], int(r_end))
            if not c_end:
                self.assertAlmostEqual(cs[i].item(), xcs[i].item(), places=4)
        self.assertTrue(any(c or r for c, r in ends), "fixture should contain an answer that keeps its EOS")

    def test_removed_amount_is_closing_eos_logp(self):
        """sum(with EOS) - sum(without) = log p(EOS) at the closing position, computed directly.

        (The EOS logit still gets a small gradient from the softmax normaliser at the other positions;
        only the closing EOS target itself is removed from the reward.)"""
        from adaptive_simpo.modeling import batch_logp_sums, encode_pair
        eos = self.tok.eos_token_id
        row = self.rows[0]
        (ids, lab), _ = encode_pair(row, self.tok, 4096, 2048, True, "simpo")
        self.assertEqual(lab[-1], eos)
        with torch.no_grad():
            cs, _, _, _ = batch_logp_sums(self.model, [row], self.tok, 4096, 2048, "cpu", truncation="simpo")
            xcs, _, _, _ = batch_logp_sums(self.model, [row], self.tok, 4096, 2048, "cpu", truncation="simpo",
                                           exclude_eos=True)
            logits = self.model(input_ids=torch.tensor([ids])).logits[0, -2].float()
            direct = torch.log_softmax(logits, -1)[eos].item()
        self.assertAlmostEqual(cs.item() - xcs.item(), direct, places=3)


if __name__ == "__main__":
    unittest.main()
