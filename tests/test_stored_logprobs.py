"""Base-model reward gaps from the log-probabilities stored with on-policy answers (onpolicy/decode.py):
modeling.stored_logp_sums reproduces batch_logp_sums wherever the training encoding keeps the sampled
tokens, refuses the rest, and train.py's zeroparam sigma0 = base SD uses it with a forward-pass fallback."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from tests.test_sft_adapt import TOKENIZER, rows, tiny


def attach(row, model, tok, name):
    """The row as onpolicy/annotate.py writes it: prompt and answer token ids (answer + the closing
    <|im_end|>, as sampled) and the model's log-probability of every answer token."""
    from adaptive_simpo.modeling import prompt_ids
    p = prompt_ids(tok, row["prompt"])
    out = dict(row, prompt_token_ids=p, logprob_model=name)
    for key in ("chosen", "rejected"):
        a = tok.encode(row[key], add_special_tokens=False) + [tok.eos_token_id]
        x = torch.tensor([p + a])
        with torch.no_grad():
            lp = torch.log_softmax(model(x).logits[0, len(p) - 1:-1].float(), -1)
        out[f"{key}_token_ids"] = a
        out[f"{key}_logprobs"] = lp.gather(1, torch.tensor(a)[:, None])[:, 0].tolist()
    return out


@unittest.skipUnless((TOKENIZER / "tokenizer.json").exists(), "needs the Qwen3-0.6B tokenizer")
class StoredLogprobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import Qwen3ForCausalLM
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model_dir, cls.tok = tiny(Path(cls.tmp.name))
        cls.model = Qwen3ForCausalLM.from_pretrained(cls.model_dir).eval()
        cls.rows = [attach(r, cls.model, cls.tok, str(cls.model_dir)) for r in rows(8)]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_matches_forward_where_the_encoding_keeps_the_sampled_tokens(self):
        from adaptive_simpo.modeling import batch_logp_sums, encode_pair, prompt_ids, stored_logp_sums
        for max_length, max_prompt, truncation in ((2048, 1024, "simpo"), (256, 128, "always"), (96, 48, "simpo")):
            for exclude_eos in (False, True):
                enc = dict(max_length=max_length, max_prompt=max_prompt, truncation=truncation)
                with torch.no_grad():
                    fwd = torch.stack(batch_logp_sums(self.model, self.rows, self.tok, device="cpu",
                                                      exclude_eos=exclude_eos, **enc)[:4], 1)
                used = 0
                for row, want in zip(self.rows, fwd):
                    got = stored_logp_sums(row, self.tok, exclude_eos=exclude_eos, **enc)
                    (ids, labels), _ = encode_pair(row, self.tok, chat_prompt=True, **enc)
                    cut = labels.count(-100) < len(prompt_ids(self.tok, row["prompt"]))
                    self.assertEqual(got is None, cut, (enc, exclude_eos))  # only a cut prompt is refused here
                    if got is not None:
                        used += 1
                        torch.testing.assert_close(torch.tensor(got, dtype=torch.float64), want.double(),
                                                   rtol=1e-4, atol=1e-3)
                if max_length == 2048:
                    self.assertEqual(used, len(self.rows))  # nothing cut: every pair from the stored logprobs
                if max_length == 96:
                    self.assertGreater(len(self.rows), used)  # long prompts cut: those need the forward pass
                    # answers cut to max_length - max_prompt are scored as prefix sums of the stored logprobs
                    self.assertGreater(used, 0)

    def test_refuses_tokens_the_encoding_does_not_reproduce(self):
        from adaptive_simpo.modeling import stored_logp_sums
        enc = dict(max_length=2048, max_prompt=1024, truncation="simpo")
        row = self.rows[0]
        self.assertIsNotNone(stored_logp_sums(row, self.tok, **enc))
        bad = dict(row, chosen_token_ids=row["chosen_token_ids"][:-1] + [151643])  # stopped on <|endoftext|>
        self.assertIsNone(stored_logp_sums(bad, self.tok, **enc))
        bad = dict(row, rejected_token_ids=row["rejected_token_ids"][:-1], rejected_logprobs=row["rejected_logprobs"][:-1])
        self.assertIsNone(stored_logp_sums(bad, self.tok, **enc))  # hit the length limit: no stop token
        bad = dict(row, prompt_token_ids=row["prompt_token_ids"][1:])  # prompt tokenized differently
        self.assertIsNone(stored_logp_sums(bad, self.tok, **enc))
        bad = dict(row, chosen_logprobs=row["chosen_logprobs"][:-1])
        self.assertIsNone(stored_logp_sums(bad, self.tok, **enc))
        self.assertIsNone(stored_logp_sums({k: row[k] for k in ("prompt", "chosen", "rejected")}, self.tok, **enc))

    def test_zeroparam_sigma0_from_stored_logprobs(self):
        import train
        tmp = Path(self.tmp.name)
        data = tmp / "stored.jsonl"
        mixed = self.rows[:7] + [dict(self.rows[7], logprob_model="another-model")]
        data.write_text("".join(json.dumps(r) + "\n" for r in mixed), encoding="utf-8")
        common = ["--model", str(self.model_dir), "--data", str(data), "--device", "cpu", "--no-bf16",
                  "--no-gradient-checkpointing", "--max-length", "256", "--max-prompt", "128", "--truncation", "simpo",
                  "--lr", "1e-3", "--margin", "zeroparam", "--zp-weight", "none", "--batch-size", "4",
                  "--checkpoint-every", "0", "--max-steps", "1"]
        train.main(common + ["--output", str(tmp / "stored")])
        train.main(common + ["--no-stored-logprobs", "--output", str(tmp / "forward")])
        a, b = (torch.load(tmp / d / "zp_base.pt") for d in ("stored", "forward"))
        self.assertEqual(a["n_other_model"], 1)
        self.assertEqual(a["n_stored"] + a["n_forward"], 8)
        self.assertGreater(a["n_stored"], 0)
        self.assertEqual((b["n_stored"], b["n_forward"]), (0, 8))
        torch.testing.assert_close(a["gaps"], b["gaps"], rtol=1e-4, atol=1e-4)
        self.assertAlmostEqual(a["sd"], b["sd"], places=4)
        summary = json.loads((tmp / "stored" / "margin_stats.json").read_text())
        self.assertEqual(summary["zp_base_n_stored"], a["n_stored"])
        self.assertAlmostEqual(summary["zp_sigma0"], a["sd"], places=6)


if __name__ == "__main__":
    unittest.main()
