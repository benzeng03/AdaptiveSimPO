"""train.py with --margin median / zscore, --k-het and --k-grad: the two-pass --micro-batch run reproduces the one-pass run."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from tests.test_sft_adapt import ROWS, TOKENIZER, tiny


@unittest.skipUnless((TOKENIZER / "tokenizer.json").exists(), "needs the Qwen3-0.6B tokenizer")
class MedianHetTrainingTests(unittest.TestCase):
    def test_micro_batch_matches_one_pass(self):
        import train
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model_dir, _ = tiny(tmp)
            data = tmp / "train.jsonl"
            data.write_text("\n".join(ROWS.read_text(encoding="utf-8").splitlines()[:16]), encoding="utf-8")
            common = ["--model", str(model_dir), "--data", str(data), "--device", "cpu", "--no-bf16",
                      "--no-gradient-checkpointing", "--batch-size", "8", "--max-length", "256",
                      "--max-prompt", "128", "--lr", "1e-3", "--checkpoint-every", "0"]
            for extra, variant, keys in ((["--margin", "median"], "median", ("median",)),
                                         (["--k-het", "0.3"], "calibrated-het0.3",
                                          ("calib_k", "calib_k_pair_mean", "calib_k_pair_max")),
                                         (["--k-center", "median"], "calibrated-median", ("calib_k", "median")),
                                         (["--k-grad"], "calibrated-kgrad", ("calib_k", "calib_nll", "scale_push")),
                                         (["--k-grad", "--k-center", "median"], "calibrated-kgrad-median",
                                          ("calib_k", "calib_nll", "median", "scale_push")),
                                         (["--margin", "zscore"], "zscore", ("calib_nll", "scale_push"))):
                one, two = tmp / f"{variant}-1", tmp / f"{variant}-2"
                train.main(common + extra + ["--output", str(one)])
                train.main(common + extra + ["--micro-batch", "3", "--output", str(two)])
                self.assertEqual(json.loads((one / "margin_stats.json").read_text())["variant"], variant)
                m1 = [json.loads(l) for l in (one / "metrics.jsonl").read_text().splitlines()]
                m2 = [json.loads(l) for l in (two / "metrics.jsonl").read_text().splitlines()]
                self.assertEqual(len(m1), 2)
                for a, b in zip(m1, m2):
                    for key in ("loss", "gamma_mean", "weight_mean") + keys:
                        self.assertTrue(math.isclose(a[key], b[key], rel_tol=1e-3, abs_tol=1e-4),
                                        f"{variant} {key}: {a[key]} vs {b[key]}")
            with self.assertRaises(SystemExit):  # k_het needs the calibrated margin
                train.main(common + ["--margin", "fixed", "--k-het", "0.3", "--output", str(tmp / "bad")])


if __name__ == "__main__":
    unittest.main()
