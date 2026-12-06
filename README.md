# AdaptiveSimPO: Zero-Parameter SimPO

Ben Zeng, Yu Huang

Simple Preference Optimization (SimPO; Meng et al., 2024) trains a language model on preference pairs with a reward scale $\beta$ and a target gap $\gamma/\beta$. Selecting these values for a new model or dataset can require several fine-tuning runs, which is computationally expensive. **Zero-Parameter SimPO (Z0)** sets both before fine-tuning: it computes $\sigma_0$, the standard deviation of the starting model's training-pair gaps $\Delta$ in mean token log-probability, and sets $\beta=1/\sigma_0$ and $\gamma/\beta=\sigma_0$. Equivalently, Z0 measures each gap in units of $\sigma_0$, so its logit is the dimensionless $\Delta/\sigma_0-1$ and the target lies one initial standard deviation above zero.

On 1,860 Qwen3-0.6B test pairs, Z0 reached 70.00% accuracy, compared with 70.27% for the best of eleven SimPO settings evaluated on those pairs (paired difference −0.27 percentage points, 95% CI −1.61 to +1.08). Against that checkpoint, Z0's GPT-judged win rate (ties counted as half) was 56.8% on AlpacaEval prompts (53.7–59.8%) and 52.5% on Arena-Hard prompts (48.5–56.4%). On Qwen3-4B the paired difference in ranking accuracy between Z0 and SimPO was −3.39 percentage points (−5.47 to −1.35), but Z0's win rates against SimPO were 60.3% on AlpacaEval (57.0–63.5%) and 58.4% on Arena-Hard (54.2–62.4%).

## Method

### The SimPO gap

For a prompt $x_i$ with a preferred response $y_i^w$ and a rejected response $y_i^l$, define

$$
s_\theta(y\mid x)=\frac{1}{|y|}\log\pi_\theta(y\mid x),\qquad \Delta_i=s_\theta(y_i^w\mid x_i)-s_\theta(y_i^l\mid x_i).
$$

Here $|y|$ is the length of the response and $\Delta_i$ is measured in nats per token. A positive gap ranks the preferred response over the rejected one. With $\sigma$ the logistic sigmoid, the SimPO loss and its gradient are

$$
L_i=-\log\sigma\left(\beta\left(\Delta_i-\frac{\gamma}{\beta}\right)\right),\qquad
\nabla_\theta L_i=-\beta\thinspace\sigma(\gamma-\beta\Delta_i)\thinspace\nabla_\theta\Delta_i.
$$

The sigmoid weight falls to one half at $\Delta_i=\gamma/\beta$, and a larger $\beta$ makes the transition around that point steeper. The threshold and the transition width $1/\beta$ both have the units of $\Delta_i$, which suggests measuring each relative to a typical initial gap. The SimPO authors tuned both across settings: $\beta$ from 2 to 10 and $\gamma/\beta$ from 0.1 to 0.8.

### Z0 with a one-sigma target

Compute $\sigma_0$, the population standard deviation of the starting checkpoint's gaps over all training pairs, and keep it fixed throughout fine-tuning. With $z_i=\Delta_i/\sigma_0$, the normalized Z0 loss and its gradient are

$$
L_i=-\log\sigma(z_i-1),\qquad \nabla_\theta L_i=-\frac{1}{\sigma_0}\thinspace\sigma(1-z_i)\thinspace\nabla_\theta\Delta_i.
$$

In SimPO's notation $\beta=1/\sigma_0$ and $\gamma=1$, so the target gap is $\gamma/\beta=\sigma_0$. For Qwen3-0.6B, $\sigma_0=0.197$ nats per token gives an effective $\beta$ of 5.1; for Qwen3-4B, $\sigma_0=0.076$ gives $\beta=13.1$ and a target of 0.076, both outside the ranges of settings reported in the SimPO paper. Measuring gaps in units of $\sigma_0$ adapts the loss to how dispersed the starting model's gaps are, which differs across models. The target of one unit is a convention: under the weight $\sigma(1-z_i)$, a tied pair receives 0.73, a pair at the target 0.50 and a pair three units above zero 0.12, so the update fades once a pair's gap exceeds one standard deviation $\sigma_0$.

![Gradient weight against the gap in units of sigma_0](assets/z0_weights.png)

Gradient weight against the gap $\Delta/\sigma_0$. Dashed lines mark each loss's target $\gamma/\beta$, where the weight is 1/2. SimPO at $\gamma/\beta=0.5$ places its target at $2.5\sigma_0$ on Qwen3-0.6B and at $6.6\sigma_0$ on Qwen3-4B.

### Implementation

`train.py --margin zeroparam` (the default; variant name `zeroparam-sd-inner`) uses the mean log-probability difference $\Delta$ as the gap. Before the first update it computes the starting model's gaps on every training pair, takes their population standard deviation as $\sigma_0$ and saves both in `OUTPUT/zp_base.pt`, so a resumed run reuses them. The training loss is $c\thinspace\sigma_0\thinspace\mathrm{softplus}(1-\Delta_i/\sigma_0)$ averaged over the batch, where $c$ is `--beta` (2 for the Qwen3-0.6B runs, 1 for Qwen3-4B); it cancels in $\Delta/\sigma_0$ and only rescales the gradient, and with gradient-norm clipping at 1 it does not change the update once the norm exceeds 1 (in a check on Qwen3-0.6B, all 30 updates were clipped, with pre-clip norms of 6.7–31). The loss is a sum over pairs, so `--micro-batch` splits each batch into chunks for the forward and backward passes, with the same gradient as one pass.

Following SimPO's on-policy instruction-tuned setup, the responses are sampled from the starting checkpoint before fine-tuning, so the starting gaps can come at no extra forward-pass cost: `onpolicy/decode.py` stores the log-probability of every sampled token (vLLM's raw log-probabilities, before temperature and top-k/top-p), `onpolicy/annotate.py` keeps them for the chosen and rejected responses, and `train.py` takes a pair's starting gap from them whenever the training encoding reproduces the sampled tokens. Only the remaining pairs get a forward pass (`--no-stored-logprobs` runs it on all of them). For Qwen3-4B the stored values covered 3,254 of the 3,618 training pairs; the Qwen3-0.6B data were generated before we stored them, so all 3,832 starting gaps came from a scoring pass.

The defaults of `train.py` are the reported setup (full fine-tuning, batches of 128 pairs in micro-batches of 16, learning rate $3\times10^{-5}$ with warm-up and cosine decay, SimPO truncation, the on-policy training pairs); `--lora` trains LoRA adapters instead. Each step logs the batch's gap mean and standard deviation, the share of misranked pairs, the mean gradient weight and its share on misranked pairs, $\sigma_0$ (`zp_sigma0`), the unscaled negative log-likelihood (`zp_nll`) and the gradient norm before clipping. The SimPO baseline is `--margin fixed --gamma G --beta B` (variant `fixed-g<G>`, or `simpo-b<B>-fixed-g<G>` when $\beta\ne2$).

## Experimental setup

| Setting | Value |
|---|---|
| Models | Qwen3-0.6B and Qwen3-4B, all parameters, thinking disabled, following SimPO's instruct setting |
| Preference pairs | For each UltraFeedback prompt, five answers from the corresponding starting checkpoint (temperature 0.7, top-p 0.8, top-k 20, as the Qwen3 model cards recommend for non-thinking mode); ArmoRM-Llama3-8B-v0.1 scores them and the highest-scoring answer is paired with the lowest-scoring one. Prompts with five identical answers are dropped. Sampling takes place once, before training |
| Data sizes | Qwen3-0.6B: 4,096 training prompts give 3,832 pairs, the 2,000 UltraFeedback test prompts give 1,860 pairs. Qwen3-4B: 3,618 and 1,772 pairs. There is no separate development set |
| Training | AdamW with bf16 weights and fp32 master weights, batch 128 pairs, one epoch (30 updates for 0.6B with micro-batches of 16, 29 for 4B with micro-batches of 8), seed 42, 10% linear warm-up then cosine decay, gradient-norm clipping at 1 |
| Lengths | SimPO's truncation rule: if the prompt and the longer response exceed 1,024 tokens, keep the last 512 prompt tokens; if still too long, cut each response to 512 tokens |
| Compute | One NVIDIA L4 (24 GB) for Qwen3-0.6B, one NVIDIA A100 (40 GB) for Qwen3-4B. One epoch of SimPO took about 0.74 and 0.72 GPU-hours, including checkpoint saving and in-trainer evaluation |
| 0.6B comparison | At $\beta=2$, nine SimPO settings crossing $\gamma\in\lbrace0.5,1,1.5\rbrace$ with learning rates $\lbrace1,2,3\rbrace\times10^{-5}$ (best: $\gamma=1$ at $3\times10^{-5}$); then, at that learning rate and $\gamma/\beta=0.5$, $\beta\in\lbrace5,10\rbrace$. Of the eleven, $\beta=5$, $\gamma=2.5$ had the highest test accuracy and is the generation comparator. Z0 at $3\times10^{-5}$ |
| 4B comparison | SimPO $\beta=2$, $\gamma=1$, which had its highest test accuracy at $5\times10^{-5}$ among five learning rates from $3\times10^{-6}$ to $8\times10^{-5}$; Z0 at the same learning rate |
| Ranking accuracy | A pair is correct if the preferred answer has the higher mean token log-probability. Paired 95% bootstrap intervals over test pairs and exact McNemar p-values, both treating the selected SimPO checkpoint as fixed |
| Generation | All 805 AlpacaEval prompts (one also appears in training and is excluded, leaving 804) and the 500 Arena-Hard v0.1 prompts, same sampling as the data, at most 2,048 new tokens |
| Judge | GPT-6.2-Sol (low reasoning effort) through the Codex CLI (`research/llm_judge.py`), anonymized answers in both orders: a Z0 win requires both judgments to favor Z0, a loss both to favor SimPO, everything else is a tie counted as half a win. Win rate $(W+0.5T)/N$ with a 95% bootstrap interval over prompts; order agreement is the share of prompts on which the two judgments agreed |

The comparators are selected on the test pairs, which favors the baseline. The win rates are local comparisons with one judge, not official AlpacaEval 2 or Arena-Hard scores.

## Results

### Qwen3-0.6B

Z0 ranked 70.00% of the test pairs correctly, 0.27 percentage points below the selected SimPO baseline (95% CI −1.61 to +1.08).

| Method | $\gamma/\beta$ | Accuracy | Diff. (pp) | 95% CI | p |
|---|---:|---:|---:|---:|---:|
| Starting model | — | 54.03% | −16.24 | (−19.25, −13.28) | <0.001 |
| SimPO $\beta=2$, $\gamma=0.5$ | 0.25 | 69.09% | −1.18 | (−2.63, +0.22) | 0.11 |
| SimPO $\beta=2$, $\gamma=1$ | 0.50 | 69.57% | −0.70 | (−2.10, +0.81) | 0.38 |
| SimPO $\beta=2$, $\gamma=1.5$ | 0.75 | 68.82% | −1.45 | (−2.96, +0.16) | 0.079 |
| **SimPO $\beta=5$, $\gamma=2.5$** (selected) | 0.50 | **70.27%** | — | — | — |
| SimPO $\beta=10$, $\gamma=5$ | 0.50 | 69.03% | −1.24 | (−2.58, +0.22) | 0.088 |
| **Z0** ($\beta=1/\sigma_0=5.1$) | 0.20 | **70.00%** | −0.27 | (−1.61, +1.08) | 0.76 |

The table shows the five SimPO settings trained at $3\times10^{-5}$, the learning rate used for Z0. Differences are in percentage points from SimPO $\beta=5$, $\gamma=2.5$.

![Paired accuracy differences](assets/ranking_diffs.png)

In the blind generation comparison, Z0's win rate against the selected checkpoint was 56.8% on AlpacaEval and 52.5% on Arena-Hard; the Arena-Hard interval includes 50%.

| Prompt set | W / T / L (Z0) | Win rate | 95% CI | Order agreement |
|---|---:|---:|---:|---:|
| AlpacaEval (804 judged) | 380 / 153 / 271 | **56.8%** | 53.7%–59.8% | 85.0% |
| Arena-Hard (500) | 219 / 87 / 194 | 52.5% | 48.5%–56.4% | 84.2% |

### Qwen3-4B

At a learning rate of $5\times10^{-5}$, Z0 ranked 64.56% of the test pairs correctly, 3.39 percentage points below SimPO (95% CI −5.47 to −1.35). Its win rate against SimPO was 60.3% on AlpacaEval and 58.4% on Arena-Hard, and both 95% intervals lie above 50%.

| Method | $\gamma/\beta$ | Accuracy | Diff. (pp) | 95% CI | p |
|---|---:|---:|---:|---:|---:|
| Starting model | — | 53.56% | −14.39 | (−17.10, −11.51) | <0.001 |
| **SimPO $\beta=2$, $\gamma=1$** | 0.50 | **67.95%** | — | — | — |
| **Z0** ($\beta=1/\sigma_0=13.1$) | 0.08 | 64.56% | −3.39 | (−5.47, −1.35) | 0.001 |

| Prompt set | W / T / L (Z0) | Win rate | 95% CI | Order agreement |
|---|---:|---:|---:|---:|
| AlpacaEval (804 judged) | 449 / 72 / 283 | **60.3%** | 57.0%–63.5% | 91.7% |
| Arena-Hard (500) | 266 / 52 / 182 | **58.4%** | 54.2%–62.4% | 89.6% |

![Training curves](assets/training.png)

Training curves on Qwen3-0.6B (learning rate $3\times10^{-5}$, top) and Qwen3-4B ($5\times10^{-5}$, bottom). Left: batch mean $\Delta/\sigma_0$, with each method's target (dashed; SimPO's $\gamma/\beta=0.5$ is $2.5\sigma_0$ on 0.6B and $6.6\sigma_0$ on 4B). Middle: batch accuracy. Right: mean gradient weight. On 0.6B the SimPO curve is $\beta=2$, $\gamma=1$, the best setting of the $\beta=2$ stage; the training log of $\beta=5$, $\gamma=2.5$ was not kept.

![Test-gap densities](assets/test_gaps.png)

Density of the test gaps $\Delta/\sigma_0$, truncated to $[-5,10]$, for the starting model, the SimPO comparator and Z0. The standard deviation of the test gaps is $6.5\sigma_0$ for SimPO and $5.2\sigma_0$ for Z0 on 0.6B, and $12.5\sigma_0$ and $3.7\sigma_0$ on 4B.

On Qwen3-0.6B the batch mean gaps of Z0 and SimPO moved almost together, while Z0's gradient weights fell lower. On Qwen3-4B the two methods ranked similar fractions of each batch correctly, but SimPO kept pushing the batch mean gap toward its target of $6.6\sigma_0$, while Z0 leveled off near its target of one $\sigma_0$. A larger target keeps rewarding pairs that are already well separated, so SimPO pushed its gaps further apart and ranked more test pairs correctly. Separating responses this far, however, can fit the preference labels at the expense of answer quality, consistent with the judge's preference for Z0. Z0's target of one initial standard deviation instead acts as a conservative estimate of how far the gaps need to separate, set from the starting model's gap distribution rather than by searching over fine-tuning runs.

![Generation outcomes](assets/generation_wtl.png)

### Answer length

On Qwen3-0.6B, Z0's answers were longer than SimPO's on average (mean 177 vs. 146 tokens on AlpacaEval, 321 vs. 245 on Arena-Hard). On Qwen3-4B, Z0's answers were longer on Arena-Hard (mean 527 vs. 403 tokens), but on AlpacaEval its mean matched SimPO's (284 vs. 288). Fewer than 2% of answers reached the 2,048-token limit.

![Answer length and win rate](assets/answer_length.png)

*Top: cumulative distribution of generated tokens (dotted: ten tokens). Bottom: Z0's win rate by log length ratio in sextile groups with 95% bootstrap intervals; line: linear fit; diamond: fitted score at equal length, with a 95% interval from refitting the regression on bootstrap samples of prompts.*

We regressed each prompt's score on the log ratio of Z0 to SimPO answer lengths. All four slopes were positive: Z0 tended to score higher when its answer was longer relative to SimPO's. The fitted win rate at equal length was:

| Model | AlpacaEval | Arena-Hard |
|---|---:|---:|
| Qwen3-0.6B | 56.1% (53.0–59.2%) | 50.5% (46.6–54.5%) |
| Qwen3-4B | 67.1% (63.8–70.3%) | 63.1% (59.2–67.0%) |

## Conclusion

The spread of the starting model's preference gaps supplies a scale and a target for SimPO before the first update. On Qwen3-0.6B, Z0 came within 0.27 percentage points of the highest ranking accuracy in the eleven-setting search; on Qwen3-4B, its accuracy was 3.39 percentage points below SimPO's at the same learning rate. On 0.6B Arena-Hard, Z0's observed win rate was 52.5% and its fitted win rate at equal answer length 50.5%. On 0.6B AlpacaEval and both 4B prompt sets, the observed and fitted win rates were above 50%.

### Limitations

- **Training variability.** We trained one seed per configuration due to limited computational resources; our intervals do not cover variation across training runs.
- **Scope.** We studied two model sizes, 0.6B and 4B, which are small by current standards, and one training prompt dataset whose preference pairs were all labeled by a single reward model.
- **Generation evaluation.** One language model judged the answers, and we did not independently verify their factual accuracy. Our length adjustment is a regression on the observed lengths, not a controlled comparison.
- **Margin choice.** We set the target at one $\sigma_0$ by convention, without establishing theoretically or empirically which multiple of $\sigma_0$ works best.

### Related work

DPO (Rafailov et al., 2023) learns from preference pairs through a closed-form reward under KL regularization with a frozen reference policy; SimPO, CPO and ORPO dispense with the reference. Methods that adjust the scale or the margin during training from batch statistics, such as β-DPO (a per-batch $\beta$), γ-PO (larger margins for pairs with larger reward gaps) and AMaPO (instance-wise margins), add hyperparameters of their own. Z0 instead fixes both from one statistic of the starting model before training.

Run directories (local, under `outputs/`): `run-full-onpolicy-bs128-lrgrid-ep1-seed42-L1024-simpo-20261129` (the $\beta=2$ grid), `run-full-onpolicy-bs128-lr3e-05-ep1-seed42-L1024-simpo-b5-20261202` and `-b10-20261202` ($\beta=5$, 10), `run-full-onpolicy-bs128-lr3e-05-ep1-seed42-L1024-simpo-zpsd-20261201` (Z0), `judge-full-sd/` (0.6B generations and judgements); `run-full-onpolicy-q4b-bs128-lrgrid-ep1-seed42-L1024-simpo-qwen3-4b` and `gen-q4b-full-20261203/` (Qwen3-4B). `research/plot_readme_figures.py` draws the figures in `assets/` from the numbers above.

## Setup

The experiments ran on a Linux GPU machine (Google Cloud, one NVIDIA L4 or A100). `cloud/setup.sh` creates `.venv` (Python 3.14 via uv, the versions in `requirements.txt`), downloads Qwen3-0.6B into `models/`, checks CUDA and runs the unit tests; `cloud/GUIDE.md` (in Chinese: `cloud/GUIDE.zh.md`) walks through creating the machine, building the data, training, resuming and judging. The official UltraFeedback-binarized Parquet files go in `data/ultrafeedback_binarized/`, and `prepare_data.py` builds the prompt files from them.

```bash
bash cloud/setup.sh
.venv/bin/python prepare_data.py
```

GPT judging runs locally through the Codex desktop app (Windows):

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.12.1+cu130" --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

```bash
# Tests (loss formulas and gradients, stored log-probabilities, truncation, CPU end-to-end runs with a tiny Qwen3)
.venv/bin/python -m unittest discover -s tests -t . -v

# On-policy pairs: five samples per prompt with vLLM, ArmoRM scores, highest / lowest kept
# (writes data/uf_onpolicy_train4096.jsonl and data/uf_onpolicy_test2000.jsonl)
bash cloud/onpolicy.sh

# Train SimPO (beta=2, gamma=1) and Z0, score them on the test pairs, generate on AlpacaEval and
# Arena-Hard; the defaults of cloud/run.sh and train.py are the reported setup
bash cloud/run.sh --attn flash_attention_2

# The SimPO grid of the 0.6B comparison
bash cloud/run.sh --lr "1e-5 2e-5 3e-5" --variants "fixed:0.5 fixed:1 fixed:1.5" --alpaca 0 --arena 0
bash cloud/run.sh --beta 5 --variants "fixed:2.5" --alpaca 0 --arena 0
bash cloud/run.sh --beta 10 --variants "fixed:5" --alpaca 0 --arena 0
```

`cloud/onpolicy.sh` and the defaults of the scripts use Qwen3-0.6B. For another starting model (the Qwen3-4B runs) pass `--model` to `onpolicy/decode.py`, `generate.py` and, through `EXTRA_TRAIN_ARGS`, to `train.py`.

`cloud/run.sh` trains every variant (`fixed:<γ>`, `zeroparam`; with several `--lr` values each variant is trained at each, named `<variant>-lr<LR>`), scores them on the test pairs, picks the fixed variant with the highest test accuracy as the baseline, generates answers for it and for the best Z0 model, and packs the run directory as `outputs/<run>.tar.gz` (without model weights). A rerun with the same `--run-dir` skips finished variants and resumes an interrupted one from its last checkpoint. Judge the generations locally:

```powershell
.\.venv\Scripts\python.exe research\llm_judge.py outputs\<run>\generations-ae805-seed42-g16-t0.7-p0.8-k20 --variant zeroparam-sd-inner --baseline fixed-g1 --model gpt-6.2-sol --effort low
```

The scripts can also be run on their own (see `--help` on each), for example:

```bash
.venv/bin/python train.py --output outputs/custom/z0                                  # Z0
.venv/bin/python train.py --margin fixed --gamma 1 --output outputs/custom/fixed-g1   # SimPO, beta 2
```

Custom data is UTF-8 JSONL with one pair per line, `{"prompt": "...", "chosen": "...", "rejected": "..."}`. A string prompt is wrapped as a user message in the chat template; a message list is used as is. Pairs written by `onpolicy/annotate.py` also carry the sampled token ids and log-probabilities, which `train.py` uses for $\sigma_0$.

## Data

| File | Contents |
|---|---|
| `data/ultrafeedback_binarized/{train,test}_prefs-00000-of-00001.parquet` | The official [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) splits: 61,135 and 2,000 pairs (local only) |
| `data/uf_train4096.jsonl` | 4,096 `train_prefs` pairs, seed 42, whose prompts are the training prompts (local only; `prepare_data.py`) |
| `data/uf_test2000.jsonl` | All 2,000 `test_prefs` pairs, whose prompts are the test prompts; no prompt is shared with the training prompts (local only) |
| `data/uf_onpolicy_train4096.jsonl`, `data/uf_onpolicy_test2000.jsonl` | The on-policy pairs (3,832 and 1,860) with all five scored responses per prompt (local only; `cloud/onpolicy.sh`) |
| `data/uf_onpolicy_q4b_{train4096,test2000}.jsonl` | The Qwen3-4B pairs (3,618 and 1,772), built the same way (local only) |
| `data/onpolicy/` | The per-seed samples (local only) |
| `data/uf_original_train.jsonl`, `data/uf_original_test.jsonl` | 256 and 64 off-policy pairs kept in the repository for the tests |
| `data/alpaca_eval_gpt4_baseline.json` | The 805 AlpacaEval instructions with their GPT-4 reference answers |
| `data/arena-hard-v0.1/question.jsonl` | The 500 Arena-Hard v0.1 questions from `lm-sys/arena-hard-auto` (local only) |

## Repository layout

| Path | Contents |
|---|---|
| `adaptive_simpo/margins.py` | The Z0 and fixed-margin losses (`pair_losses`, `margin_loss` with gradient-weight statistics, `simpo_loss`) |
| `adaptive_simpo/rewards.py` | The SimPO reward gap (`reward_gap`) |
| `adaptive_simpo/modeling.py` | Chat templating and truncation, summed and length-normalized response log-probabilities (answer positions only, chunked through `lm_head`), the starting gaps from stored sampling log-probabilities (`stored_logp_sums`), model loading for LoRA adapters and full models |
| `adaptive_simpo/optim.py` | AdamW on fp32 master weights of a bf16 model, optionally in CPU memory |
| `adaptive_simpo/evalcache.py` | Cache of a trained model's log-probabilities on evaluation pairs (`train.py --eval-data`) |
| `onpolicy/decode.py`, `onpolicy/annotate.py` | On-policy sampling (vLLM) and reward-model annotation into preference pairs |
| `prepare_data.py` | Builds the prompt and pair files from the official Parquet splits |
| `train.py` | Trains one variant (Z0 or fixed-margin SimPO); writes the weights, `metrics.jsonl`, `margin_stats.json`, `training_args.json`, and resumable checkpoints |
| `score_pairs.py` | Pairwise accuracy of the trained models and the starting model on a pair file |
| `generate.py` | Samples answers of several models on the same prompts, cached per prompt group |
| `summarize.py` | Collects a run into `RUN/results.md` |
| `cloud/` | `setup.sh`, `onpolicy.sh` and `run.sh` for the GPU machine; `watchdog.ps1`, `startup-script.sh` and `autoresume.example.sh` restart a preempted Spot VM and resume the run; `len_probe.py` measures memory and time per step; `GUIDE.md` and `GUIDE.zh.md` (step-by-step guide in English and Chinese) |
| `research/` | `llm_judge.py` (blind two-order judging through the Codex CLI), `lc_winrate.py` (length-controlled win rate of a judged comparison), `add_reference.py` (adds reference or external answers to a generation directory), `devtest_scores.py` (test accuracy and paired comparisons with a baseline) |
| `tests/` | Unit tests for the losses and gradients, stored log-probabilities, truncation, the optimiser, baseline selection, and CPU end-to-end runs with a tiny random Qwen3 |
| `assets/` | The figures in this README |
| `models/`, `outputs/`, `.venv/` | Local only (git-ignored): model weights, experiment outputs, the Python environment |

## References

- Yu Meng, Mengzhou Xia, Danqi Chen. *SimPO: Simple Preference Optimization with a Reference-Free Reward.* NeurIPS 2024. [arXiv:2405.14734](https://arxiv.org/abs/2405.14734)
- Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
- Haoran Xu et al. *Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine Translation* (CPO). ICML 2024. [arXiv:2401.08417](https://arxiv.org/abs/2401.08417)
- Jiwoo Hong, Noah Lee, James Thorne. *ORPO: Monolithic Preference Optimization without Reference Model.* [arXiv:2403.07691](https://arxiv.org/abs/2403.07691)
- Junkang Wu et al. *β-DPO: Direct Preference Optimization with Dynamic β.* NeurIPS 2024. [arXiv:2407.08639](https://arxiv.org/abs/2407.08639)
- Jie Sun et al. *Robust Preference Optimization via Dynamic Target Margins* (γ-PO). Findings of ACL 2025. [arXiv:2506.03690](https://arxiv.org/abs/2506.03690)
- Ruibo Deng, Duanyu Feng, Wenqiang Lei. *AMaPO: Adaptive Margin-attached Preference Optimization for Language Model Alignment.* AAAI 2026. [arXiv:2511.09385](https://arxiv.org/abs/2511.09385)
- Ganqu Cui et al. *UltraFeedback: Boosting Language Models with Scaled AI Feedback.* ICML 2024. [arXiv:2310.01377](https://arxiv.org/abs/2310.01377)
- Yann Dubois et al. *Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators.* COLM 2024. [arXiv:2404.04475](https://arxiv.org/abs/2404.04475)
- Tianle Li et al. *From Crowdsourced Data to High-Quality Benchmarks: Arena-Hard and BenchBuilder Pipeline.* [arXiv:2406.11939](https://arxiv.org/abs/2406.11939)
- An Yang et al. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
