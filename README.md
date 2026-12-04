# AdaptiveSimPO: Zero-Parameter SimPO

Ben Zeng, Yu Huang

SimPO (Meng et al., 2024) trains a policy to rank a preferred response above a rejected one with a logistic loss on the difference of their length-normalized log-likelihoods, scaled by $\beta$ and shifted by a target margin $\gamma$. Both are tuned by grid search, and their best values change from one model and dataset to the next. **Zero-Parameter SimPO (Z0)** removes that search. It measures the log-likelihood gap in units of $\sigma_0$, the standard deviation of the starting model's gaps over the training pairs (computed once, before training), and places the margin at one such standard deviation: the loss is $-\log\sigma(\Delta/\sigma_0-1)$. In SimPO's terms Z0 sets $\beta=1/\sigma_0$ and $\gamma/\beta=\sigma_0$ from the data.

With full fine-tuning of Qwen3-0.6B on on-policy UltraFeedback pairs, Z0 reaches 70.00% pairwise accuracy on 1,860 held-out pairs, compared with 70.27% for the highest-scoring of eleven SimPO settings on those same pairs (paired difference −0.27 percentage points, 95% CI −1.61 to +1.08, exact McNemar p = 0.76). The interval and test treat the selected comparator as fixed. In blind pairwise comparisons judged by GPT-6.2-Sol, Z0's answers are preferred to that setting's on the full AlpacaEval set (win rate 56.8%, 95% CI 53.7–59.8%), have a win rate of 52.5% on Arena-Hard v0.1 (95% CI 48.5–56.4%), and are preferred to those of SimPO at its default $\beta=2$ on both (63.0% and 62.8%). On Qwen3-4B the picture is mixed: at the same learning rate Z0 is up to 3.4 points less accurate than SimPO, but at the learning rate where each is best without degenerate generations, Z0's answers win 80.5% on AlpacaEval and 75.6% on Arena-Hard.

## Method

### SimPO

For a prompt $x$ with preferred response $y^w$ and rejected response $y^l$, let

$$
\Delta=\frac{1}{|y^w|}\log\pi_\theta(y^w\mid x)-\frac{1}{|y^l|}\log\pi_\theta(y^l\mid x)
$$

be the difference in mean token log-probability ($|y|$ is the number of response tokens), so $\Delta>0$ means the pair is ranked correctly; $\Delta_i$ is the gap of pair $i$. SimPO minimizes

$$
L_{\mathrm{SimPO},i}=-\log\sigma(\beta\Delta_i-\gamma)=-\log\sigma\left(\beta\left(\Delta_i-\frac{\gamma}{\beta}\right)\right),
\qquad
\sigma(a)=\frac{1}{1+e^{-a}},
$$

with gradient

$$
\nabla_\theta L_{\mathrm{SimPO},i}=-\beta\thinspace w_i\thinspace\nabla_\theta\Delta_i,\qquad w_i=\sigma(\gamma-\beta\Delta_i).
$$

The logit compares the gap, in nats per token, with a threshold $\gamma/\beta$ and expresses the difference in a unit $1/\beta$. Both are in the units of $\Delta$, whose spread changes with the model and the data, so their best values change with the setting and the grid search has to be repeated. The SimPO authors tune $\gamma$ through the ratio $\gamma/\beta$, and the values they select range over $\beta\in[2,10]$ and $\gamma/\beta\in[0.1,0.8]$.

### Z0

Before training, compute the gaps $\Delta^{(0)}_j$ of the starting model on all training pairs (one forward pass without gradients) and let $\sigma_0$ be their standard deviation. With $z_i=\Delta_i/\sigma_0$, Z0 minimizes

$$
L_{\mathrm{Z0},i}=-\log\sigma(z_i-1)=-\log\sigma\left(\frac{1}{\sigma_0}\left(\Delta_i-\sigma_0\right)\right),
$$

with gradient

$$
\nabla_\theta L_{\mathrm{Z0},i}=-\frac{1}{\sigma_0}\thinspace w_i\thinspace\nabla_\theta\Delta_i,\qquad w_i=\sigma(1-z_i).
$$

In SimPO's terms, Z0 sets $\beta=1/\sigma_0$ and $\gamma/\beta=\sigma_0$: both come from one statistic of the data instead of a search. In our setting $\sigma_0=0.197$ nats per token, so $\beta=5.1$ and $\gamma/\beta=0.20$, inside the range SimPO reports. $\sigma_0$ is frozen for the whole run. As training separates the pairs, $z_i$ grows and $w_i$ decays, so well-separated pairs receive progressively smaller weights. With on-policy pairs the starting model has almost no preference between its own two responses (mean gap on the training pairs: −0.002), so the statistic uses only the spread of the gaps, not their mean.

**β-consistency and a dimensionless gap.** Implementations of SimPO score a response as $\frac{\beta}{|y|}\log\pi_\theta(y\mid x)$, so the gap is $r=\beta\Delta$ and its starting spread is $\beta\sigma_0$. The ratio

$$
\frac{r}{\mathrm{SD}(r^{(0)})}=\frac{\beta\Delta}{\beta\thinspace\mathrm{SD}(\Delta^{(0)})}=z
$$

does not depend on $\beta$, or on any positive rescaling of the score: $z$ is the gap measured in starting-model standard deviations, so the normalized loss is invariant. The training code multiplies this loss by the initial reward-gap standard deviation, which scales the gradient by a constant. In our runs every update was clipped to norm 1 (pre-clip norms 6.7–31 at $\beta=2$, which halve at $\beta=1$ and stay above 1), so positive rescalings for which both norms exceed the threshold give the same clipped gradient in exact arithmetic.

**A one-sigma margin.** The constant 1 places the margin at one standard deviation of the starting gaps: the loss asks the preferred response to beat the rejected one by more than a typical starting-model fluctuation. It is also the half-weight point: $w=\sigma(1-z)$ is 0.73 at $z=0$, exactly 1/2 at $z=1$ and 0.12 at $z=3$, giving progressively smaller weights as the gap grows. We fixed the one-sigma multiplier by convention.

### Implementation

`train.py --margin zeroparam` (the default; variant name `zeroparam-sd-inner`) uses the plain mean log-probability difference $\Delta$ as the gap (`--beta` defaults to 1 here; any other value is accepted and cancels in $\Delta/\sigma_0$). Before the first update it computes the starting model's gaps on every training pair, takes their population standard deviation as $\sigma_0$ and saves both in `OUTPUT/zp_base.pt`, so a resumed run reuses them. The loss is $\sigma_0\thinspace\mathrm{softplus}(1-\Delta_i/\sigma_0)$ averaged over the batch: multiplying by the constant $\sigma_0$ puts the gradient weights $w_i=\sigma(1-\Delta_i/\sigma_0)$ on the same scale as fixed-margin SimPO. The loss is a sum over pairs, so `--micro-batch` simply splits each batch into chunks for the forward and backward passes, with the same gradient as one pass.

For on-policy data the pass that computes $\sigma_0$ is mostly free: `onpolicy/decode.py` stores the log-probability of every sampled token under the sampling model (vLLM's raw log-probabilities, before temperature and top-$k$/top-$p$), `onpolicy/annotate.py` keeps them for the chosen and rejected responses, and `train.py` takes a pair's starting gap from them whenever the training encoding reproduces the sampled tokens (the prompt is not cut, and the response re-tokenizes to the sampled tokens and ends on the `<|im_end|>` that training appends, or is cut before it). Only the remaining pairs get a forward pass; `--no-stored-logprobs` runs it on all of them.

Each step logs the batch's gap mean and standard deviation, the share of misranked pairs, the mean gradient weight and its share on misranked pairs, $\sigma_0$ (`zp_sigma0`), the unscaled negative log-likelihood (`zp_nll`) and the gradient norm before clipping. `margin_stats.json` stores the training averages, $\sigma_0$ and the median, MAD and SD of the starting gaps.

`train.py` also trains the baselines: fixed-margin SimPO (`--margin fixed --gamma G --beta B`, variant `fixed-g<G>`, or `simpo-b<B>-fixed-g<G>` when $\beta\ne2$) and DPO (`--reward dpo --margin fixed --gamma 0`, variant `dpo-fixed-g0`, $\beta=0.1$; the reference is the starting model, kept as a frozen copy under full fine-tuning or as the model with its LoRA adapter disabled).

## Experiment

| Setting | Value |
|---|---|
| Policy | Qwen3-0.6B, all 596M parameters, thinking disabled; bf16 with fp32 master weights (AdamW moments and masters in CPU memory), FlashAttention-2, gradient checkpointing |
| Training pairs | On-policy: for each of 4,096 UltraFeedback `train_prefs` prompts the starting model samples five responses (seeds 13, 21, 42, 79, 100; temperature 0.7, top-p 0.8, top-k 20, as the Qwen3-0.6B model card suggests; at most 4,096 new tokens, vLLM), ArmoRM-Llama3-8B-v0.1 scores them, and the highest- and lowest-scoring responses form a pair. Prompts whose five responses are identical are dropped: 3,832 pairs |
| Test pairs | The same procedure on all 2,000 `test_prefs` prompts: 1,860 pairs. There is no separate development set |
| Compute | One NVIDIA L4 for Qwen3-0.6B and one NVIDIA A100 (40 GB) for Qwen3-4B. Representative one-epoch SimPO runs took 0.74 and 0.72 GPU-hours respectively, including checkpoint saving and in-trainer evaluation. |
| Optimisation | Batch 128 pairs (micro-batches of 16), one epoch (30 updates), learning rate $3\times10^{-5}$ with 10% linear warm-up and cosine decay, gradient-norm clipping at 1, seed 42 |
| Lengths | SimPO's truncation rule: nothing is cut unless the prompt plus the longer response exceeds 1,024 tokens; then the prompt keeps its last 512 tokens and, if still too long, both responses are cut to 512 |
| Baselines | SimPO in two stages: at $\beta=2$, $\gamma\in\lbrace0.5,1,1.5\rbrace$ and learning rates $\lbrace1,2,3\rbrace\times10^{-5}$ (best: $\gamma=1$ at $3\times10^{-5}$); then, at that learning rate and $\gamma/\beta=0.5$, $\beta\in\lbrace5,10\rbrace$. Of the eleven settings $\beta=5$, $\gamma=2.5$ has the highest test accuracy and is the "best of the grid". Both stages select on the test pairs, which favours the baseline. DPO with $\beta=0.1$ |
| Ranking accuracy | Share of test pairs whose preferred response has the higher mean token log-probability (for DPO, the higher implicit reward). Paired differences with a 95% bootstrap interval over pairs and an exact McNemar test |
| Generation | All 805 AlpacaEval prompts (one also appears among the training prompts and is excluded from judging, leaving 804) and the 500 Arena-Hard v0.1 prompts, same sampling as the data, at most 2,048 new tokens, 16 prompts per sampling seed; both policies use the same seed per prompt group |
| Generation check | Used to choose learning rates above $3\times10^{-5}$ and on Qwen3-4B. A model passes if its generations are healthy: on the chosen responses of 200 test pairs the median log-probability of the closing end-of-turn token is at least $\log 10^{-3}$, and on 100 AlpacaEval prompts at least 95% of the answers end before 2,048 tokens, at most 10% have 10 tokens or fewer, and none switches to another language or degrades into keyword lists |
| Judge | GPT-6.2-Sol, low reasoning effort, through the Codex CLI (`research/llm_judge.py`), blind and in both answer orders in separate calls: a prompt is a win only if both orders agree, otherwise a tie. Win rate $=(W+0.5T)/N$ with a 95% bootstrap interval over prompts |

The Qwen3-4B runs use the same procedure with Qwen3-4B as the sampling and starting model (3,618 training pairs, 1,772 test pairs, 29 updates per epoch, micro-batches of 8). The win rates are local comparisons with one judge, not official AlpacaEval 2 or Arena-Hard scores.

## Results

### Ranking accuracy

On-policy test set (1,860 pairs, one seed, learning rate $3\times10^{-5}$). Δ is the paired difference from the best of the grid, SimPO $\beta=5$, $\gamma=2.5$, in percentage points. $\gamma/\beta$ is the margin in nats per token ($\sigma_0$ for Z0).

| Method | $\gamma/\beta$ | Accuracy | Δ (95% CI) | McNemar p |
|---|---:|---:|---:|---:|
| Starting model | — | 54.03% | −16.24 (−19.25, −13.28) | <0.001 |
| SimPO $\beta=2$, $\gamma=0.5$ | 0.25 | 69.09% | −1.18 (−2.63, +0.22) | 0.11 |
| SimPO $\beta=2$, $\gamma=1$ | 0.50 | 69.57% | −0.70 (−2.10, +0.81) | 0.38 |
| SimPO $\beta=2$, $\gamma=1.5$ | 0.75 | 68.82% | −1.45 (−2.96, +0.16) | 0.079 |
| **SimPO $\beta=5$, $\gamma=2.5$** (best of grid) | 0.50 | **70.27%** | — | — |
| SimPO $\beta=10$, $\gamma=5$ | 0.50 | 69.03% | −1.24 (−2.58, +0.22) | 0.088 |
| DPO ($\beta=0.1$, scored by its implicit reward) | 0 | 67.26% | −3.01 (−5.59, −0.21) | 0.029 |
| **Z0** ($\beta=1/\sigma_0=5.1$) | 0.20 | **70.00%** | −0.27 (−1.61, +1.08) | 0.76 |

Raising $\beta$ from 2 to 5 to 10 at $\gamma/\beta=0.5$ gives 69.57%, 70.27% and 69.03%. Z0, with no search over $\beta$ or $\gamma$, is 0.27 points below the best of the grid. None of the competitive SimPO settings differs significantly from the best of the grid either, whereas DPO is 3.0 points lower.

### Generation

Z0 against the best of the grid and against SimPO at $\beta=2$, $\gamma=1$ (the best setting of the $\beta=2$ stage), on both full prompt sets:

| Comparison | Prompt set | Wins / ties / losses (Z0) | Z0 win rate (95% CI) | Order-consistent |
|---|---|---:|---:|---:|
| Z0 vs SimPO $\beta=5$, $\gamma=2.5$ | AlpacaEval (804) | 380 / 153 / 271 | **56.8%** (53.7%–59.8%) | 85.0% |
| | Arena-Hard v0.1 (500) | 219 / 87 / 194 | 52.5% (48.5%–56.4%) | 84.2% |
| Z0 vs SimPO $\beta=2$, $\gamma=1$ | AlpacaEval (804) | 444 / 125 / 235 | **63.0%** (59.9%–66.1%) | 87.2% |
| | Arena-Hard v0.1 (500) | 276 / 76 / 148 | **62.8%** (59.0%–66.6%) | 85.8% |

Against the best of the grid Z0 is preferred on AlpacaEval, where the interval excludes 50%, and on par on Arena-Hard. Against SimPO at $\beta=2$ it is preferred on both; part of that margin comes from early stopping, since SimPO at $\beta=2$ ends 18% of its answers within 10 tokens on both prompt sets, against 5% (AlpacaEval) and 1% (Arena-Hard) for Z0.

### Higher learning rates

At learning rates above $3\times10^{-5}$ the 0.6B models stop generating usable answers, while their test accuracy no longer rises:

| Method | $3\times10^{-5}$ | $5\times10^{-5}$ | $8\times10^{-5}$ |
|---|---:|---:|---:|
| SimPO $\beta=2$, $\gamma=1$ | 69.57% | 70.38%\* | 69.95%\* |
| Z0 | 70.00% | 69.03%\* | 69.30%\* |

\* Fails the generation check: at $5\times10^{-5}$, 24% (SimPO) and 32% (Z0) of the AlpacaEval answers have 10 tokens or fewer, and 58% of SimPO's contain non-Latin script; SimPO at $8\times10^{-5}$ answers every prompt with a single token. (At $3\times10^{-5}$ SimPO already ends 17% of these answers within 10 tokens, so it misses that threshold too, but its answers are otherwise fluent.) The gain of SimPO from $3\times10^{-5}$ to $5\times10^{-5}$ (+0.81 points, p = 0.46) is not significant, so $3\times10^{-5}$ is the reported learning rate.

### More training pairs

With four times as many on-policy pairs (16,384 `train_prefs` prompts; the first 4,096 are the original training prompts, the others are sampled and scored the same way: 15,336 pairs, 120 updates; $\sigma_0=0.209$) and smaller learning rates, both methods gain about five points on the same 1,860 test pairs:

| Method | $5\times10^{-6}$ | $1\times10^{-5}$ |
|---|---:|---:|
| SimPO $\beta=2$, $\gamma=1$ | 69.41% | **74.73%** |
| Z0 | **70.75%** | 74.52% |

Relative to the same method on 4,096 pairs (learning rate $3\times10^{-5}$), the gain at $1\times10^{-5}$ is +5.16 points for SimPO (95% CI +3.12 to +7.15) and +4.52 for Z0 (+2.80 to +6.40), both p below 0.001. At the same learning rate Z0 is +1.34 points better at $5\times10^{-6}$ (+0.16 to +2.58, p = 0.04) and on par at $1\times10^{-5}$ (−0.22, p = 0.83). All four models pass the generation check, but SimPO at $1\times10^{-5}$ mixes Chinese words into the English text of 17 of 100 AlpacaEval answers (Z0: 2), and its chosen responses lose far more probability than Z0's (mean token log-probability −3.02 against −1.49; −0.46 for the starting model). These runs were not judged.

### Qwen3-4B

The same comparison on Qwen3-4B, trained and tested on its own on-policy pairs (1,772 test pairs; starting model 53.56%; $\sigma_0=0.076$, a third of the 0.6B value), with a grid over learning rates. Test accuracy:

| Method | $3\times10^{-6}$ | $1\times10^{-5}$ | $3\times10^{-5}$ | $5\times10^{-5}$ | $8\times10^{-5}$ |
|---|---:|---:|---:|---:|---:|
| SimPO $\beta=2$, $\gamma=1$ | 55.59% | 57.96% | 63.43% | **67.95%** | 67.38%\* |
| SimPO $\beta=5$, $\gamma=2.5$ | 55.59% | 58.92% | 63.15%† | | |
| SimPO $\beta=10$, $\gamma=5$ | 55.64% | 57.84% | 64.45% | | |
| Z0 | 55.98% | 58.35% | **62.08%** | 64.56%\* | 64.67%\* |

\* Fails the generation check: 13% (SimPO at $8\times10^{-5}$) and 19% (Z0 at $5\times10^{-5}$) of the AlpacaEval answers have 10 tokens or fewer, and Z0 at $8\times10^{-5}$ never stops. † Its chosen responses lose the closing end-of-turn token (median log-probability −11.2), although its generations end normally.

Accuracy still rises with the learning rate, and at the same learning rate Z0 falls behind SimPO at $\beta=2$ as the rate grows: +0.40 points at $3\times10^{-6}$ and $1\times10^{-5}$, −1.35 at $3\times10^{-5}$ (p = 0.18), −3.39 at $5\times10^{-5}$ (95% CI −5.47 to −1.35, p = 0.001) and −2.71 at $8\times10^{-5}$ (p = 0.009). The best models that pass the generation check are SimPO at $5\times10^{-5}$ (67.95%) and Z0 at $3\times10^{-5}$ (62.08%). Their generations, and those of Z0 at $5\times10^{-5}$:

| Comparison | Prompt set | Wins / ties / losses (Z0) | Z0 win rate (95% CI) | Order-consistent |
|---|---|---:|---:|---:|
| Z0 $3\times10^{-5}$ vs SimPO $5\times10^{-5}$ | AlpacaEval (804) | 617 / 61 / 126 | **80.5%** (78.0%–83.0%) | 92.7% |
| | Arena-Hard v0.1 (500) | 357 / 42 / 101 | **75.6%** (71.9%–79.2%) | 91.6% |
| Z0 $5\times10^{-5}$ vs SimPO $5\times10^{-5}$ | AlpacaEval (804) | 449 / 72 / 283 | **60.3%** (57.0%–63.5%) | 91.7% |
| | Arena-Hard v0.1 (500) | 266 / 52 / 182 | **58.4%** (54.2%–62.4%) | 89.6% |

Z0 at $3\times10^{-5}$ writes longer answers (461 against 288 tokens on AlpacaEval, 759 against 403 on Arena-Hard) but also wins where its answer is more than 25% shorter (74.0% and 63.0%). At $5\times10^{-5}$ it loses mostly through early stopping: 147 of its AlpacaEval and 53 of its Arena-Hard answers have 10 tokens or fewer (SimPO: 7 and 0), and it wins only 47.7% and 30.9% of the prompts where its answer is more than 25% shorter. Without the prompts where either answer has 10 tokens or fewer, its win rate is 65.4% (61.9%–69.0%) and 63.5% (59.3%–67.7%).

Run directories (local, under `outputs/`): `run-full-onpolicy-bs128-lrgrid-ep1-seed42-L1024-simpo-20261129` (the $\beta=2$ grid), `run-full-onpolicy-bs128-lr3e-05-ep1-seed42-L1024-simpo-b5-20261202` and `-b10-20261202` ($\beta=5$, 10), `run-full-onpolicy-dpo-bs128-lr3e-05-ep1-seed42-L1024-simpo-20261130` (DPO), `run-full-onpolicy-bs128-lr3e-05-ep1-seed42-L1024-simpo-zpsd-20261201` (Z0), `judge-full-sd/` (the generations and judgements); `run-full-onpolicy-bs128-lr{5e-05,8e-05}-ep1-seed42-L1024-simpo-hilr-20261203` and `gen-q06-hilr-bs128-L1024-20261203/` (higher learning rates); `run-full-onpolicy-16k-bs128-lrgrid-ep1-seed42-L1024-simpo-20261203` (more pairs); `run-full-onpolicy-q4b-bs128-lrgrid-ep1-seed42-L1024-simpo-qwen3-4b` with its `-b5`, `-b10` and `-lr8e-05` siblings and `gen-q4b-full-20261203/` (Qwen3-4B).

### Limitations

- **Scope.** Two model sizes, one dataset and one training seed. The intervals reflect sampling of test pairs and prompts, not variation across training runs, and at 0.6B none of the ranking differences between competitive settings is significant.
- **Larger model.** On Qwen3-4B Z0 is less accurate than SimPO at $\beta=2$ at the higher learning rates, and at $5\times10^{-5}$ it stops early on almost a fifth of the prompts. The tuning it saves on $\beta$ and $\gamma$ does not extend to the learning rate, which still has to be searched, with a check on the generations.
- **The margin constant.** Pairwise labels cannot identify a margin, so setting it to one standard deviation is a convention that we have not justified theoretically.
- **Evaluation.** Generation is judged by a single LLM judge, between small models whose answers often contain factual errors; the generation check uses thresholds we set ourselves.

### Related work

Methods that adapt the scale or the margin of DPO-style losses from the current batch, such as β-DPO (a per-batch $\beta$), γ-PO (larger margins for pairs with larger reward gaps) and AMaPO (instance-wise margins that shift effort towards misranked pairs), add hyperparameters of their own. Z0 instead fixes both from one statistic of the starting model before training.

## Setup

The experiments ran on a Linux GPU machine (Google Cloud, one NVIDIA L4 or A100). `cloud/setup.sh` creates `.venv` (Python 3.14 via uv, the versions in `requirements.txt`), downloads Qwen3-0.6B into `models/`, checks CUDA and runs the unit tests; `cloud/GUIDE.zh.md` walks through creating the machine. The official UltraFeedback-binarized Parquet files go in `data/ultrafeedback_binarized/`, and `prepare_data.py` builds the prompt files from them.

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

# Train, score on the test pairs, generate on AlpacaEval and Arena-Hard (the reported setup)
EXTRA_TRAIN_ARGS="--micro-batch 16" bash cloud/run.sh --full --fp32-master cpu --schedule cosine \
  --attn flash_attention_2 --batch-size 128 --simpo-length --lr 3e-5 --variants "fixed:1 zeroparam" \
  --train-data data/uf_onpolicy_train4096.jsonl --dev-data none --test-data data/uf_onpolicy_test2000.jsonl \
  --alpaca 805 --arena 500 --temperature 0.7 --top-p 0.8 --top-k 20 --max-new-tokens 2048
# SimPO at another beta: --beta 5 --variants "fixed:2.5";  DPO: --variants "dpo-fixed:0"
```

`cloud/onpolicy.sh` and the defaults of the scripts use Qwen3-0.6B. For another starting model (the Qwen3-4B runs) pass `--model` to `onpolicy/decode.py`, `generate.py` and, through `EXTRA_TRAIN_ARGS`, to `train.py`.

`cloud/run.sh` trains every variant (`fixed:<γ>`, `zeroparam`, `dpo-fixed:<γ>`; with several `--lr` values each variant is trained at each, named `<variant>-lr<LR>`), scores them on the test pairs, picks the fixed variant with the highest test accuracy as the baseline, generates answers for it and for the best Z0 model, and packs the run directory as `outputs/<run>.tar.gz` (without model weights). A rerun with the same `--run-dir` skips finished variants and resumes an interrupted one from its last checkpoint. Judge the generations locally:

```powershell
.\.venv\Scripts\python.exe research\llm_judge.py outputs\<run>\generations-ae805-seed42-g16-t0.7-p0.8-k20 --variant zeroparam-sd-inner --baseline fixed-g1 --model gpt-6.2-sol --effort low
```

The scripts can also be run on their own (see `--help` on each), for example:

```bash
.venv/bin/python train.py --margin zeroparam --no-lora --data data/uf_onpolicy_train4096.jsonl --output outputs/custom/z0
```

Custom data is UTF-8 JSONL with one pair per line, `{"prompt": "...", "chosen": "...", "rejected": "..."}`. A string prompt is wrapped as a user message in the chat template; a message list is used as is. Pairs written by `onpolicy/annotate.py` also carry the sampled token ids and log-probabilities, which `train.py` uses for $\sigma_0$.

## Data

| File | Contents |
|---|---|
| `data/ultrafeedback_binarized/{train,test}_prefs-00000-of-00001.parquet` | The official [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) splits: 61,135 and 2,000 pairs (local only) |
| `data/uf_train4096.jsonl` | 4,096 `train_prefs` pairs, seed 42, whose prompts are the training prompts (local only; `prepare_data.py`) |
| `data/uf_test2000.jsonl` | All 2,000 `test_prefs` pairs, whose prompts are the test prompts; no prompt is shared with the training prompts (local only) |
| `data/uf_onpolicy_train4096.jsonl`, `data/uf_onpolicy_test2000.jsonl` | The on-policy pairs (3,832 and 1,860) with all five scored responses per prompt (local only; `cloud/onpolicy.sh`) |
| `data/uf_onpolicy_train16384.jsonl`, `data/uf_onpolicy_q4b_{train4096,test2000}.jsonl` | The 15,336 pairs of the larger training set, and the Qwen3-4B pairs (3,618 and 1,772), built the same way (local only) |
| `data/onpolicy/` | The per-seed samples (local only) |
| `data/uf_original_train.jsonl`, `data/uf_original_test.jsonl` | 256 and 64 off-policy pairs kept in the repository for the tests |
| `data/alpaca_eval_gpt4_baseline.json` | The 805 AlpacaEval instructions with their GPT-4 reference answers |
| `data/arena-hard-v0.1/question.jsonl` | The 500 Arena-Hard v0.1 questions from `lm-sys/arena-hard-auto` (local only) |

## Repository layout

| Path | Contents |
|---|---|
| `adaptive_simpo/margins.py` | The Z0 and fixed-margin losses (`pair_losses`, `margin_loss` with gradient-weight statistics, `simpo_loss`, `dpo_loss`) |
| `adaptive_simpo/rewards.py` | The SimPO and DPO reward gaps (`reward_gap`) |
| `adaptive_simpo/modeling.py` | Chat templating and truncation, summed and length-normalized response log-probabilities (answer positions only, chunked through `lm_head`), the starting gaps from stored sampling log-probabilities (`stored_logp_sums`), model loading for LoRA adapters and full models |
| `adaptive_simpo/optim.py` | AdamW on fp32 master weights of a bf16 model, optionally in CPU memory |
| `adaptive_simpo/evalcache.py` | Cache of a trained model's log-probabilities on evaluation pairs (`train.py --eval-data`) |
| `onpolicy/decode.py`, `onpolicy/annotate.py` | On-policy sampling (vLLM) and reward-model annotation into preference pairs |
| `prepare_data.py` | Builds the prompt and pair files from the official Parquet splits |
| `train.py` | Trains one variant (Z0, fixed-margin SimPO, DPO); writes the weights, `metrics.jsonl`, `margin_stats.json`, `training_args.json`, and resumable checkpoints |
| `score_pairs.py` | Pairwise accuracy of the trained models and the starting model on a pair file |
| `generate.py` | Samples answers of several models on the same prompts, cached per prompt group |
| `summarize.py` | Collects a run into `RUN/results.md` |
| `cloud/` | `setup.sh`, `onpolicy.sh` and `run.sh` for the GPU machine; `watchdog.ps1`, `startup-script.sh` and `autoresume.example.sh` restart a preempted Spot VM and resume the run; `len_probe.py` measures memory and time per step; `GUIDE.zh.md` |
| `research/` | `llm_judge.py` (blind two-order judging through the Codex CLI), `lc_winrate.py` (length-controlled win rate of a judged comparison), `add_reference.py` (adds reference or external answers to a generation directory), `devtest_scores.py` (test accuracy and paired comparisons with a baseline) |
| `tests/` | Unit tests for the losses and gradients, stored log-probabilities, truncation, the optimiser, baseline selection, and CPU end-to-end runs with a tiny random Qwen3 |
| `models/`, `outputs/`, `.venv/` | Local only (git-ignored): model weights, experiment outputs, the Python environment |

## References

- Yu Meng, Mengzhou Xia, Danqi Chen. *SimPO: Simple Preference Optimization with a Reference-Free Reward.* NeurIPS 2024. [arXiv:2405.14734](https://arxiv.org/abs/2405.14734)
- Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
- Junkang Wu et al. *β-DPO: Direct Preference Optimization with Dynamic β.* NeurIPS 2024. [arXiv:2407.08639](https://arxiv.org/abs/2407.08639)
- Jie Sun et al. *Robust Preference Optimization via Dynamic Target Margins* (γ-PO). Findings of ACL 2025. [arXiv:2506.03690](https://arxiv.org/abs/2506.03690)
- Ruibo Deng, Duanyu Feng, Wenqiang Lei. *AMaPO: Adaptive Margin-attached Preference Optimization for Language Model Alignment.* AAAI 2026. [arXiv:2511.09385](https://arxiv.org/abs/2511.09385)
- Ganqu Cui et al. *UltraFeedback: Boosting Language Models with Scaled AI Feedback.* ICML 2024. [arXiv:2310.01377](https://arxiv.org/abs/2310.01377)
- Yann Dubois et al. *Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators.* COLM 2024. [arXiv:2404.04475](https://arxiv.org/abs/2404.04475)
- Tianle Li et al. *From Crowdsourced Data to High-Quality Benchmarks: Arena-Hard and BenchBuilder Pipeline.* [arXiv:2406.11939](https://arxiv.org/abs/2406.11939)
- An Yang et al. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
