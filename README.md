# AdaptiveSimPO

Ben Zeng, Yu Huang

SimPO (Meng et al., 2024) trains a policy to rank preferred responses above rejected ones with a single fixed target reward margin γ. The best γ varies across models and datasets, so it is usually chosen by grid search, which costs one full training run per candidate value and requires held-out data for model selection. We propose a **calibrated margin** $\gamma_i=(1-\hat k)r_i$, obtained by reading the SimPO loss as the negative log-likelihood of a Bradley–Terry model whose log-odds are proportional to the reward gap, $\log\frac{p_i}{1-p_i}=kr_i$. Under a normal approximation to the reward gaps the slope has the closed form $k=2\mu/\sigma^2$, which we estimate from every batch. The margin therefore has no free magnitude to tune, and a single training run replaces both the γ grid and the selection step. On Qwen3-0.6B fine-tuned with LoRA on 4,096 UltraFeedback pairs, the untuned calibrated margin matches the best fixed margin from γ ∈ {0, 0.5, 1, 1.5, 2, 2.5}, chosen with hindsight on the 1,986 test pairs, in held-out preference accuracy (65.6% vs. 66.1%, exact McNemar p = 0.53) and reaches win rates of 82.3% on the full AlpacaEval set (804 prompts) and 88.0% on the full Arena-Hard v0.1 set (500 prompts) against it in pairwise generation comparisons judged by GPT-6.2-Sol (ties count as half; length-controlled 82.8% and 87.3%). Against the public answers of Gemma-2B-it, which both 0.6B policies lose to, the calibrated policy wins 26.7% (AlpacaEval) and 34.9% (Arena-Hard) of the prompts, against 13.3% and 12.6% for the fixed margin.

## Setup

On a machine without the local folders, download [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) to `models/Qwen3-0.6B`, the two UltraFeedback-binarized Parquet files to `data/ultrafeedback_binarized/`, then create the environment and the data subsets (Windows, Python 3.14, NVIDIA GPU with CUDA 13):

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.12.1+cu130" --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
```

## Usage

```powershell
# Tests (formula checks + CPU pipeline smoke test)
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v

# Full experiment: train fixed γ ∈ {0, 1, 2} and calibrated -> dev selection -> test scoring -> generate -> judge -> results.md
.\run_experiment.ps1 -WhatIf
.\run_experiment.ps1

# Evaluate an existing run (pass the variants it contains)
.\run_experiment.ps1 -RunDir outputs\run-bs16-lr0.0001-ep1-seed42-C -EvalOnly -Variants "fixed:0","fixed:1","fixed:2","calibrated"

# GPT judge on the cached generations of a run
.\.venv\Scripts\python.exe research\llm_judge.py outputs\<run>\generations-ae128-seed42-g16 --variant calibrated --baseline fixed-g2 --model gpt-6.2-sol --effort low
```

Variant specs are `fixed:<γ>`, `calibrated`, `calibrated-ema:<β>` (the calibrated margin with `--k-ema β`), `calibrated-logistic` (`--k-family logistic`) and `calibrated-logistic-ema:<β>`; see Implementation. With `-SkipEval` no fixed variant is required. With `-EvalOnly` the adapter list is built from `-Variants`, so pass the variants the run directory contains. `-GenerateVariants` restricts generation to the listed non-fixed variants (the dev-selected baseline is always generated), and `-GenerateGroup` (default 16) sets how many prompts share one sampling seed. `-BatchSize`, `-LearningRate` and `-Epochs` set the optimisation budget (defaults 16, 1e-4 and 1) and the run directory name records them; `-TrainData`, `-DevData` and `-TestData` replace the data files. Re-running with an existing `-RunDir` trains only the missing variants and reuses cached generations. `research/merge_runs.py` combines run directories for one evaluation; `--adapters` keeps only the listed adapters, and a run given as `PATH=SUFFIX` has SUFFIX appended to its adapter names. The individual scripts can be run directly; see `--help` on each, for example:

```powershell
.\.venv\Scripts\python.exe train.py --margin calibrated --output outputs\custom\calibrated
```

`--reward` chooses the reward gap $r_i$ that the margin acts on; the loss is always $\mathrm{softplus}(\gamma_i-r_i)$ with a fixed or calibrated $\gamma_i$. With $S(y)$ the summed log-probability of an answer, $|y|$ its number of tokens and $S_\mathrm{ref}$ the same under the base model:

| `--reward` | $r_i$ | Default β | Variant name |
|---|---|---|---|
| `simpo` (default) | $\beta\left(S(y^w)/\lvert y^w\rvert-S(y^l)/\lvert y^l\rvert\right)$ | 2 | `fixed-g2`, `calibrated` |
| `dpo` | $\beta\left[(S-S_\mathrm{ref})(y^w)-(S-S_\mathrm{ref})(y^l)\right]$ | 0.1 | `dpo-calibrated` |
| `dpo-noref` | $\beta\left(S(y^w)-S(y^l)\right)$ | 0.1 | `dpo-noref-calibrated` |
| `r-dpo` | the DPO gap $+\alpha(\lvert y^w\rvert-\lvert y^l\rvert)$, `--rdpo-alpha` (default 0.05) | 0.1 | `rdpo-a0.05-calibrated` |
| `orpo` | $\beta\left[\mathrm{lo}(y^w)-\mathrm{lo}(y^l)\right]$, $\mathrm{lo}=m-\log(1-e^m)$, $m=S/\lvert y\rvert$; the loss adds the chosen answer's mean NLL: $\mathrm{NLL}(y^w)+\lambda\cdot$ preference loss, `--orpo-lambda` (default 0.1) | 1 | `orpo-l0.1-calibrated` |

`dpo` and `r-dpo` need LoRA: the reference is the model with the adapter disabled. With a reference every gap is 0 at the first step, so the calibrated $\hat k$ starts at its lower bound until the policy moves (`--k-ema` smooths the start). `score_pairs.py` scores each adapter with its own reward (the base model as reference) and also reports `accuracy_mean_logp`, the accuracy of the length-normalised gap, which is comparable across rewards; the fixed baseline is chosen among SimPO adapters only. These rewards have not been trained or evaluated in the experiments reported here.

Custom data is UTF-8 JSONL with one pair per line: `{"prompt": "...", "chosen": "...", "rejected": "..."}`, optionally with `score_chosen` and `score_rejected`. A string prompt is wrapped as a user message in the chat template; a message list is used as is.

## Method

### SimPO reward gap and loss

For prompt $x_i$, winning (chosen) answer $y_i^w$ and losing (rejected) answer $y_i^l$, SimPO uses the length-normalised log-likelihood of the policy $\pi_\theta$ as an implicit reward:

$$
\frac{\beta}{|y|}\log\pi_\theta(y\mid x)=\frac{\beta}{|y|}\sum_{k=1}^{|y|}\log\pi_\theta(y_k\mid x,y_{\lt k}),
$$

where $|y|$ is the number of answer tokens. The reward gap of pair $i$ is

$$
r_i=\frac{\beta}{|y_i^w|}\log\pi_\theta(y_i^w\mid x_i)-\frac{\beta}{|y_i^l|}\log\pi_\theta(y_i^l\mid x_i).
$$

$r_i>0$ means the pair is ranked correctly and $r_i<0$ means it is misranked. With a target margin $\gamma_i$, the per-pair SimPO loss is

$$
L_i=-\log\sigma(r_i-\gamma_i)=\mathrm{softplus}(\gamma_i-r_i),\qquad
\sigma(a)=\frac{1}{1+e^{-a}},\quad \mathrm{softplus}(a)=\log\left(1+e^{a}\right),
$$

and the training objective is the batch mean of $L_i$. SimPO uses one constant $\gamma_i=\gamma$ for all pairs, tuned per setting.

$\gamma_i$ is detached after it is computed, so

$$
\frac{\partial L_i}{\partial r_i}=-\sigma(\gamma_i-r_i)=-\frac{1}{1+e^{\thinspace r_i-\gamma_i}}.
$$

At the same $r_i$, a larger $\gamma_i$ puts more gradient weight on raising that pair's reward gap. A pair with $\gamma_i=0$ still trains.

### Calibrated margins: the SimPO loss as a negative log-likelihood

The SimPO loss $-\log\sigma(r_i-\gamma_i)$ has the form of a negative log-likelihood, so minimising it maximises the likelihood of the observed labels under some Bradley–Terry model. With $\gamma_i=0$ that model takes the reward gap itself as the log-odds that $y_i^w$ is preferred. But $r$ is a score, not a calibrated log-odds: $r=3$ does not mean that the label agrees with the ranking with probability $\sigma(3)\approx0.95$. The calibrated margin instead lets the log-odds be *proportional* to the gap, estimates the constant from the data, and picks $\gamma_i$ so that the SimPO loss is exactly the negative log-likelihood of that model.

#### Motivation: minimising the SimPO loss maximises a likelihood

**A Bradley–Terry model with a temperature.** Assume that the label prefers $y_i^w$ over $y_i^l$ with probability

$$
p_i=\sigma(kr_i),\qquad\text{i.e.}\qquad \log\frac{p_i}{1-p_i}=kr_i ,
$$

so the log-odds are proportional to the reward gap. $k>0$ is an inverse temperature: it says how many log-odds one unit of reward gap is worth. The likelihood of the labels of a batch $B$ and its negative logarithm are

$$
\mathcal L_B(\theta)=\prod_{i\in B}p_i,\qquad
-\log\mathcal L_B(\theta)=-\sum_{i\in B}\log\sigma(kr_i).
$$

$k=1$ gives back the SimPO loss with zero margin.

**Matching the SimPO loss.** The SimPO loss of each pair equals its term of this negative log-likelihood when

$$
-\log\sigma(r_i-\gamma_i)=-\log\sigma(kr_i)
\quad\Longleftrightarrow\quad
\gamma_i=(1-k)\thinspace r_i .
$$

With this margin, minimising the SimPO loss is maximising the likelihood of the labels under the calibrated model.

**The gradient.** $k$ is estimated from the current batch as $\hat k$ (see "Estimating $k$" below) and held fixed within the step. Then

$$
\nabla_\theta\big(-\log\mathcal L_B\big)=-\hat k\sum_{i\in B}\sigma(-\hat k r_i)\thinspace \nabla_\theta r_i .
$$

The SimPO loss with the detached margin $\gamma_i=(1-\hat k)r_i$ has gradient $-\sum_i\sigma(\gamma_i-r_i)\thinspace \nabla_\theta r_i$ (from $\partial L_i/\partial r_i$ above), and $\sigma(\gamma_i-r_i)=\sigma(-\hat k r_i)$. Both therefore give every pair the same weight

$$
w_i=-\frac{\partial L_i}{\partial r_i}=\sigma(\gamma_i-r_i)=\sigma(-\hat k r_i),
$$

and differ only by the common factor $\hat k$: the forward losses are equal, and because the margin is detached, back-propagation leaves the factor out. The SimPO step with the calibrated margin thus points along the gradient of the calibrated log-likelihood, with a raw size that differs by $1/\hat k$ at the same learning rate.

This weight is the only way a detached margin acts on training. Conversely, every weight $w\in(0,1)$ is produced by the margin $\gamma_i=r_i+\mathrm{logit}\thinspace w$, so a margin rule is a rule for sharing the gradient among pairs; since Adam normalises the overall scale of the update, mainly the relative weights matter (training logs the share of $\sum_iw_i$ on misranked pairs as `weight_share_misranked`). Three properties of the calibrated weight follow:

- *It is the surprise of the observed outcome* under the calibrated model: a correctly ranked pair gets $1-\sigma(\hat k|r_i|)$ and a misranked pair gets $\sigma(\hat k|r_i|)$. The zero margin uses $\sigma(-r_i)$ instead, which treats $r_i$ itself as log-odds.
- *It changes the temperature of the weights.* For a margin rule $\gamma=g(r)$, $\partial w/\partial r=(g'-1)\thinspace w(1-w)$, so the logit of the weight has slope $g'-1$ in $r$. A fixed γ ($g'=0$) keeps the slope $-1$ and only shifts the sigmoid; the calibrated margin ($g'=1-\hat k$) has slope $-\hat k$, which for $0<\hat k<1$ flattens the weight profile.
- *It needs margins of both signs.* With $\gamma_i=0$ a misranked pair already has $w_i>1/2$, so lowering its weight requires a negative margin. For $0<\hat k<1$ the calibrated margin is positive for correctly ranked pairs and negative for misranked ones.

#### Estimating $k$

Assume that the reward gaps of the current pairs are normal, $r\sim\mathcal N(\mu,\sigma^2)$, with density

$$
p(a)\propto\exp\left[-\frac{(a-\mu)^2}{2\sigma^2}\right].
$$

Every pair is oriented by its label, so among the pairs whose gap has magnitude $a>0$, those with $r=a$ agree with their label and those with $r=-a$ disagree. The log-odds of agreement at $|r|=a$ are therefore the log density ratio, and the model requires them to equal $ka$:

$$
ka=\log\frac{p(a)}{p(-a)}=\frac{(a+\mu)^2-(a-\mu)^2}{2\sigma^2}=\frac{4\mu a}{2\sigma^2}=\frac{2\mu}{\sigma^2}\thinspace a,
\qquad\text{so}\qquad k=\frac{2\mu}{\sigma^2}.
$$

For normal gaps the logistic model is thus exact, and $2\mu/\sigma^2$ is also the value of $k$ that maximises the likelihood. The implementation uses $\hat k=2\bar r_B/s_B^2$, computed from the $B=16$ gaps of the current batch (population variance), with a lower bound of 0.01: a batch with a nonpositive mean gap carries no evidence that the scores are informative, and $\hat k=0.01$ then gives every pair a weight close to 1/2. In training, 32 of the 256 steps (12.5%; 21 of them in the first half) hit this bound, while the largest estimate was 2.05.

- *Real gaps.* Real gaps are not normal (see Limitations), so on real data $2\mu/\sigma^2$ is an approximation. Heavy tails inflate the variance and pull $2\bar r/s^2$ down, which flattens the weights.
- *Small batches.* With 16 gaps the estimate is noisy: in the experiment it ranged from 0.02 to 0.77 over the first 8 steps, and averaged 0.23 over training.

The rule needs no search over a margin magnitude; the lower bound is an implementation choice.

#### What happens to each kind of pair

The table crosses the sign of $r$ with its size and compares three rules at the same gap. Every rule column is the per-pair gradient weight $w=\sigma(\gamma-r)$ of that rule, i.e. how strongly the pair is pushed:

- *Zero margin*: $\gamma=0$, weight $\sigma(-r)$;
- *Fixed γ = 1*: SimPO with a constant margin, weight $\sigma(1-r)$;
- *Calibrated, $\hat k=0.5$*: the calibrated margin at a slope typical of a trained model, weight $\sigma(-0.5r)$;
- *Calibrated margin*: the margin $\gamma=(1-\hat k)r$ itself at $\hat k=0.5$, in reward units (for comparison, the fixed rule's margin is 1 for every pair).

| Pair | $r$ | Zero margin: weight $\sigma(-r)$ | Fixed γ = 1: weight $\sigma(1-r)$ | Calibrated, $\hat k=0.5$: weight $\sigma(-0.5r)$ | Calibrated margin $(1-\hat k)r$, $\hat k=0.5$ | What happens |
|---|---:|---:|---:|---:|---:|---|
| confidently correct | +5 | 0.007 | 0.018 | 0.076 | +2.5 | The zero margin treats the pair as solved (weight $\approx e^{-r}$), and a fixed γ = 1 barely changes this: shifting the sigmoid helps only near $r\approx\gamma$. Under the calibrated model a gap of this size agrees with the labels only with probability $\sigma(\hat kr)=0.92$, so the weight is ten times the zero margin's and the positive margin asks for a wider gap. Risk: a gap that is large for the wrong reason, such as a one-token rejected answer, keeps being reinforced. |
| barely correct | +0.3 | 0.426 | 0.668 | 0.463 | +0.15 | Near zero the zero margin and the calibrated rule both give about 1/2 and the calibrated margin is about zero; a fixed γ = 1 raises the weight on both sides. The calibrated weight has slope $-\hat k/4$ around zero, against $-1/4$ for the zero margin and about $-0.20$ for fixed γ = 1, so it separates the two sides less. This is where ambiguous labels sit (on the untrained model's training pairs, 12–18% of the pairs in the central deciles of $r$ have tied annotation scores, against 5% in the top decile), and near-ties are treated almost symmetrically. |
| barely misranked | −0.3 | 0.574 | 0.786 | 0.537 | −0.15 | As for barely correct pairs: about 1/2 under the zero margin and the calibrated rule, higher under a fixed γ = 1. |
| confidently misranked | −5 | 0.993 | 0.998 | 0.924 | −2.5 | The zero margin gives nearly full weight, and a fixed γ = 1 even more. Under the calibrated model a disagreement at this confidence is expected with probability $\sigma(-\hat k\lvert r\rvert)=0.08$, so the negative margin lowers the weight. Calibration narrows the gap between misranked and correctly ranked pairs at this confidence, but for any fixed $\hat k>0$, $w(a)\to0$ and $w(-a)\to1$ as $a\to\infty$. |

#### Implementation

`--margin calibrated` (variant `calibrated`) sets $\gamma_i=(1-\hat k)r_i$ with $\hat k=2\bar r_B/(s_B^2+\epsilon)$, the mean and population variance of the current batch's detached gaps, $\epsilon=10^{-3}$, and at least 0.01 (a nonpositive batch mean gives this lower bound). $\epsilon$ keeps $\hat k$ finite when the gaps barely differ, for example a single pair, or the first steps of a reward with a reference, where every gap is close to 0. It is negligible next to the batch variances of the reported runs (about 2 to 30), which were trained before it was added. Each step logs $\hat k$ as `calib_k`, and `margin_stats.json` stores its mean over training as `calib_k_mean`. `--k-min x` changes the lower bound, and `--k-min none` (variant suffix `-nokmin`) removes it: a batch whose gaps are negative on average then gets $\hat k\lt 0$, so the weight $\sigma(-\hat kr_i)$ grows with $r_i$ and the pairs already ranked correctly are pushed hardest, and $\hat k=0$ gives every pair weight 1/2.

`--k-het λ` (variant suffix `-het<λ>`) gives each pair its own slope, $k_i=\hat k/\big(1+\lambda(u_i/\bar u_B-1)\big)$ with $u_i=1/|y^w_i|+1/|y^l_i|$ (the denominator is kept at least 0.05). The mean log-probability of a short answer averages fewer tokens and is noisier, so a pair with short answers gets a higher temperature: a measurement-error model in which the gap variance grows with $u_i$. On the 1,986 LoRA test pairs, fitting $\lambda$ by maximum likelihood gave about 0.3 and a held-out log-likelihood about 0.016 nats per pair better than a single slope.

`--margin median` (variant `median`) uses one shared margin, the median of the batch's detached gaps: every pair gets $\gamma_i=\mathrm{median}_B(r)$, so exactly half the batch has weight above 1/2. The loss depends only on $r_i-\mathrm{median}_B(r)$: it rewards pairs that are separated more than a typical pair, not the event $r_i\gt 0$ itself, and the margin rises with the scale of the gaps.

Two options keep the batch statistics inside the gradient. `--k-grad` (variant suffix `-kgrad`) uses the calibrated loss $-\log\sigma(\hat k r_i)$ with $\hat k=2\bar r_B/(s_B^2+\epsilon)$ not detached. Because $\hat k(ar)=\hat k(r)/a$ (up to $\epsilon$), the loss does not change when every gap is scaled by the same factor, so its gradient has no component along that direction ($\sum_j r_j\thinspace\partial L/\partial r_j=0$): it cannot lower the loss by inflating the scale of the gaps. With the detached $\hat k$ the weights satisfy $\sum_i w_ir_i\gt 0$ whenever the moment estimate is below the maximum-likelihood slope, as it is for heavy-tailed gaps, which pushes the scale up at every step. `--margin zscore` (variant `zscore`) uses $-\log\sigma(z_i)$ with $z_i=(r_i-\bar r_B)/\sqrt{s_B^2+\epsilon}$, the mean and variance again not detached; this loss is unchanged by a common shift or scale of the gaps, so it only reshapes the gaps relative to each other. Both losses are multiplied by a detached factor ($1/\hat k$, or $\sqrt{s_B^2+\epsilon}$) so that the gradient weights are on the scale of the detached rule; each step logs the unscaled negative log-likelihood as `calib_nll` and $\frac{1}{B}\sum_iw_ir_i$, with $w_i=-B\thinspace\partial L/\partial r_i$, as `scale_push`. With `--micro-batch`, the first pass computes $\partial L/\partial r_i$ for the whole batch and the second backpropagates $\sum_i(\partial L/\partial r_i)r_i$ chunk by chunk, which gives the same gradient.

`--k-center median` (variant suffix `-median`) centres the calibrated logit at the batch median $m_B$ of the gaps (detached), with $\hat k$ computed from the uncentred gaps as before. With the detached $\hat k$ (variant `calibrated-median`) this is the margin $\gamma_i=(1-\hat k)r_i+\hat k m_B$, weight $\sigma(-\hat k(r_i-m_B))$ and forward loss $-\log\sigma(\hat k(r_i-m_B))$. Combined with `--k-grad` (variant `calibrated-kgrad-median`) the loss is $-\log\sigma(\hat k(r_i-m_B))$ with $\hat k$ kept in the graph. That loss is still unchanged by a common scaling of the gaps; because $m_B$ is detached, the gradient keeps a small component along that direction, $\sum_j r_j\thinspace\partial L/\partial r_j=-m_B\thinspace\partial L/\partial m_B$.

`--margin zeroparam` implements Zero-Param Batch-SimPO for comparison: the loss is $\frac{1}{B}\sum_i w_i\thinspace\mathrm{softplus}(1-r_i/\sigma_0)$, a fixed SimPO margin with slope $1/\sigma_0$ and margin $\sigma_0$, where $\sigma_0$ is a gap scale fixed before or early in training. Its gap is the plain mean log-probability difference $r_i=\log\pi_\theta(y^w|x)/|y^w|-\log\pi_\theta(y^l|x)/|y^l|$ (`--beta` defaults to 1 here): $\beta$ cancels in $r_i/\sigma_0$ and only rescales the gradient, and with the gradient-norm clip at 1 every update of our runs was clipped (pre-clip norms 6.7 to 31 at $\beta=2$), so the updates do not depend on it. The $\sigma_0$ values below are for $\beta=2$, as trained; halve them for the plain difference. By default (`--zp-sigma sd`, variant infix `-sd`) $\sigma_0$ is the standard deviation of the starting model's gaps over the whole training set, computed in one no-gradient pass before training; it depends only on the starting model, the data and the encoding, so it can be shared across runs. For on-policy data this pass is mostly free: `onpolicy/decode.py` stores each sampled token's log-probability under the sampling model (vLLM's raw log-probabilities, before temperature and top-$k$/top-$p$), `onpolicy/annotate.py` keeps them for the chosen and rejected answers, and `train.py` takes a pair's gap from them whenever the training encoding reproduces the sampled tokens (prompt not cut, the answer re-tokenizes to the sampled tokens and ends on the `<|im_end|>` that training appends, or is cut before it), running the forward pass only on the remaining pairs (`--no-stored-logprobs` runs it on all). `--zp-sigma mad` uses $1.4826$ times their median absolute deviation instead (infix `-mad`). `--zp-sigma warmup` (no infix) sets $\sigma_0$ to the running mean of the batch standard deviations $\sqrt{s_B^2+\epsilon}$ over the learning-rate warmup updates and then freezes it; with few warmup updates and heavy-tailed gaps this estimate is noisy (three batches of 128 in our run: 0.362, against 0.393 over the training set), although the two gave the same test accuracy (70.2% and 70.0%). `--zp-margin-quantile` $q$ replaces the margin term 1 by $\Phi^{-1}(q)$, so the logit is $r_i/\sigma_0-\Phi^{-1}(q)$ and the margin is the $q$-quantile $\sigma_0\Phi^{-1}(q)$ of a mean-zero normal with standard deviation $\sigma_0$ (suffix `-q`$q$); with `--zp-margin-empirical` (a starting-model $\sigma_0$ only) the margin is instead the $q$-quantile of the starting model's own training-set gaps (suffix `-eq`$q$). The detached outer weight is $w_i=1$ (`--zp-weight none`, suffix `-inner`) or $w_i=\max(0,1-\alpha z_i)$, with $z_i$ the batch z-score (`moment`, the default) or the normal score $\Phi^{-1}((\mathrm{rank}_i+1/2)/B)$ of the gap's rank in the batch (`rank`, suffix `-rank`), and $\alpha=\exp(g_1/\sqrt{g_2})$, $g_1$ and $g_2$ the third and fourth moments of the batch z-scores (`--zp-sign minus` flips the sign), or the normal-CDF gate $w_i=2\Phi(z_i^{\mathrm{len}})$ with $z_i^{\mathrm{len}}=\frac{r_i-c}{\sqrt{s_B^2+\epsilon}}\sqrt{L_{\mathrm{eff},i}/\bar L_{\mathrm{eff}}}$, $L_{\mathrm{eff},i}=2L_{w,i}L_{l,i}/(L_{w,i}+L_{l,i})$ the harmonic mean of the two answer lengths and $\bar L_{\mathrm{eff}}$ its batch mean, centred at $c=0$ (`phi0`) or at the batch mean (`phimu`). Under a flat prior on a pair's true gap with noise variance $s_B^2\bar L_{\mathrm{eff}}/L_{\mathrm{eff},i}$, $\Phi(z_i^{\mathrm{len}})$ is the posterior probability that the true gap exceeds $c$. The loss is multiplied by the detached $\sigma_0$ so that the gradient weights $w_i\sigma(1-r_i/\sigma_0)$ are on the scale of the other rules. It needs a reference-free reward: with a reference every starting gap is 0.

`--k-ema β` (variant `calibrated-ema<β>`) estimates $\hat k$ from exponential moving averages of the gap moments instead of the current batch alone: $m_t=\beta m_{t-1}+(1-\beta)\bar r_{B_t}$ and $q_t=\beta q_{t-1}+(1-\beta)\overline{r^2}_{B_t}$, one update per micro-batch with the current batch included, bias-corrected as in Adam ($\hat m_t=m_t/(1-\beta^t)$, likewise $\hat q_t$), and $\hat k_t=\max(2\hat m_t/(\hat q_t-\hat m_t^2+\epsilon),0.01)$. $\beta=0$ is the per-batch rule. The averages are saved in resumable checkpoints, and they keep $\hat k$ informative when a micro-batch holds a single pair, where the batch variance is zero. Replaying the logged batch moments of the reported calibrated run with $\beta=0.9$ (a half-life of about 7 steps) gives a mean $\hat k$ of 0.13 instead of 0.23 and a step-to-step spread about five times smaller, and the lower bound is never reached; the ratio $2\bar r_B/s_B^2$ of 16 gaps is biased upwards. No model has been trained with this option yet.

`--k-family logistic` (variant `calibrated-logistic`) replaces the normal reference with a logistic location model $r=\mu+sL$, $L$ standard logistic, fitted to the same two moments: $\mu=\bar r$ and $s=\sqrt{3(s_B^2+\epsilon)}/\pi$ (from the batch or from the moving averages). Its calibration logit

$$g(r)=\log\frac{f(r)}{f(-r)}=2\log\cosh\frac{r+\mu}{2s}-2\log\cosh\frac{r-\mu}{2s}$$

is odd, rises with slope $(2/s)\tanh(\mu/2s)$ at $r=0$ and saturates at $c=2\mu/s$: however confidently a pair is ranked, it agrees with its label with probability at most $\sigma(c)$. The margin is $\gamma_i=r_i-g(r_i)$, so the weight is $\sigma(-g(r_i))$ and the forward loss $-\log\sigma(g(r_i))$; for small $\mu/s$ the slope at zero is $\pi^2/6\approx1.64$ times the normal $2\mu/s^2$. A nonpositive mean or a slope below 0.01 falls back to the linear rule with $\hat k=0.01$. Each step logs the slope as `calib_k` and the ceiling as `calib_c`. On the 1986 test gaps of the reported models the logistic curve fits the observed agreement rates better than the linear one (a conditional log-likelihood higher by 1 to 10 nats), because the agreement rate levels off at large $|r|$; no model has been trained with this option yet.

`--anchor {mean,eos,both}` (variant suffix `-anchor-<kind>`) adds a calibrated base anchor on the chosen answers. With $a_i$ the chosen answer's mean log-probability (`mean`) or the log-probability of its closing EOS token (`eos`, only for answers whose EOS survives truncation), and $a_i^0$ the same under the starting model (computed once before training and saved in `anchor_base.pt`, so no reference forward pass is needed), the drift is $d_i=\beta(a_i-a_i^0)$. The event "the chosen answer is not below the base" is calibrated like the preference: $P(d>0\mid |d|)=\sigma(\hat k_ad)$ with $\hat k_a=2\bar d_B/(s_{d,B}^2+\epsilon)$, at least 0.01, from the batch or, with `--anchor-ema β`, from moving averages. Each pair adds $\mathrm{softplus}((1-\hat k_a)d_i-d_i)$, whose forward value is $-\log\sigma(\hat k_ad_i)$ and whose gradient weight is $\sigma(-\hat k_ad_i)$; the terms are summed per pair and averaged over the batch. When the chosen answers fall below the base on average, $\hat k_a$ sits at 0.01 and the term is a pull on the chosen log-probability with weight about 1/2; when they stay above it, answers far above the base get weights near 0. At the first step the drifts are float noise around 0, and $\epsilon$ keeps $\hat k_a$ at its lower bound there. Each step logs `anchor_<kind>_k`, the batch mean drift and the share below the base. In a first test (full fine-tuning, on-policy pairs, batch 128, lr 3e-5, 30 steps) neither kind worked: with `mean` the chosen answers stayed slightly below the base, $\hat k_a$ stayed at 0.01 and the pull was strong enough to stop preference learning (test accuracy 53.3%, base 53.0%); with `eos` the closing EOS was held up but EOS became the most likely token at every position, so every generated answer was empty.

`--sft-weight w` (suffix `-sft<w>`) adds $w$ times the chosen answers' mean per-token NLL, $-\frac{1}{B}\sum_i s_{w,i}$. `--stop-weight w` (suffix `-stop<w>`) adds $w$ times their stop-decision NLL, the log-likelihood of stopping exactly where the answer stops:

$$\ell^{\mathrm{stop}}_i=-\log p_\theta(\mathrm{EOS}\mid x,y^w_{\lt L})-\sum_{t\lt L}\log\big(1-p_\theta(\mathrm{EOS}\mid x,y^w_{\lt t})\big),$$

averaged over the pairs ($L$ is the position of the closing EOS; an answer cut before its EOS has only the second sum). It needs no base values, is close to 0 for a model that already stops where its answers stop, and pushes back both when the closing EOS collapses and when EOS rises in the middle of an answer. Each step logs `sft_nll`, `stop_nll` and `pref_loss`.

`--sft-adapt` (needs `--micro-batch`, replaces `--sft-weight`) sets the weight $\alpha$ of the chosen NLL from the data at every step. The preference likelihood cannot identify $\alpha$: it depends only on differences of scores, so it is unchanged when every score of a prompt moves by the same amount, which is exactly what the NLL term controls. The three rules therefore use other information:

- `dual` (suffix `-sftdual`): $\alpha$ is the Lagrange multiplier of "the chosen answers' mean per-token log-probability stays within $\delta$ nats of its value under the starting model", updated as $\alpha\leftarrow\max\big(0,\alpha+\eta(\overline{a^0-a}-\delta)\big)$ on each batch before its update (`--sft-delta`, default 0.2; `--sft-dual-lr`, default 1; $a^0$ is computed once, as for `--anchor mean`).
- `project` (suffix `-sftproj`): the smallest $\alpha\ge0$ for which a plain gradient step does not lower the batch mean chosen log-probability $\bar s$ to first order, $\alpha=\max\big(0,\langle g,\nabla\bar s\rangle/\lVert\nabla\bar s\rVert^2\big)$ with $g$ the gradient of the rest of the loss. It costs a second forward and backward pass per micro-batch.
- `ches` (suffix `-sftches`): per pair, $\alpha_i=\beta w_i\max\big(0,\langle h_{w,i},h_{l,i}\rangle/\lVert h_{w,i}\rVert^2-1\big)$, where $h$ is an answer's mean final hidden state and $w_i=\sigma(\gamma_i-r_i)$. Through the last layer, a pair's preference gradient lowers its chosen answer only when the rejected answer's representation points the same way and is larger; the hidden-state inner products are the cheap proxy used by the CHES score in work on likelihood displacement.

Each step logs `sft_alpha` and `sft_nll`, plus `sft_drop` (`dual`), `sft_cos` (`project`) or `sft_ches_ratio` (`ches`).

### Advantage: no per-setting γ search

Fixed-margin SimPO is sensitive to γ. In the SimPO paper, win rate improves as the target margin grows but degrades once it becomes too large (Section 4.3). The best value also differs a lot between settings. The authors grid-search γ ∈ {0.3, 0.5, 1.0, 1.2, 1.4, 1.6} jointly with β and the learning rate, and end up with γ = 1.6, 0.3, 1.0 and 1.4 for Mistral-Base, Mistral-Instruct, Llama-3-Base and Llama-3-Instruct (Table 8). Each candidate is a full training run, and choosing among them needs held-out data.

The calibrated margin removes this search:

- **The margin is set from the data during training.** $\hat k$ is recomputed from every batch, so the margins follow the state of training with no schedule.
- **Scale-free.** Rescaling every gap, for example by a different β, rescales $\hat k$ inversely and leaves the weights unchanged (except at the lower bound of $\hat k$).
- **Lower cost.** One calibrated run replaces the fixed-γ grid plus the selection step. In the experiment below the fixed baseline is the best of six trained candidates, picked on the test pairs themselves; the calibrated margin is trained once.

The lower bound of $\hat k$ is a fixed implementation choice, and the learning rate was not tuned for either rule.

### Limitations

- **The gaps are not normal.** $k=2\mu/\sigma^2$ is exact only for normal gaps. The measured gaps are skewed and heavy-tailed (untrained model: skewness +1.2, excess kurtosis 33, driven by pairs with a one-token answer; trained adapters: excess kurtosis 3.8–6.3), which inflates $\sigma^2$ and biases $\hat k$ downwards. After training, $\sigma(\hat k|r|)$ is still within 0.06–0.08 of the observed agreement rates in eight equal-count bins of $|r|$.
- **$\hat k$ comes from 16 gaps.** The per-batch estimate is noisy (0.02–0.77 early in training).
- The objective ignores the scale of $r$, which is left to the optimiser (learning rate, Adam).
- Ranking accuracy is not generation quality.
- The experiment uses one seed, one model size (Qwen3-0.6B), 4,096 training pairs and one judge; generalisation to larger models is untested.
- Other definitions of the reward gap $r$ (another length normalisation, or a reference-based reward) are not explored.

### Related work

Several methods adapt the per-pair margin or weight of DPO-style objectives. AMaPO gives instance-wise margins that shift effort towards misranked pairs; γ-PO gives larger margins to pairs with larger reward gaps; AlphaDPO adapts the reward margin with a reference-policy ratio. FocalPO reweights towards pairs that are already ranked correctly, and Selective DPO drops the hardest examples. β-DPO adapts β per batch, which is close in spirit to the calibrated margin's temperature correction: with $k$ fixed within a step, the calibrated gradient points in the same direction as the zero-margin gradient with β replaced by $k\beta$. Preference-tuned models also rarely correct rankings that their starting model gets wrong (Chen et al., 2024).

## Data

All pairs come from [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized): training pairs from the `train_prefs` split, test pairs from `test_prefs`.

| File | Contents |
|---|---|
| `data/ultrafeedback_binarized/train_prefs-00000-of-00001.parquet` | Official `train_prefs` split, 61,135 pairs (local only, 226 MB) |
| `data/ultrafeedback_binarized/test_prefs-00000-of-00001.parquet` | Official `test_prefs` split, 2,000 pairs (local only) |
| `data/uf_train4096.jsonl` | 4,096 training pairs from `train_prefs` (local only; built by `prepare_data.py`) |
| `data/uf_devtest1986.jsonl` | The 1,986 test pairs: all eligible `test_prefs` pairs, the concatenation of the two files below (local only) |
| `data/uf_dev500.jsonl`, `data/uf_test1486.jsonl` | The first 500 and the remaining 1,486 test pairs. `prepare_data.py` writes them separately and `score_pairs.py --split dev` / `--split test` scores them separately (local only) |
| `data/uf_original_train.jsonl` | 256-pair subset kept in the repository (the first 256 rows of `uf_train4096.jsonl`), used by the smoke test |
| `data/uf_original_test.jsonl` | 64-pair subset kept in the repository (the first 64 rows of `uf_dev500.jsonl`) |
| `data/alpaca_eval_gpt4_baseline.json` | 805 AlpacaEval instructions with GPT-4 reference answers, used for generation |
| `data/arena-hard-v0.1/question.jsonl` | 500 Arena-Hard v0.1 questions from `lm-sys/arena-hard-auto`, used for generation (local only) |
| `data/alpaca_eval_results/gemma-2b-it/model_outputs.json` | The public AlpacaEval outputs of Gemma-2B-it (805 answers, 22 of them empty), from `tatsu-lab/alpaca_eval` (local only) |
| `data/arena-hard-v0.1/model_answer/gemma-2b-it.jsonl` | The public Arena-Hard v0.1 answers of Gemma-2B-it (500), from the Hugging Face dataset `lmarena-ai/arena-hard-auto` (local only); `gemma-2b-it_outputs.json` holds the same answers in question order |

`prepare_data.py` keeps the two small subsets as prefixes and samples the rest with seed 42. No prompt appears in more than one split, and pairs with an empty or identical chosen and rejected answer are skipped. The JSONL rows are `{"prompt", "chosen", "rejected", "score_chosen", "score_rejected"}`: the whitespace-stripped prompt, the final chosen and rejected assistant messages, and the UltraFeedback annotation scores (the two small subsets keep only the first three fields). The annotation scores are tied in 482 training and 270 test pairs. Such a label carries no preference, so scoring also reports accuracy on the untied pairs.

## Experiment

| Setting | Value |
|---|---|
| Policy | Qwen3-0.6B, LoRA r=16 (α=32) on `q_proj`/`v_proj`, BF16, gradient checkpointing |
| Training data | `data/uf_train4096.jsonl` (4,096 pairs) |
| Optimisation | AdamW, constant lr 1e-4, β=2, batch 16 pairs, 1 epoch (256 updates), seed 42 |
| Lengths | prompt ≤192 tokens (keeps the end), prompt + answer ≤384 tokens (keeps the start); EOS counts as an answer token |
| Variants | fixed γ ∈ {0, 0.5, 1, 1.5, 2, 2.5}, one run each; the calibrated margin $\gamma_i=(1-\hat k)r_i$ with $\hat k=2\bar r_B/s_B^2$ of the current batch, trained once |
| Baseline | the fixed margin with the highest test accuracy (γ = 2), chosen with hindsight |
| Test pairs | the 1,986 pairs of `data/uf_devtest1986.jsonl` (scored as its two parts with `score_pairs.py`, combined by `research/devtest_scores.py`): pairwise accuracy ($r>0$); each variant is compared with the baseline on the same pairs, with 95% bootstrap intervals over pairs and an exact McNemar test |
| Generation | The full AlpacaEval set (804 of 805 prompts; the one prompt that exactly matches a training prompt is excluded) and the full Arena-Hard v0.1 set (500 prompts), Qwen chat template with thinking disabled, temperature 0.9, top-p 1, ≤4096 new tokens, 16 prompts per sampling group. Both policies use the same sampling seed per prompt group |
| External models | The public answers of Gemma-2B-it on both prompt sets, and the GPT-4 Turbo reference answers of AlpacaEval, added to the generation directories as one more policy (`research/add_reference.py`) and judged in the same way |
| Judge | GPT-6.2-Sol (medium reasoning, through the Codex CLI; `research/llm_judge.py`), in both answer orders: a win needs both orders to agree, anything else is a tie. Win rate $=(W+0.5T)/N$ with a 95% prompt-bootstrap interval |

There is no separate development set. The fixed baseline is the best fixed margin on the test pairs, which tilts the comparison in its favour; the calibrated margin is not tuned on anything. The win rates are local comparisons with one judge, not official AlpacaEval 2 or Arena-Hard scores.

## Results

Run directories: `outputs/run-bs16-lr0.0001-ep1-seed42-C2` (fixed γ ∈ {0, 1, 2} and the calibrated adapter, stored as `calibrated-batch`), `outputs/run-bs16-lr0.0001-ep1-seed42-AB` (γ = 0.5, 1.5) and `outputs/run-bs16-lr0.0001-ep1-seed42-20261122-g2.5-g3` (γ = 2.5). All share the configuration above; the calibrated margin is trained once, with no tuning.

### Preference pairs

| Variant | Train acc (4,096 pairs) | Test acc (1,986 pairs) | Δ test vs fixed γ = 2 (95% CI) | McNemar p |
|---|---:|---:|---:|---:|
| untrained model | 56.30% | 55.19% | −10.88 (−13.44, −8.46) | <0.001 |
| fixed γ = 0 | 69.65% | 63.65% | −2.42 (−3.83, −1.01) | <0.001 |
| fixed γ = 0.5 | 70.97% | 64.80% | −1.26 (−2.42, −0.05) | 0.050 |
| fixed γ = 1 | 71.34% | 65.46% | −0.60 (−1.66, +0.45) | 0.31 |
| fixed γ = 1.5 | 72.00% | 65.56% | −0.50 (−1.31, +0.25) | 0.25 |
| **fixed γ = 2** (best on test) | 72.58% | **66.06%** | baseline | — |
| fixed γ = 2.5 | **73.10%** | 65.96% | −0.10 (−0.81, +0.60) | 0.89 |
| calibrated | 71.90% | 65.61% | −0.45 (−1.81, +0.81) | 0.53 |

Training accuracy is the fit to the 4,096 training pairs after the single epoch. It keeps rising with γ, while test accuracy rises up to about γ = 1 and is flat from there on. The calibrated margin is 9 pairs behind the best fixed margin, a difference the test cannot distinguish from zero. Log-loss is not comparable between the two rules: the calibrated likelihood does not push the scale of $r$, so the log-loss of the raw gaps is higher (1.07 vs 0.74 on the test pairs). During training $\hat k$ averaged 0.23, and 47.4% of the gradient weight fell on misranked pairs, close to an even split. That split is what the model predicts: if $p(a)/p(-a)=e^{\hat ka}$ (see "Estimating $k$"), then $p(a)\thinspace \sigma(-\hat ka)=p(-a)\thinspace \sigma(\hat ka)$, so at every $|r|$ the correctly ranked and the misranked pairs carry the same total weight.

![Reward accuracy against γ, reward-gap distributions and log-likelihood of chosen responses](figures/png/simpo/simpo_fig3_margin.png)

*Drawn after Figure 3 of the SimPO paper. (a) Train and test accuracy of the fixed margins against γ, with the calibrated margin as horizontal lines (the figure labels the 1,986 test pairs "val"). (b) Distribution of the reward gap $r$ on the test pairs. (c) Average per-token log-probability of the chosen responses on the test pairs.*

The calibrated margin produces a wider distribution of reward gaps and a lower log-likelihood of $y^w$ than any fixed γ: the mean average log-probability of the chosen responses is −4.41, against −2.65 for γ = 0 down to −3.24 for γ = 2.5, and −1.96 before training. This holds although its mean margin during training (1.02) is about that of γ = 1 and below those of γ ≥ 1.5. The calibrated likelihood does not tie the gaps to a target, so the scale of $r$ grows more freely, which is also why its log-loss on raw gaps is higher.

### Generation

Generation on the full AlpacaEval set (804 prompts) and the full Arena-Hard v0.1 set (500 prompts), judged by GPT-6.2-Sol. Every answer ended before the 4,096-token limit (longest 2,259 tokens). Every prompt is judged in both answer orders, in separate calls of 8 prompts, with the first-named answer in slot A for half of the prompts in each pass; it wins a prompt only if both orders prefer it, loses if both prefer the other answer, and otherwise ties.

| Prompts | Comparison | Wins / ties / losses | Win rate (95% CI) | LC win rate (95% CI) | Order-consistent |
|---|---|---:|---:|---:|---:|
| AlpacaEval (804) | calibrated vs fixed γ = 2 | 617 / 90 / 97 | 82.3% (80.0%–84.7%) | 82.8% (80.0%–85.7%) | 89.2% |
| Arena-Hard (500) | calibrated vs fixed γ = 2 | 420 / 40 / 40 | 88.0% (85.4%–90.5%) | 87.3% (84.1%–90.6%) | 92.0% |
| AlpacaEval (804) | calibrated vs GPT-4 reference | 8 / 5 / 791 | 1.3% (0.6%–2.1%) | 1.3% (0.6%–2.0%) | 99.5% |
| AlpacaEval (804) | fixed γ = 2 vs GPT-4 reference | 4 / 1 / 799 | 0.6% (0.1%–1.1%) | 0.5% (0.0%–1.1%) | 100% |
| AlpacaEval (804) | calibrated vs Gemma-2B-it | 187 / 55 / 562 | 26.7% (23.8%–29.7%) | 25.7% (20.7%–30.4%) | 93.3% |
| AlpacaEval (804) | fixed γ = 2 vs Gemma-2B-it | 90 / 34 / 680 | 13.3% (11.1%–15.6%) | 11.7% (8.9%–14.6%) | 95.8% |
| Arena-Hard (500) | calibrated vs Gemma-2B-it | 147 / 55 / 298 | 34.9% (31.0%–38.8%) | 34.5% (25.5%–43.9%) | 89.0% |
| Arena-Hard (500) | fixed γ = 2 vs Gemma-2B-it | 53 / 20 / 427 | 12.6% (9.9%–15.4%) | 11.1% (7.2%–15.2%) | 96.0% |

The judge chose slot A 54.5% (AlpacaEval) and 53.1% (Arena-Hard) of the time in the head-to-head comparisons. The length-controlled (LC) win rate follows AlpacaEval 2: a logistic model $\mathrm{logit}\thinspace P(\text{win})=a+b\tanh(\Delta/\mathrm{sd}\thinspace \Delta)$ of the per-prompt score (1, 0.5, 0) on the difference $\Delta$ in answer length (characters) is fitted, and the LC win rate is $\sigma(a)$, the win rate with the length term set to zero (`research/lc_winrate.py`; AlpacaEval's instruction-difficulty term needs many models and is left out, so the number is not comparable with the leaderboard). The fitted length coefficient is $b=-0.09$ on AlpacaEval and $b=+0.18$ on Arena-Hard, and the LC win rate stays within one point of the raw one. The gap is not explained by length. Calibrated answers are longer on average (AlpacaEval 431 vs 319 tokens, Arena-Hard 702 vs 500) and in 81% and 85% of prompts, but the win rate does not rise with the length difference:

| Calibrated answer vs baseline | AlpacaEval prompts | AlpacaEval win rate | Arena-Hard prompts | Arena-Hard win rate |
|---|---:|---:|---:|---:|
| more than 25% longer | 475 | 79.5% | 314 | 87.3% |
| within 25% | 264 | 86.6% | 157 | 89.8% |
| more than 25% shorter | 65 | 86.2% | 29 | 86.2% |

A linear fit of the score on the log length ratio gives 0.84 at equal length with slope −0.06 on AlpacaEval, and 0.88 with slope +0.01 on Arena-Hard.

Against the GPT-4 reference answers on AlpacaEval both policies lose almost every prompt (only 13 prompts give either policy any credit), so this comparison is at its floor and does not separate them; a 0.6B model is far from GPT-4 under this judge.

Gemma-2B-it is a weaker external model (its LC win rate against GPT-4 Turbo on the official AlpacaEval 2 leaderboard is 5.4%). Both 0.6B policies still lose to it, but the calibrated policy wins two to three times as often as the fixed margin. Its LC interval on Arena-Hard is wide because its answers are about twice as long as Gemma's (3,311 vs 1,603 characters) and the length differences are widely spread; the point estimate barely moves.

### Analysis

![Reward margin against length difference, and average log-probability against response length](figures/png/simpo/simpo_fig2_length.png)

*Drawn after Figure 2 of the SimPO paper, on the test pairs and only on responses that were not truncated by the 384-token limit: 966 pairs in (a), 2,418 responses in (b) and (c). (a) Mean reward gap by the length difference $|y^w|-|y^l|$, with 95% intervals. (b, c) Average per-token log-probability against response length.*

Before training the reward gap tracks length: it is negative when $y^w$ is the shorter answer, and the average log-probability of a response has Spearman correlation 0.34 with its length. After training this dependence is gone (ρ = 0.06 for fixed γ = 2 and 0.07 for the calibrated margin), and both trained policies keep a positive mean margin when $y^w$ is shorter.

| AlpacaEval (804 prompts) | Arena-Hard (500 prompts) |
|---|---|
| ![Per-prompt outcomes against Gemma-2B-it on AlpacaEval](figures/png/simpo/simpo_fig7_heatmap.png) | ![Per-prompt outcomes against Gemma-2B-it on Arena-Hard](figures/png/simpo/simpo_fig8_heatmap.png) |

*Drawn after Figure 7 of the SimPO paper: per-prompt outcomes of the two policies (A) against the same baseline B = Gemma-2B-it; A ≥ B means the judge gives A at least a tie.*

When only one of the two policies matches or beats Gemma-2B-it on a prompt, it is almost always the calibrated one: 136 against 18 prompts on AlpacaEval and 139 against 10 on Arena-Hard (exact McNemar p ≈ 1e-23 and 3e-30).

On preference pairs the calibrated margin ties the tuned fixed margin; on generation the judge clearly prefers it on both prompt sets, head to head and against the same external model. This is one seed and one judge.

## Repository layout

Local LoRA adapters are grouped under `models/`. Load the reported batch-calibrated adapter from `models/calibrated-batch/` and the current fixed-margin adapters from `models/fixed-gamma/fixed-g<G>/`. Earlier adapters are grouped by training run under `models/archive/`.

| Path | Contents |
|---|---|
| `adaptive_simpo/margins.py` | Fixed and calibrated margins (`compute_margins`), the calibration slope $2\bar r/s^2$ (`calibration_slope`) and its moving-average version (`MomentEMA`), the logistic calibration logit (`logistic_logit`), the margin loss on any reward gap with gradient-weight statistics (`margin_loss`, `simpo_loss`) |
| `adaptive_simpo/rewards.py` | Reward gaps for `--reward`: SimPO, DPO, DPO without reference, R-DPO, ORPO (`reward_gap`) |
| `adaptive_simpo/modeling.py` | Prompt templating, truncation, length-normalised answer log-probabilities (answer positions only, chunked through `lm_head`), model/adapter loading |
| `prepare_data.py` | Builds the train/dev/test JSONL subsets from the official Parquet splits |
| `train.py` | Trains one variant; writes LoRA weights, `metrics.jsonl` (per step), `margin_stats.json`, `training_args.json` |
| `score_pairs.py` | Scores adapters and the base model on the two parts of the test set (`--split dev`, `--split test`) or on the training pairs (`--split train`); writes `<split>_scores.{json,csv}`, and `selection.json` for `dev` |
| `generate.py` | Samples answers for several adapters on the same prompts; caches each prompt group |
| `summarize.py` | Collects everything into `RUN/results.md`: training and dev table, paired test comparisons against the baseline, and the GPT-judge win rates |
| `run_experiment.ps1` | Runs the whole pipeline end to end; the judging step calls `research/llm_judge.py` (GPT-6.2-Sol, low reasoning effort) for every non-fixed variant against the dev-selected baseline |
| `research/` | `merge_runs.py` (combines run directories, optionally keeping only selected adapters), `llm_judge.py` (blind two-order judging with a GPT model through the Codex CLI), `lc_winrate.py` (length-controlled win rate of a judged comparison), `add_reference.py` (adds the AlpacaEval reference answers, or another model's AlpacaEval outputs, to a generation directory as one more policy), `devtest_scores.py` (accuracy on the 1,986 test pairs and paired comparisons with a baseline, from the scores of the two parts), `response_logps.py` (per-response average log-probabilities and answer lengths on the test pairs, for the analysis figures) |
| `figures/png/simpo/` | The four figures above, drawn after Figures 2, 3 and 7 of the SimPO paper |
| `tests/` | Unit tests for the margin formulas and gradients, baseline selection, and a CPU end-to-end smoke test with a tiny random Qwen3 |
| `data/` | Training and test pairs, official UltraFeedback splits, AlpacaEval instructions (see Data) |
| `models/`, `papers/`, `.venv/`, `outputs/` | Local only (git-ignored): the Qwen3-0.6B checkpoint and the trained adapters, the SimPO paper, the Python environment, experiment outputs |

## References

- Yu Meng, Mengzhou Xia, Danqi Chen. *SimPO: Simple Preference Optimization with a Reference-Free Reward.* NeurIPS 2024. [arXiv:2405.14734](https://arxiv.org/abs/2405.14734)
- Ruibo Deng, Duanyu Feng, Wenqiang Lei. *AMaPO: Adaptive Margin-attached Preference Optimization for Language Model Alignment.* AAAI 2026. [arXiv:2511.09385](https://arxiv.org/abs/2511.09385)
- Jie Sun et al. *Robust Preference Optimization via Dynamic Target Margins* (γ-PO). Findings of ACL 2025. [arXiv:2506.03690](https://arxiv.org/abs/2506.03690)
- Junkang Wu et al. *AlphaDPO: Adaptive Reward Margin for Direct Preference Optimization.* ICML 2025. [arXiv:2410.10148](https://arxiv.org/abs/2410.10148)
- Tong Liu et al. *FocalPO: Enhancing Preference Optimizing by Focusing on Correct Preference Rankings.* ACL 2025 (short). [arXiv:2501.06645](https://arxiv.org/abs/2501.06645)
- Chengqian Gao et al. *Principled Data Selection for Alignment: The Hidden Risks of Difficult Examples* (Selective DPO). ICML 2025. [arXiv:2502.09650](https://arxiv.org/abs/2502.09650)
- Junkang Wu et al. *β-DPO: Direct Preference Optimization with Dynamic β.* NeurIPS 2024. [arXiv:2407.08639](https://arxiv.org/abs/2407.08639)
- Angelica Chen et al. *Preference Learning Algorithms Do Not Learn Preference Rankings.* NeurIPS 2024. [arXiv:2405.19534](https://arxiv.org/abs/2405.19534)
