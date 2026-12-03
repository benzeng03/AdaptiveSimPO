"""Train one preference-optimisation policy on JSONL pairs: a margin rule (--margin fixed or
calibrated) applied to a reward gap (--reward simpo, dpo, dpo-noref, r-dpo or orpo; see
adaptive_simpo/rewards.py). The loss is softplus(gamma_i - r_i), plus the chosen answer's NLL for ORPO.

DPO and R-DPO use summed log-probabilities and the frozen base model as reference: with LoRA the
reference is the same model with the adapter disabled, so no second copy is loaded; with full
fine-tuning a frozen copy of the base model is kept on the device.

Every variant shares the model, data, shuffling order, LoRA initialisation and
optimiser settings for a given --seed, so only the margin rule differs.

--anchor adds a calibrated base anchor for the chosen answers: with d_i = beta * (a_i - a_i0), a the
chosen answer's mean log-probability (mean) and/or its closing-EOS log-probability (eos) and a_i0 the
same under the starting model (computed once before training and kept in OUTPUT/anchor_base.pt), each
pair adds softplus((1 - k) d_i - d_i), k = max(2 mean(d) / (var(d) + 1e-3), 0.01) over the batch (or EMA
moments, --anchor-ema): a second event "the chosen answer is not below the base", calibrated like the preference
(adaptive_simpo/margins.anchor_margins). The terms are summed per pair and averaged over the batch.

--sft-weight w adds w times the chosen answers' mean per-token NLL; --stop-weight w adds w times their
stop-decision NLL, -log p(EOS) at the closing EOS plus -log(1 - p(EOS)) at every earlier answer position
(no base values needed: it teaches both "stop here" and "do not stop here"). Both are averaged over the pairs.

--sft-adapt sets the weight alpha of that chosen NLL from the data at every step instead (needs --micro-batch;
the preference likelihood cannot identify it, being invariant to a common shift of the scores):
  dual     a Lagrange multiplier for "the chosen answers' mean per-token log-probability stays within
           --sft-delta nats of its value under the starting model": alpha <- max(0, alpha + --sft-dual-lr *
           (mean(a0 - a) - delta)), from the batch before its update (a0 as for --anchor mean);
  project  the smallest alpha >= 0 for which the update does not lower the batch mean chosen log-probability
           to first order (plain gradient step): alpha = max(0, <g_pref, g_s> / |g_s|^2), g_s the gradient of
           that mean; costs a second forward/backward per micro-batch;
  ches     per pair alpha_i = beta * w_i * max(0, <h_w, h_l> / |h_w|^2 - 1), h the answers' mean final hidden
           states and w_i = sigmoid(gamma_i - r_i): the hidden-state proxy (as in the CHES score of
           likelihood displacement) for the rejected answer's gradient pulling the chosen one down.

With --checkpoint-every N the trainable weights, optimiser state and running statistics are
saved to OUTPUT/checkpoint every N steps; rerunning the same command with --resume continues
from there (the data order is fixed by --seed, so the batches already trained on are skipped).
The checkpoint is removed once the run finishes.
"""
import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from adaptive_simpo import evalcache
from adaptive_simpo.margins import (ANCHORS, CENTERS, FAMILIES, K_MIN, KINDS, MAD_TO_SD, ZP_SIGMAS, ZP_WEIGHTS,
                                    MarginConfig, MomentEMA, ZeroParamScale, anchor_loss, margin_loss)
from adaptive_simpo.modeling import TRUNCATIONS, batch_logp_sums, read_jsonl, stored_logp_sums
from adaptive_simpo.rewards import DEFAULT_BETA, NEEDS_REFERENCE, REWARDS, reward_gap
from adaptive_simpo.optim import MasterAdamW, make_optimizer

HERE = Path(__file__).resolve().parent


SFT_ADAPT = ("none", "dual", "project", "ches")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(HERE / "models/Qwen3-0.6B"))
    p.add_argument("--data", default=str(HERE / "data/uf_train4096.jsonl"))
    p.add_argument("--output", required=True)
    p.add_argument("--reward", choices=REWARDS, default="simpo",
                   help="reward gap the margin acts on (adaptive_simpo/rewards.py)")
    p.add_argument("--margin", choices=KINDS, default="calibrated", help="margin rule")
    p.add_argument("--k-het", type=float, default=0.0,
                   help="calibrated: per-pair slope k / (1 + k_het (u_i / mean u - 1)), u = 1/L_w + 1/L_l "
                        "(short answers get a higher temperature); 0 = one slope per batch")
    p.add_argument("--k-grad", action="store_true",
                   help="calibrated: let gradients flow through k = 2 mean / (var + eps) (scale-invariant loss)")
    p.add_argument("--k-center", choices=CENTERS, default="zero",
                   help="calibrated (normal family): logit k (r_i - c), c = 0 or the batch median of the gaps "
                        "(detached); works with and without --k-grad")
    p.add_argument("--gamma", type=float, default=0.5, help="fixed margin (reward units)")
    p.add_argument("--zp-sigma", choices=ZP_SIGMAS, default="sd",
                   help="--margin zeroparam: sigma0 = SD (sd, the default) or 1.4826 MAD (mad) of the base model's "
                        "gaps over the training set, computed in one no-grad pass before training; or the "
                        "cumulative mean of the batch gap SDs over the LR-warmup updates, then frozen (warmup; "
                        "noisy when there are few warmup updates)")
    p.add_argument("--zp-weight", choices=ZP_WEIGHTS, default="moment",
                   help="--margin zeroparam: outer weight max(0, 1 - alpha z) with the batch z-score (moment) or "
                        "the rank normal score (rank), the normal-CDF gate 2 Phi(z_len) centred at 0 (phi0) or at "
                        "the batch mean (phimu), z_len = (r - c) / batch SD * sqrt(L_eff / mean L_eff), or none")
    p.add_argument("--zp-sign", choices=("plus", "minus"), default="plus",
                   help="--margin zeroparam: alpha = exp(+-skew / sqrt(kurtosis)); plus = anti-noise mode")
    p.add_argument("--zp-margin-quantile", type=float, default=None, metavar="P",
                   help="--margin zeroparam: logit r / sigma0 - Phi^-1(P), i.e. the margin is the P-quantile "
                        "sigma0 Phi^-1(P) of a mean-0 normal with SD sigma0; default logit r / sigma0 - 1")
    p.add_argument("--zp-margin-empirical", action="store_true",
                   help="with --zp-margin-quantile P and --zp-sigma mad|sd: the margin is the P-quantile of the base "
                        "model's own training-set gaps (logit r / sigma0 - Q_P / sigma0) instead of sigma0 Phi^-1(P)")
    p.add_argument("--stored-logprobs", action=argparse.BooleanOptionalAction, default=True,
                   help="--zp-sigma sd|mad: take the base gaps from the log-probabilities stored with on-policy "
                        "answers (onpolicy/decode.py), where the training encoding reproduces the sampled tokens, "
                        "and run the base forward pass only on the other pairs; --no-stored-logprobs: forward on all")
    p.add_argument("--k-ema", type=float, default=0.0,
                   help="calibrated margin: estimate k = 2 mean / var from exponential moving averages "
                        "(this decay, bias-corrected, one update per micro-batch) of the gap mean and "
                        "second moment instead of the current batch alone; 0 = current batch only")
    p.add_argument("--k-family", choices=FAMILIES, default="normal",
                   help="calibrated margin: reference distribution of the gaps, estimated from their mean "
                        "and variance. normal: linear logit 2 mean r / var; logistic: logistic location "
                        "model, a logit that rises with slope (2/s) tanh(mean/2s) and saturates at "
                        "2 mean / s, s = sqrt(3 var) / pi (adaptive_simpo/margins.py)")
    p.add_argument("--k-min", type=lambda v: None if v.lower() == "none" else float(v), default=K_MIN,
                   help="calibrated (normal family): lower bound of k (default 0.01); 'none' = no bound, "
                        "so batches with a nonpositive mean gap get k <= 0")
    p.add_argument("--beta", type=float, default=None,
                   help="reward scale; default 2.0 for simpo, 0.1 for dpo / dpo-noref / r-dpo, 1.0 for orpo, "
                        "and 1.0 for --margin zeroparam (r = plain mean log-prob difference; beta cancels in r / sigma0)")
    p.add_argument("--rdpo-alpha", type=float, default=0.05,
                   help="r-dpo: r = DPO gap + alpha * (|y_w| - |y_l|) in answer tokens")
    p.add_argument("--orpo-lambda", type=float, default=0.1,
                   help="orpo: loss = NLL(y_w) + lambda * preference loss")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accumulate", type=int, default=1,
                   help="micro-batches per update; margins are computed per micro-batch")
    p.add_argument("--micro-batch", type=int, default=0,
                   help="two-pass large batches: margins (and k) from all --batch-size gaps, computed in a "
                        "no-grad pass in micro-batches of this size, then forward/backward in the same "
                        "micro-batches; 0 = one pass over the whole batch")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--schedule", choices=("constant", "cosine"), default="constant",
                   help="cosine: 10%% warmup, cosine decay, grad-norm clip 1 (SimPO recipe)")
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--max-prompt", type=int, default=192)
    p.add_argument("--truncation", choices=TRUNCATIONS, default="always",
                   help="always: cut every prompt to --max-prompt; simpo: cut only pairs longer than "
                        "--max-length, as SimPO/TRL do (see modeling.encode_pair)")
    p.add_argument("--no-eos-reward", dest="eos_reward", action="store_false",
                   help="leave each answer's closing EOS token out of the reward gap (it then gets no "
                        "gradient from the preference loss); scoring after training keeps it")
    p.add_argument("--anchor", choices=ANCHORS, default="none",
                   help="calibrated base anchor on the chosen answers: mean = their mean log-probability, "
                        "eos = their closing EOS log-probability, both = the two terms (see the module doc)")
    p.add_argument("--anchor-ema", type=float, default=0.0,
                   help="anchor slope k from EMA moments of the drifts with this decay (0 = current batch)")
    p.add_argument("--sft-weight", type=float, default=0.0,
                   help="add this times the chosen answers' NLL (mean per-token, averaged over the pairs)")
    p.add_argument("--stop-weight", type=float, default=0.0,
                   help="add this times the chosen answers' stop-decision NLL: -log p(EOS) at the closing EOS "
                        "and -log(1 - p(EOS)) at every other answer position, summed per answer and "
                        "averaged over the pairs")
    p.add_argument("--sft-adapt", choices=SFT_ADAPT, default="none",
                   help="set the chosen-NLL weight from the data each step: dual, project or ches "
                        "(see the module doc; needs --micro-batch)")
    p.add_argument("--sft-delta", type=float, default=0.2,
                   help="--sft-adapt dual: allowed drop of the chosen mean log-probability (nats/token)")
    p.add_argument("--sft-dual-lr", type=float, default=1.0,
                   help="--sft-adapt dual: step size of the multiplier per nat/token of excess drop")
    p.add_argument("--no-chat-prompt", dest="chat_prompt", action="store_false")
    p.add_argument("--lora", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-lora trains every weight (full fine-tuning)")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--attn-implementation", default=None,
                   help="attention kernel passed to from_pretrained, e.g. sdpa, flash_attention_2 "
                        "(default: the transformers default)")
    p.add_argument("--eval-data", nargs="*", default=[], metavar="FILE",
                   help="after training, score the model on these pair files and cache the summed "
                        "log-probabilities in OUTPUT/eval_cache (score_pairs.py reuses them)")
    p.add_argument("--fp32-master", choices=("auto", "gpu", "cpu", "off"), default="auto",
                   help="AdamW on fp32 copies of bf16 weights (auto: whenever a trainable weight is "
                        "below fp32, i.e. full fine-tuning in bf16; cpu: keep the copies and moments "
                        "in CPU memory)")
    p.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    p.add_argument("--checkpoint-every", type=int, default=32,
                   help="save a resumable checkpoint every N steps (at optimiser updates); 0 = never")
    p.add_argument("--resume", action="store_true",
                   help="continue from OUTPUT/checkpoint if there is one, else start over in OUTPUT")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def margin_config(args):
    return MarginConfig(kind=args.margin, gamma=args.gamma, k_ema=args.k_ema, family=args.k_family,
                        k_het=getattr(args, "k_het", 0.0), k_grad=getattr(args, "k_grad", False),
                        k_center=getattr(args, "k_center", "zero"),
                        k_min=getattr(args, "k_min", K_MIN),
                        # the --zp-sigma default (sd) only applies to the zeroparam loss; other margins keep the
                        # neutral value, and old training args without the key were trained with "warmup"
                        zp_sigma=getattr(args, "zp_sigma", "warmup") if args.margin == "zeroparam" else "warmup",
                        zp_weight=getattr(args, "zp_weight", "moment"),
                        zp_sign=-1 if getattr(args, "zp_sign", "plus") == "minus" else 1,
                        zp_margin=getattr(args, "zp_margin_quantile", None),
                        zp_margin_empirical=getattr(args, "zp_margin_empirical", False))


def default_beta(args):
    """The reward's default beta; 1 for the zeroparam loss, whose gap is the plain mean log-probability difference
    (it divides the gap by its own scale sigma0, so beta cancels: r / sigma0 is the same for every beta)."""
    return 1.0 if args.margin == "zeroparam" else DEFAULT_BETA[args.reward]


def variant_name(args, cfg):
    """fixed-g2 / calibrated for SimPO; otherwise <reward>[-a<alpha>|-l<lambda>][-b<beta>]-<margin>,
    with beta only when it is not the default (e.g. dpo-fixed-g0, rdpo-a0.05-calibrated)."""
    if args.reward == "simpo" and args.beta == default_beta(args):
        return cfg.name + anchor_suffix(args)
    tag = {"r-dpo": f"rdpo-a{args.rdpo_alpha:g}", "orpo": f"orpo-l{args.orpo_lambda:g}"}.get(args.reward, args.reward)
    if args.beta != default_beta(args):
        tag += f"-b{args.beta:g}"
    return f"{tag}-{cfg.name}{anchor_suffix(args)}"


def anchor_suffix(args):
    """-anchor-<kind>[-ema<b>], -sft<w>, -stop<w> for the extra terms in use."""
    anchor, out = getattr(args, "anchor", "none"), ""
    if anchor != "none":
        out += f"-anchor-{anchor}" + (f"-ema{args.anchor_ema:g}" if args.anchor_ema else "")
    if getattr(args, "sft_weight", 0.0):
        out += f"-sft{args.sft_weight:g}"
    if getattr(args, "stop_weight", 0.0):
        out += f"-stop{args.stop_weight:g}"
    adapt = getattr(args, "sft_adapt", "none")
    if adapt != "none":
        out += {"dual": "-sftdual", "project": "-sftproj", "ches": "-sftches"}[adapt]
    return out


ANCHOR_KINDS = {"none": (), "mean": ("mean",), "eos": ("eos",), "both": ("mean", "eos")}


def base_gap_scale(model, rows, encode, batch_size, args):
    """1.4826 MAD (and SD, median) of the reward gaps under the (untrained) model over the training rows.

    On-policy rows that carry the base model's log-probabilities from sampling (onpolicy/decode.py ->
    annotate.py) take their gap from those where the training encoding reproduces the sampled tokens
    (modeling.stored_logp_sums); only the other rows get a forward pass (--no-stored-logprobs: all of them)."""
    sums = torch.zeros(len(rows), 4, dtype=torch.float64)  # chosen_sum, rejected_sum, chosen_len, rejected_len
    todo, stored, foreign = list(range(len(rows))), 0, 0
    if getattr(args, "stored_logprobs", True):
        keys = ("tokenizer", "max_length", "max_prompt", "chat_prompt", "truncation", "exclude_eos")
        todo = []
        for i, row in enumerate(rows):
            # logprobs sampled from another model than the one trained here are not its base log-probabilities
            same = Path(str(row.get("logprob_model", args.model))).name == Path(str(args.model)).name
            foreign += not same
            s = stored_logp_sums(row, **{k: encode[k] for k in keys}) if same else None
            if s is None:
                todo.append(i)
            else:
                sums[i] = torch.tensor(s, dtype=torch.float64)
        stored = len(rows) - len(todo)
    with torch.no_grad():
        for b in range(0, len(todo), batch_size):
            idx = todo[b:b + batch_size]
            out = batch_logp_sums(model, [rows[i] for i in idx], **encode)[:4]
            sums[idx] = torch.stack([t.double().cpu() for t in out], 1)
    cs, rs, cl, rl = sums.unbind(1)
    r = reward_gap(args.reward, args.beta, cs, rs, cl, rl, alpha=args.rdpo_alpha).double()
    med = r.median()
    mad = (r - med).abs().median().item()
    return dict(sigma=MAD_TO_SD * mad, mad=mad, median=med.item(), sd=r.std(correction=0).item(), n=r.numel(),
                gaps=r.float(), n_stored=stored, n_forward=len(todo), n_other_model=foreign)


def base_anchor_values(model, rows, encode, batch_size):
    """Chosen answers' mean and closing-EOS log-probabilities under the (untrained) model, per row."""
    mean, eos, has = [], [], []
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            cs, _, cl, _, ce, _, ch, _ = batch_logp_sums(model, rows[i:i + batch_size], **encode, with_eos=True)
            mean.append((cs.float() / cl).cpu())
            eos.append(ce.float().cpu())
            has.append(ch.cpu())
    return dict(mean=torch.cat(mean), eos=torch.cat(eos), has_eos=torch.cat(has))


# Arguments that may differ between an interrupted run and its resumption.
RESUME_FREE = {"output", "resume", "checkpoint_every", "device", "max_steps", "eval_data"}


def save_checkpoint(output, model, optimizer, scheduler, state):
    """Write OUTPUT/checkpoint atomically: build checkpoint.tmp, then swap it in."""
    tmp, final, old = output / "checkpoint.tmp", output / "checkpoint", output / "checkpoint.old"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    if not isinstance(optimizer, MasterAdamW):  # with fp32 masters the weights are in the optimiser
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                   tmp / "trainable.pt")
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    if scheduler is not None:
        torch.save(scheduler.state_dict(), tmp / "scheduler.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    if final.exists():
        shutil.rmtree(old, ignore_errors=True)
        final.rename(old)
    tmp.rename(final)
    shutil.rmtree(old, ignore_errors=True)


def find_checkpoint(output):
    for name in ("checkpoint", "checkpoint.old"):  # .old survives a crash in the middle of the swap
        if (output / name / "state.json").exists():
            return output / name
    return None


def load_checkpoint(ckpt, model, optimizer, scheduler):
    if (ckpt / "trainable.pt").exists():
        trainable = torch.load(ckpt / "trainable.pt", map_location="cpu")
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if set(trainable) != set(params):
            raise SystemExit(f"checkpoint {ckpt} does not match the model's trainable parameters")
        with torch.no_grad():
            for name, value in trainable.items():
                params[name].copy_(value)
    optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu"))
    if scheduler is not None:
        scheduler.load_state_dict(torch.load(ckpt / "scheduler.pt", map_location="cpu"))
    return json.loads((ckpt / "state.json").read_text(encoding="utf-8"))


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 < args.max_prompt < args.max_length:
        parser.error("require 0 < max-prompt < max-length")
    if min(args.epochs, args.batch_size, args.accumulate) < 1:
        parser.error("epochs, batch-size and accumulate must be positive")
    if args.beta is None:
        args.beta = default_beta(args)
    if not (math.isfinite(args.beta) and args.beta > 0):
        parser.error("beta must be positive and finite")
    if not math.isfinite(args.rdpo_alpha) or not (math.isfinite(args.orpo_lambda) and args.orpo_lambda >= 0):
        parser.error("rdpo-alpha must be finite and orpo-lambda finite and >= 0")
    if args.micro_batch < 0 or (args.micro_batch and (args.accumulate > 1 or args.reward == "orpo")):
        parser.error("--micro-batch must be >= 0 and cannot be combined with --accumulate or --reward orpo")
    if args.k_ema and args.margin != "calibrated":
        parser.error("--k-ema applies only to --margin calibrated")
    if args.k_family != "normal" and args.margin != "calibrated":
        parser.error("--k-family applies only to --margin calibrated")
    if not 0 <= args.anchor_ema < 1 or (args.anchor_ema and args.anchor == "none"):
        parser.error("--anchor-ema must be in [0, 1) and needs --anchor")
    for name in ("sft_weight", "stop_weight"):
        if not (math.isfinite(getattr(args, name)) and getattr(args, name) >= 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and >= 0")
    if args.sft_weight and args.reward == "orpo":
        parser.error("--sft-weight: orpo already includes the chosen NLL (--orpo-lambda)")
    adapt = args.sft_adapt
    if adapt != "none" and (not args.micro_batch or args.sft_weight):
        parser.error("--sft-adapt needs --micro-batch and replaces --sft-weight")
    if not (math.isfinite(args.sft_delta) and math.isfinite(args.sft_dual_lr) and args.sft_dual_lr >= 0):
        parser.error("--sft-delta must be finite and --sft-dual-lr finite and >= 0")
    kinds = ANCHOR_KINDS[args.anchor]
    extras = bool(kinds) or args.sft_weight > 0 or args.stop_weight > 0 or adapt != "none"
    anchor_emas = {kind: MomentEMA(args.anchor_ema) if args.anchor_ema else None for kind in kinds}
    try:
        cfg = margin_config(args)
    except ValueError as err:
        parser.error(str(err))
    ema = MomentEMA(cfg.k_ema) if cfg.kind == "calibrated" and cfg.k_ema else None
    if cfg.kind == "zeroparam" and args.reward in NEEDS_REFERENCE:
        parser.error("zeroparam is reference-free: with a reference every base gap is 0, so sigma0 is undefined")
    variant = variant_name(args, cfg)
    output = Path(args.output)
    if args.checkpoint_every < 0:
        parser.error("checkpoint-every must be >= 0")
    ckpt = find_checkpoint(output) if args.resume and output.exists() else None
    if ckpt is None and output.exists() and any(output.iterdir()):
        if not args.resume:
            parser.error(f"output directory is not empty: {output}")
        if (output / "margin_stats.json").exists():
            parser.error(f"{output} already holds a finished run")
        print(f"[train] no checkpoint in {output}: starting over", flush=True)
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    if ckpt is not None:
        saved = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))["args"]
        # an option added after the checkpoint was written counts as its default there
        changed = {k: (saved.get(k, parser.get_default(k)), v) for k, v in vars(args).items()
                   if k not in RESUME_FREE and saved.get(k, parser.get_default(k)) != v}
        if changed:
            parser.error(f"--resume with different arguments than the checkpoint (old, new): {changed}")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    rows = read_jsonl(args.data)
    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=True, collate_fn=list,
                        generator=torch.Generator().manual_seed(args.seed))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    load = dict(dtype=dtype)
    if args.attn_implementation:
        load["attn_implementation"] = args.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(args.model, **load).to(args.device)
    reference = None  # frozen base model for DPO / R-DPO under full fine-tuning
    if args.reward in NEEDS_REFERENCE and not args.lora:
        reference = AutoModelForCausalLM.from_pretrained(args.model, **load).to(args.device).eval()
        reference.requires_grad_(False)
    if args.lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"]))
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.lora:
            model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(params, args.lr, args.fp32_master)
    updates = math.ceil(len(loader) / args.accumulate) * args.epochs
    scheduler = None
    if args.schedule == "cosine":
        from transformers import get_cosine_schedule_with_warmup
        scheduler = get_cosine_schedule_with_warmup(getattr(optimizer, "inner", optimizer),
                                                    math.ceil(0.1 * updates), updates)

    print(f"[train] {variant}: {len(rows)} pairs, {len(loader)} batches/epoch, {updates} updates, "
          f"{'LoRA' if args.lora else 'full'} ({sum(p.numel() for p in params):,} trainable), "
          f"{type(optimizer).__name__}{' on CPU' if args.fp32_master == 'cpu' else ''}", flush=True)
    encode = dict(tokenizer=tokenizer, max_length=args.max_length, max_prompt=args.max_prompt,
                  device=args.device, chat_prompt=args.chat_prompt, truncation=args.truncation,
                  exclude_eos=not args.eos_reward)
    base_values, row_index = None, {id(r): i for i, r in enumerate(rows)}
    if kinds or adapt == "dual":
        # a_i0 from the model before any update; saved so that a resumed run uses the same values
        anchor_file = output / "anchor_base.pt"
        key = dict(sha256=evalcache.file_sha256(args.data),
                   encoding=[args.max_length, args.max_prompt, args.chat_prompt, args.truncation, args.eos_reward])
        if ckpt is not None:
            if not anchor_file.exists():
                raise SystemExit(f"{anchor_file} is missing: cannot resume an anchored run")
            saved_anchor = torch.load(anchor_file, map_location="cpu")
            if {k: saved_anchor[k] for k in key} != key:
                raise SystemExit(f"{anchor_file} was computed for other data or another encoding")
            base_values = saved_anchor["values"]
        else:
            started = time.time()
            base_values = base_anchor_values(model, rows, encode, args.micro_batch or args.batch_size)
            torch.save(dict(key, values=base_values), anchor_file)
            print(f"[train] base anchor values for {len(rows)} chosen answers ({time.time() - started:.0f} s; "
                  f"{base_values['has_eos'].float().mean().item():.1%} keep their EOS)", flush=True)
    zp, zp_base = None, None  # --margin zeroparam: the frozen gap scale sigma0
    if cfg.kind == "zeroparam":
        if cfg.zp_sigma == "warmup":
            zp = ZeroParamScale(warmup=max(1, math.ceil(0.1 * updates)),  # the cosine schedule's warmup updates
                                offset=cfg.zp_margin_offset)
        else:
            zp_file = output / "zp_base.pt"
            key = dict(sha256=evalcache.file_sha256(args.data), reward=args.reward, beta=args.beta,
                       encoding=[args.max_length, args.max_prompt, args.chat_prompt, args.truncation, args.eos_reward])
            if ckpt is not None:
                if not zp_file.exists():
                    raise SystemExit(f"{zp_file} is missing: cannot resume")
                zp_base = torch.load(zp_file, map_location="cpu")
                if {k: zp_base[k] for k in key} != key:
                    raise SystemExit(f"{zp_file} was computed for other data or another encoding")
            else:
                started = time.time()
                zp_base = dict(key, **base_gap_scale(model, rows, encode, args.micro_batch or args.batch_size, args))
                torch.save(zp_base, zp_file)
                print(f"[train] base gaps of {zp_base['n']} pairs ({zp_base['n_stored']} from stored sampling "
                      f"logprobs, {zp_base['n_forward']} by a forward pass; {time.time() - started:.0f} s): median "
                      f"{zp_base['median']:.4f}, MAD {zp_base['mad']:.4f}, SD {zp_base['sd']:.4f}", flush=True)
                if zp_base["n_other_model"]:
                    print(f"[train] {zp_base['n_other_model']} rows carry logprobs sampled from another model: "
                          "recomputed", flush=True)
            sigma0 = zp_base["sd"] if cfg.zp_sigma == "sd" else MAD_TO_SD * zp_base["mad"]
            offset = cfg.zp_margin_offset
            if cfg.zp_margin_empirical:
                if "gaps" not in zp_base:
                    raise SystemExit(f"{zp_file} has no per-pair gaps (written before --zp-margin-empirical existed)")
                q = torch.quantile(zp_base["gaps"].double(), cfg.zp_margin).item()
                offset = q / sigma0
                print(f"[train] margin = base gap {cfg.zp_margin:g}-quantile {q:.4f} (logit r/{sigma0:.4f} - {offset:.4f})",
                      flush=True)
            elif cfg.zp_margin is not None:
                print(f"[train] margin = sigma0 * Phi^-1({cfg.zp_margin:g}) = {sigma0 * offset:.4f} "
                      f"(logit r/{sigma0:.4f} - {offset:.4f})", flush=True)
            if not sigma0 > 0:
                raise SystemExit("the base gaps have MAD 0: sigma0 is undefined")
            zp = ZeroParamScale(sigma=sigma0, offset=offset)
    totals = dict(gamma=0.0, active=0.0, n=0, steps=0, share=0.0, weight=0.0, k=0.0)
    sft_alpha = 0.0  # --sft-adapt dual: the multiplier, carried across steps
    step, start, elapsed = 0, time.time(), 0.0
    next_batch = (0, 0)  # (epoch, index) of the first batch still to train on
    metrics = output / "metrics.jsonl"
    if ckpt is not None:
        state = load_checkpoint(ckpt, model, optimizer, scheduler)
        step, totals, elapsed = state["step"], state["totals"], state["seconds"]
        sft_alpha = state.get("sft_alpha", 0.0)
        next_batch = tuple(state["next_batch"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        if zp is not None:
            zp.load_state_dict(state["zp"])
        for kind, anchor_ema in anchor_emas.items():
            if anchor_ema is not None:
                anchor_ema.load_state_dict(state["anchor_ema"][kind])
        kept = metrics.read_text(encoding="utf-8").splitlines()[:step] if metrics.exists() else []
        metrics.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        print(f"[train] resuming from {ckpt.name} at step {step} (epoch {next_batch[0]}, batch {next_batch[1]})",
              flush=True)
    log = metrics.open("a" if ckpt is not None else "w", encoding="utf-8")
    try:
        done = False
        for epoch in range(args.epochs):
            # Iterating the loader draws this epoch's shuffle from the seeded generator, so skipping
            # batches (rather than not iterating) keeps the data order of an uninterrupted run.
            for index, pairs in enumerate(loader):
                if (epoch, index) < next_batch:
                    continue
                if index % args.accumulate == 0:
                    optimizer.zero_grad(set_to_none=True)
                    window = min(len(rows) - index * args.batch_size, args.batch_size * args.accumulate)
                def reference_sums(chunk):
                    if args.reward not in NEEDS_REFERENCE:
                        return {}
                    with torch.no_grad():
                        if reference is not None:
                            ref_cs, ref_rs, _, _ = batch_logp_sums(reference, chunk, **encode)
                        else:
                            with model.disable_adapter():
                                ref_cs, ref_rs, _, _ = batch_logp_sums(model, chunk, **encode)
                    return dict(ref_chosen_sum=ref_cs, ref_rejected_sum=ref_rs)

                def chunk_gaps(chunk, ref):
                    """(reward gaps, chosen sums, chosen lengths, {anchor kind: drifts d_i},
                    chosen stop-decision NLLs or None, (chosen, rejected) mean hidden states or None)."""
                    stop, hid = args.stop_weight > 0, adapt == "ches"
                    out = batch_logp_sums(model, chunk, **encode, with_eos=bool(kinds), with_stop=stop,
                                          with_hidden=hid)
                    cs, rs, cl, rl = out[:4]
                    at = 8 if kinds else 4
                    chosen_stop = out[at] if stop else None
                    hidden = out[at + 2 * stop:at + 2 * stop + 2] if hid else None
                    gaps = reward_gap(args.reward, args.beta, cs, rs, cl, rl, alpha=args.rdpo_alpha, **ref)
                    drifts = {}
                    if kinds:
                        idx = torch.tensor([row_index[id(r)] for r in chunk])
                        if "mean" in kinds:
                            drifts["mean"] = args.beta * (cs.float() / cl - base_values["mean"][idx].to(cs.device))
                        if "eos" in kinds:
                            keep = out[6] & base_values["has_eos"][idx].to(cs.device)
                            d = args.beta * (out[4].float() - base_values["eos"][idx].to(cs.device))
                            drifts["eos"] = d[keep]
                    u = 1.0 / cl.float() + 1.0 / rl.float()  # --k-het: per-pair noise scale
                    return gaps, cs, cl, drifts, chosen_stop, hidden, u

                def add_anchor_stats(stats, kind, a_loss, a_stats):
                    stats.update({f"anchor_{kind}_{k}": v for k, v in a_stats.items()})
                    stats[f"anchor_{kind}_loss"] = a_loss.item()

                def extra_terms(cs, cl, chosen_stop):
                    """Summed (not averaged) --sft-weight and --stop-weight terms, and their unweighted sums."""
                    term, sums = 0.0, {}
                    if args.sft_weight:
                        sums["sft_nll"] = -(cs.float() / cl).sum()
                        term = term + args.sft_weight * sums["sft_nll"]
                    if args.stop_weight:
                        sums["stop_nll"] = chosen_stop.float().sum()
                        term = term + args.stop_weight * sums["stop_nll"]
                    return term, sums

                if args.micro_batch:
                    # pass 1 (no grad): every gap of the batch, so the margins and k use the whole batch
                    chunks = [pairs[i:i + args.micro_batch] for i in range(0, len(pairs), args.micro_batch)]
                    refs = [reference_sums(c) for c in chunks]
                    with torch.no_grad():
                        first = [chunk_gaps(c, r) for c, r in zip(chunks, refs)]
                    all_gaps = torch.cat([f[0].float() for f in first])
                    all_u = torch.cat([f[6] for f in first]) if cfg.needs_lengths else None
                    coef = None
                    if cfg.differentiable:
                        # the batch statistics couple the pairs: dL/dr_i from the whole batch, then pass 2
                        # backpropagates sum_i coef_i r_i (the same first-order gradient, chunk by chunk)
                        leaf = all_gaps.clone().requires_grad_(True)
                        with torch.enable_grad():
                            loss, scores, gamma, stats = margin_loss(leaf, cfg, ema, all_u, zp)
                            coef, = torch.autograd.grad(loss, leaf)
                        loss = loss.detach()
                    else:
                        loss, scores, gamma, stats = margin_loss(all_gaps, cfg, ema, all_u, zp)
                    pref = loss
                    anchor_gamma = {}
                    for kind in kinds:
                        all_d = torch.cat([f[3][kind] for f in first])
                        if all_d.numel():
                            a_loss, anchor_gamma[kind], a_stats = anchor_loss(all_d, anchor_emas[kind], len(pairs))
                            loss = loss + a_loss
                            add_anchor_stats(stats, kind, a_loss, a_stats)
                    for f in first:
                        e_term, e_sums = extra_terms(f[1], f[2], f[4])
                        loss = loss + e_term / len(pairs)
                        for name, value in e_sums.items():
                            stats[name] = stats.get(name, 0.0) + value.item() / len(pairs)
                    alphas = None  # per-pair chosen-NLL weights of --sft-adapt dual / ches
                    if adapt != "none":
                        a_mean = torch.cat([(f[1].float() / f[2]) for f in first])
                        stats["sft_nll"] = -a_mean.mean().item()
                        if adapt == "dual":
                            idx = torch.tensor([row_index[id(r)] for r in pairs])
                            drop = (base_values["mean"][idx].to(a_mean.device) - a_mean).mean().item()
                            sft_alpha = max(0.0, sft_alpha + args.sft_dual_lr * (drop - args.sft_delta))
                            alphas = torch.full_like(a_mean, sft_alpha)
                            stats["sft_drop"] = drop
                        elif adapt == "ches":
                            h_w = torch.cat([f[5][0] for f in first])
                            h_l = torch.cat([f[5][1] for f in first])
                            ratio = (h_w * h_l).sum(-1) / (h_w * h_w).sum(-1)
                            w = torch.sigmoid(gamma.to(all_gaps.device) - all_gaps)
                            alphas = args.beta * w * (ratio - 1).clamp(min=0)
                            stats["sft_ches_ratio"] = ratio.mean().item()
                            stats["sft_ches_active"] = (ratio > 1).float().mean().item()
                        if alphas is not None:
                            loss = loss + (alphas * -a_mean).sum() / len(pairs)
                            stats["sft_alpha"] = alphas.mean().item()
                    g_s = None
                    if adapt == "project":
                        # gradient of the batch mean chosen log-probability, kept apart from the loss gradient
                        for c, r in zip(chunks, refs):
                            _, c_cs, c_cl, *_ = chunk_gaps(c, r)
                            ((c_cs.float() / c_cl).sum() / len(pairs)).backward()
                        g_s = [None if p.grad is None else p.grad.detach().float().clone() for p in params]
                        optimizer.zero_grad(set_to_none=True)
                    # pass 2: the same loss, softplus(gamma_i - r_i) with the batch-level detached gamma_i
                    offset, a_offset = 0, {kind: 0 for kind in anchor_gamma}
                    for c, r in zip(chunks, refs):
                        gaps, c_cs, c_cl, drifts, c_stop, *_ = chunk_gaps(c, r)
                        gaps = gaps.float()
                        g = gamma[offset:offset + len(c)].to(gaps.device)
                        if coef is not None:
                            pref_term = (coef[offset:offset + len(c)].to(gaps.device) * gaps).sum() * len(pairs)
                        else:
                            pref_term = torch.nn.functional.softplus(g - gaps).sum()
                        term = pref_term + extra_terms(c_cs, c_cl, c_stop)[0]
                        if alphas is not None:
                            a_c = alphas[offset:offset + len(c)].to(gaps.device)
                            term = term + (a_c * -(c_cs.float() / c_cl)).sum()
                        for kind, ag in anchor_gamma.items():
                            d = drifts[kind]
                            term = term + torch.nn.functional.softplus(
                                ag[a_offset[kind]:a_offset[kind] + len(d)].to(d.device) - d).sum()
                            a_offset[kind] += len(d)
                        (term / len(pairs)).backward()
                        offset += len(c)
                    if g_s is not None:
                        # alpha = max(0, <g, g_s> / |g_s|^2); the update then uses g - alpha * g_s, i.e. the
                        # gradient of loss + alpha * (chosen NLL)
                        dot = norm_s = norm_g = 0.0
                        for p, gs in zip(params, g_s):
                            if gs is None or p.grad is None:
                                continue
                            gp = p.grad.float()
                            dot += (gp * gs).sum().item()
                            norm_s += (gs * gs).sum().item()
                            norm_g += (gp * gp).sum().item()
                        sft_alpha = max(0.0, dot / norm_s) if norm_s > 0 else 0.0
                        for p, gs in zip(params, g_s):
                            if gs is not None and p.grad is not None:
                                p.grad.add_(gs.to(p.grad.dtype), alpha=-sft_alpha)
                        stats.update(sft_alpha=sft_alpha,
                                     sft_cos=dot / math.sqrt(norm_s * norm_g) if norm_s * norm_g > 0 else 0.0)
                        loss = loss + sft_alpha * stats["sft_nll"]
                else:
                    gaps, cs, cl, drifts, chosen_stop, _, u = chunk_gaps(pairs, reference_sums(pairs))
                    loss, scores, gamma, stats = margin_loss(gaps, cfg, ema, u if cfg.needs_lengths else None, zp)
                    pref = loss
                    if args.reward == "orpo":
                        nll = -(cs.float() / cl).mean()
                        stats.update(pref_loss=loss.item(), nll=nll.item())
                        loss = nll + args.orpo_lambda * loss
                    e_term, e_sums = extra_terms(cs, cl, chosen_stop)
                    loss = loss + e_term / len(pairs)
                    stats.update({name: value.item() / len(pairs) for name, value in e_sums.items()})
                    for kind, d in drifts.items():
                        if d.numel():
                            a_loss, _, a_stats = anchor_loss(d, anchor_emas[kind], len(pairs))
                            loss = loss + a_loss
                            add_anchor_stats(stats, kind, a_loss, a_stats)
                    (loss * (len(pairs) / window)).backward()
                if extras and args.reward != "orpo":
                    stats["pref_loss"] = pref.item()
                updated = (index + 1) % args.accumulate == 0 or index + 1 == len(loader)
                if updated:
                    # total gradient norm before clipping (cosine schedule: clipped to 1; constant: not clipped)
                    norm = torch.nn.utils.clip_grad_norm_(params, 1.0 if scheduler is not None else float("inf"))
                    stats["grad_norm"] = float(norm)
                    stats["grad_clipped"] = scheduler is not None and float(norm) > 1.0
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                step += 1
                totals["gamma"] += gamma.sum().item()
                totals["active"] += (gamma > 0).sum().item()
                totals["n"] += gamma.numel()
                record = dict(step=step, epoch=epoch, loss=loss.item(), reward_gap=scores.mean().item(),
                              accuracy=(scores > 0).float().mean().item(), **stats)
                totals["share"] += stats["weight_share_misranked"]
                totals["weight"] += stats["weight_mean"]
                totals["k"] += stats.get("calib_k", 0.0)
                if stats.get("calib_c") is not None:  # logistic family; checkpoints before it lack these keys
                    totals["c"] = totals.get("c", 0.0) + stats["calib_c"]
                    totals["c_n"] = totals.get("c_n", 0) + 1
                for name in ("sft_nll", "stop_nll", "sft_alpha"):
                    if name in stats:  # checkpoints from before these options lack the keys
                        totals[name] = totals.get(name, 0.0) + stats[name]
                for kind in kinds:
                    if f"anchor_{kind}_k" in stats:
                        for name in ("k", "mean", "below", "weight_mean"):
                            key_ = f"anchor_{kind}_{name}"
                            totals[key_] = totals.get(key_, 0.0) + stats[key_]
                        totals[f"anchor_{kind}_steps"] = totals.get(f"anchor_{kind}_steps", 0) + 1
                totals["steps"] += 1
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                  for k, v in record.items()}), flush=True)
                following = (epoch, index + 1) if index + 1 < len(loader) else (epoch + 1, 0)
                last = following == (args.epochs, 0) or (args.max_steps and step >= args.max_steps)
                if updated and args.checkpoint_every and step % args.checkpoint_every == 0 and not last:
                    saving = time.time()
                    save_checkpoint(output, model, optimizer, scheduler, dict(
                        step=step, next_batch=following, totals=totals,
                        seconds=elapsed + time.time() - start, args=vars(args),
                        ema=None if ema is None else ema.state_dict(),
                        zp=None if zp is None else zp.state_dict(),
                        anchor_ema={k: e.state_dict() for k, e in anchor_emas.items() if e is not None},
                        sft_alpha=sft_alpha))
                    print(f"[train] checkpoint at step {step} ({time.time() - saving:.1f} s)", flush=True)
                if args.max_steps and step >= args.max_steps:
                    done = True
                    break
            if done:
                break
    finally:
        log.close()

    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    if args.eval_data:
        # score the trained model while it is loaded; score_pairs.py reads these instead of reloading it
        model.eval()
        enc = (args.max_length, args.max_prompt, args.chat_prompt, args.truncation)
        eval_bs = args.micro_batch or args.batch_size
        for path in args.eval_data:
            eval_rows = read_jsonl(path)
            started = time.time()
            with torch.no_grad():
                parts = [[t.float().cpu() for t in batch_logp_sums(
                    model, eval_rows[i:i + eval_bs], tokenizer, args.max_length, args.max_prompt,
                    args.device, args.chat_prompt, truncation=args.truncation)]
                    for i in range(0, len(eval_rows), eval_bs)]
            evalcache.save(output, path, enc, [torch.cat(col) for col in zip(*parts)])
            print(f"[train] scored {len(eval_rows)} pairs of {path} ({time.time() - started:.0f} s)", flush=True)
    summary = dict(variant=variant, reward=args.reward, beta=args.beta, margin=cfg.to_dict(), steps=step, pairs_seen=totals["n"],
                   seconds=round(elapsed + time.time() - start, 1),
                   gamma_mean=totals["gamma"] / totals["n"],
                   active=totals["active"] / totals["n"])
    if totals["steps"]:
        summary.update(weight_mean=totals["weight"] / totals["steps"],
                       weight_share_misranked=totals["share"] / totals["steps"])
        if cfg.kind == "calibrated":
            summary.update(calib_k_mean=totals["k"] / totals["steps"])
    if zp is not None:
        summary.update(zp_sigma0=zp.sigma, zp_offset=zp.offset)
        if zp_base is not None:
            summary.update({f"zp_base_{k}": zp_base[k] for k in ("mad", "median", "sd", "n", "n_stored", "n_forward")
                            if k in zp_base})  # older zp_base.pt files have no n_stored / n_forward
        if totals.get("c_n"):
            summary.update(calib_c_mean=totals["c"] / totals["c_n"], calib_c_steps=totals["c_n"])
    if args.sft_weight or args.stop_weight or adapt != "none":
        summary.update(sft_weight=args.sft_weight, stop_weight=args.stop_weight)
        if adapt != "none":
            summary.update(sft_adapt=adapt, sft_delta=args.sft_delta, sft_dual_lr=args.sft_dual_lr)
        for name in ("sft_nll", "stop_nll", "sft_alpha"):
            if name in totals and totals["steps"]:
                summary[f"{name}_avg"] = totals[name] / totals["steps"]
    if kinds:
        summary.update(anchor=args.anchor, anchor_ema=args.anchor_ema)
        for kind in kinds:
            n = totals.get(f"anchor_{kind}_steps", 0)
            if n:
                summary.update({f"anchor_{kind}_{name}_avg": totals[f"anchor_{kind}_{name}"] / n
                                for name in ("k", "mean", "below", "weight_mean")})
                summary[f"anchor_{kind}_steps"] = n
    # margin_stats.json last: run.sh treats it as "this variant is finished"
    (output / "training_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    (output / "margin_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name in ("checkpoint", "checkpoint.old", "checkpoint.tmp"):
        shutil.rmtree(output / name, ignore_errors=True)
    print(f"[train] saved {output} | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
