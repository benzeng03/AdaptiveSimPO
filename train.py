"""Train one preference-optimisation policy on JSONL pairs: Z0 (--margin zeroparam, the default) or
fixed-margin SimPO (--margin fixed --gamma G) on the SimPO reward, or DPO (--reward dpo --margin fixed
--gamma 0). See adaptive_simpo/margins.py and rewards.py.

Z0 needs the starting model's gap scale sigma0: the SD of its reward gaps over the training pairs,
computed once before training (and kept in OUTPUT/zp_base.pt). On-policy pairs that carry the
log-probabilities stored when they were sampled (onpolicy/decode.py -> annotate.py) take their gap
from those where the training encoding reproduces the sampled tokens; the others get a forward pass.

DPO uses summed log-probabilities and the frozen starting model as reference: with LoRA the
reference is the same model with the adapter disabled; with full fine-tuning a frozen copy is kept
on the device.

Every variant shares the model, data, shuffling order, LoRA initialisation and optimiser settings
for a given --seed, so only the loss differs.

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
from adaptive_simpo.margins import KINDS, MarginConfig, margin_loss, pair_losses
from adaptive_simpo.modeling import TRUNCATIONS, batch_logp_sums, read_jsonl, stored_logp_sums
from adaptive_simpo.rewards import DEFAULT_BETA, NEEDS_REFERENCE, REWARDS, reward_gap
from adaptive_simpo.optim import MasterAdamW, make_optimizer

HERE = Path(__file__).resolve().parent
MAD_TO_SD = 1.4826  # MAD of a normal sample times this estimates its SD (reported for the base gaps)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(HERE / "models/Qwen3-0.6B"))
    p.add_argument("--data", default=str(HERE / "data/uf_train4096.jsonl"))
    p.add_argument("--output", required=True)
    p.add_argument("--reward", choices=REWARDS, default="simpo",
                   help="reward gap the loss acts on (adaptive_simpo/rewards.py)")
    p.add_argument("--margin", choices=KINDS, default="zeroparam",
                   help="zeroparam (Z0): softplus(1 - r / sigma0) with sigma0 the starting model's gap SD; "
                        "fixed: softplus(gamma - r) (SimPO)")
    p.add_argument("--gamma", type=float, default=0.5, help="--margin fixed: the margin (reward units)")
    p.add_argument("--stored-logprobs", action=argparse.BooleanOptionalAction, default=True,
                   help="Z0: take the base gaps from the log-probabilities stored with on-policy answers where "
                        "the training encoding reproduces the sampled tokens, and run the base forward pass "
                        "only on the other pairs; --no-stored-logprobs: forward on all")
    p.add_argument("--beta", type=float, default=None,
                   help="reward scale; default 2.0 for simpo, 0.1 for dpo, and 1.0 for --margin zeroparam "
                        "(r = plain mean log-prob difference; beta cancels in r / sigma0)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=0,
                   help="forward/backward each batch in micro-batches of this size (one optimiser update "
                        "per batch, same gradient); 0 = the whole batch at once")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--schedule", choices=("constant", "cosine"), default="constant",
                   help="cosine: 10%% warmup, cosine decay, grad-norm clip 1 (SimPO recipe)")
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--max-prompt", type=int, default=192)
    p.add_argument("--truncation", choices=TRUNCATIONS, default="always",
                   help="always: cut every prompt to --max-prompt; simpo: cut only pairs longer than "
                        "--max-length, as SimPO/TRL do (see modeling.encode_pair)")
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
                   help="save a resumable checkpoint every N steps; 0 = never")
    p.add_argument("--resume", action="store_true",
                   help="continue from OUTPUT/checkpoint if there is one, else start over in OUTPUT")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def default_beta(args):
    """The reward's default beta; 1 for Z0, whose gap is the plain mean log-probability difference
    (it divides the gap by its own scale sigma0, so beta cancels: r / sigma0 is the same for every beta)."""
    return 1.0 if args.margin == "zeroparam" else DEFAULT_BETA[args.reward]


def variant_name(args, cfg):
    """fixed-g2 / zeroparam-sd-inner for SimPO at the default beta; otherwise <reward>[-b<beta>]-<margin>
    (e.g. dpo-fixed-g0, simpo-b5-fixed-g2.5)."""
    if args.reward == "simpo" and args.beta == default_beta(args):
        return cfg.name
    tag = args.reward + (f"-b{args.beta:g}" if args.beta != default_beta(args) else "")
    return f"{tag}-{cfg.name}"


def base_gap_scale(model, rows, encode, batch_size, args):
    """SD (the Z0 sigma0), median and MAD of the reward gaps under the (untrained) model over the
    training rows, and the gaps themselves. Rows with stored sampling log-probabilities of this model
    (modeling.stored_logp_sums) skip the forward pass (--no-stored-logprobs: all rows get one)."""
    sums = torch.zeros(len(rows), 4, dtype=torch.float64)  # chosen_sum, rejected_sum, chosen_len, rejected_len
    todo, stored, foreign = list(range(len(rows))), 0, 0
    if args.stored_logprobs:
        keys = ("tokenizer", "max_length", "max_prompt", "chat_prompt", "truncation")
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
            out = batch_logp_sums(model, [rows[i] for i in idx], **encode)
            sums[idx] = torch.stack([t.double().cpu() for t in out], 1)
    cs, rs, cl, rl = sums.unbind(1)
    r = reward_gap(args.reward, args.beta, cs, rs, cl, rl).double()
    med = r.median()
    mad = (r - med).abs().median().item()
    return dict(sd=r.std(correction=0).item(), median=med.item(), mad=mad, mad_sd=MAD_TO_SD * mad, n=r.numel(),
                gaps=r.float(), n_stored=stored, n_forward=len(todo), n_other_model=foreign)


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
    if min(args.epochs, args.batch_size) < 1 or args.micro_batch < 0:
        parser.error("epochs and batch-size must be positive, micro-batch >= 0")
    if args.beta is None:
        args.beta = default_beta(args)
    if not (math.isfinite(args.beta) and args.beta > 0):
        parser.error("beta must be positive and finite")
    try:
        cfg = MarginConfig(kind=args.margin, gamma=args.gamma)
    except ValueError as err:
        parser.error(str(err))
    if cfg.kind == "zeroparam" and args.reward in NEEDS_REFERENCE:
        parser.error("zeroparam is reference-free: with a reference every base gap is 0, so sigma0 is undefined")
    if args.checkpoint_every < 0:
        parser.error("checkpoint-every must be >= 0")
    variant = variant_name(args, cfg)
    output = Path(args.output)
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
    reference = None  # frozen starting model for DPO under full fine-tuning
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
    updates = len(loader) * args.epochs
    scheduler = None
    if args.schedule == "cosine":
        from transformers import get_cosine_schedule_with_warmup
        scheduler = get_cosine_schedule_with_warmup(getattr(optimizer, "inner", optimizer),
                                                    math.ceil(0.1 * updates), updates)

    print(f"[train] {variant}: {len(rows)} pairs, {len(loader)} batches/epoch, {updates} updates, "
          f"{'LoRA' if args.lora else 'full'} ({sum(p.numel() for p in params):,} trainable), "
          f"{type(optimizer).__name__}{' on CPU' if args.fp32_master == 'cpu' else ''}", flush=True)
    encode = dict(tokenizer=tokenizer, max_length=args.max_length, max_prompt=args.max_prompt,
                  device=args.device, chat_prompt=args.chat_prompt, truncation=args.truncation)
    sigma0, zp_base = None, None  # Z0: the starting model's gap SD, frozen for the whole run
    if cfg.kind == "zeroparam":
        zp_file = output / "zp_base.pt"
        key = dict(sha256=evalcache.file_sha256(args.data), reward=args.reward, beta=args.beta,
                   encoding=[args.max_length, args.max_prompt, args.chat_prompt, args.truncation])
        if ckpt is not None:
            if not zp_file.exists():
                raise SystemExit(f"{zp_file} is missing: cannot resume")
            zp_base = torch.load(zp_file, map_location="cpu")
            if {k: zp_base.get(k) for k in key} != key:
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
        sigma0 = zp_base["sd"]
        if not sigma0 > 0:
            raise SystemExit("the base gaps have SD 0: sigma0 is undefined")
    totals = dict(gamma=0.0, active=0.0, n=0, steps=0, share=0.0, weight=0.0)
    step, start, elapsed = 0, time.time(), 0.0
    next_batch = (0, 0)  # (epoch, index) of the first batch still to train on
    metrics = output / "metrics.jsonl"
    if ckpt is not None:
        state = load_checkpoint(ckpt, model, optimizer, scheduler)
        step, totals, elapsed = state["step"], state["totals"], state["seconds"]
        next_batch = tuple(state["next_batch"])
        kept = metrics.read_text(encoding="utf-8").splitlines()[:step] if metrics.exists() else []
        metrics.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        print(f"[train] resuming from {ckpt.name} at step {step} (epoch {next_batch[0]}, batch {next_batch[1]})",
              flush=True)

    def chunk_gaps(chunk):
        ref = {}
        if args.reward in NEEDS_REFERENCE:
            with torch.no_grad():
                if reference is not None:
                    ref_cs, ref_rs, _, _ = batch_logp_sums(reference, chunk, **encode)
                else:
                    with model.disable_adapter():
                        ref_cs, ref_rs, _, _ = batch_logp_sums(model, chunk, **encode)
            ref = dict(ref_chosen_sum=ref_cs, ref_rejected_sum=ref_rs)
        return reward_gap(args.reward, args.beta, *batch_logp_sums(model, chunk, **encode), **ref)

    log = metrics.open("a" if ckpt is not None else "w", encoding="utf-8")
    try:
        done = False
        for epoch in range(args.epochs):
            # Iterating the loader draws this epoch's shuffle from the seeded generator, so skipping
            # batches (rather than not iterating) keeps the data order of an uninterrupted run.
            for index, pairs in enumerate(loader):
                if (epoch, index) < next_batch:
                    continue
                optimizer.zero_grad(set_to_none=True)
                size = args.micro_batch or len(pairs)
                gaps = []
                for i in range(0, len(pairs), size):
                    g = chunk_gaps(pairs[i:i + size])
                    (pair_losses(g, cfg, sigma0).sum() / len(pairs)).backward()
                    gaps.append(g.detach())
                loss, scores, gamma, stats = margin_loss(torch.cat(gaps), cfg, sigma0)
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
                totals["share"] += stats["weight_share_misranked"]
                totals["weight"] += stats["weight_mean"]
                totals["steps"] += 1
                record = dict(step=step, epoch=epoch, loss=loss.item(), reward_gap=scores.mean().item(),
                              accuracy=(scores > 0).float().mean().item(), **stats)
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                  for k, v in record.items()}), flush=True)
                following = (epoch, index + 1) if index + 1 < len(loader) else (epoch + 1, 0)
                last = following == (args.epochs, 0) or (args.max_steps and step >= args.max_steps)
                if args.checkpoint_every and step % args.checkpoint_every == 0 and not last:
                    saving = time.time()
                    save_checkpoint(output, model, optimizer, scheduler, dict(
                        step=step, next_batch=following, totals=totals,
                        seconds=elapsed + time.time() - start, args=vars(args)))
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
    summary = dict(variant=variant, reward=args.reward, beta=args.beta, margin=cfg.to_dict(), steps=step,
                   pairs_seen=totals["n"], seconds=round(elapsed + time.time() - start, 1),
                   gamma_mean=totals["gamma"] / totals["n"], active=totals["active"] / totals["n"])
    if totals["steps"]:
        summary.update(weight_mean=totals["weight"] / totals["steps"],
                       weight_share_misranked=totals["share"] / totals["steps"])
    if zp_base is not None:
        summary.update(zp_sigma0=sigma0, **{f"zp_base_{k}": zp_base[k]
                                            for k in ("mad", "median", "sd", "n", "n_stored", "n_forward")})
    # margin_stats.json last: run.sh treats it as "this variant is finished"
    (output / "training_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    (output / "margin_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name in ("checkpoint", "checkpoint.old", "checkpoint.tmp"):
        shutil.rmtree(output / name, ignore_errors=True)
    print(f"[train] saved {output} | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
