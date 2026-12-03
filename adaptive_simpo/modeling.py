"""Tokenisation and length-normalised log-probabilities for preference pairs."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_ids(tokenizer, prompt, chat_prompt=True):
    """Token ids of the prompt, ending with the assistant generation prefix."""
    if chat_prompt and isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]
    if isinstance(prompt, list):
        kwargs = {"enable_thinking": False} if chat_prompt else {}
        ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                            return_dict=False, **kwargs)
    else:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if tokenizer.bos_token_id is not None:
            ids.insert(0, tokenizer.bos_token_id)
    if not ids:
        raise ValueError("prompt needs at least one token")
    return list(ids)


TRUNCATIONS = ("always", "simpo")


def encode_pair(row, tokenizer, max_length, max_prompt, chat_prompt=True, truncation="always"):
    """Return [(ids, labels) for chosen, (ids, labels) for rejected].

    Long prompts keep their end; long answers keep their start. EOS is appended
    to each answer and counts as an answer token when it survives truncation.

    truncation="always": the prompt is always cut to its last max_prompt tokens, then each
    answer to max_length - len(prompt).
    truncation="simpo": the SimPO/TRL rule (keep_end). Nothing is cut unless the prompt plus
    the longer answer exceeds max_length; then the prompt is cut to its last max_prompt
    tokens, and if the pair is still too long, both answers are cut to max_length - max_prompt."""
    if truncation not in TRUNCATIONS:
        raise ValueError(f"truncation must be one of {TRUNCATIONS}")
    prefix = prompt_ids(tokenizer, row["prompt"], chat_prompt)
    answers = []
    for key in ("chosen", "rejected"):
        answer = tokenizer.encode(row[key], add_special_tokens=False)
        if not answer:
            raise ValueError(f"empty {key} response")
        eos = tokenizer.eos_token_id
        if eos is not None and answer[-1] != eos:
            answer.append(eos)
        answers.append(answer)
    if truncation == "always":
        prefix = prefix[-max_prompt:]
        answers = [a[:max_length - len(prefix)] for a in answers]
    else:
        longer = max(len(a) for a in answers)
        if len(prefix) + longer > max_length:
            prefix = prefix[-max_prompt:]
            if len(prefix) + longer > max_length:
                answers = [a[:max_length - max_prompt] for a in answers]
    return [(prefix + a, [-100] * len(prefix) + a) for a in answers]


STORED_KEYS = ("prompt_token_ids", "chosen_token_ids", "chosen_logprobs", "rejected_token_ids", "rejected_logprobs")


def stored_logp_sums(row, tokenizer, max_length, max_prompt, chat_prompt=True, truncation="always",
                     exclude_eos=False):
    """(chosen_sum, rejected_sum, chosen_len, rejected_len) from the log-probabilities stored when the
    answers were sampled (onpolicy/decode.py -> annotate.py), as batch_logp_sums would compute them
    under the sampling model; None when the row has none or the training encoding does not reproduce
    the sampled tokens: the prompt was cut or tokenizes differently, an answer re-tokenizes differently,
    or the EOS that encode_pair appends (where it survives truncation) is not the sampled stop token."""
    if not all(k in row for k in STORED_KEYS):
        return None
    (chosen, labels), (rejected, _) = encode_pair(row, tokenizer, max_length, max_prompt, chat_prompt, truncation)
    n = labels.count(-100)
    if chosen[:n] != list(row["prompt_token_ids"]):
        return None
    eos, out = tokenizer.eos_token_id, []
    for key, ids in (("chosen", chosen), ("rejected", rejected)):
        answer, stored, lps = ids[n:], row[f"{key}_token_ids"], row[f"{key}_logprobs"]
        if len(lps) != len(stored) or list(stored[:len(answer)]) != answer:
            return None
        lps = lps[:len(answer)]
        if exclude_eos and len(answer) > 1 and answer[-1] == eos:
            lps = lps[:-1]
        out.append((float(sum(lps)), len(lps)))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def stop_nll(logits, tokens, eos):
    """Per-position negative log-likelihood of the binary stop decision: -log p(EOS) where the target
    is EOS, -log(1 - p(EOS)) elsewhere. 1 - p(EOS) is the softmax mass of the other tokens, computed
    directly so it stays exact when p(EOS) is close to 1."""
    lse = torch.logsumexp(logits, -1)
    log_eos = logits[:, eos] - lse
    log_rest = torch.logsumexp(logits.index_fill(1, torch.tensor([eos], device=logits.device), float("-inf")), -1) - lse
    return -torch.where(tokens.eq(eos), log_eos, log_rest)


def _chunked_answer_logps(lm, ids, mask, labels, chunk=64, average=True, with_last=False, stop_eos=None,
                          with_hidden=False):
    """Project only answer positions through lm_head, in checkpointed chunks.

    Avoids materialising (batch, length, vocab) logits for 150k-vocab models.
    with_last: also return the log-probability of each sequence's last scored token.
    stop_eos: an EOS id; also return each sequence's summed stop-decision NLL (see stop_nll).
    with_hidden: also return each sequence's mean final hidden state over its scored positions (the
    states that predict the answer tokens; detached, fp32)."""
    hidden = lm.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    targets = labels[:, 1:]
    seq, pos = targets.ne(-100).nonzero(as_tuple=True)
    states_all, tokens_all = hidden[seq, pos], targets[seq, pos]

    def token_nll(states, tokens):
        logits = lm.lm_head(states).float()
        nll = F.cross_entropy(logits, tokens, reduction="none")
        return nll if stop_eos is None else torch.stack([nll, stop_nll(logits, tokens, stop_eos)])

    parts = []
    for states, tokens in zip(states_all.split(chunk), tokens_all.split(chunk)):
        if torch.is_grad_enabled():
            parts.append(checkpoint(token_nll, states, tokens, use_reentrant=False))
        else:
            parts.append(token_nll(states, tokens))
    nll = torch.cat(parts, -1)
    if stop_eos is not None:
        nll, stop = nll
    totals = nll.new_zeros(ids.size(0)).index_add(0, seq, nll)
    out = -totals / targets.ne(-100).sum(1) if average else -totals
    extra = ()
    if with_last:
        # nonzero() is row-major, so each sequence's last scored token ends its run of entries
        ends = torch.bincount(seq, minlength=ids.size(0)).cumsum(0) - 1
        extra += (-nll[ends],)
    if stop_eos is not None:
        extra += (nll.new_zeros(ids.size(0)).index_add(0, seq, stop),)
    if with_hidden:
        states = states_all.detach().float()
        total = states.new_zeros(ids.size(0), states.size(-1)).index_add(0, seq, states)
        extra += (total / targets.ne(-100).sum(1).clamp(min=1)[:, None],)
    return (out, *extra) if extra else out


def batch_logps(model, rows, tokenizer, max_length, max_prompt, device, chat_prompt=True, average=True,
                truncation="always"):
    """Per-token mean (average=True, SimPO) or summed (average=False, DPO) log-probabilities
    (chosen, rejected) for a list of pairs."""
    sums, lengths, *_ = _answer_logps(model, rows, tokenizer, max_length, max_prompt, device, chat_prompt,
                                        truncation)
    return (sums / lengths if average else sums).chunk(2)


def batch_logp_sums(model, rows, tokenizer, max_length, max_prompt, device, chat_prompt=True,
                    truncation="always", exclude_eos=False, with_eos=False, with_stop=False, with_hidden=False):
    """Summed answer log-probabilities and answer lengths (tokens scored, after truncation):
    (chosen_sum, rejected_sum, chosen_len, rejected_len). The mean log-probability is sum / len.
    exclude_eos: leave out the closing EOS token (when it survived truncation) from both the sum
    and the length, so it gets no gradient from a reward built on these sums.
    with_eos: also return (chosen_eos, rejected_eos, chosen_has_eos, rejected_has_eos), the
    log-probability of each answer's closing EOS (0 where truncation removed it) and whether it is
    there; it is scored whether or not exclude_eos is set.
    with_stop: also return (chosen_stop, rejected_stop), each answer's stop-decision NLL summed over
    its scored positions: -log p(EOS) at the closing EOS, -log(1 - p(EOS)) at every other position
    (an answer cut before its EOS has only "do not stop" terms). Returned after the with_eos values.
    with_hidden: also return (chosen_hidden, rejected_hidden), each answer's mean final hidden state over
    its scored positions (detached, fp32). Returned last."""
    sums, lengths, eos_logp, has_eos, stop, hidden = _answer_logps(
        model, rows, tokenizer, max_length, max_prompt, device, chat_prompt, truncation, exclude_eos, with_stop,
        with_hidden)
    out = (*sums.chunk(2), *lengths.chunk(2))
    if with_eos:
        out += (*eos_logp.chunk(2), *has_eos.chunk(2))
    if with_stop:
        out += (*stop.chunk(2),)
    return out + (*hidden.chunk(2),) if with_hidden else out


def _answer_logps(model, rows, tokenizer, max_length, max_prompt, device, chat_prompt, truncation,
                  exclude_eos=False, with_stop=False, with_hidden=False):
    """(summed log-probabilities, answer token counts, closing-EOS log-probabilities, has-EOS flags,
    stop-decision NLLs or None, mean final hidden states or None) for [chosen..., rejected...] of the pairs. Every answer token is scored;
    exclude_eos then takes the closing EOS out of the sum and the length (unless it is the answer's only
    token)."""
    encoded = [encode_pair(r, tokenizer, max_length, max_prompt, chat_prompt, truncation) for r in rows]
    sequences = [pair[i] for i in (0, 1) for pair in encoded]
    eos = tokenizer.eos_token_id
    has_eos = torch.tensor([eos is not None and targets[-1] == eos for _, targets in sequences], device=device)
    width = max(len(ids) for ids, _ in sequences)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = torch.full((len(sequences), width), pad, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, (tokens, targets) in enumerate(sequences):
        ids[i, :len(tokens)] = torch.tensor(tokens)
        labels[i, :len(tokens)] = torch.tensor(targets)
        mask[i, :len(tokens)] = 1
    ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
    lm = model.get_base_model() if hasattr(model, "peft_config") else model
    lengths = labels[:, 1:].ne(-100).sum(1)
    if with_stop and eos is None:
        raise ValueError("with_stop needs a tokenizer with an EOS token")
    stop = hidden = None
    if hasattr(lm, "model") and hasattr(lm, "lm_head"):
        sums, last, *rest = _chunked_answer_logps(lm, ids, mask, labels, average=False, with_last=True,
                                                  stop_eos=eos if with_stop else None, with_hidden=with_hidden)
        stop = rest.pop(0) if with_stop else None
        hidden = rest.pop(0) if with_hidden else None
    else:
        if with_hidden:
            raise ValueError("with_hidden needs a model with .model and .lm_head")
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        nll = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels[:, 1:],
                              ignore_index=-100, reduction="none")
        sums = -nll.sum(1)
        last_pos = torch.tensor([len(tokens) - 2 for tokens, _ in sequences], device=device)
        last = -nll.gather(1, last_pos[:, None])[:, 0]
        if with_stop:
            seq, pos = labels[:, 1:].ne(-100).nonzero(as_tuple=True)
            per = stop_nll(logits[:, :-1][seq, pos].float(), labels[:, 1:][seq, pos], eos)
            stop = per.new_zeros(ids.size(0)).index_add(0, seq, per)
    eos_logp = torch.where(has_eos, last, torch.zeros_like(last))
    if exclude_eos:
        drop = has_eos & (lengths > 1)
        sums = sums - torch.where(drop, last, torch.zeros_like(last))
        lengths = lengths - drop.long()
    return sums, lengths, eos_logp, has_eos, stop, hidden


def adapter_key(name: str) -> str:
    """PEFT module names cannot contain '.', e.g. the directory name fixed-g0.5."""
    return name.replace(".", "_")


def load_policy(base, adapters=None, device="cuda", bf16=True):
    """Load a base causal LM, optionally with named LoRA adapters {name: path}.

    Select an adapter with model.set_adapter(adapter_key(name))."""
    from transformers import AutoModelForCausalLM
    dtype = torch.bfloat16 if bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype).to(device)
    if adapters:
        from peft import PeftModel
        items = list(adapters.items())
        model = PeftModel.from_pretrained(model, str(items[0][1]), adapter_name=adapter_key(items[0][0]))
        for name, path in items[1:]:
            model.load_adapter(str(path), adapter_name=adapter_key(name))
    return model.eval()


def is_adapter_dir(path: Path) -> bool:
    return all((Path(path) / f).is_file() for f in
               ("adapter_model.safetensors", "adapter_config.json", "training_args.json"))


def is_full_dir(path: Path) -> bool:
    """A fully fine-tuned model saved by train.py --no-lora."""
    path = Path(path)
    return ((path / "config.json").is_file() and (path / "training_args.json").is_file()
            and not (path / "adapter_config.json").exists()
            and any(path.glob("model*.safetensors")))


def is_policy_dir(path: Path) -> bool:
    return is_adapter_dir(path) or is_full_dir(path)


class Policies:
    """The base model, LoRA adapters and fully fine-tuned models behind one interface.

    LoRA adapters share one copy of the base model. Each full model is a separate copy, loaded
    on first use; at most keep_full of them stay in memory (the least recently used is freed).

        policies = Policies(base, {"fixed-g2": path, ...}, "cuda")
        with policies.use("fixed-g2") as model: ...
    """

    def __init__(self, base, dirs, device="cuda", bf16=True, keep_full=1):
        self.device, self.keep_full = device, max(1, keep_full)
        self.dtype = torch.bfloat16 if bf16 else torch.float32
        self.lora = {n: Path(p) for n, p in dirs.items() if is_adapter_dir(p)}
        self.full = {n: Path(p) for n, p in dirs.items() if n not in self.lora}
        bad = [n for n, p in self.full.items() if not is_full_dir(p)]
        if bad:
            raise SystemExit(f"not a LoRA adapter or full model directory: {bad}")
        self.shared = load_policy(base, self.lora, device, bf16)
        self.loaded = {}  # name -> full model, least recently used first

    def __contains__(self, name):
        return name == "base" or name in self.lora or name in self.full

    def _full(self, name):
        model = self.loaded.pop(name, None)
        if model is None:
            while len(self.loaded) >= self.keep_full:
                del self.loaded[next(iter(self.loaded))]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(self.full[name], dtype=self.dtype).to(self.device).eval()
        self.loaded[name] = model
        return model

    @contextmanager
    def use(self, name):
        if name == "base" and self.lora:
            with self.shared.disable_adapter():
                yield self.shared
        elif name == "base":
            yield self.shared
        elif name in self.lora:
            self.shared.set_adapter(adapter_key(name))
            yield self.shared
        else:
            yield self._full(name)
