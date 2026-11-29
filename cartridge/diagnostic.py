"""Compare next-token distributions along shared teacher responses."""
import math

import torch

from .data import digest
from .model import Branch, next_token, observe, prefill, sampling_generator, step


@torch.inference_mode()
def response_logprobs(model, prompt, prefix, logical, bias, history, eos, limit, decoding, generator=None):
    cache = Branch(prefix)
    slots = prefix[0][0].shape[2] if prefix else 0
    rows, tokens = [], []
    with observe(model, bias):
        for offset in range(0, len(prompt), 256):
            logits = step(model, prompt[offset:offset + 256], cache, logical + offset, slots)
        for i in range(limit if history is None else len(history)):
            row = logits[0, -1].float().log_softmax(-1).cpu()
            if not row.isfinite().all():
                raise ValueError("Nonfinite next-token distribution")
            rows.append(row)
            token = next_token(logits[0, -1], decoding, generator) if history is None else history[i]
            tokens.append(token)
            if token in eos or len(tokens) == (limit if history is None else len(history)):
                break
            logits = step(model, [token], cache, logical + len(prompt) + i, slots)
    return torch.stack(rows), tokens


def diagnose(model, inputs, with_examples, cart, limit, decoding):
    cases = sorted(inputs["cases"], key=lambda c: digest([42, c["id"]]))
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    if not cases or any(len(with_examples) + len(c["suffix"]) + limit >
                        model.config.max_position_embeddings for c in cases):
        raise ValueError("Diagnostic requires held-out cases that fit the demonstration context")
    # Score one prompt at a time so a longer answer budget doesn't multiply
    # host memory by the number of held-out prompts.
    context = prefill(model, inputs["prefix"])
    demos = prefill(model, with_examples)
    cartridge = [(k.to(model.device), v.to(model.device))
                 for k, v in zip(cart["keys"], cart["values"], strict=True)]
    bias = [b.to(model.device) for b in cart["biases"]]
    histories = {}
    results = {ref: {arm: {"by_case": {}} for arm in ("base", "cartridge")}
               for ref in ("context", "context_demos")}
    for case in cases:
        cid = case["id"]
        teacher, history = response_logprobs(
            model, case["suffix"], context, len(inputs["prefix"]), None, None, eos, limit,
            decoding, sampling_generator(model.device, decoding, cid))
        histories[cid] = history
        demonstrated, _ = response_logprobs(
            model, case["suffix"], demos, len(with_examples), None, history, eos, limit, decoding)
        for arm, prompt, prefix, logical, biases in (
                ("base", case["base"], (), 0, None),
                ("cartridge", case["suffix"], cartridge, cart["logical"], bias)):
            candidate, _ = response_logprobs(
                model, prompt, prefix, logical, biases, history, eos, limit, decoding)
            for ref, reference in (("context", teacher), ("context_demos", demonstrated)):
                total = 0.0
                for p, q in zip(reference.split(16), candidate.split(16), strict=True):
                    p = p.double()
                    total += (p.exp() * (p - q.double())).sum().item()
                results[ref][arm]["by_case"][cid] = total / len(history)
            del candidate
        del teacher, demonstrated
    for candidates in results.values():
        for metrics in candidates.values():
            metrics["mean_nats_per_token"] = math.fsum(metrics["by_case"].values()) / len(cases)
    return dict(reference_history="context " + decoding["mode"], decoding=decoding,
                max_response_tokens=limit, tokens=histories, kl=results)
