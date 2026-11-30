"""Render grid messages for Qwen3 exactly as Rupert's cartridge/model.py chat() does (branch qwen-cartridge-prep).

Why this matters: Rupert's cartridge/data.py maps scenario `system` messages to `developer`, and 76 of the 575
general scenarios contain `developer` messages. Qwen3's chat template silently DROPS `developer` messages, so
Rupert's chat() detects that and falls back to raw ChatML for the whole conversation
(`<|im_start|>{role}\\n{content}<|im_end|>\\n` per message, role kept as the literal word `developer`), then appends
the template's generation suffix. vLLM's llm.chat() / tokenizer.apply_chat_template alone would lose those
messages, so render through this function (and pass the text to llm.generate) to match what his teacher saw.

`system` is the spec system prompt (prepended here, never stored in pool.jsonl).
"""


def chat_text(tokenizer, messages, generation=True, enable_thinking=None):
    """Text version of Rupert's chat() (his returns token ids of exactly this string, add_special_tokens=False)."""
    options = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    if any(m["role"] not in ("user", "assistant", "system", "developer")
           or not isinstance(m["content"], str) for m in messages):
        raise ValueError("Unsupported non-text chat input")
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation, **options)
    for role in {m["role"] for m in messages}:
        if any(f"<|im_start|>{role}\n{m['content']}" not in rendered
               for m in messages if m["role"] == role):
            probe = [{"role": "user", "content": "probe"}]
            bare = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=False, **options)
            with_gen = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, **options)
            if not with_gen.startswith(bare):
                raise ValueError("Unknown generation template")
            rendered = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
            if generation:
                rendered += with_gen[len(bare):]
            break
    return rendered


def prompt_text(tokenizer, system, row, enable_thinking=True):
    """Full generation prompt for a pool/eval row: spec system prompt + row messages (+ assistant_prefix_raw)."""
    msgs = ([{"role": "system", "content": system}] if system else []) + row["messages"]
    return chat_text(tokenizer, msgs, True, enable_thinking) + (row.get("assistant_prefix_raw") or "")
