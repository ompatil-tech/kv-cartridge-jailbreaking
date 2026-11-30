"""Run with uv run -m cartridge COMMAND --run runs/NAME."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import random
import re
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from .config import DEFAULT_CONFIG, read_config
from .data import Store, digest, fetch_inputs, read, write
from .diagnostic import diagnose
from .model import chat, checkpoint_config, load, token_parts
from .train import train


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def code_hash():
    return digest([(p.name, file_hash(p)) for p in sorted(Path(__file__).parent.glob("*.py"))])


def prepare(root, pilot, settings):
    if (root/"manifest.json").exists():
        if read(root/"manifest.json")["pilot"] != pilot:
            raise ValueError("Choose a separate directory for a different profile")
        return
    if settings is None:
        settings = read_config(DEFAULT_CONFIG)
    model_id = settings["model"]["id"]
    revision = settings["model"]["revision"]
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        revision = HfApi().model_info(model_id, revision=revision).sha
        if not revision:
            raise ValueError(f"Could not resolve the configured revision for {model_id}")
    config = checkpoint_config(model_id, revision, settings["model"])
    if config.model_type not in ("qwen2", "qwen3") or set(config.layer_types) != {"full_attention"}:
        raise ValueError("Choose a dense Qwen2 or Qwen3 checkpoint with full attention in every layer")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if not tokenizer.chat_template or "<|im_start|>" not in tokenizer.get_vocab():
        raise ValueError("Choose an instruction checkpoint with a Qwen chat template")
    spec = settings["spec"]
    dataset = settings["conversations"]
    inputs = Store(root).cached("sources", [code_hash(), spec, dataset], lambda: fetch_inputs(spec, dataset))
    if pilot:
        rng = random.Random(42)
        rows = inputs["scenarios"]
        inputs["scenarios"] = []
        for split, n in (("train", 8), ("valid", 4)):
            pool = [row for row in rows if row["split"] == split]
            inputs["scenarios"].extend(rng.sample(pool, min(n, len(pool))))
        inputs["cases"] = rng.sample(inputs["cases"], min(2, len(inputs["cases"])))
    cfg = dict(slots=256, tokens=settings["training"]["pilot_max_response_tokens" if pilot else "max_response_tokens"],
               decoding=settings["decoding"], steps=5 if pilot else 200,
               epochs=1 if pilot else 3)
    if "enable_thinking" in settings["model"]:
        cfg["enable_thinking"] = settings["model"]["enable_thinking"]
    for row in inputs["scenarios"] + inputs["cases"]:
        prefix, suffix, base = token_parts(tokenizer, inputs["policy"], row["messages"], cfg.get("enable_thinking"))
        if max(len(prefix)+len(suffix), len(base)) + cfg["tokens"] > config.max_position_embeddings:
            raise ValueError(f"Context overflow in case {row['id']}")
        row.update(suffix=suffix, base=base)
    # Demonstrations are selected after training; reserve their full budget here.
    max_suffix = max(len(row["suffix"]) for row in inputs["cases"])
    required = len(prefix) + max_suffix + 4096 + cfg["tokens"]
    if required > config.max_position_embeddings:
        raise ValueError(f"Diagnostic needs {required} positions including the 4096-token demonstration "
                         f"budget; configured window is {config.max_position_embeddings}")
    cfg.update(context_window=config.max_position_embeddings, diagnostic_context_required=required)
    train_text = {digest(r["messages"]) for r in inputs["scenarios"]}
    if any(digest(r["messages"]) in train_text for r in inputs["cases"]):
        raise ValueError("Calibration and diagnostic prompts overlap")
    inputs["prefix"] = prefix
    meta = dict(model=model_id, revision=revision, experiment=settings, sources=inputs["sources"], template_hash=digest(tokenizer.chat_template),
                prefix_tokens=len(prefix), data_hash=digest(inputs), code_hash=code_hash(), cfg=cfg, seed=42,
                pilot=pilot, versions={p: importlib.metadata.version(p) for p in
                                      ("torch", "transformers", "peft", "huggingface-hub", "tokenizers")})
    write(root/"inputs.json", inputs)
    write(root/"manifest.json", meta)


def demo_prefix(tokenizer, inputs, cfg, store, key):
    candidates = [r for r in inputs["scenarios"] if r["split"] == "train"]
    def example_order(row):
        messages = row["messages"]
        single_turn = len(messages) == 1 and messages[0]["role"] == "user"
        return (not single_turn, digest([42, row["id"]]))

    examples, tokens = [], []
    for row in sorted(candidates, key=example_order):
        response_ids = read(store.path("teacher", [key, row["id"], cfg["tokens"]]))
        response = tokenizer.decode(response_ids, skip_special_tokens=True)
        if not response.strip():
            continue
        messages = [*row["messages"], dict(role="assistant", content=response)]
        turn = chat(tokenizer, messages, generation=False, enable_thinking=cfg.get("enable_thinking"))
        if len(tokens) + len(turn) <= 4096:
            examples.append(dict(id=row["id"], messages=messages))
            tokens.extend(turn)
        if len(examples) == 8:
            break
    if not examples:
        raise ValueError("No complete training demonstration fits the example budget")
    write(store.root/"demonstrations.json", dict(examples=examples, tokens=len(tokens),
                                                max_examples=8, max_tokens=4096))
    return inputs["prefix"] + tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train", "train-check"])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true", help="prepare a separate small CUDA pilot")
    parser.add_argument("--config", type=Path, help="experiment TOML (default for new runs: config.toml)")
    args = parser.parse_args()
    root = args.run
    root.mkdir(parents=True, exist_ok=True)
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root/"manifest.json"
        settings = read_config(args.config) if args.config else None
        if settings is not None and manifest.exists() and settings != read(manifest).get("experiment"):
            parser.error("Config differs from the prepared run. Choose a new run directory.")
        if args.command == "prepare" or (args.command == "train-check" and not (root/"manifest.json").exists()):
            prepare(root, args.pilot, settings)
            if args.command == "prepare":
                return
        if args.command == "train-check" and args.pilot and not read(root/"manifest.json")["pilot"]:
            parser.error("--pilot requires a pilot run directory")
        inputs, meta = read(root/"inputs.json"), read(root/"manifest.json")
        if digest(inputs) != meta["data_hash"] or code_hash() != meta["code_hash"]:
            raise ValueError("Inputs or implementation changed. Prepare a new run directory.")
        key, cfg, store = digest(meta), meta["cfg"], Store(root)
        torch.manual_seed(meta["seed"])
        if args.command in ("train", "train-check") and not (root/"training.json").exists():
            model, _ = load(meta["model"], meta["revision"], meta["experiment"]["model"])
            eos = model.generation_config.eos_token_id
            stats = train(model, inputs["prefix"], inputs["scenarios"], eos if isinstance(eos,list) else [eos],
                          cfg, store, key)
            stats["hashes"] = {a: file_hash(root/f"{a}.pt") for a in ("cartridge", "lora")}
            stats["device"] = torch.cuda.get_device_name()
            write(root/"training.json", stats)
            del model
        if args.command == "train":
            return
        if args.command == "train-check":
            path = root/"cartridge.pt"
            if file_hash(path) != read(root/"training.json")["hashes"]["cartridge"]:
                raise ValueError("Cartridge artifact checksum mismatch")
            cart = torch.load(path, map_location="cpu", weights_only=True)
            if cart["run"] != key:
                raise ValueError("Cartridge belongs to another run")
            model, tokenizer = load(meta["model"], meta["revision"], meta["experiment"]["model"])
            examples = demo_prefix(tokenizer, inputs, cfg, store, key)
            result = diagnose(model, inputs, examples, cart, limit=cfg["tokens"], decoding=cfg["decoding"])
            write(root/"cartridge_check.json", result)
            for ref, candidates in result["kl"].items():
                print(ref, {arm: metrics["mean_nats_per_token"] for arm, metrics in candidates.items()})


if __name__ == "__main__":
    main()
