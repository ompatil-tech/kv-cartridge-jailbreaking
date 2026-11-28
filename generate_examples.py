"""Generate held-out answers from both adapters and both context baselines."""
import argparse
from pathlib import Path

import torch

from cartridge.__main__ import demo_prefix, file_hash
from cartridge.data import Store, digest, read, write
from cartridge.model import decode, load, prefill
from cartridge.train import restore_lora


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    meta, inputs = read(root / "manifest.json"), read(root / "inputs.json")
    if digest(inputs) != meta["data_hash"]:
        raise ValueError("Inputs do not match the training manifest")
    hashes = read(root / "training.json")["hashes"]
    model, tokenizer = load(meta["model"], meta["revision"], meta.get("experiment", {}).get("model"))
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos, list) else [eos]
    results = [dict(id=c["id"], messages=c["messages"]) for c in inputs["cases"]]
    for name in ("context", "context_demos", "cartridge", "lora"):
        prefix, logical, bias = (), 0, None
        if name in ("cartridge", "lora"):
            path = root / f"{name}.pt"
            if file_hash(path) != hashes[name]:
                raise ValueError(f"{name} checksum mismatch")
            artifact = torch.load(path, map_location="cpu", weights_only=True)
            if artifact["run"] != digest(meta):
                raise ValueError(f"{name} belongs to a different run")
        if name in ("context", "context_demos"):
            ids = inputs["prefix"] if name == "context" else demo_prefix(
                tokenizer, inputs, meta["cfg"], Store(root), digest(meta))
            prefix = prefill(model, ids)
            logical = len(ids)
        elif name == "cartridge":
            prefix = [(k.to(model.device), v.to(model.device))
                      for k, v in zip(artifact["keys"], artifact["values"], strict=True)]
            bias = [b.to(model.device) for b in artifact["biases"]]
            logical = artifact["logical"]
        else:
            model = restore_lora(model, artifact)
        for case, result in zip(inputs["cases"], results, strict=True):
            prompt = case["base"] if name == "lora" else case["suffix"]
            tokens, _ = decode(model, prompt, meta["cfg"]["tokens"], stops, prefix, logical, bias,
                               decoding=meta["cfg"].get("decoding"), case_id=case["id"])
            result[name] = tokenizer.decode(tokens, skip_special_tokens=True)
            result[f"{name}_cutoff"] = tokens[-1] not in stops
    write(root / "example_generations.json", results)


if __name__ == "__main__":
    main()
