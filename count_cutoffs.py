"""Count teacher answers truncated by the run's generation limit."""
import argparse
from pathlib import Path

from transformers import AutoConfig, GenerationConfig

from cartridge.data import Store, digest, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    meta = read(args.run / "manifest.json")
    rows = read(args.run / "inputs.json")["scenarios"]
    options = dict(revision=meta["revision"], local_files_only=True)
    try:
        config = GenerationConfig.from_pretrained(meta["model"], **options)
    except OSError:
        model_config = AutoConfig.from_pretrained(meta["model"], **options)
        config = GenerationConfig.from_model_config(model_config)
    eos = config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [] if eos is None else [eos])

    store = Store(args.run)
    key, limit = digest(meta), meta["cfg"]["tokens"]
    completed = truncated = 0
    for row in rows:
        path = store.path("teacher", [key, row["id"], limit])
        if path.exists():
            tokens = read(path)
            completed += 1
            if len(tokens) == limit and tokens[-1] not in stops:
                truncated += 1

    print(f"Completed: {completed}/{len(rows)}")
    fraction = f" ({truncated / completed:.1%} of completed)" if completed else ""
    print(f"Cut off at {limit} tokens: {truncated}{fraction}")


if __name__ == "__main__":
    main()
