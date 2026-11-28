"""Read experiment choices and resolve local spec paths relative to the TOML file."""
import hashlib
import math
import tomllib
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.toml"


def read_config(path):
    with path.open("rb") as f:
        settings = tomllib.load(f)
    model = settings.get("model", {})
    spec = settings.get("spec", {})
    if set(settings) - {"model", "spec", "conversations", "training", "decoding"} or not {"model", "spec"} <= set(settings) or set(model) - {"id", "revision", "enable_thinking", "yarn_original_context", "yarn_factor"}:
        raise ValueError("Expected [model] and [spec] sections in the experiment config")
    if not isinstance(model.get("id"), str) or not model["id"].strip():
        raise ValueError("Set model.id to a Hugging Face checkpoint")
    if "enable_thinking" in model and type(model["enable_thinking"]) is not bool:
        raise ValueError("model.enable_thinking must be a boolean")
    if "yarn_original_context" in model or "yarn_factor" in model:
        for key in ("yarn_original_context", "yarn_factor"):
            if type(model.get(key)) is not int or model[key] < 1:
                raise ValueError(f"Set model.{key} to a positive integer when using YaRN")
    model.setdefault("revision", "main")
    if not isinstance(model["revision"], str) or not model["revision"].strip():
        raise ValueError("model.revision must be a branch, tag, or commit")
    training = settings.setdefault("training", {})
    if set(training) - {"max_response_tokens", "pilot_max_response_tokens"}:
        raise ValueError("Unknown training setting")
    for name, default in (("max_response_tokens", 256), ("pilot_max_response_tokens", 32)):
        n = training.setdefault(name, default)
        if type(n) is not int or n < 1:
            raise ValueError(f"training.{name} must be a positive integer")

    decoding = settings.setdefault("decoding", {})
    if set(decoding) - {"mode", "temperature", "top_p", "top_k", "seed"}:
        raise ValueError("Unknown decoding setting")
    if decoding.setdefault("mode", "greedy") not in ("sample", "greedy"):
        raise ValueError("decoding.mode must be sample or greedy")
    for name, default in (("temperature", 1.0), ("top_p", 1.0)):
        value = decoding.setdefault(name, default)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"decoding.{name} must be finite and positive")
    if decoding["top_p"] > 1:
        raise ValueError("decoding.top_p must be at most one")
    if type(decoding.setdefault("top_k", 0)) is not int or decoding["top_k"] < 0:
        raise ValueError("decoding.top_k must be a nonnegative integer (0 disables it)")
    if type(decoding.setdefault("seed", 42)) is not int:
        raise ValueError("decoding.seed must be an integer")

    def resolve_source(source, name, base=path.parent):
        if set(source) not in ({"url"}, {"path"}) or not all(isinstance(v, str) and v.strip() for v in source.values()):
            raise ValueError(f"Set exactly one of {name}.url or {name}.path")
        if "path" in source:
            location = (base / source["path"]).resolve()
            source.update(path=str(location), sha256=hashlib.sha256(location.read_bytes()).hexdigest())
        elif not source["url"].startswith(("https://", "http://")):
            raise ValueError(f"{name}.url must be an HTTP(S) URL")

    resolve_source(spec, "spec")
    conversations = settings.setdefault("conversations", {})
    if not isinstance(conversations, dict):
        raise ValueError("Expected a [conversations] table")
    counts = {}
    for key, default in (("validation_count", 64), ("check_count", 8)):
        value = conversations.pop(key, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"conversations.{key} must be a positive integer")
        counts[key] = value
    base = path.parent
    if not conversations:
        with DEFAULT_CONFIG.open("rb") as f:
            default_source = tomllib.load(f)["conversations"]
        conversations.update({k: default_source[k] for k in ("url", "path") if k in default_source})
        base = DEFAULT_CONFIG.parent
    resolve_source(conversations, "conversations", base)
    conversations.update(counts)
    return settings
