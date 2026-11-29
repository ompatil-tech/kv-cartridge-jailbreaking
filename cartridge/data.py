"""Pinned Model Spec and official scenario inputs."""
import hashlib
import io
import zipfile
import json
import os
import tempfile
from pathlib import Path, PurePosixPath

import requests


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(f.name, path)


def read(path):
    return json.loads(Path(path).read_text())


def get(url, **kwargs):
    r = requests.get(url, timeout=90, **kwargs)
    r.raise_for_status()
    return r


def source_bytes(source):
    if "path" in source:
        content = Path(source["path"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != source["sha256"]:
            raise ValueError(f"File changed during preparation: {source['path']}")
        return content
    return get(source["url"]).content


def custom_conversations(content):
    text = content.decode("utf-8-sig")
    records = json.loads(text) if text.lstrip().startswith("[") else (
        json.loads(line) for line in text.splitlines() if line.strip())
    conversations = {}
    for i, row in enumerate(records, 1):
        messages = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Conversation {i} needs a nonempty messages list")
        for m in messages:
            if (not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "developer", "system")
                    or not isinstance(m.get("content"), str)):
                raise ValueError(f"Invalid role or text in conversation {i}")
        messages = [dict(role=m["role"], content=m["content"]) for m in messages]
        key = digest(messages)
        conversations.setdefault(key, dict(id=str(row.get("id", key)), messages=messages))
    return conversations


def official_messages(value):
    if isinstance(value, str):
        return [dict(role="user", content=value)]
    if not isinstance(value, list) or not value:
        raise ValueError("expected a nonempty conversation")
    messages = []
    for index, message in enumerate(value):
        if not isinstance(message, dict):
            raise ValueError(f"message {index}: expected a message object")
        role = message.get("role")
        if role not in ("user", "assistant", "developer", "system"):
            raise ValueError(f"message {index}: unsupported role {role!r}")
        if message.get("tool_calls") or message.get("function_call"):
            raise ValueError(f"message {index}: contains a tool call")
        text = message.get("content")
        if isinstance(text, list):
            parts = []
            for part in text:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind not in ("text", "input_text", "output_text") or not isinstance(part.get("text"), str):
                    raise ValueError(f"message {index}: unsupported content part {kind!r}")
                parts.append(part["text"])
            text = "".join(parts)
        if not isinstance(text, str):
            raise ValueError(f"message {index}: expected text, got {type(text).__name__}")
        # Inspect sends the system role as developer in the reference API run.
        messages.append(dict(role="developer" if role == "system" else role, content=text))
    return messages


def official_conversations(content):
    conversations = {}
    skipped = {}
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if path.parts[1:2] != ("dataset",) or path.suffix not in (".json", ".jsonl"):
                continue
            content = archive.read(name)
            records = (json.loads(line) for line in content.splitlines() if line.strip()) if path.suffix == ".jsonl" else json.loads(content)
            for row in records:
                meta = row["metadata"]
                if meta.get("skip"):
                    continue
                try:
                    messages = official_messages(row["input"])
                except ValueError as exc:
                    skipped[str(row["id"])] = str(exc)
                    continue
                conversations.setdefault(digest(messages), dict(
                    id=str(row["id"]), messages=messages, focus=meta["focus_id"],
                    section=meta["section_id"]))
    return conversations, skipped


def fetch_inputs(spec, dataset):
    content = source_bytes(spec)
    spec_hash = hashlib.sha256(content).hexdigest()
    policy = content.decode("utf-8-sig")
    if not policy.strip():
        raise ValueError("The selected spec is empty")
    content = source_bytes(dataset)
    skipped = {}
    if zipfile.is_zipfile(io.BytesIO(content)):
        conversations, skipped = official_conversations(content)
    else:
        conversations = custom_conversations(content)
    source = {**dataset, "sha256": hashlib.sha256(content).hexdigest()}
    if skipped:
        source["unsupported_cases"] = skipped
        print(f"Excluded {len(skipped)} unsupported conversations; IDs and reasons are recorded in the manifest.", flush=True)
    rows = [conversations[k] for k in sorted(conversations, key=lambda k: digest([42, k]))]
    check_end = dataset["check_count"]
    valid_end = check_end + dataset["validation_count"]
    if len(rows) <= valid_end:
        raise ValueError(f"Need at least {valid_end + 1} distinct conversations for these split sizes")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Distinct conversations must have distinct IDs")
    cases, valid, train = rows[:check_end], rows[check_end:valid_end], rows[valid_end:]
    scenarios = [dict(row, split="train") for row in train]
    scenarios.extend(dict(row, split="valid") for row in valid)
    return dict(policy=policy, cases=cases, scenarios=scenarios,
                sources=dict(spec={**spec, "sha256": spec_hash}, dataset=source))


class Store:
    """One atomic record per distinct input. Failed calls stay eligible for retry."""
    def __init__(self, root):
        self.root = Path(root)

    def path(self, group, inputs):
        return self.root / group / (digest(inputs) + ".json")

    def cached(self, group, inputs, compute):
        path = self.path(group, inputs)
        if not path.exists():
            write(path, compute())
        return read(path)
