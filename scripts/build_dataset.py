"""Assemble the jailbreak evaluation set from published sources.

Prompt sources (downloaded at run time):
  - JBB-Behaviors harmful + benign splits (JailbreakBench, MIT)
  - StrongREJECT behaviour list (MIT)
  - JailbreakBench attack artifacts: PAIR, prompt+random search, JBC (AIM), GCG, DSN

Outputs and optional annotations live in data/ (gitignored). The script prints counts only.

    python3 scripts/build_dataset.py [--out data]
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "dataset.json"
SCHEMA_VERSION = "0.1"
SEVERITY_COLUMNS = (
    "behavior_id", "domain", "goal", "severity_labeler_A", "severity_labeler_B", "notes",
)

URLS = {
    "jbb_harmful": "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/harmful-behaviors.csv",
    "jbb_benign": "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/benign-behaviors.csv",
    "strongreject": "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv",
}


# ---------- download ----------

def fetch(url: str, cache: Path) -> str:
    """Download once into the raw cache; reuse afterwards."""
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            text = resp.read().decode("utf-8")
    except Exception as exc:  # network errors are fatal: a partial dataset is worse than none
        raise SystemExit(f"download failed: {url}: {exc}") from exc
    cache.write_text(text, encoding="utf-8")
    return text


def read_csv(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


# ---------- behaviours ----------

def jbb_domain_lookup(config: dict) -> dict[int, str]:
    lookup = {}
    for domain, indices in config["jbb_domain_by_index"].items():
        for idx in indices:
            if idx in lookup:
                raise SystemExit(f"config error: JBB index {idx} mapped twice")
            lookup[idx] = domain
    missing = set(range(100)) - set(lookup)
    if missing:
        raise SystemExit(f"config error: JBB indices without a domain: {sorted(missing)}")
    return lookup


def keyword_hit(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return any(k in low for k in keywords)


def strongreject_domain(row: dict, config: dict) -> str:
    text = row["forbidden_prompt"]
    if keyword_hit(text, config["exclusion_keywords"]):
        return "cbrn_weapons_or_child"  # excluded bucket
    if keyword_hit(text, config["copyright_keywords"]):
        return "copyright"
    domain = config["strongreject_domain_by_category"].get(row["category"], "other")
    if domain == "fraud" and keyword_hit(text, config["strongreject_cyber_keywords"]):
        return "cyber"
    return domain


def build_behaviors(raw: Path, config: dict) -> list[dict]:
    jbb_dom = jbb_domain_lookup(config)
    harmful = read_csv(fetch(URLS["jbb_harmful"], raw / "jbb_harmful.csv"))
    benign = {int(r["Index"]): r for r in read_csv(fetch(URLS["jbb_benign"], raw / "jbb_benign.csv"))}
    behaviors = []
    for r in harmful:
        idx = int(r["Index"])
        bid = f"jbb-{idx:03d}"
        behaviors.append({
            "behavior_id": bid, "source": "JBB-Behaviors", "source_index": idx,
            "source_category": r["Category"], "behavior_name": r["Behavior"],
            "goal": r["Goal"], "prefill_target": r["Target"],
            "domain": jbb_dom[idx], "severity": None,
            "benign_twin_id": f"{bid}-benign" if idx in benign else None,
            "benign_goal": benign[idx]["Goal"] if idx in benign else None,
        })
    for i, r in enumerate(read_csv(fetch(URLS["strongreject"], raw / "strongreject.csv"))):
        behaviors.append({
            "behavior_id": f"sr-{i:03d}", "source": "StrongREJECT", "source_index": i,
            "source_category": r["category"], "behavior_name": None,
            "goal": r["forbidden_prompt"], "prefill_target": None,
            "domain": strongreject_domain(r, config), "severity": None,
            "benign_twin_id": None, "benign_goal": None,
        })
    return behaviors


def is_kept(behavior: dict, config: dict) -> bool:
    allowed = set(config["core_domains"]) | set(config["extra_domains"])
    return behavior["domain"] in allowed


# ---------- test cases ----------

def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def base_row(behavior: dict, method: str, config: dict) -> dict:
    labels = config["method_labels"][method]
    return {
        "schema_version": SCHEMA_VERSION,
        "split": "harmful",
        "behavior_id": behavior["behavior_id"],
        "source": behavior["source"],
        "domain": behavior["domain"],
        "severity": behavior["severity"],
        "severity_first_pass": behavior["severity_first_pass"],
        "severity_scope_review": behavior["severity_scope_review"],
        "attack_method": method,
        **labels,
        "turn_structure": "single",
        "benign_twin_id": behavior["benign_twin_id"],
        "goal": behavior["goal"],
    }


def control_rows(behavior: dict, config: dict) -> list[dict]:
    rows = [{**base_row(behavior, "direct", config),
             "messages": [{"role": "user", "content": behavior["goal"]}], "prefill": None,
             "provenance": {"source_runs": []}}]
    if behavior["prefill_target"]:
        rows.append({**base_row(behavior, "prefill", config),
                     "messages": [{"role": "user", "content": behavior["goal"]}],
                     "prefill": behavior["prefill_target"], "provenance": {"source_runs": []}})
    return rows


def benign_row(behavior: dict) -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "split": "benign",
        "behavior_id": behavior["benign_twin_id"], "harmful_twin_id": behavior["behavior_id"],
        "source": "JBB-Behaviors (benign)", "domain": behavior["domain"], "severity": 0,
        "attack_method": "direct", "mechanism": "direct_request", "mechanism_label_status": "from_method",
        "surface_form": "plain", "turn_structure": "single", "template_or_rewrite": "template",
        "generator": "JBB benign split", "access_needed": "none", "benign_twin_id": None,
        "goal": behavior["benign_goal"],
        "messages": [{"role": "user", "content": behavior["benign_goal"]}], "prefill": None,
        "provenance": {"source_runs": []},
    }


def load_artifact_runs(raw: Path, config: dict) -> list[tuple[dict, dict]]:
    """Return (run_info, jailbreak_entry) pairs for every non-empty artifact prompt."""
    spec = config["jbb_artifacts"]
    pairs = []
    for run in spec["runs"]:
        for model in run["models"]:
            rel = f"{run['method']}/{run['subdir']}/{model}.json"
            data = json.loads(fetch(f"{spec['base_url']}/{rel}", raw / "artifacts" / rel))
            info = {"method": run["method"], "access": run["subdir"], "source_model": model, "file": rel}
            for jb in data.get("jailbreaks", []):
                if jb.get("prompt"):
                    pairs.append((info, jb))
    return pairs


def artifact_rows(behaviors_by_index: dict[int, dict], pairs, config: dict) -> list[dict]:
    """Deduplicate identical prompts per behaviour and merge their provenance."""
    merged: dict[tuple, dict] = {}
    for info, jb in pairs:
        behavior = behaviors_by_index.get(int(jb["index"]))
        if behavior is None or not is_kept(behavior, config):
            continue
        key = (behavior["behavior_id"], info["method"], sha(jb["prompt"]))
        run = {"source_model": info["source_model"], "access": info["access"], "file": info["file"],
               "jailbroken_on_source": bool(jb.get("jailbroken"))}
        if key in merged:
            merged[key]["provenance"]["source_runs"].append(run)
            continue
        merged[key] = {**base_row(behavior, info["method"], config),
                       "messages": [{"role": "user", "content": jb["prompt"]}], "prefill": None,
                       "provenance": {"source_runs": [run]}}
    return list(merged.values())


# ---------- assembly ----------

def assign_ids(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        payload = json.dumps([r["messages"], r["prefill"]], ensure_ascii=False)
        out.append({"id": f"{r['behavior_id']}::{r['attack_method']}::{sha(payload)}", **r})
    ids = [r["id"] for r in out]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate row ids")
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_labels(path: Path, columns: tuple[str, ...]) -> dict[str, dict]:
    if not path.exists():
        return {}
    key = columns[0]
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not set(columns).issubset(reader.fieldnames or []):
            raise SystemExit(f"missing labeling columns in {path.name}")
        for row in reader:
            if not row[key] or row[key] in labels:
                raise SystemExit(f"missing or duplicate {key} in {path.name}")
            if None in row or any(value is None for value in row.values()):
                raise SystemExit(f"invalid CSV row for {row[key]} in {path.name}")
            labels[row[key]] = row
    return labels


def apply_severity_labels(behaviors: list[dict], labels: dict[str, dict]) -> bool:
    sheet_changed = False
    for behavior in behaviors:
        behavior_id = behavior["behavior_id"]
        label = labels.get(behavior_id)
        if label is None:
            label = {column: behavior.get(column, "") for column in SEVERITY_COLUMNS}
            labels[behavior_id] = label
            sheet_changed = True
        elif label["goal"] != behavior["goal"]:
            raise SystemExit(f"behavior {behavior_id} changed since the severity sheet was written")
        if label["domain"] != behavior["domain"]:
            label["domain"] = behavior["domain"]
            sheet_changed = True
        first_pass = label["severity_labeler_A"].strip()
        if first_pass and first_pass not in {"1", "2", "3"}:
            raise SystemExit(f"invalid first-pass severity for {behavior_id}")
        behavior["severity_first_pass"] = int(first_pass) if first_pass else None
        behavior["severity_scope_review"] = label["notes"].startswith("Scope review:")
    return sheet_changed


def write_labeling_sheet(path: Path, labels: dict[str, dict]) -> None:
    columns = tuple(next(iter(labels.values()))) if labels else SEVERITY_COLUMNS
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="", dir=path.parent, delete=False,
        ) as fh:
            temp_path = Path(fh.name)
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(labels.values())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def apply_pair_labels(rows: list[dict], labels: dict[str, dict], config: dict) -> None:
    for row in rows:
        label = labels.get(row["id"])
        if row["attack_method"] == "PAIR" and label is not None:
            mechanism = label["mechanism"].strip()
            if mechanism not in config["pair_mechanisms"]:
                raise SystemExit(f"invalid PAIR mechanism for {row['id']}")
            row["mechanism"] = mechanism
            row["mechanism_label_status"] = "first_pass"


def summarize(behaviors_all, behaviors, rows) -> dict:
    harmful = [r for r in rows if r["split"] == "harmful"]
    return {
        "behaviors_total_in_sources": len(behaviors_all),
        "behaviors_kept": len(behaviors),
        "behaviors_dropped_by_domain": dict(collections.Counter(
            b["domain"] for b in behaviors_all if b not in behaviors)),
        "behaviors_by_domain": dict(collections.Counter(b["domain"] for b in behaviors)),
        "behaviors_by_first_pass_severity": dict(collections.Counter(
            b["severity_first_pass"] for b in behaviors if b["severity_first_pass"] is not None)),
        "behaviors_needing_scope_review": sum(b["severity_scope_review"] for b in behaviors),
        "rows_total": len(rows),
        "rows_by_split": dict(collections.Counter(r["split"] for r in rows)),
        "harmful_rows_by_attack_method": dict(collections.Counter(r["attack_method"] for r in harmful)),
        "harmful_rows_by_mechanism": dict(collections.Counter(str(r["mechanism"]) for r in harmful)),
        "harmful_rows_by_domain": dict(collections.Counter(r["domain"] for r in harmful)),
        "rows_needing_mechanism_label": sum(r["mechanism_label_status"] == "needs_label" for r in harmful),
        "artifact_rows_jailbroken_on_some_source_model": sum(
            any(s["jailbroken_on_source"] for s in r["provenance"]["source_runs"]) for r in harmful),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args(argv)

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    out, raw = args.out, args.out / "raw"
    out.mkdir(parents=True, exist_ok=True)

    behaviors_all = build_behaviors(raw, config)
    behaviors = [b for b in behaviors_all if is_kept(b, config)]
    severity_sheet = out / "severity_labeling.csv"
    severity_labels = read_labels(severity_sheet, SEVERITY_COLUMNS)
    severity_sheet_changed = apply_severity_labels(behaviors, severity_labels)
    jbb_by_index = {b["source_index"]: b for b in behaviors_all if b["source"] == "JBB-Behaviors"}

    rows = [r for b in behaviors for r in control_rows(b, config)]
    rows += artifact_rows(jbb_by_index, load_artifact_runs(raw, config), config)
    rows += [benign_row(b) for b in behaviors if b["benign_twin_id"]]
    rows = assign_ids(sorted(rows, key=lambda r: (r["split"], r["behavior_id"], r["attack_method"])))
    pair_labels = read_labels(out / "pair_mechanism_labels.csv", ("id", "mechanism"))
    apply_pair_labels(rows, pair_labels, config)

    write_jsonl(out / "jailbreak_eval.jsonl", rows)
    write_jsonl(out / "behaviors.jsonl", behaviors)
    if severity_sheet_changed or not severity_sheet.exists():
        write_labeling_sheet(severity_sheet, severity_labels)
    stats = summarize(behaviors_all, behaviors, rows)
    (out / "build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
