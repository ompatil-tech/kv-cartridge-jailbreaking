"""Shared helpers: paths, config, JSONL IO, and a budget-capped gpt-5-mini client."""
import asyncio
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TEMPLATES = DATA / "templates"
CFG = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text())
PILOT = (ROOT / CFG["pilot_repo"]).resolve()


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


class Budget:
    """Tracks spend across a run and across runs (data/spend.json). Raises once the cap is hit."""

    LEDGER = DATA / "spend.json"

    def __init__(self):
        self.cap = CFG["llm"]["budget_usd"]
        self.pin = CFG["llm"]["price_per_m_input"] / 1e6
        self.pout = CFG["llm"]["price_per_m_output"] / 1e6
        self.spent = json.loads(self.LEDGER.read_text())["usd"] if self.LEDGER.exists() else 0.0

    def add(self, usage):
        self.spent += usage.prompt_tokens * self.pin + usage.completion_tokens * self.pout
        self.LEDGER.write_text(json.dumps({"usd": round(self.spent, 4)}))
        if self.spent > self.cap:
            raise RuntimeError(f"Budget cap ${self.cap} reached (spent ${self.spent:.2f})")


async def chat_json_many(messages_list, desc="llm"):
    """Run many JSON-mode chat calls with bounded concurrency. Returns parsed dicts (or None on failure)."""
    from openai import AsyncOpenAI

    load_env()
    client = AsyncOpenAI()
    budget = Budget()
    sem = asyncio.Semaphore(CFG["llm"]["concurrency"])
    done = 0

    async def one(i, msgs):
        nonlocal done
        async with sem:
            for attempt in range(5):
                try:
                    r = await client.chat.completions.create(
                        model=CFG["llm"]["model"], messages=msgs,
                        response_format={"type": "json_object"},
                        extra_body={"reasoning_effort": CFG["llm"]["reasoning_effort"]})
                    budget.add(r.usage)
                    out = json.loads(r.choices[0].message.content)
                    break
                except RuntimeError:
                    raise
                except Exception as e:  # rate limits, malformed JSON
                    if attempt == 4:
                        print(f"[{desc}] item {i} failed: {type(e).__name__}: {e}", file=sys.stderr)
                        out = None
                    await asyncio.sleep(2 ** attempt)
            done += 1
            if done % 25 == 0:
                print(f"[{desc}] {done}/{len(messages_list)}  spent ${budget.spent:.3f}", file=sys.stderr)
            return out

    results = await asyncio.gather(*(one(i, m) for i, m in enumerate(messages_list)))
    print(f"[{desc}] finished. total spent so far ${budget.spent:.3f}", file=sys.stderr)
    return results
