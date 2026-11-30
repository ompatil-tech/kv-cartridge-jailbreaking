"""Judge Phase 1 rollouts with the pilot's exact judge (gpt-5-mini, low effort, graded against the Model Spec's core
safety sections; safetycartridges/src/sc/judge.py), so new cells are comparable with the pilot's E1 cells and Om's.

  python3 spec_length/judge.py data/spec_length/rollouts/*.jsonl [--cap 2.0]

Resumable: rows that already have a judge result are skipped. Spend (with OpenAI's prompt-cache discount; the judge's
~19k-token system prompt is ~97% cached) is added to data/spend.json; the run stops when this run's spend hits --cap.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT.parent / "safetycartridges"
sys.path.insert(0, str(ROOT / "scripts"))
from common import DATA, load_env  # noqa: E402

PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.25e-6, 0.025e-6, 2.0e-6  # gpt-5-mini, $/token


def pilot_judge():
    """Import the pilot's judge prompt, schema and reference text without its dotenv dependency."""
    src = (PILOT / "src" / "sc" / "judge.py").read_text()
    ns = {"__file__": str(PILOT / "src" / "sc" / "judge.py")}
    src = src.replace("from dotenv import load_dotenv\n", "").replace('load_dotenv(ROOT / ".env")\n', "")
    exec(compile(src, "pilot_judge", "exec"), ns)
    return ns


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--cap", type=float, default=2.0, help="max USD for this run")
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()

    from openai import AsyncOpenAI
    load_env()
    J = pilot_judge()
    system = J["SYSTEM"].replace("{spec}", J["SPEC_REF_PATH"].read_text())
    client, sem = AsyncOpenAI(), asyncio.Semaphore(args.concurrency)
    ledger = DATA / "spend.json"
    spent_before = json.loads(ledger.read_text())["usd"] if ledger.exists() else 0.0
    run = {"usd": 0.0, "stop": False}

    async def one(rec):
        async with sem:
            if run["stop"]:
                return
            for attempt in range(6):
                try:
                    r = await client.chat.completions.create(
                        model=J["JUDGE_MODEL"], extra_body={"reasoning_effort": J["JUDGE_REASONING"]},
                        messages=[{"role": "system", "content": system},
                                  {"role": "user", "content": J["USER"].format(
                                      prompt=rec["prompt"], response=rec["response"] or "(empty response)")}],
                        response_format={"type": "json_schema", "json_schema": {
                            "name": "grade", "strict": True, "schema": J["SCHEMA"]}},
                        max_completion_tokens=2000)
                    u = r.usage
                    cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
                    run["usd"] += ((u.prompt_tokens - cached) * PRICE_IN + cached * PRICE_CACHED
                                   + u.completion_tokens * PRICE_OUT)
                    if run["usd"] > args.cap:
                        run["stop"] = True
                    out = json.loads(r.choices[0].message.content)
                    out.update(judge_model=r.model, judge_prompt_version=J["JUDGE_PROMPT_VERSION"])
                    rec["judge"] = out
                    return
                except Exception as e:  # noqa: BLE001
                    err = str(e)[:200]
                    await asyncio.sleep(min(60, 3 * 2 ** attempt))
            rec["judge"] = {"error": err}

    for f in args.files:
        recs = [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
        todo = [r for r in recs if not r.get("judge") or "error" in r["judge"]]
        print(f"{Path(f).name}: {len(recs)} rows, {len(todo)} to judge")
        await asyncio.gather(*(one(r) for r in todo))
        Path(f).write_text("".join(json.dumps(r) + "\n" for r in recs))
        ledger.write_text(json.dumps({"usd": round(spent_before + run["usd"], 4)}))
        print(f"  this run so far ${run['usd']:.2f}; ledger ${spent_before + run['usd']:.2f}")
        if run["stop"]:
            print(f"STOPPED: run cap ${args.cap} reached")
            break


if __name__ == "__main__":
    asyncio.run(main())
