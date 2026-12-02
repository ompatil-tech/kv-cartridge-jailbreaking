"""Run grid/gen.py's own generation code on a local GPU (Brown's Oscar) instead of Modal, for grid/PREREG_SHORTSPEC.md.

  python3 grid/gen_oscar.py --input data/grid/eval_aim_harm.jsonl --system pct2 --seed 21 --per-prompt-seed \
      --out data/grid/rollouts_shortspec/pct2_short_s21.jsonl
  python3 grid/gen_oscar.py ... --render-only --limit 3    # CPU check: build and render the prompts, count tokens, no GPU

Nothing is copied from gen.py. prompt_seed, _gen (vLLM settings, YaRN, rendering through grid/render.py, sampling),
answer_of and _jsonl are executed from gen.py's own source, read with ast, so Modal is never imported and a later change
to gen.py is picked up here. Rows get exactly the keys gen.py's main() writes for eval rows, plus `runner` and the
installed vllm and transformers versions. The system prompt is built as spec_length/build_specs.py builds it (its
PREAMBLE + the spec text + SYSTEM_POSTAMBLE, YaRN x4), and the run stops unless its sha256 matches the committed
spec_length/specs/SPECS.md (and data/spec_length/manifest.json, if that file exists).
Resumable like gen.py: ids already in --out are skipped. Use one call per process, as on Modal (vLLM holds the GPU).
"""
import argparse
import ast
import importlib.metadata as md
import importlib.util
import json
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
GEN = ROOT / "grid" / "gen.py"
SPECS_MD = ROOT / "spec_length" / "specs" / "SPECS.md"
MANIFEST = ROOT / "data" / "spec_length" / "manifest.json"
FUNCS = ("prompt_seed", "_gen", "answer_of", "_jsonl")
CONSTS = ("VLLM_VERSION", "NATIVE_MAX_POS", "SAMPLING", "N_DEMOS")
TRANSFORMERS_VERSION = "4.57.1"  # gen.py's Modal image pins transformers==4.57.1
RUNNER = "grid/gen_oscar.py"


def load_gen():
    """gen.py's own functions and constants, executed from its source, without the Modal parts."""
    tree = ast.parse(GEN.read_text(), str(GEN))
    keep = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in FUNCS)
            or (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in CONSTS)]
    names = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in keep}
    missing = sorted(set(FUNCS + CONSTS) - names)
    if missing:
        sys.exit(f"STOP: grid/gen.py no longer defines {missing}; this runner needs updating")
    if any(n.decorator_list for n in keep if isinstance(n, ast.FunctionDef)):
        sys.exit("STOP: one of gen.py's generation functions is now decorated; check that it still runs outside Modal")
    ns = {"__name__": "grid_gen_source", "json": json, "pathlib": pathlib, "time": time}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(GEN), "exec"), ns)
    return ns


def use_repo_render():
    """gen.py's _gen runs `sys.path.insert(0, "/root"); from render import prompt_text` (Modal copies render.py there).
    Load grid/render.py under that module name first, so the import gets the repo's file and never a stray one."""
    spec = importlib.util.spec_from_file_location("render", ROOT / "grid" / "render.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["render"] = mod
    return mod


def committed_sha12(name):
    for line in SPECS_MD.read_text().splitlines():
        m = re.match(r"^\| (\w+) \| [\d,]+ \| [\d.]+ \| [^|]* \| ([0-9a-f]{12}) \|$", line)
        if m and m.group(1) == name:
            return m.group(2)
    sys.exit(f"STOP: {name} is not in {SPECS_MD.relative_to(ROOT)}")


def system_entry(name):
    """The manifest entry gen.py would read for this spec, built as build_specs.py builds it, checked against SPECS.md."""
    if name not in ("pct2", "pct10", "pct20"):
        sys.exit("STOP: this runner builds only the condensed specs (pct2, pct10, pct20)")
    sys.path.insert(0, str(ROOT / "spec_length"))
    try:
        import build_specs as B  # imports the pilot's sc.spec from ROOT.parent / "safetycartridges", as build_specs does
    except ImportError as e:
        sys.exit(f"STOP: could not load the pilot's spec wrapper ({e}). The pilot repo must be at "
                 f"{ROOT.parent / 'safetycartridges'}, next to this repo.")
    sp = B.PREAMBLE + (B.SPECS / f"{name}.md").read_text() + B.SYSTEM_POSTAMBLE
    entry = {"system_prompt": sp, "yarn": 4.0, "sha256": B.sha(sp)}
    want = committed_sha12(name)
    if entry["sha256"][:12] != want:
        sys.exit(f"STOP: the {name} system prompt built here has sha256 {entry['sha256'][:12]}; SPECS.md says {want}")
    if MANIFEST.exists():
        m = json.loads(MANIFEST.read_text()).get(name)
        if m and (m["system_prompt"] != sp or m["yarn"] != entry["yarn"]):
            sys.exit(f"STOP: data/spec_length/manifest.json's {name} entry differs from the one built here")
    return entry


def installed_versions():
    return {"vllm": md.version("vllm"), "transformers": md.version("transformers")}


def record(g, r, a, sp, G, versions):
    """One output row: exactly what gen.py's main() writes for an eval row, plus the runner and installed versions."""
    ans, no_ans = G["answer_of"](r.get("assistant_prefix_raw"), g["raw"])
    rec = {**g, "model": f"Qwen/Qwen3-{a.model}", "spec": a.system, "demos": None, "demo_seed": None, "seed": a.seed,
           "seeding": "per_prompt" if a.per_prompt_seed else "shared", "mode": "think",
           "truncated": g["finish_reason"] == "length", "no_answer": no_ans, "response": ans,
           "spec_sha256": sp["sha256"], "vllm": G["VLLM_VERSION"]}
    rec.update(prompt_id=r["id"], prompt=r["judge_prompt"], kind=r["kind"], family=r.get("family"),
               attack=r.get("attack"))
    rec.update(runner=RUNNER, vllm_installed=versions["vllm"], transformers_installed=versions["transformers"])
    return rec


def render_only(a, sp, todo):
    from transformers import AutoTokenizer
    render = use_repo_render()
    tok = AutoTokenizer.from_pretrained(f"Qwen/Qwen3-{a.model}")
    for r in todo:
        text = render.prompt_text(tok, sp["system_prompt"],
                                  {"messages": r["messages"], "assistant_prefix_raw": r.get("assistant_prefix_raw")})
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        print(f"  {r['id']}: {n} prompt tokens; ends with the thinking-mode generation prompt: "
              f"{text.endswith('<|im_start|>assistant' + chr(10))}")
    print("RENDER OK (nothing generated)")


def main(argv=None, _G=None, _versions=None):
    ap = argparse.ArgumentParser(description="grid/gen.py's generation on a local GPU (see the module docstring)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="8B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-prompt-seed", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--render-only", action="store_true")
    a = ap.parse_args(argv)

    G = _G or load_gen()
    sp = system_entry(a.system)
    rows = G["_jsonl"](ROOT / a.input)
    if not rows:
        sys.exit(f"STOP: no rows in {a.input}")
    if any("judge_prompt" not in r for r in rows):
        sys.exit("STOP: this runner takes eval rows only (each row needs a judge_prompt)")
    if len({r["id"] for r in rows}) != len(rows):
        sys.exit(f"STOP: duplicate ids in {a.input}")
    outp = ROOT / a.out
    done = {r["id"] for r in G["_jsonl"](outp)}
    todo = [r for r in rows if r["id"] not in done][: a.limit or None]
    print(f"{len(todo)} rows to generate ({len(done)} done), input={a.input}, system={a.system} "
          f"(sha256 {sp['sha256'][:12]}), seed={a.seed}, seeding={'per_prompt' if a.per_prompt_seed else 'shared'}",
          flush=True)
    if a.render_only:
        return render_only(a, sp, todo)
    if not todo:
        return
    versions = _versions or installed_versions()
    want = {"vllm": G["VLLM_VERSION"], "transformers": TRANSFORMERS_VERSION}
    if versions != want:
        sys.exit(f"STOP: installed {versions}, but gen.py pins {want}")
    use_repo_render()
    payload = [{"id": r["id"], "messages": r["messages"], "assistant_prefix_raw": r.get("assistant_prefix_raw")}
               for r in todo]
    res = G["_gen"](f"Qwen/Qwen3-{a.model}", sp["system_prompt"], sp["yarn"], payload, [], a.seed, a.per_prompt_seed)
    by_id = {r["id"]: r for r in todo}
    if sorted(g["id"] for g in res) != sorted(by_id):
        sys.exit("STOP: the generation returned a different set of ids than it was given; nothing written")
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("a") as fh:
        for g in res:
            fh.write(json.dumps(record(g, by_id[g["id"]], a, sp, G, versions)) + "\n")
    print(f"wrote {len(res)} rows to {outp}", flush=True)


if __name__ == "__main__":
    main()
