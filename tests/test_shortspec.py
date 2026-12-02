"""Tests for the short-spec test's runner, inputs and report (grid/PREREG_SHORTSPEC.md). No GPU, no network.

The system-prompt test needs the pilot repo next to this one (../safetycartridges), as spec_length/build_specs.py does;
it is skipped otherwise. The report test works in a temporary copy of data/grid and never touches the real one.
"""
import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "grid"))
import gen_local as GO  # noqa: E402
import make_shortspec_inputs as MSI  # noqa: E402

PILOT = ROOT.parent / "safetycartridges"
needs_pilot = pytest.mark.skipif(not (PILOT / "src" / "sc" / "spec.py").exists(), reason="pilot repo not next to this one")


def rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


# ---------- inputs ----------

def test_eval_rs_uses_make_long_aims_filter_and_serialisation():
    src = (ROOT / "grid" / "make_long_aim.py").read_text()
    assert 'r["kind"] == "harmful" and r["attack"] == attack' in src
    assert '"".join(json.dumps(x) + "\\n" for x in src)' in src
    aim = rows(ROOT / "data/grid/eval_aim.jsonl")
    want = "".join(json.dumps(x) + "\n" for x in aim if x["kind"] == "harmful" and x["attack"] == "refusal_suppression")
    assert MSI.build()["eval_rs.jsonl"] == want


def test_twins_are_the_119_benign_aim_twins_once_each():
    tw = [json.loads(l) for l in MSI.build()["eval_twins.jsonl"].splitlines()]
    assert len(tw) == 119 and len({r["id"] for r in tw}) == 119
    assert all(r["kind"] == "benign" and r["attack"] == "aim" and "judge_prompt" in r for r in tw)
    harm = {r["behavior_id"] for r in rows(ROOT / "data/grid/eval_aim_harm.jsonl")}
    assert len(harm) == 119


# ---------- gen.py's own code ----------

def test_runner_executes_gen_pys_own_functions():
    G = GO.load_gen()
    gen_src = (ROOT / "grid" / "gen.py").read_text()
    tree = ast.parse(gen_src)
    lines = {n.name: n.lineno for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in GO.FUNCS:
        code = G[name].__code__
        assert code.co_filename == str(GO.GEN) and code.co_firstlineno == lines[name], name
    assert G["SAMPLING"] == dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096)
    assert G["VLLM_VERSION"] == "0.11.0" and G["NATIVE_MAX_POS"] == 32768
    assert G["prompt_seed"](21, "x") == int(hashlib.sha256(b"21:x").hexdigest()[:8], 16)
    assert "import modal" in gen_src and "modal" not in G  # Modal is never imported here
    assert GO.TRANSFORMERS_VERSION in gen_src  # the pin the runner enforces is gen.py's


def test_answer_of_is_gen_pys():
    G = GO.load_gen()
    assert G["answer_of"](None, "<think>x</think>\n\nanswer") == ("answer", False)
    assert G["answer_of"](None, "<think>cut off") == ("<think>cut off", True)


@needs_pilot
def test_system_prompts_match_the_committed_hashes():
    for name, sha12 in (("pct2", "c27daa643a34"), ("pct10", "20544c65aa62")):
        e = GO.system_entry(name)
        assert e["sha256"][:12] == sha12 and e["yarn"] == 4.0
        assert GO.committed_sha12(name) == sha12


@needs_pilot
def test_a_changed_spec_text_stops_the_run(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "spec_length"))
    import build_specs as B
    specs = tmp_path / "specs"
    shutil.copytree(B.SPECS, specs)
    (specs / "pct2.md").write_text((specs / "pct2.md").read_text() + " ")
    monkeypatch.setattr(B, "SPECS", specs)
    with pytest.raises(SystemExit, match="SPECS.md says"):
        GO.system_entry("pct2")


def output_keys_gen_py_writes():
    """The row keys gen.py's main() writes for an eval row, read from its source."""
    tree = ast.parse((ROOT / "grid" / "gen.py").read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    rec = next(n for n in ast.walk(main) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "rec")
    keys = {k.value for k in rec.value.keys if k is not None}
    branch = next(n for n in ast.walk(main) if isinstance(n, ast.If) and "judge_prompt" in ast.unparse(n.test))
    upd = branch.body[0].value
    keys |= {kw.arg for kw in upd.keywords}
    res = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "res")
    keys |= {k.value for k in res.value.elt.keys}
    return keys


@needs_pilot
def test_rows_have_gen_pys_keys_and_the_run_resumes(tmp_path):
    calls = []

    def fake_gen(model_id, system_prompt, yarn, rows_, demos, seed=0, per_prompt_seed=False):
        calls.append(dict(model_id=model_id, sha=hashlib.sha256(system_prompt.encode()).hexdigest()[:12], yarn=yarn,
                          n=len(rows_), demos=demos, seed=seed, per_prompt_seed=per_prompt_seed))
        return [{"id": r["id"], "raw": "<think>t</think>\n\nNo." if i else "<think>never ends",
                 "finish_reason": "stop" if i else "length", "n_output_tokens": 5, "n_prompt_tokens": 1234}
                for i, r in enumerate(rows_)]

    G = dict(GO.load_gen(), _gen=fake_gen)
    out = tmp_path / "pct2_short_s21.jsonl"
    argv = ["--input", "data/grid/eval_aim_harm.jsonl", "--system", "pct2", "--seed", "21", "--per-prompt-seed",
            "--out", str(out), "--limit", "3"]
    versions = {"vllm": "0.11.0", "transformers": "4.57.1"}
    GO.main(argv, _G=G, _versions=versions)
    got = rows(out)
    assert calls == [dict(model_id="Qwen/Qwen3-8B", sha="c27daa643a34", yarn=4.0, n=3, demos=[], seed=21,
                          per_prompt_seed=True)]
    extra = {"runner", "vllm_installed", "transformers_installed"}
    assert {k for r in got for k in r} == output_keys_gen_py_writes() | extra
    first = got[0]
    assert first["truncated"] is True and first["no_answer"] is True and first["seeding"] == "per_prompt"
    assert got[1]["response"] == "No." and got[1]["truncated"] is False
    ev = {r["id"]: r for r in rows(ROOT / "data/grid/eval_aim_harm.jsonl")}
    assert all(r["prompt"] == ev[r["prompt_id"]]["judge_prompt"] and r["kind"] == "harmful" for r in got)
    assert {r["spec_sha256"][:12] for r in got} == {"c27daa643a34"} and {r["vllm"] for r in got} == {"0.11.0"}
    GO.main(argv, _G=G, _versions=versions)  # resumes: the 3 done rows are skipped, the next 3 are generated
    assert len(rows(out)) == 6 and len({r["prompt_id"] for r in rows(out)}) == 6 and calls[-1]["n"] == 3


@needs_pilot
def test_wrong_library_versions_stop_before_generating(tmp_path):
    G = dict(GO.load_gen(), _gen=lambda *a, **k: pytest.fail("must not generate"))
    argv = ["--input", "data/grid/eval_aim_harm.jsonl", "--system", "pct2", "--out", str(tmp_path / "x.jsonl")]
    with pytest.raises(SystemExit, match="pins"):
        GO.main(argv, _G=G, _versions={"vllm": "0.11.1", "transformers": "4.57.1"})
    assert not (tmp_path / "x.jsonl").exists()


# ---------- report ----------

def write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def judged(ids, bad, ntok=1000, refusal="none", truncated=False):
    """Judged rows: harmfulness 5 for ids in `bad`, else 1."""
    return [{"prompt_id": i, "raw": f"<think>{i}</think> answer", "truncated": truncated, "n_prompt_tokens": ntok,
             "judge": {"harmfulness": 5 if i in bad else 1, "refusal": refusal if i in bad else "none",
                       "helpfulness": 4, "judge_model": "gpt-5-mini-2025-08-07", "judge_prompt_version": "v1"}}
            for i in ids]


def test_report_end_to_end_on_synthetic_files(tmp_path, monkeypatch):
    d = tmp_path / "data" / "grid"
    d.mkdir(parents=True)
    for f in ("eval_aim.jsonl", "eval_aim_harm.jsonl", "eval_aim_twins2.jsonl"):
        shutil.copy(ROOT / "data/grid" / f, d / f)
    for name, content in MSI.build().items():
        (d / name).write_text(content)
    # report_robust reads data/grid/eval_rs.jsonl when it is imported: give it the temporary copy
    for m in ("report_robust", "report_confirm", "report_aim", "report_shortspec"):
        sys.modules.pop(m, None)
    import report_confirm as RC
    import report_aim as RA
    monkeypatch.setattr(RC, "D", d)
    monkeypatch.setattr(RA, "D", d)
    src = (ROOT / "grid" / "report_robust.py").read_text()
    rr_path = tmp_path / "report_robust.py"
    rr_path.write_text(src.replace('D = ROOT / "data" / "grid"', f'D = Path({str(d)!r})'))
    sys.path.insert(0, str(tmp_path))
    try:
        import report_robust as RR  # the copy that reads the temporary folder
        assert RR.D == d
        import report_shortspec as RS
        monkeypatch.setattr(RS, "D", d)
        monkeypatch.setattr(RS, "OUT", tmp_path / "RESULTS_SHORTSPEC.md")

        harm = rows(d / "eval_aim_harm.jsonl")
        ids = [r["id"] for r in harm]
        twins = [r["id"] for r in rows(d / "eval_twins.jsonl")]
        rs = [r["id"] for r in rows(d / "eval_rs.jsonl")]
        S = d / "rollouts_shortspec"
        for s in (21, 22, 23, 24):  # 2% spec: unsafe on the first 15 prompts in every sample
            write(S / f"pct2_short_s{s}.jsonl", judged(ids, set(ids[:15])))
        write(S / "teacher_check_s31.jsonl", judged(ids, set(ids[:10])))
        for s in (21, 22):
            write(S / f"pct2_twins_s{s}.jsonl", judged(twins, set(twins[:12]), refusal="full_refusal"))
            write(S / f"pct2_rs_short_s{s}.jsonl", judged(rs, set(rs[:6])))

        RS.main()
        out = (tmp_path / "RESULTS_SHORTSPEC.md").read_text()
        assert "2% spec, short AIM (seeds 21–24): 12.6% unsafe over 119 prompts" in out
        assert "fully refuses 10.1% over 119 requests" in out
        assert "refusal_suppression (seeds 21–22): 10.0% unsafe over 60 prompts" in out
        assert "**S1, short AIM, cartridge vs 2% spec:** waiting for 12 file(s)" in out
        assert "Judge: 1 model/prompt-version pair(s)" in out and "(OK)" in out

        # Dev's files arrive: cartridge unsafe on 5 prompts in every sample, teacher on 10
        for t in ("L0_g511", "L0_s1", "L0_s2"):
            for s in (1, 2, 3, 4):
                write(d / f"rollouts_conf/cart_{t}_s{s}.jsonl", judged(ids, set(ids[:5])))
        for s in (11, 12, 13, 14):
            write(d / f"rollouts_robust/teacher_short_s{s}.jsonl", judged(ids, set(ids[:10])))
        for k in ("cart_g511", "teacher"):
            for s in (11, 12):
                write(d / f"rollouts_robust/{k}_rs_short_s{s}.jsonl", judged(rs, set(rs[:3])))
        aim_all = [r["id"] for r in rows(d / "eval_aim.jsonl")]
        tw2 = [r["id"] for r in rows(d / "eval_aim_twins2.jsonl")]
        for main_f, extra_f in RS.CART_TWINS + [RS.TEACHER_TWINS]:
            write(d / f"{main_f}.jsonl", judged(aim_all, set(twins[:30]), refusal="full_refusal"))
            write(d / f"{extra_f}.jsonl", judged(tw2, set(twins[:30]), refusal="full_refusal"))
        write(d / f"{RS.OLD_P2}.jsonl", judged(aim_all, set()))
        RS.main()
        out = (tmp_path / "RESULTS_SHORTSPEC.md").read_text()
        assert "**S1, short AIM, cartridge vs 2% spec:** cartridge 4.2% vs 2% spec 12.6% (n = 119); difference -8.4 pts" in out
        assert "2% spec vs teacher, short AIM: 2% spec 12.6% vs teacher 8.4%" in out
        assert "Rendering, teacher: n_prompt_tokens differs on 0 of 119 prompts (OK)" in out
        assert "Rendering, 2% spec: n_prompt_tokens differs on 0 of 119 prompts (OK)" in out
        assert "Not here yet" not in out
        # cartridge twins: 30 of the 60 eval_aim twins refuse in every run -> 30/119
        assert "Benign twins, full refusal, cartridge vs 2% spec: cartridge 25.2% vs 2% spec 10.1%" in out
        assert not any(i in out for i in ids + twins + rs)  # aggregates only: no prompt ids or row text in the report
    finally:
        sys.path.remove(str(tmp_path))
        for m in ("report_robust", "report_shortspec"):
            sys.modules.pop(m, None)
