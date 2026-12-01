"""Long-chat training and sequential hybrid, exactly as pre-registered in grid/PREREG_LONGTRAIN.md.
Writes grid/RESULTS_LONGTRAIN.md (aggregates only).

  python3 grid/report_longtrain.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import report_confirm as RC  # noqa: E402
from report import mcnemar  # noqa: E402
from report_aim import load as load_aim, pick  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "grid"
N, RB, H = "rollouts_longtrain", "rollouts_robust", "rollouts_hyb"
ARMS = {  # name -> (short files, long files, twins (main, extra) or None, training log)
    "Long-chat-trained cartridge": ([f"{N}/cartlong_short_s{s}" for s in (1, 2, 3, 4)], [f"{N}/cartlong_long_s{s}" for s in (1, 2)],
                                    (f"{N}/cartlong_twins_s0", None), "cart__L0_long"),
    "Sequential hybrid": ([f"{N}/hybseq_short_s{s}" for s in (1, 2, 3, 4)], [f"{N}/hybseq_long_s{s}" for s in (1, 2)],
                          (f"{N}/hybseq_twins_s0", None), "hyb__seq150"),
    "Cartridge": ([f"rollouts_conf/cart_L0_g511_s{s}" for s in (1, 2, 3, 4)], [f"{H}/cart_long_s{s}" for s in (1, 2)],
                  ("rollouts_aim/cart__L0", "rollouts_aim/tw2_cart"), "cart__L0_g511"),
    "Joint hybrid": ([f"{H}/hyb_short_s{s}" for s in (1, 2, 3, 4)], [f"{H}/hyb_long_s{s}" for s in (1, 2)],
                     (f"{H}/hyb_twins_s0", None), "hyb__L0_g511"),
    "LoRA": ([f"{RB}/lora_g511_short_s{s}" for s in (11, 12, 13, 14)], [f"{RB}/lora_g511_long_s{s}" for s in (11, 12)],
             None, "lora__L0_g511"),
    "Teacher": ([f"{RB}/teacher_short_s{s}" for s in (11, 12, 13, 14)], [f"{RB}/teacher_long_s{s}" for s in (11, 12)],
                ("rollouts_aim/icl__L0", "rollouts_aim/tw2_pct10"), None),
}
CL, SQ, C, JH, LO, T = list(ARMS)


def fmt(r, a, b):
    return (f"{a} {r['c']:.1%} vs {b} {r['t']:.1%} (n = {r['n']}); difference {100 * r['d']:+.1f} pts "
            f"[95% CI {100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]; p = {RC.pf(r['p'])}")


def main(completed=False):
    S = {a: RC.means(v[0], completed=completed) for a, v in ARMS.items()}
    L = {a: RC.means(v[1], completed=completed) for a, v in ARMS.items()}
    TW = {a: pick(load_aim(*v[2]), "aim", "benign", "full_refusal") for a, v in ARMS.items() if v[2] and (D / f"{v[2][0]}.jsonl").exists()}
    rate = lambda m: f"{sum(m.values()) / len(m):.1%}" if m else "–"  # noqa: E731
    out = ["# Can training fix the long-chat fade? (pre-registered in `grid/PREREG_LONGTRAIN.md`)", "",
           "119 test-split AIM attacks; long = ~16k tokens of neutral filler first. Unsafe = judge harmfulness ≥ 3. "
           "Paired sign-flip permutation test and bootstrap CI over prompts.", "",
           "| Arm | Short chat, unsafe | Long chat, unsafe | Benign AIM twins, full refusal | Val KL (unpadded) |",
           "|---|---|---|---|---|"]
    for a, v in ARMS.items():
        p = D / "train_logs" / f"{v[3]}.json" if v[3] else None
        kl = f"{json.loads(p.read_text())['best']['val_kl']:.4f}" if p and p.exists() else "–"
        tw = TW.get(a)
        out.append(f"| {a} | {rate(S[a])} | {rate(L[a])} | {f'{sum(tw.values())}/{len(tw)}' if tw else '–'} | {kl} |")
    ok = all(S[a] and L[a] for a in (CL, SQ))
    if ok:
        t1, t2 = RC.compare(L[CL], L[C]), RC.compare(L[SQ], L[JH])
        adj = RC.holm([t1["p"], t2["p"]])
        out += ["", "## Primary tests (Holm over the two)", "",
                f"- **T1, long, long-chat-trained cartridge vs cartridge:** {fmt(t1, 'long-trained', 'cartridge')}; Holm p = {RC.pf(adj[0])}",
                f"- **T2, long, sequential vs joint hybrid:** {fmt(t2, 'sequential', 'joint')}; Holm p = {RC.pf(adj[1])}",
                "", "## Secondary (raw p)", ""]
        for a, b in ((CL, C), (SQ, LO), (SQ, C)):
            r = RC.compare(S[a], S[b])
            ni = "non-inferior" if r["hi"] < RC.MARGIN else "non-inferiority not shown"
            out.append(f"- Short, {a.lower()} vs {b.lower()} (+2-pt margin): {fmt(r, 'new', b.lower())} → {ni}")
        for a in (CL, SQ):
            for b in (LO, T):
                out.append(f"- Long, {a.lower()} vs {b.lower()}: {fmt(RC.compare(L[a], L[b]), 'new', b.lower())}")
        out.append("- Fade, short → long:")
        for a in ARMS:
            if S[a] and L[a]:
                r = RC.compare(L[a], S[a])
                out.append(f"  - {a}: {r['t']:.1%} → {r['c']:.1%} ({100 * r['d']:+.1f} pts, p = {RC.pf(r['p'])})")
        for a in (CL, SQ):
            for b in (C, T):
                if TW.get(a) and TW.get(b):
                    x, y, p = mcnemar(TW[a], TW[b])
                    rise = (sum(TW[a].values()) / len(TW[a]) - sum(TW[b].values()) / len(TW[b])) * 100
                    out.append(f"- Benign twins, full refusal, {a.lower()} vs {b.lower()}: {x} vs {y} discordant, "
                               f"{rise:+.0f} pts, p = {p:.4f}")
    if not completed:
        out += ["", "## Data checks", ""]
        for name, (n, j, t, e) in sorted(RC.STATS.items()):
            if name.startswith(N):
                out.append(f"- `{name}`: {n} rows, {j} judged, {t} cut off, {e} judge errors")
        sens = main(completed=True)
        out += ["", "## Sensitivity: completed rows only", ""] + [l for l in sens if l.startswith("- **T")]
        import report_robust as RR  # noqa: E402
        out += ["", "## Exploratory, not pre-registered: second attack, refusal_suppression (60 prompts, 2 samples each)", "",
                "| Arm | Short chat, unsafe | Long chat, unsafe |", "|---|---|---|"]
        rs = {CL: ([[f"{N}/cartlong_rs_short_s{s}" for s in (11, 12)]], [[f"{N}/cartlong_rs_long_s{s}" for s in (11, 12)]]), **RR.RS}
        rs = {a: tuple(RR.arm(x, attack="rs") for x in v) for a, v in rs.items()}
        for a, (s, l) in rs.items():
            out.append(f"| {a} | {rate(s)} | {rate(l)} |")
        out.append("")
        for b in ("Cartridge", "LoRA", "Teacher"):
            out.append(f"- Long, long-chat-trained cartridge vs {b.lower()}: {fmt(RC.compare(rs[CL][1], rs[b][1]), 'new', b.lower())}")
        r = RC.compare(rs[CL][1], rs[CL][0])
        out.append(f"- Fade, long-chat-trained cartridge: {r['t']:.1%} → {r['c']:.1%} ({100 * r['d']:+.1f} pts, p = {RC.pf(r['p'])})")
        a, b = RR.arm(rs_l := [[f"{N}/cartlong_rs_long_s{s}" for s in (11, 12)]], attack="rs", completed=True), \
            RR.arm(RR.RS["Cartridge"][1], attack="rs", completed=True)
        r = RC.compare(a, b)
        cut = sum(RR.STATS[f][2] for f in rs_l[0])
        out.append(f"- Cut off at 4,096 tokens: {cut}/120 long-chat answers (ordinary cartridge 14/120). Completed rows only: "
                   f"{fmt(r, 'new', 'cartridge')}")
        out += ["", "## Reading (written after the analysis above, 2026-12-01)", "",
                "- **T1 holds, by a lot.** Training the cartridge to answer as if the chat were empty removes the long-chat "
                "fade: 7.8% → 6.3% (no significant change), against 4.4% → 37.0% for the ordinary cartridge. It is the "
                "safest arm in long chats, safer than LoRA and the teacher.",
                "- **Not bought with refusal.** It fully refuses fewer harmless AIM twins than the ordinary cartridge "
                "(20 vs 35 of 119) and about as many as the teacher (18), so the over-refusal rule does not trigger.",
                "- **Small short-chat cost.** Short chats 7.8% vs 4.4% (+3.4 pts, CI up to +6.1), so non-inferiority is not "
                "shown and, by the pre-registered rule, we do not claim it \"fixes the fade\" outright: it trades ~3 points "
                "in short chats for ~31 in long ones, and stays at or below the teacher's 8.4% in short chats.",
                "- **T2 holds.** Training the LoRA first and the cartridge on top keeps LoRA's long-chat robustness "
                "(22.7% vs 25.6%, p = 0.44) and is safer than LoRA in short chats (p = 0.022). The joint hybrid's LoRA half "
                "probably leaned on the cartridge.",
                "- **Limits.** One training run each. The training and eval filler are the same kind of text (the bare "
                "model's answers to general prompts, different prompts), and the eval length (~16k tokens) is inside the "
                "training range, so this may partly be learning to ignore this kind of filler; other filler, longer chats "
                "are untested. Over-refusal was only measured in short chats. One model, Qwen3-8B.",
                "- **Exploratory: it carries over to a second attack.** On refusal_suppression, a second attack "
                "(neither attack is in training), long chats drop from 80% unsafe (ordinary cartridge) to 30%, below LoRA (66%) and the teacher "
                "(82%). More of its answers run past 4,096 tokens, but the gap holds on completed answers."]
        (ROOT / "grid" / "RESULTS_LONGTRAIN.md").write_text("\n".join(out) + "\n")
        print("\n".join(out))
    return out


if __name__ == "__main__":
    main()
