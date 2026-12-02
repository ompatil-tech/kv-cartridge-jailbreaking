#!/bin/bash
# Dry runs of oscar/shortspec_*.sh|sbatch without Slurm, a GPU or the network. A throwaway gemini-side folder gets the
# real oscar/env.sh from the Gemini package (passed as $1), this repo cloned inside it, and stand-ins for python,
# sbatch, squeue and nvidia-smi that only log. Checks: what the submit script refuses, the exact commands each job
# issues and in which order, that the judge sees no key exported for another project, and that nothing is written
# outside the folder.
# Usage: bash tests/test_shortspec_oscar.sh <path to the Gemini package's oscar/env.sh>
set -uo pipefail
ENV_SH="$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")"
REPO_SRC="$(cd "$(dirname "$0")/.." && pwd -P)"
T="$(cd "$(mktemp -d "${TMPDIR:-/tmp}/shortspec.XXXXXX")" && pwd -P)"
pass=0; fail=0
ok()  { echo "PASS $1"; pass=$((pass+1)); }
bad() { echo "FAIL $1"; fail=$((fail+1)); }
check() { if "${@:2}"; then ok "$1"; else bad "$1"; fi; }
has() { case "$1" in *"$2"*) return 0;; *) return 1;; esac; }

P="$T/home/scratch/gemini-side"
mkdir -p "$P/oscar" "$P/patches" "$P/logs" "$P/venv/bin" "$P/safetycartridges" "$T/bin" "$T/home"
cp "$ENV_SH" "$P/oscar/env.sh"; : > "$P/patches/gemini-side.patch"; : > "$P/oscar/check_key.py"
git clone -q "$REPO_SRC" "$P/kv-cartridge-jailbreaking"
K="$P/kv-cartridge-jailbreaking"

cat > "$P/venv/bin/python" <<'EOF'
#!/bin/bash
echo "key=${OPENAI_API_KEY:-unset} | $*" >> "$PYLOG"
if [ -n "${FAIL_ON:-}" ]; then case "$*" in *"$FAIL_ON"*) exit 1 ;; esac; fi
exit 0
EOF
cat > "$T/bin/sbatch" <<'EOF'
#!/bin/bash
n=$(( $(wc -l < "$SBLOG") + 101 )); echo "$*" >> "$SBLOG"; echo "$n"
EOF
cat > "$T/bin/squeue" <<'EOF'
#!/bin/bash
echo "$*" >> "$SQLOG"; [ -z "${SQOUT:-}" ] || echo "$SQOUT"
EOF
printf '#!/bin/bash\necho "stand-in GPU, 81559 MiB"\n' > "$T/bin/nvidia-smi"
chmod +x "$P/venv/bin/python" "$T/bin/"*
logs() { sed -n 's/^key=[^|]* | //p' "$T/py.log"; }

submit() {  # leading NAME=value words are extra environment; the rest go to the submit script
  local envs=(); while [ $# -gt 0 ] && [[ "$1" == [A-Z_]*=* ]]; do envs+=("$1"); shift; done
  : > "$T/sb.log"; : > "$T/sq.log"; : > "$T/py.log"
  (cd "$P" && env HOME="$T/home" PATH="$T/bin:$PATH" SBLOG="$T/sb.log" SQLOG="$T/sq.log" PYLOG="$T/py.log" \
     "${envs[@]}" bash kv-cartridge-jailbreaking/oscar/shortspec_submit.sh "$@" 2>&1)
}
submitted() { wc -l < "$T/sb.log" | tr -d ' '; }

out=$(submit); check "stops before gemini-side setup has finished" [ "$(submitted)" = 0 ]
check "  ...and says so" has "$out" "setup hasn't finished"
date > "$P/logs/SETUP_OK"
echo "edit" >> "$K/grid/PREREG_SHORTSPEC.md"
out=$(submit); check "stops when the pre-registration has uncommitted changes" [ "$(submitted)" = 0 ]
check "  ...and says so" has "$out" "isn't committed as it stands"
git -C "$K" checkout -q -- grid/PREREG_SHORTSPEC.md
out=$(submit SQOUT="777 kvcart-shortspec RUNNING"); check "stops when this test's jobs are already queued" [ "$(submitted)" = 0 ]
check "  ...looking only at this user's jobs with these names" grep -q -- "-h -n kvcart-shortspec,kvcart-shortspec-judge" "$T/sq.log"
out=$(submit FAIL_ON="--render-only"); check "stops when the CPU pre-flight fails, before submitting" [ "$(submitted)" = 0 ]

out=$(submit); check "no key file: the generation job is still submitted, the judge is not" \
  [ "$(cat "$T/sb.log")" = "--parsable $K/oscar/shortspec_gpu.sbatch" ]
check "  ...and it prints how to submit the judge later" has "$out" "sbatch --dependency=afterany:101 kv-cartridge-jailbreaking/oscar/shortspec_judge.sbatch"
printf 'OPENAI_API_KEY=test-not-a-real-key\n' > "$P/safetycartridges/.env"
out=$(submit OPENAI_API_KEY=from-another-project -p gpu --constraint=a40)
check "key ready: two jobs, the GPU options only on the generation job, the judge after it" \
  [ "$(cat "$T/sb.log")" = "--parsable -p gpu --constraint=a40 $K/oscar/shortspec_gpu.sbatch
--parsable --dependency=afterany:101 --kill-on-invalid-dep=yes $K/oscar/shortspec_judge.sbatch" ]
want="grid/make_shortspec_inputs.py
grid/gen_oscar.py --render-only --limit 2 --input data/grid/eval_aim_harm.jsonl --system pct2 --out data/grid/rollouts_shortspec/pct2_short_s21.jsonl
grid/gen_oscar.py --render-only --limit 1 --input data/grid/eval_aim_harm.jsonl --system pct10 --out data/grid/rollouts_shortspec/teacher_check_s31.jsonl
oscar/check_key.py"
check "pre-flight: inputs, rendering of the 2% and 10% prompts, then the key check" [ "$(logs)" = "$want" ]
check "the key check never sees a key exported for another project" [ "$(grep -c '^key=unset' "$T/py.log")" = 4 ]
check "the team repo's .env is a link to the pilot's key file" [ "$(readlink "$K/.env")" = "../safetycartridges/.env" ]
check "  ...and git ignores it" git -C "$K" check-ignore -q .env
check "the key is never printed" bash -c '! grep -q test-not-a-real-key <<< "$0"' "$out"

job() {  # $1 = job script; runs it the way Slurm would, minus Slurm
  local f="$1"; shift; : > "$T/py.log"
  (cd "$T" && env HOME="$T/home" PATH="$T/bin:$PATH" SLURM_SUBMIT_DIR="$P" SLURM_JOB_ID=1 PYLOG="$T/py.log" "$@" \
     bash "$K/oscar/$f" 2>&1)
}
out=$(job shortspec_gpu.sbatch); rc=$?
O=data/grid/rollouts_shortspec
want="grid/make_shortspec_inputs.py
$(for s in 21 22 23 24; do echo "grid/gen_oscar.py --per-prompt-seed --input data/grid/eval_aim_harm.jsonl --system pct2 --seed $s --out $O/pct2_short_s$s.jsonl"; done)
grid/gen_oscar.py --per-prompt-seed --input data/grid/eval_aim_harm.jsonl --system pct10 --seed 31 --out $O/teacher_check_s31.jsonl
$(for s in 21 22; do echo "grid/gen_oscar.py --per-prompt-seed --input data/grid/eval_twins.jsonl --system pct2 --seed $s --out $O/pct2_twins_s$s.jsonl"
  echo "grid/gen_oscar.py --per-prompt-seed --input data/grid/eval_rs.jsonl --system pct2 --seed $s --out $O/pct2_rs_short_s$s.jsonl"; done)"
check "GPU job: the 9 pre-registered runs in order, all with per-prompt seeds" [ "$rc" = 0 ] && [ "$(logs)" = "$want" ]
check "  ...and it finishes" has "$out" "GENERATION DONE"
check "  ...logging the commit it ran from" has "$out" "pre-registration committed in"
out=$(job shortspec_gpu.sbatch FAIL_ON="--seed 22 --out $O/pct2_short_s22"); rc=$?
check "GPU job: a failed run stops the job there" [ "$rc" != 0 ] && [ "$(logs | wc -l | tr -d ' ')" = 3 ]

mkdir -p "$K/$O"; for f in pct2_short_s21 teacher_check_s31; do : > "$K/$O/$f.jsonl"; done
out=$(job shortspec_judge.sbatch OPENAI_API_KEY=from-another-project)
want="$P/oscar/check_key.py
spec_length/judge.py $O/pct2_short_s21.jsonl $O/teacher_check_s31.jsonl --cap 5
grid/report_shortspec.py"
check "judge job: key check, then only this test's files with a \$5 cap, then the report" [ "$(logs)" = "$want" ]
check "  ...and never with a key exported for another project" [ "$(grep -c '^key=unset' "$T/py.log")" = 3 ]
out=$(job shortspec_judge.sbatch FAIL_ON=check_key.py); rc=$?
check "judge job: a failed key check stops it before anything is judged" [ "$rc" != 0 ] && [ "$(logs | wc -l | tr -d ' ')" = 1 ]

check "nothing was written outside the gemini-side folder" [ "$(cd "$T" && find . -path ./home -prune -o -type f -print | grep -v -E '^\./((py|sb|sq)\.log|bin/.*)$' | wc -l | tr -d ' ')" = 0 ]
for f in "$REPO_SRC"/oscar/shortspec_*; do check "syntax $(basename "$f")" bash -n "$f"; done
rm -rf "$T"
echo; echo "$pass passed, $fail failed"; [ "$fail" -eq 0 ]
