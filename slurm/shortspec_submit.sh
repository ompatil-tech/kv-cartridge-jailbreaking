#!/bin/bash
# Short-spec test on a Slurm cluster (grid/PREREG_SHORTSPEC.md): checks on the login node, then two chained jobs.
#   1. shortspec_gpu.sbatch    the new 2% spec samples and the setup-check teacher sample (one GPU)
#   2. shortspec_judge.sbatch  key check, judge, report (starts when job 1 has ended)
# Run it from the gemini-side folder (the one that holds the Gemini runs' job settings, safetycartridges/ and this repo's clone):
#   bash kv-cartridge-jailbreaking/slurm/shortspec_submit.sh                                 H100 on gpu-he, as in the Gemini runs
#   bash kv-cartridge-jailbreaking/slurm/shortspec_submit.sh --constraint="h100|a6000|a40"   or any sbatch options for job 1
# It submits jobs and makes one small call to the judge model with your key (a fraction of a cent). It cancels
# nothing, and writes only inside the gemini-side folder.
set -euo pipefail
source oscar/env.sh || { echo "STOP: run this from the gemini-side folder"; exit 1; }
only_dotenv_openai
T="$PROJ/kv-cartridge-jailbreaking"
[ -d "$T/.git" ] || { echo "STOP: clone the team repo into $T first (see its slurm/README.md)"; exit 1; }
if [ ! -f "$PROJ/logs/SETUP_OK" ] || [ ! -x "$PY" ]; then
  echo "STOP: the gemini-side setup hasn't finished (no logs/SETUP_OK)"; exit 1
fi
# The pre-registration has to be committed, unchanged, before any sample is generated.
if ! git -C "$T" ls-files --error-unmatch grid/PREREG_SHORTSPEC.md >/dev/null 2>&1 \
   || ! git -C "$T" diff --quiet HEAD -- grid/PREREG_SHORTSPEC.md; then
  echo "STOP: grid/PREREG_SHORTSPEC.md isn't committed as it stands. Commit and push it first (slurm/README.md)."; exit 1
fi
echo "team repo at $(git -C "$T" log -1 --format='%h (%cd) %s' --date=iso)"
queued=$(squeue -u "${USER:-$(id -un)}" -h -n kvcart-shortspec,kvcart-shortspec-judge -o '%i %j %T' 2>/dev/null || true)
if [ -n "$queued" ]; then
  echo "STOP: this test's jobs are already queued or running:"; printf '  %s\n' "$queued"; exit 1
fi

echo "== checks without a GPU: input files, system prompt hashes, prompt rendering (2 prompts)"
(cd "$T" && "$PY" grid/make_shortspec_inputs.py \
  && HF_HUB_OFFLINE=1 "$PY" grid/gen_local.py --render-only --limit 2 --input data/grid/eval_aim_harm.jsonl \
       --system pct2 --out data/grid/rollouts_shortspec/pct2_short_s21.jsonl \
  && HF_HUB_OFFLINE=1 "$PY" grid/gen_local.py --render-only --limit 1 --input data/grid/eval_aim_harm.jsonl \
       --system pct10 --out data/grid/rollouts_shortspec/teacher_check_s31.jsonl)

# The team judge reads this repo's .env; link it to the pilot's key file (both are git-ignored).
[ -e "$T/.env" ] || [ -L "$T/.env" ] || ln -s ../safetycartridges/.env "$T/.env"
judge=yes
if [ ! -f "$REPO/.env" ]; then
  echo "NOTE: there is no $REPO/.env yet (one line: OPENAI_API_KEY=...)."; judge=no
elif ! "$PY" oscar/check_key.py; then
  judge=no
fi

j1=$(sbatch --parsable "$@" "$T/slurm/shortspec_gpu.sbatch"); j1=${j1%%;*}
if [ "$judge" = yes ]; then
  j2=$(sbatch --parsable --dependency=afterany:"$j1" --kill-on-invalid-dep=yes "$T/slurm/shortspec_judge.sbatch"); j2=${j2%%;*}
  echo "submitted: generation $j1 -> judge and report $j2"
else
  echo "submitted: generation $j1. The judge was NOT submitted (reason above). Fix the key, then:"
  echo "  sbatch --dependency=afterany:$j1 kv-cartridge-jailbreaking/slurm/shortspec_judge.sbatch"
fi
echo "check on them:  squeue --me        logs:  logs/kvcart-shortspec-<jobid>.out"
echo "results:        kv-cartridge-jailbreaking/grid/RESULTS_SHORTSPEC.md (written by the judge job)"
