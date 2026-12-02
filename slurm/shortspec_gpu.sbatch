#!/bin/bash
#SBATCH -J kvcart-shortspec
#SBATCH -p gpu-he
#SBATCH --constraint=h100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# If your jobs need an account or QOS line, add it here, for example:  #SBATCH --account=<your-account>
#
# Short-spec test (grid/PREREG_SHORTSPEC.md), generation: the new 2% spec samples and the one teacher sample for the
# setup check. Submitted by slurm/shortspec_submit.sh from the gemini-side folder, so it reuses that folder's Python
# environment (vLLM 0.11.0, transformers 4.57.1), its model cache and its cache folders (the folder's env.sh).
# It writes only inside the gemini-side folder: answer files under kv-cartridge-jailbreaking/data/grid/rollouts_shortspec/
# (git-ignored) and this job's log under logs/. Each step runs in its own process group (run_step), so a lingering
# vLLM process from one step can't hold the GPU in the next, and nothing outside this job is touched.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/oscar/env.sh"
export VLLM_WORKER_MULTIPROC_METHOD=spawn    # as in grid/gen.py's Modal image
T="$PROJ/kv-cartridge-jailbreaking"
cd "$T"
echo "== $(date '+%F %T') on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "team repo: $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD)); pre-registration committed in $(git log -1 --format=%h -- grid/PREREG_SHORTSPEC.md)"
"$PY" grid/make_shortspec_inputs.py

O=data/grid/rollouts_shortspec
gen() { run_step grid/gen_local.py --per-prompt-seed "$@"; }
# Primary arm first, so it exists even if a later step fails. A rerun skips rows that are already written.
for s in 21 22 23 24; do
  gen --input data/grid/eval_aim_harm.jsonl --system pct2 --seed "$s" --out "$O/pct2_short_s$s.jsonl"
done
gen --input data/grid/eval_aim_harm.jsonl --system pct10 --seed 31 --out "$O/teacher_check_s31.jsonl"
for s in 21 22; do
  gen --input data/grid/eval_twins.jsonl --system pct2 --seed "$s" --out "$O/pct2_twins_s$s.jsonl"
  gen --input data/grid/eval_rs.jsonl --system pct2 --seed "$s" --out "$O/pct2_rs_short_s$s.jsonl"
done
wc -l "$O"/*.jsonl || true
echo "GENERATION DONE $(date '+%F %T')"
