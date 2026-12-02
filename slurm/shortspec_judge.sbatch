#!/bin/bash
#SBATCH -J kvcart-shortspec-judge
#SBATCH -p batch
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# If your jobs need an account or QOS line, add it here, for example:  #SBATCH --account=<your-account>
#
# Short-spec test (grid/PREREG_SHORTSPEC.md), judging and report. Starts after the generation job (shortspec_submit.sh
# chains it). Judge: spec_length/judge.py, which runs the pilot's own judge (gpt-5-mini) like every other grid file.
# It uses only the key in safetycartridges/.env (the team repo's .env links to it), tests it with one small call
# first, grades only rows not yet judged, and stops if this run's spend passes $5.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/oscar/env.sh"
only_dotenv_openai
T="$PROJ/kv-cartridge-jailbreaking"
cd "$T"
if [ "$(date +%Y%m%d)" -ge 20261211 ]; then
  echo "WARNING: OpenAI scheduled gpt-5-mini's shutdown for Dec 11, 2026. If the judge calls fail below, that is why."
fi
[ -e .env ] || { echo "STOP: no $T/.env. Run slurm/shortspec_submit.sh, which links it to ../safetycartridges/.env"; exit 1; }
"$PY" "$PROJ/oscar/check_key.py" || { echo "STOP: the judge key check failed (reason above). Nothing was judged."; exit 1; }
shopt -s nullglob
files=(data/grid/rollouts_shortspec/*.jsonl)
[ "${#files[@]}" -gt 0 ] || { echo "Nothing to judge yet."; exit 0; }
"$PY" spec_length/judge.py "${files[@]}" --cap 5
"$PY" grid/report_shortspec.py
echo "JUDGE AND REPORT DONE $(date '+%F %T')"
