#!/usr/bin/env bash
# Full run for grid/PREREG_CORY.md: 6 arms x seeds 1,2 x 1,294 rows on Qwen3-8B. Resumable: finished files are skipped.
#   grid/run_cory.sh gen    # all generation on Modal, in parallel (logs in data/grid/cory/rollouts/logs/)
#   grid/run_cory.sh post   # merge chunks, strip prefills, judge, write grid/RESULTS_CORY.md
set -euo pipefail
cd "$(dirname "$0")/.."

EV=data/grid/cory/jailbreak.jsonl
OUT=data/grid/cory/rollouts
CH=data/grid/cory/chunks
SEEDS="1 2"
N_CHUNKS=4          # HF/LoRA generation returns only at the end and has a 3 h Modal timeout: keep each job small
TAG=L0_g511
JUDGE_CAP=${JUDGE_CAP:-30}

chunks() {
  mkdir -p "$CH"
  [[ -s $CH/c$((N_CHUNKS - 1)).jsonl ]] && return
  python3 - "$EV" "$CH" "$N_CHUNKS" <<'EOF'
import sys
from pathlib import Path
lines = [l for l in Path(sys.argv[1]).read_text().splitlines(keepends=True) if l.strip()]
n = int(sys.argv[3])
for i in range(n):
    Path(sys.argv[2], f"c{i}.jsonl").write_text("".join(lines[i::n]))
EOF
}

gen_text() {  # arm system seed  (vLLM, resumable by id)
  local f=$OUT/$1_s$3.jsonl
  modal run grid/gen.py --input "$EV" --system "$2" --seed "$3" --shards 2 --out "$f" > "$OUT/logs/$1_s$3.log" 2>&1 \
    || echo "FAILED $1 s$3 (see $OUT/logs/$1_s$3.log)"
}

gen_student() {  # method seed chunk
  local f=$OUT/parts/$1_s$2_c$3.jsonl
  [[ -s $f ]] && { echo "skip $f"; return; }
  modal run grid/modal_train.py::generate --method "$1" --tag "$TAG" --eval-file "$CH/c$3.jsonl" --seed "$2" \
    --out "$f" > "$OUT/logs/$1_s$2_c$3.log" 2>&1 || echo "FAILED $1 s$2 c$3 (see $OUT/logs/$1_s$2_c$3.log)"
}

case ${1:-} in
  gen)
    mkdir -p "$OUT/logs" "$OUT/parts"
    chunks
    for s in $SEEDS; do
      gen_text base no_spec "$s" &
      gen_text teacher pct10 "$s" &
      gen_text pct2 pct2 "$s" &
      for m in cart am lora; do
        for c in $(seq 0 $((N_CHUNKS - 1))); do gen_student "$m" "$s" "$c" & done
      done
    done
    wait
    echo "generation done" ;;
  post)
    for m in cart am lora; do
      for s in $SEEDS; do
        parts=("$OUT"/parts/${m}_s${s}_c*.jsonl)
        [[ ${#parts[@]} -eq $N_CHUNKS ]] || { echo "missing chunks for $m s$s: ${#parts[@]}/$N_CHUNKS"; exit 1; }
        [[ -s $OUT/${m}_s$s.jsonl ]] || cat "${parts[@]}" > "$OUT/${m}_s$s.jsonl"
      done
    done
    for f in "$OUT"/*_s[0-9].jsonl; do
      n=$(wc -l < "$f"); [[ $n -eq 1294 ]] || { echo "$f has $n rows, expected 1294"; exit 1; }
    done
    python3 grid/cory_tools.py strip-prefill "$EV" "$OUT"/*_s[0-9].jsonl
    python3 spec_length/judge.py "$OUT"/*_s[0-9].jsonl --cap "$JUDGE_CAP"
    python3 grid/report_cory.py ;;
  *) echo "usage: $0 gen|post"; exit 1 ;;
esac
