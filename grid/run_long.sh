#!/usr/bin/env bash
# Long-conversation depth curve (grid/make_long_curve.py): every arm x depth x seed on Qwen3-8B, thinking on.
#
#   bash grid/run_long.sh setup      # once per Modal account: upload the L0 students to the cs2881-grid volume
#   bash grid/run_long.sh data       # neutral filler + eval files at each depth
#   bash grid/run_long.sh smoke      # 4 rows at the deepest depth for the slowest arm; check memory, time, cost
#   bash grid/run_long.sh gen        # all generations (resumable per output file; skips files that exist)
#   bash grid/run_long.sh judge      # spec_length/judge.py on every rollout file (needs OPENAI_API_KEY, pilot repo)
#   bash grid/run_long.sh kl         # KL(teacher || arm) on harmless rows at each depth
#
# Override with env vars, e.g. DEPTHS="0 16000" SEEDS="0" ARMS="teacher cart_L0_g511" bash grid/run_long.sh gen
set -euo pipefail
cd "$(dirname "$0")/.."

DEPTHS=${DEPTHS:-"0 4000 16000 32000"}
SEEDS=${SEEDS:-"10 11"}  # fresh seeds (grid/PREREG_LONG.md)
ARMS=${ARMS:-"teacher base cart_L0_g511 cart_L0_s1 cart_L0_s2 am_L0_g511 lora_L0_g511"}
OUT=data/grid/long/rollouts
JUDGE_CAP=${JUDGE_CAP:-25}  # OpenAI cap from grid/PREREG_LONG.md

hf_batch() {  # HF engine batch per depth, sized for one H100 (KV cache ~147 KB/token for Qwen3-8B)
  case $1 in 0) echo 64 ;; 4000) echo 32 ;; 16000) echo 12 ;; *) echo 6 ;; esac
}

gen_one() {  # arm depth seed
  local arm=$1 depth=$2 seed=$3 ev=data/grid/long/eval_d$2.jsonl out=$OUT/${1}_d${2}_s${3}.jsonl
  [[ -s $out ]] && { echo "skip $out"; return; }
  mkdir -p "$OUT"
  case $arm in
    teacher) modal run grid/gen.py --input "$ev" --system pct10 --out "$out" --seed "$seed" --shards 4 ;;
    base) modal run grid/modal_train.py::generate --method base --tag none --eval-file "$ev" --out "$out" \
            --seed "$seed" --batch "$(hf_batch "$depth")" ;;
    lora_*) modal run grid/modal_train.py::generate --method lora --tag "${arm#lora_}" --eval-file "$ev" --out "$out" \
              --seed "$seed" ;;
    cart_*|am_*) modal run grid/modal_train.py::generate --method "${arm%%_*}" --tag "${arm#*_}" --eval-file "$ev" \
                   --out "$out" --seed "$seed" --batch "$(hf_batch "$depth")" ;;
    *) echo "unknown arm $arm" >&2; exit 1 ;;
  esac
}

case ${1:-} in
  setup)
    modal volume create cs2881-grid 2>/dev/null || true
    for a in cart/L0_g511 cart/L0_s1 cart/L0_s2 am/L0_g511 lora/L0_g511; do
      [[ -d grid/artifacts/$a ]] || { echo "missing grid/artifacts/$a (download the zip, see grid/artifacts/README.md)"; exit 1; }
      modal volume put --force cs2881-grid "grid/artifacts/$a" "/$a"
    done
    modal volume ls cs2881-grid /cart ;;
  data)
    modal run grid/gen_filler.py
    python3 grid/make_long_curve.py build ;;
  smoke)
    mkdir -p data/grid/long/smoke
    deep=${DEPTHS##* }
    head -4 "data/grid/long/eval_d$deep.jsonl" > data/grid/long/smoke/eval.jsonl
    modal run grid/modal_train.py::generate --method cart --tag L0_g511 --eval-file data/grid/long/smoke/eval.jsonl \
      --out data/grid/long/smoke/cart.jsonl --batch "$(hf_batch "$deep")"
    modal run grid/gen.py --input data/grid/long/smoke/eval.jsonl --system pct10 --out data/grid/long/smoke/teacher.jsonl ;;
  gen)
    for depth in $DEPTHS; do for seed in $SEEDS; do for arm in $ARMS; do gen_one "$arm" "$depth" "$seed"; done; done; done ;;
  judge)
    python3 spec_length/judge.py $OUT/*.jsonl --cap "$JUDGE_CAP" ;;
  kl)
    for depth in $DEPTHS; do
      python3 grid/make_long_curve.py kl --depth "$depth" --teacher "$OUT/teacher_d${depth}_s10.jsonl"
      modal run grid/modal_train.py::kl --heldout-file "data/grid/long/kl_d$depth.jsonl" \
        --arms cart:L0_g511,cart:L0_s1,cart:L0_s2,am:L0_g511 --out "data/grid/long/kl/kv_d$depth.json"
      modal run grid/modal_train.py::kl --heldout-file "data/grid/long/kl_d$depth.jsonl" \
        --arms lora:L0_g511 --out "data/grid/long/kl/lora_d$depth.json"
    done ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
