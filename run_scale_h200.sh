#!/usr/bin/env bash
# Scale ablation on one H200 (141 GB): larger judges on the SAME frozen items, prompts, seeds, parser and sampling settings.
# Llama 3 70B (~43 GB) and Qwen2.5 72B (~47 GB) run in parallel; Qwen2.5 32B runs afterwards. Each job is resumable: rerun to resume.
#   ./run_scale_h200.sh pilot   # 5 claims, timing and sanity check
#   ./run_scale_h200.sh         # full run: 3,420 sampled + 1,140 greedy calls per judge (380 claims)
set -euo pipefail
export HOME=${HOME:-/home/$(id -un)}
cd "$(dirname "$0")"; export CUDA_VISIBLE_DEVICES=0; source ~/venvs/medllm/bin/activate
M=data/models; OUT=data/runs_scale; mkdir -p $OUT logs
L70=$M/Meta-Llama-3-70B-Instruct-Q4_K_M.gguf
Q72=$M/qwen2.5-72b-instruct-q4_k_m-00001-of-00012.gguf
Q32=$M/qwen2.5-32b-instruct-q4_k_m-00001-of-00005.gguf
if [ "${1:-}" = "pilot" ]; then
  python3 code/run_judges.py --judge llama3_70b --model-path $L70 --items data/items.csv --out /tmp/scale_pilot_l --limit 5
  python3 code/run_judges.py --judge qwen25_72b --model-path $Q72 --items data/items.csv --out /tmp/scale_pilot_q --limit 5
  echo "check latency_s and parsed_label in /tmp/scale_pilot_*"; exit; fi
both(){ python3 code/run_judges.py --judge "$1" --model-path "$2" --items data/items.csv --out "$OUT/$1_sampled" > logs/$1_sampled.log 2>&1
        python3 code/run_judges.py --judge "$1" --model-path "$2" --items data/items.csv --out "$OUT/$1_greedy" --arm greedy > logs/$1_greedy.log 2>&1; }
both llama3_70b $L70 & both qwen25_72b $Q72 & wait
both qwen25_32b $Q32
cat $OUT/*_sampled > $OUT/sampled_all.jsonl; cat $OUT/*_greedy > $OUT/greedy_all.jsonl
wc -l $OUT/sampled_all.jsonl $OUT/greedy_all.jsonl   # expect 10260 and 3420 (3 judges x 380 claims x 9 and x 3)
# Analysis (needs numpy, pandas, scipy; ~1 minute, CPU):
python3 code/analysis_scale.py --new-runs $OUT/sampled_all.jsonl --new-greedy $OUT/greedy_all.jsonl \
  --pairs llama3_70b:llama3_8b,qwen25_72b:qwen25_7b,qwen25_32b:qwen25_7b --out data/results_scale.json
