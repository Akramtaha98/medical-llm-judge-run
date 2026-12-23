#!/usr/bin/env bash
# Reviewer-requested runs on one H200 (GPU 0). Resumable.
#   ./run_revision_h200.sh pilot   # 3 claims per judge, sanity check
#   ./run_revision_h200.sh         # full: two small judges
set -euo pipefail
export HOME=${HOME:-/home/$(id -un)}
cd "$(dirname "$0")"; export CUDA_VISIBLE_DEVICES=0
source $HOME/venvs/medllm/bin/activate
M=data/models; OUT=data/runs_revision; mkdir -p $OUT logs
L8=$M/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf
Q7=$M/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
if [ "${1:-}" = "pilot" ]; then
  python code/run_revision.py --judge llama3_8b --model-path $L8 --out /tmp/$USER-rev_l.jsonl --limit 3
  python code/run_revision.py --judge qwen25_7b --model-path $Q7 --out /tmp/$USER-rev_q.jsonl --limit 3
  exit; fi
python code/run_revision.py --judge llama3_8b --model-path $L8 --out $OUT/llama3_8b.jsonl 2>&1 | tee logs/rev_llama.log
python code/run_revision.py --judge qwen25_7b --model-path $Q7 --out $OUT/qwen25_7b.jsonl 2>&1 | tee logs/rev_qwen.log
echo "ALL DONE"; wc -l $OUT/*.jsonl
