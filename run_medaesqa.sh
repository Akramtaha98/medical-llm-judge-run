#!/usr/bin/env bash
# MedAESQA external check (notes/medaesqa_plan.md). Resumable.
#   ./run_medaesqa.sh pilot   # fetch abstracts, 3 items per judge
#   ./run_medaesqa.sh         # full run
set -euo pipefail
cd "$(dirname "$0")"
[ -n "${VIRTUAL_ENV:-}" ] || source "$HOME/venvs/medllm/bin/activate"
M=${MODELS:-data/models}; OUT=data/runs_medaesqa; mkdir -p $OUT logs
L8=$M/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf
Q7=$M/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
ls -l "$L8" "$Q7"
python code/run_medaesqa.py --fetch-only
if [ "${1:-}" = "pilot" ]; then
  rm -f /tmp/$USER-mae_[lq].jsonl
  python code/run_medaesqa.py --judge llama3_8b --model-path $L8 --out /tmp/$USER-mae_l.jsonl --limit 3
  python code/run_medaesqa.py --judge qwen25_7b --model-path $Q7 --out /tmp/$USER-mae_q.jsonl --limit 3
  grep -h -o '"variant": "[^"]*", "seed": [0-9]*, "parsed_label": [^,]*' /tmp/$USER-mae_[lq].jsonl | sort | uniq -c
  exit; fi
python code/run_medaesqa.py --judge llama3_8b --model-path $L8 --out $OUT/llama3_8b.jsonl 2>&1 | tee logs/mae_llama.log
python code/run_medaesqa.py --judge qwen25_7b --model-path $Q7 --out $OUT/qwen25_7b.jsonl 2>&1 | tee logs/mae_qwen.log
echo "ALL DONE"; wc -l $OUT/*.jsonl
