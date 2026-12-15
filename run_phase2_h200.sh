#!/usr/bin/env bash
# Phase 2 on one H200.  All steps are resumable; rerun to resume.
#   ./run_phase2_h200.sh nli        # second NLI baseline on MedQuAD Set B + both NLI models on RAGTruth   (~10 min)
#   ./run_phase2_h200.sh pilot      # RAGTruth judges, 5 claims, timing and sanity check
#   ./run_phase2_h200.sh judges     # RAGTruth: 5 judges x (9 sampled + 3 greedy conditions) on 578 claims
#   ./run_phase2_h200.sh analyse    # CPU analysis -> data/results_ragtruth.json
#   ./run_phase2_h200.sh            # build + nli + judges + analyse
# Prerequisites: setup_h200.sh (llama.cpp env), get_models.sh + get_models_scale.sh (GGUF files), setup_nli_env.sh (NLI env).
set -euo pipefail
export HOME=${HOME:-/home/$(id -un)}
cd "$(dirname "$0")"; export CUDA_VISIBLE_DEVICES=0
NLI_PY=$HOME/venv_nli/bin/python; LL_ENV=$HOME/venvs/medllm/bin/activate
M=data/models; RT=data/ragtruth; OUT=$RT/runs; mkdir -p $OUT logs data/external
L8=$M/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf;           Q7=$M/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
L70=$M/Meta-Llama-3-70B-Instruct-Q4_K_M.gguf;         Q72=$M/qwen2.5-72b-instruct-q4_k_m-00001-of-00012.gguf
Q32=$M/qwen2.5-32b-instruct-q4_k_m-00001-of-00005.gguf
NLI1=MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli; NLI2=facebook/bart-large-mnli
CTX=8192   # RAGTruth passages are up to ~450 words (three passages); 4096 is enough but 8192 leaves margin

build(){
  [ -d data/external/RAGTruth/dataset ] || git clone --depth 1 https://github.com/ParticleMedia/RAGTruth data/external/RAGTruth
  git -C data/external/RAGTruth rev-parse HEAD > $RT.commit 2>/dev/null || true
  python3 code/build_ragtruth_items.py --ragtruth data/external/RAGTruth/dataset --out $RT
  cp $RT.commit $RT/ragtruth_commit.txt 2>/dev/null || true; rm -f $RT.commit
}
nli(){
  # 1) second NLI verifier on the frozen MedQuAD Set B, identical protocol to the first one
  $NLI_PY code/nli_baseline_second.py --model $NLI2 --device cuda --out data/results_nli_second.json
  # 2) both verifiers on RAGTruth (dev threshold + transfer threshold from MedQuAD dev)
  $NLI_PY code/ragtruth_nli.py --model $NLI1 --tag deberta --transfer-results data/results_nli.json --device cuda
  $NLI_PY code/ragtruth_nli.py --model $NLI2 --tag bart    --transfer-results data/results_nli_second.json --device cuda
}
if [ "${1:-}" = "pilot" ]; then
  [ -f $RT/items_test.csv ] || build
  source $LL_ENV
  python3 code/run_judges.py --judge qwen25_7b --model-path $Q7 --items $RT/items_test.csv --out /tmp/rt_pilot_q --limit 5 --n-ctx $CTX
  echo "check latency_s and parsed_label in /tmp/rt_pilot_q"; exit; fi
if [ "${1:-}" = "nli" ]; then [ -f $RT/items_test.csv ] || build; nli; exit; fi
if [ "${1:-}" = "analyse" ]; then
  python3 code/analysis_ragtruth.py --dir $RT --nli deberta,bart --out data/results_ragtruth.json; exit; fi

[ -f $RT/items_test.csv ] || build
if [ "${1:-}" != "judges" ]; then nli; fi
source $LL_ENV
both(){ python3 code/run_judges.py --judge "$1" --model-path "$2" --items $RT/items_test.csv --out "$OUT/$1_sampled" --n-ctx $CTX > logs/rt_$1_sampled.log 2>&1
        python3 code/run_judges.py --judge "$1" --model-path "$2" --items $RT/items_test.csv --out "$OUT/$1_greedy" --arm greedy --n-ctx $CTX > logs/rt_$1_greedy.log 2>&1; }
if [ "${SEQ:-0}" = "1" ]; then   # one job at a time (use if the GPU has less than ~120 GB free)
  for s in "llama3_8b $L8" "qwen25_7b $Q7" "qwen25_32b $Q32" "llama3_70b $L70" "qwen25_72b $Q72"; do both $s; done
else
  both llama3_8b $L8 & both qwen25_7b $Q7 & both llama3_70b $L70 & both qwen25_72b $Q72 & wait   # 8+7+43+47 GB in 141 GB
  both qwen25_32b $Q32
fi
cat $OUT/*_sampled > $OUT/sampled_all.jsonl; cat $OUT/*_greedy > $OUT/greedy_all.jsonl
wc -l $OUT/sampled_all.jsonl $OUT/greedy_all.jsonl   # expect 26010 and 8670 (5 judges x 578 claims x 9 and x 3)
python3 code/analysis_ragtruth.py --dir $RT --nli deberta,bart --out data/results_ragtruth.json
