#!/usr/bin/env bash
# Scale ablation: download the larger judges (pinned Hugging Face revisions) into data/models and record SHA-256.
# Needs ~42 GB (Llama 3 70B) + ~47 GB (Qwen2.5 72B) + ~20 GB (Qwen2.5 32B) of disk.  Resumable: rerun if interrupted.
set -euo pipefail
export HOME=${HOME:-/home/$(id -un)}
cd "$(dirname "$0")"; source ~/venvs/medllm/bin/activate
uv pip install -q huggingface_hub scipy 2>/dev/null || pip install -q huggingface_hub scipy
M=data/models; mkdir -p $M
hf download bartowski/Meta-Llama-3-70B-Instruct-GGUF --revision 60662f1eb60bb4843d98e2bac32f9d5b407084db \
   --include "Meta-Llama-3-70B-Instruct-Q4_K_M.gguf" --local-dir $M
hf download Qwen/Qwen2.5-72B-Instruct-GGUF --revision 7ca3bc388f97b264c4283bc9bf1055e2abc38441 \
   --include "qwen2.5-72b-instruct-q4_k_m-*.gguf" --local-dir $M
hf download Qwen/Qwen2.5-32B-Instruct-GGUF --revision a15e3cc10f8bbb2c0af6f8f1f34a32e3b060c09d \
   --include "qwen2.5-32b-instruct-q4_k_m-*.gguf" --local-dir $M
( cd $M && sha256sum Meta-Llama-3-70B-Instruct-Q4_K_M.gguf qwen2.5-72b-instruct-q4_k_m-*.gguf qwen2.5-32b-instruct-q4_k_m-*.gguf > MODEL_SHA256_scale.txt )
cat $M/MODEL_SHA256_scale.txt | wc -l   # expect 18 files (1 + 12 + 5)
