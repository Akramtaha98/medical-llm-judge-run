# Scale ablation (exploratory extension, written before the larger judges were run)

**Status.** Not part of the frozen protocol of 2026-11-26. Added after the primary analysis, after the NLI baseline (`code/nli_baseline.py`, `data/results_nli.json`). Every result from this run is exploratory.

**Question.** Does moving from 7-8B to 32-72B parameters reduce the stable misses (unsupported claims approved under all nine conditions), especially plausible additions, or does the pattern persist?

**What is fixed (identical to the primary study).** Items `data/items.csv` (380 claims), gold labels `data/labels/gold.csv`, prompts P1-P3 (`code/prompts.py`), seeds 17/29/43, temperature 0.3, top-p 0.9, 8 output tokens, newline stop, strict parser, greedy arm (T=0, seed 17). Same inference stack (llama-cpp-python 0.3.38, Q4_K_M GGUF). Only the model changes.

**Judges and pairings.** `llama3_70b` (bartowski/Meta-Llama-3-70B-Instruct-GGUF, Q4_K_M) vs `llama3_8b`; `qwen25_72b` and `qwen25_32b` (Qwen/Qwen2.5-xB-Instruct-GGUF, Q4_K_M) vs `qwen25_7b`. Repository revisions are pinned in `get_models_scale.sh`; file hashes are written to `data/models/MODEL_SHA256_scale.txt`.

**Analyses (fixed now).** `code/analysis_scale.py`, reference condition (sampled arm, P1, seed 17): Set B sensitivity and specificity with Wilson and exact 95% intervals; unsupported claims approved in all nine conditions; prompt and seed disagreement; sensitivity by edit type (exploratory); greedy-arm summary; paired difference from the size-matched small judge and from the NLI baseline (question-level stratified paired bootstrap, B=2000; exact McNemar). Set A is descriptive only (5 unsupported claims).

**How results will be read.** Differences whose intervals include zero will be reported as not distinguishable. No claim about scaling beyond these three models, one quantization level and these prompts. No multiplicity correction; edit-type and NLI comparisons are exploratory. Quantization may reduce the larger models' accuracy relative to full precision.

**What this run cannot show.** It adds no new human labels, so it does not fix the thin Set A (5 unsupported claims). That needs new independent annotation of naturally generated answers.
