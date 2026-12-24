# Post-freeze additions (not part of the frozen protocol)

This file records analyses added after the primary analysis and after the protocol freeze of 2026-11-26. It supplements, and does not replace, `protocol_amendments.md`, which is on the freeze list and was not edited. Every result below is exploratory and uncorrected for multiple testing.

## 1. NLI verifier baseline
- Code: `code/nli_baseline.py`; output: `data/results_nli.json`.
- Model: public cross-encoder MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli, revision `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7`, not fine-tuned.
- Threshold tau = 0.0963 fixed on the 44 labelled development claims only (`data/labels_dev/`); no Set A or Set B claim was used to choose it.
- Compared with the Llama 3 8B and Qwen2.5 7B reference-condition verdicts (paired bootstrap, exact McNemar).
- Reported in the manuscript as the "NLI verifier baseline" (Methods and Results).

## 2. Larger-judge scale ablation
- Plan: `writing/4_notes/scale_ablation_plan.md` (written before the larger runs were analysed).
- Models (Q4_K_M GGUF, pinned revisions in `get_models_scale.sh`): Meta-Llama-3-70B-Instruct, Qwen2.5-72B-Instruct, Qwen2.5-32B-Instruct.
- Settings identical to the primary study: items `data/items.csv`, prompts P1 to P3, seeds 17/29/43, temperature 0.3, greedy arm, parser; only the model changed.
- Run on one H200 with llama-cpp-python 0.3.38 (`run_scale_h200.sh`); outputs in `data/runs_scale/`, analysis `code/analysis_scale.py`, results `data/results_scale.json`.
- Archive integrity: `scale_results_all.tar.gz` SHA-256 `e70f56309be46f3ada57ff6c062b3dcbb2ab4b7b76932560df46cf66c15f9460`; every run file has the expected row count (3,420 sampled and 1,140 greedy rows per judge).
- Operational deviation: while the Qwen2.5-32B sampled arm was still running, a manual second worker wrote to the same greedy file, which left 340 duplicate rows (1,480 rows, 1,140 unique, 0 label conflicts). Duplicates were removed and the original is kept in `data/runs_scale_bak/qwen25_32b_greedy.with_duplicates`.
- Result summary (Set B reference condition): Llama 3 70B 82/102 (8B: 60/102; paired difference +0.216, exact McNemar p = 1.0e-05); Qwen2.5 72B 80/102 (+0.020 over 7B, p = 0.79); Qwen2.5 32B 79/102 (+0.010, p = 1.0); specificity 98/98 for all three; 0/5 on Set A for all three.
- Limits: no new human labels, so Set A (5 unsupported claims) is unchanged; one quantization level; results do not extend beyond these models and prompts.

## 3. Post hoc analyses of stored predictions (2026-12-15)
- Added after an internal pre-submission review; no model was run. Code: `code/analysis_posthoc.py`; output: `data/results_posthoc.json`.
- Set B, reference condition (P1, seed 17; sampled arm), all five judges and the NLI verifier: pair-level accuracy (98 questions with one supported and one unsupported claim; question-level bootstrap within source strata, 2,000 samples), persistent false acceptance (the prespecified always-wrong cell over 9 conditions), balanced accuracy, MCC, Wilson intervals for proportions at the boundary.
- Combined rules: either-flags (Llama 8B or Qwen 7B; Qwen 7B or NLI; Llama 8B or NLI), at least two of three, and review of disagreements (Qwen 7B vs NLI; Qwen 7B vs Llama 8B). The review rows assume every referred claim is decided correctly by a person and are best-case figures; no human review was run.
- Holm adjustment of the exploratory exact McNemar p values within four families (larger vs smaller judge; NLI vs small judges; larger judges vs NLI; NLI vs small judges by edit type). No conclusion changed.
- Result summary: pair accuracy 0.582 (Llama 8B), 0.765 (Qwen 7B), 0.816 (Llama 70B), 0.520 (NLI); Qwen 7B/NLI disagreements 56 of 200 claims, leaving 8 of 102 unsupported claims undetected under ideal review (Qwen 7B alone: 24).
- Also changed: manuscript title; Table 1 (working files) moved to the supplement; amendment table added to the supplement.
- Limits: chosen after all judge outputs were known; exploratory; Set B is about half unsupported, so referral shares do not transfer to natural prevalence.

## 4. Second set of post hoc analyses of stored predictions (2026-12-15)
- Code: `code/analysis_posthoc_2.py`; output: `data/results_posthoc_2.json`. No model was run. Chosen after all judge outputs were known; exploratory; not adjusted for multiplicity.
- Reviewer-accuracy calculation for the Qwen 7B / NLI referral rule (reviewer correct with probability a for both classes, independent errors), random-review baseline (same referral share, error-free reviewer), question-level bootstrap intervals (2,000 draws within source strata) for the Qwen-or-NLI rule, the referral share and the reduction in missed claims.
- Paired contrasts in pair accuracy; difference in sensitivity gains between Llama (8B to 70B) and Qwen (7B to 72B); prevalence sensitivity (Set B conditional rates applied to 1% to 50% unsupported share); latency statistics by arm and seed.
- Latency note: calls ran in the order claim, prompt, seed; the first seed of each prompt took about 1.0 s and the later seeds about 0.07 s, consistent with prompt reuse in the backend; cache hits were not logged.
- Result summary: disagreement review left 8 missed (95% CI 3 to 13) against 24 (16 to 32) for Qwen alone and 17.28 expected under random review of the same 28.0% share; difference in scaling gains 0.196 (0.088 to 0.304).

## 5. External benchmark and second NLI checkpoint (2026-12-15)
- Plan fixed before any judge ran: `notes/phase2_plan.md`. Code: `code/build_ragtruth_items.py`, `code/ragtruth_nli.py`, `code/analysis_ragtruth.py`, `code/analysis_ragtruth_2.py`, `code/nli_baseline_second.py`, `run_phase2_h200.sh`; outputs: `data/results_ragtruth.json`, `data/results_ragtruth_2.json`, `data/results_nli_second.json`, `data/ragtruth/`. No frozen file was changed.
- Data: RAGTruth QA subset (ParticleMedia/RAGTruth, MIT licence), test split, good-quality responses; sentences of at least five words, refusal-like sentences dropped; unsupported = overlaps an annotated span not marked implicit-true; supported = overlaps no span; implicit-true-only sentences dropped. All 289 unsupported test sentences and 289 supported sentences matched on the response model (seed 20261215); 135 source questions. Natural unsupported share in the test pool 5.56% (289 of 5,195).
- Judges: the five judges with prompts P1 to P3, seeds 17, 29, 43, sampled and greedy arms (26,010 sampled and 8,670 greedy rows; 0 invalid). Reference condition sampled, P1, seed 17. NLI: DeBERTa and BART, thresholds tau_dev (100 + 100 RAGTruth development sentences, disjoint sources) and tau_transfer (MedQuAD threshold). Source-question bootstrap (2,000 draws).
- Result summary: balanced accuracy 0.725 to 0.801; Qwen 7B specificity 0.657 (MedQuAD 1.000); persistent false acceptance 39 to 81 of 289 (13.5% to 28.0%); Llama 8B to 70B gain in sensitivity +0.180 versus Qwen 7B to 72B -0.100 (difference +0.280, 95% CI +0.179 to +0.366); disagreement review beat random review for Llama 8B but not consistently for Qwen 7B (3 of 4 intervals include 0).
- Second NLI checkpoint (BART) on Set B: sensitivity 82/102, specificity 67/98 (threshold 0.1020 from the 44 development claims).
- Limits: exploratory, unadjusted; sentences not atomic claims; span-to-sentence reduction; non-medical text; balanced sample versus 5.6% natural prevalence; no human review of disputed claims.

## Open integrity items (not changed)
- `data/models/MODEL_SHA256_scale.txt` lists 8 of the 18 downloaded model files; rerun `sha256sum` on the server over all 18 files to complete it.
- Freeze-hash mismatches in `data/FREEZE.json`, explained (checked 2026-12-15; neither file was edited): `data/corpus/selected.csv` reproduces the frozen hash when its CRLF line endings are read as LF; `writing/4_notes/protocol_amendments.md` reproduces it when Amendment 6 (appended 2026-11-27) is removed, keeping one trailing newline. The other 16 files match byte for byte.

## 6. Agreement across conditions and clustered statistics (post hoc, no new model runs)

Date: 2026-12-15. Scripts: `code/analysis_consistency.py` and `code/analysis_clustered.py`; outputs `data/results_consistency.json` and `data/results_clustered.json`. Both use only stored verdicts.

- Agreement analysis (Set B, sampled arm): per claim the modal verdict of nine conditions, errors by agreement level, AUROC for predicting a modal-verdict error from disagreement, unanimously approved unsupported claims, risk-coverage points, and the share of reference-condition misses that were missed in all nine conditions. 97% to 98% of claims were unanimous, so intermediate agreement levels are sparse.
- Clustered statistics: question-level bootstrap intervals for persistent false acceptance on RAGTruth (replacing Wilson intervals, which treat sentences as independent) and question-level sign-flip tests for the paired Set B comparisons. No conclusion changed.
- Text edits without new data: wording of disagreement rates now states the arm (sampled at most 1.6%; greedy up to 1.9%); the greedy-identical check is stated for prompt P1 only; Table 3 and 8 captions refer to Supplementary Table S4 for McNemar values; two recent audits of LLM judge reliability were added to the related work.

Correction (2026-12-15): in `results_clustered.json`, the specificity rows of the Set B sign-flip comparisons originally counted flagged (incorrect) claims; they now count correct classifications, so a positive net favours the first judge in both classes (only the sign of the specificity net values changed; p values are unchanged). The agreement analysis was repeated on RAGTruth (`code/analysis_consistency_ragtruth.py`, `data/results_consistency_ragtruth.json`; AUROC 0.525 to 0.565; persistent share of reference misses 76% to 96%). The statement that a repeat judgment would correct about one miss in ten was replaced by the counts of misses detected in at least one other condition (4 of 42 and 3 of 24).

## 7. Peer-review revision (2026-12-23, post hoc)

- Disagreement as a binary error flag (`code/analysis_flag.py`, `data/results_flag.json`); stored verdicts only, no model run.
- Judges and NLI verifiers at matched specificity, with verifier AUROC (`code/analysis_matched.py`, `data/results_matched.json`); stored outputs only, linear interpolation on the verifier ROC curve, question-level bootstrap.
- Claims narrowed to the tested variation (title, abstract, limitations).
- Scripts for additional judge formulations with label log-probabilities (`code/run_revision.py`, `code/analysis_revision.py`) were written on 23 December and executed on 24 December (section 8).

## 8. Additional judge formulations (2026-12-24, post hoc, new inference)

- Two small judges on Set B (200 claims) and the 44 development claims: alternative system prompt, checklist prompt, claim-first order, two examples, reasoning before the label (greedy and T=0.3), label only at T=0.7 and 1.0, and label log-probabilities. Scripts `code/run_revision.py`, `code/analysis_revision.py`, `code/analysis_revision_extra.py`; outputs `data/runs_revision/`, `data/results_revision.json`, `data/results_revision_extra.json`.
- Hardware and backend differ from the original runs: AMD Radeon 8060S, Vulkan, llama-cpp-python 0.3.38, same model files. Base-condition verdicts matched the original greedy P1 run for 200/200 (Llama) and 199/200 (Qwen) claims.
- Invalid outputs were kept: Llama 32 of 800 reasoning calls and 30 label calls; Qwen none.

Parser correction for the reasoning variants (24 Dec 2026, before the full revision run). The pilot (3 claims per judge) showed that Qwen2.5 7B can write 'VERDICT: X' at the end of its last reasoning sentence, not on a separate line, so code/run_revision.py parsed it as invalid. parse_verdict now accepts a verdict at the very end of the answer with or without a line break. Prompts, sampling settings and the frozen label parser are unchanged; raw outputs are stored for every call.

## 9. Internal pre-resubmission review (2026-12-24, post hoc, stored outputs only)

- Paired comparison of added-detail detection for the reasoning arms, unreadable answers counted as failures, development-threshold values and an ROC figure (`code/analysis_revision_review2.py`; `data/results_revision_review2.json`). Correction to the first wording of the revision: sampled reasoning did raise Qwen's added-detail detection (17 to 24 of 34), although overall sensitivity did not change detectably.

## 10. External medical check on MedAESQA (2026-12-24, post hoc, new inference)

- Plan and item list (`notes/medaesqa_plan.md`, `data/medaesqa/items.csv`, SHA-256 60a87bf7def5fd1df6ccb1dce5f2478fb55c813c13371487585570ffd474453d) committed before any judge run (commit 544ee15).
- Two small judges, 594 items, 11 conditions each, 13,068 calls on the AMD Radeon 8060S host; no unreadable answers. One supporting main item without a PubMed abstract was replaced from the reserve list, as planned. Outputs `data/runs_medaesqa/`, results `data/results_medaesqa.json`.
- Deviations from the plan: none. The share of reference-condition misses approved under all nine conditions (138 of 149; 81 of 93) was derived from the planned outcomes.
- The claim-first effect seen on Set B reversed on these data; the manuscript reports this.
