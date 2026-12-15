# Phase 2 plan (written 2026-12-15, before any Phase 2 model was run)

Status: exploratory; the frozen MedQuAD protocol, items, labels and prompts are not changed.

## Aim
Check whether the main findings hold on natural (not designed) unsupported claims from another domain, and whether the NLI result depends on one checkpoint.

## External benchmark (RAGTruth, QA task)
- Items: `code/build_ragtruth_items.py`, seed 20261215. Test split, quality "good"; sentences of five or more words; refusal-like sentences dropped; unsupported = overlaps an annotated span with implicit_true False; supported = overlaps no span. Equal numbers of unsupported and supported sentences, matched on response model. Development items come from the train split (disjoint sources) and are used only to set an NLI threshold.
- Judges: the five judges of the main study, same prompts P1-P3, seeds, sampled and greedy arms, parser and settings (context length 8192 instead of 4096 because passages are longer).
- Reference condition: sampled arm, P1, seed 17. Invalid calls count as incorrect.
- Outcomes: sensitivity and specificity with Wilson and source-question bootstrap intervals; persistent false acceptance (accepted in all nine conditions); NLI AUROC and verdicts at two thresholds (RAGTruth-development threshold, and the MedQuAD-development threshold transferred without re-tuning); Qwen2.5 7B or NLI rule; disagreement referral with an error-free reviewer against random review of the same share.
- Not claimed in advance: any direction of effect. Limitations to report: sentences are not atomic claims; labels are span annotations reduced to sentence level; non-medical passages; balanced sampling, natural prevalence is lower (recorded in `data/ragtruth/manifest.json`).

## Second NLI baseline (MedQuAD Set B)
- `code/nli_baseline_second.py` runs `code/nli_baseline.py` unchanged with `facebook/bart-large-mnli`; threshold from the 44 development claims; same bootstrap and exact McNemar comparisons. The first checkpoint is not replaced.

## Multiplicity
No adjustment; all Phase 2 results are labelled exploratory.
