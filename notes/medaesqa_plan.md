# External medical check on MedAESQA: plan written before any judge run (2026-12-24)

Post hoc, exploratory, added during revision (reviewer comment 3). Outside the frozen protocol. Fixed before any judge sees any MedAESQA item. Changes after this commit must be listed here with their date and reason.

## Data
MedAESQA v1 (Gupta, Demner-Fushman and colleagues), OSF project ydbzq, DOI 10.17605/OSF.IO/YDBZQ, licence CC0 1.0 (checked on OSF, 2026-12-24). File medaesqa_v1.json, SHA-256 a062742c1678b4379121ad030a06bda574afd376f331df41575938dd9849c383. Sentences of machine-generated answers to 40 medical questions, each cited PubMed document assessed by clinicians (majority of at least three); assessment limited to title and abstract.

## Unit and exclusions
Unit: (question, answer sentence with bracketed citations removed, cited PMID). Identical units from different answering systems are merged: 6,729 unique units.
Excluded: 556 units with conflicting labels; units labelled "not relevant" or "invalid citation"; non-numeric PMIDs; sentences under five words.

## Label mapping (positive class: unsupported)
| MedAESQA relation | Our label |
|---|---|
| contradicting (a sentence of the document disagrees with the assertion) | UNSUPPORTED |
| neutral (on topic, neither validates nor invalidates) | UNSUPPORTED |
| supporting (at least one sentence agrees, none contradicts) | SUPPORTED |
| not relevant, invalid citation | excluded |

The "supporting" definition is weaker than ours: it does not require every detail of the sentence to follow from the passage. A judge that flags a "supporting" pair may be right under our rubric. The rate at which supporting pairs are flagged is therefore reported as disagreement with the MedAESQA label, not as a false-positive rate, and no specificity or balanced accuracy is compared with Set B.

## Sample (seed 20261224; code/build_medaesqa_items.py; data/medaesqa/items.csv, SHA-256 60a87bf7def5fd1df6ccb1dce5f2478fb55c813c13371487585570ffd474453d)
594 main items: all 70 eligible contradicting, 224 neutral, 300 supporting. Drawn one per question in turn; a sentence enters a relation class at most once. 140 reserve items (60 neutral, 80 supporting). A main item whose PMID has no abstract is replaced by the next reserve item of the same relation; contradicting items have no reserve and are dropped. Sample size follows the class sizes available and a run of a few hours; no power calculation.

## Passage and judges
Passage = PubMed title and abstract, retrieved by PMID at run time; a hash of each passage is stored. Llama 3 8B and Qwen2.5 7B, same GGUF files, frozen system prompt, parser and item layout. Per item and judge: P1, P2, P3 at temperature 0.3, top-p 0.9, seeds 17, 29, 43 (nine sampled conditions); greedy P1 with label log-probabilities; greedy claim-first order with log-probabilities. No prompt, threshold or setting is tuned on MedAESQA.

## Outcomes
Primary (each judge): sensitivity on unsupported items at the reference condition (sampled P1, seed 17); share of unsupported items approved under all nine conditions.
Secondary: both by relation (contradicting, neutral); prompt and seed disagreement; flag rate on supporting items; AUROC of the token score; sensitivity and flag rate at the threshold carried over unchanged from the MedQuAD development claims; the change under claim-first order.
Invalid outputs are not detections; results are also reported with them counted as errors.
Intervals: bootstrap over the 40 questions (2,000 resamples, seed 20261224). No significance test against Set B; the comparison is descriptive. Results are reported whatever their direction.

## Limitations fixed in advance
Passages are research abstracts, not patient-education pages. Sentences are not atomic claims and often combine several assertions. Each sentence is judged against one cited abstract, although the answer may cite others. Annotator agreement was low for neutral (60% on the majority label) and contradicting (68%) pairs, so reference labels are noisy. Dropping conflicting units removes ambiguous cases. The sample is balanced by design and does not reflect natural prevalence. Only 40 questions.
