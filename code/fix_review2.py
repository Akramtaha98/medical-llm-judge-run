#!/usr/bin/env python3
"""Apply the post-freeze review corrections (Protocol Amendment 6) to writing/3_source/manuscript.tex and the abstract slot.
Run from writing/3_source after code/analysis_exclusion.py and code/analysis_review2.py. Every replacement is asserted."""
import json, re
R = json.load(open('../../data/results_exclusion.json')); Q = json.load(open('../../data/results_review2.json'))
t = open('manuscript.tex', encoding='utf-8').read()
def rep(old, new, count=1):
    global t
    assert t.count(old) >= 1, 'missing: ' + old[:80]
    t = t.replace(old, new, count)
f = lambda x: f'{x:.3f}'; ci = lambda c: f'{c[0]:.3f}--{c[1]:.3f}'
L, W = R['llama3_8b'], R['qwen25_7b']; rl, rq = L['setA_restored196'], W['setA_restored196']; el, eq = L['excluded17'], W['excluded17']
pp = lambda x: f'{100*x:+.1f}'.replace('-', '$-$')          # percentage points with sign
pc = lambda d: f"{pp(d['point'])} percentage points, 95\\% CI {pp(d['ci'][0])} to {pp(d['ci'][1])}"
SB, SA = Q['B']['stability'], Q['A']['stability']

# 1. Title
rep(r"\title{Do Small Language Models Consistently Identify Unsupported Claims in Answers to Patient Questions? A Paired Evaluation of Detection and Decision Stability}",
    r"\title{Detection and Decision Stability of Two Small Language Models for Unsupported Claims in Patient Education Text: A Controlled Paired Evaluation}")

# 2. Table 3: F1 is defined (0.000) for Set A
assert Q['A']['f1_reference']['llama3_8b']['f1'] == 0 and Q['A']['f1_reference']['qwen25_7b']['f1'] == 0
rep(r"0.989 (0.968--1.000) & 1.000 & 0.000 & -- \\", r"0.989 (0.968--1.000) & 1.000 & 0.000 & 0.000 \\")
rep(r"0.977 (0.952--1.000) & 1.000 & 0.000 & -- \\", r"0.977 (0.952--1.000) & 1.000 & 0.000 & 0.000 \\")
rep(r"Precision is 0 because every flagged Set A claim was a false positive; F1 is undefined (--).",
    r"Precision and F1 are 0.000 in Set A because neither judge flagged any of the five unsupported claims, whereas Llama and Qwen produced 2 and 4 false positives; F1 is computed from counts as $2\mathrm{TP}/(2\mathrm{TP}+\mathrm{FP}+\mathrm{FN})$.")

# 3. Restored-claims counts: 197 claims, 196 assessable, 11 supported + 5 unsupported + 1 unassessable among the 17
a, b = t.index(r"\subsection{Sensitivity analysis: restoring the excluded claims}"), t.index(r"\subsection{Failure patterns}")
aa = {j: R[j]['setA_restored196']['always_approved_unsupported'] for j in R if j in ('llama3_8b', 'qwen25_7b')}
def line(name, r, e):
    return (f"{name} flagged {r['tp']} of {r['n_pos']} unsupported claims (sensitivity {f(r['sens'])}, exact 95\\% interval {ci(r['sens_ci'])}) "
            f"and {r['fp']} of {r['n_neg']} supported claims (specificity {r['n_neg']-r['fp']}/{r['n_neg']}, {100*r['spec']:.1f}\\%); of the 17 restored claims alone, it flagged {e['tp']} of {e['n_pos']} unsupported and {e['fp']} of {e['n_neg']} supported claims")
new = (r"\subsection{Sensitivity analysis: restoring the excluded claims}\label{subsec:exclusion}" "\n\n"
 "Seventeen refusal-type Set A claims had been excluded at the gold stage (Protocol Amendment~4): 11 were labelled supported, 5 unsupported and 1 unassessable. Both judges were run on these claims after the primary analysis was complete, with the same prompts, seeds, parser and settings (306 sampled and 102 greedy calls, none invalid). With the claims restored, Set A has 197 claims, of which 196 are assessable (186 supported and 10 unsupported); the unassessable claim is not scored, as in the primary analysis. Under the reference condition, "
 + line('Llama~3~8B', rl, el) + ". " + line('Qwen2.5~7B', rq, eq) + ". "
 f"Across all nine sampled conditions, {aa['llama3_8b']} of the 10 unsupported claims were approved every time by Llama and {aa['qwen25_7b']} of 10 by Qwen. "
 f"Of the {el['n_neg']} supported restored claims, Llama flagged {el['fp']} and Qwen {eq['fp']} under the reference condition, so the higher Llama sensitivity on the restored set is accompanied by a high false-positive rate on claims that state that the passage does not answer; it should not be read as selective detection of unsupported content. "
 f"Under greedy decoding, the number of the 10 unsupported claims flagged under P1, P2 and P3 was {', '.join(str(L['greedy_restored197_per_prompt'][p]['tp']) for p in ['P1','P2','P3'])} for Llama and {', '.join(str(W['greedy_restored197_per_prompt'][p]['tp']) for p in ['P1','P2','P3'])} for Qwen. "
 "With only 10 positive claims drawn from the same questions, these intervals are wide and ignore clustering, so Set A remains descriptive and the conclusions drawn from Set B are unchanged.\n\n")
t = t[:a] + new + t[b:]
rep("and the Set A estimates were recomputed with the claims restored (197 claims, 10 unsupported).",
    "and the Set A estimates were recomputed with the claims restored (197 claims, of which 196 were assessable, with 10 unsupported; one restored claim was unassessable and was not scored).")
rep("After labelling, 17 refusal-type Set A claims were excluded, leaving 180 scored Set A claims, and no scored claim was unassessable.",
    "After labelling, 17 refusal-type Set A claims were excluded (11 supported, 5 unsupported and 1 unassessable), leaving 180 scored Set A claims, and no scored claim was unassessable.")
rep(f"Restoring the 17 excluded refusal-type claims raised observed Set A sensitivity to 5/10 (Llama) and 2/10 (Qwen), but Llama also flagged 10 of the 12 supported refusal-type claims, so this sensitivity analysis does not change the conclusion.",
    f"Restoring the 17 excluded refusal-type claims raised observed Set A sensitivity to {rl['tp']}/10 (Llama) and {rq['tp']}/10 (Qwen), but Llama also flagged {el['fp']} of the {el['n_neg']} supported refusal-type claims (Qwen {eq['fp']} of {eq['n_neg']}), so this sensitivity analysis does not change the conclusion.")

# 4. Direct prompt-minus-seed comparison
rep(r"Disagreement was low throughout: at most 1.6\% of valid pairs differed, and in every judge--set combination the interval for the prompt rate overlapped that for the seed rate. Prompt rates were numerically larger than seed rates for both judges and sets, but because the intervals overlap and the paired differences between judges also include zero (Qwen minus Llama, Set B: prompt $-$0.018 to +0.009, seed $-$0.006 to +0.009), we do not claim that wording matters more than sampling, or that either judge is more stable.",
    "Disagreement was low throughout: at most 1.6\\% of valid pairs differed. Because overlapping marginal intervals do not test whether two rates differ, we also computed the prompt-minus-seed difference within each paired bootstrap draw. For Llama, prompt disagreement exceeded seed disagreement in both sets (Set B " + pc(SB['llama3_8b_prompt_minus_seed']) + "; Set A " + pc(SA['llama3_8b_prompt_minus_seed']) + "). For Qwen the difference was smaller and its interval included or touched zero (Set B " + pc(SB['qwen25_7b_prompt_minus_seed']) + "; Set A " + pc(SA['qwen25_7b_prompt_minus_seed']) + "). The difference between judges in this contrast also included zero (Qwen minus Llama, Set B " + pc(SB['qwen_minus_llama_prompt_minus_seed']) + "). Wording therefore contributed more disagreement than sampling for Llama, by about one percentage point, but we do not claim that either judge is more stable, and the absolute disagreement was small for both.")
rep(r"Within each set, intervals overlap between judges and between factors.}", r"Within each set, intervals overlap between judges; the direct paired prompt-minus-seed comparison is given in the text.}")
rep(r"Instability was not clearly larger for prompt wording than for seed: prompt rates were numerically higher, but the intervals overlap and we do not claim a difference.",
    "For Llama, prompt wording produced more disagreement than sampling seed (Set B " + pc(SB['llama3_8b_prompt_minus_seed']) + "), whereas for Qwen the paired difference was not distinguishable from zero; in both cases the absolute disagreement was small.")
rep(r"; these intervals overlap, so no difference between prompt and seed effects is claimed.",
    "; for Llama, prompt exceeded seed disagreement (paired difference " + pp(SB['llama3_8b_prompt_minus_seed']['point']) + " percentage points; 95\\% CI " + pp(SB['llama3_8b_prompt_minus_seed']['ci'][0]) + " to " + pp(SB['llama3_8b_prompt_minus_seed']['ci'][1]) + "), but not clearly for Qwen.")
open('manuscript.tex', 'w', encoding='utf-8').write(t)
open('excl_abstract.txt', 'w').write(f"Restoring 17 excluded refusal-type claims gave Set A sensitivity {rl['tp']}/10 (Llama) and {rq['tp']}/10 (Qwen), but Llama flagged {el['fp']}/{el['n_neg']} supported refusals.")
print('ok')
