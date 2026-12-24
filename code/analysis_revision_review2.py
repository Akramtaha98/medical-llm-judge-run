#!/usr/bin/env python3
"""Second internal review (post hoc, stored outputs only): paired change in added-detail detection with reasoning,
invalid outputs counted as failures, development thresholds, and an ROC figure. Writes data/results_revision_review2.json."""
import json
from collections import defaultdict
import numpy as np
from analysis_revision import ROOT, rows, table, best_threshold, boot_indices, ci, rate

gold = {r["claim_id"]: r for r in table("data/labels/gold.csv") if r["set"] == "B"}
ids = sorted(gold)
y = np.array([gold[c]["final_label"].lower() == "unsupported" for c in ids], int)
add = np.array([gold[c]["edit_type"] == "addition" for c in ids])
boots = boot_indices([gold[c]["question_id"] for c in ids], [gold[c]["source"] for c in ids])
dev_y = {r["blind_id"]: r["label"].lower() == "unsupported" for r in table("data/labels_dev/completed_R1.csv")}
dev_y = {r["claim_id"]: int(dev_y[r["blind_id"]]) for r in table("data/labels_dev/claim_key.csv")}
out, scores = {}, {}
for judge in ("llama3_8b", "qwen25_7b"):
    R = defaultdict(dict)
    for r in rows(ROOT / f"data/runs_revision/{judge}.jsonl"):
        R[(r["split"], r["variant"])][(r["claim_id"], r["seed"])] = r
    res = {"thresholds": {}, "reasoning": {}}
    def votes(v):
        cell = R[("B", v)]
        seeds = sorted({s for _, s in cell})
        lab = np.array([[cell[(c, s)]["parsed_label"] or "INVALID" for s in seeds] for c in ids])
        return (lab == "UNSUPPORTED").sum(1), (lab == "SUPPORTED").sum(1), len(seeds)
    bu, bs, _ = votes("base")
    base = bu > bs
    for v in ("cot_greedy", "cot_s"):
        u, s, n = votes(v)
        flag, ok = u > s, u != s
        m = ok & add & (y == 1)
        # failure analysis: a claim with no majority counts as wrong; a stricter version counts every invalid call as wrong
        wrong = np.where(y == 1, ~(flag & ok), ~(~flag & ok))
        calls_right = np.where(y == 1, u, s) / n
        res["reasoning"][v] = {
            "addition_base_same_claims": [int(base[m].sum()), int(m.sum())], "addition_reasoning": [int(flag[m].sum()), int(m.sum())],
            "addition_diff": rate(flag[m]) - rate(base[m]),
            "addition_diff_ci": ci(lambda i: rate(flag[i][m[i]]) - rate(base[i][m[i]]), boots),
            "addition_gained": int((flag & ~base & m).sum()), "addition_lost": int((~flag & base & m).sum()),
            "addition_invalid_as_miss": [int((flag & ok & add & (y == 1)).sum()), int((add & (y == 1)).sum())],
            "sens_invalid_as_miss": rate((flag & ok)[y == 1]), "sens_invalid_as_miss_ci": ci(lambda i: rate((flag & ok)[i][y[i] == 1]), boots),
            "spec_invalid_as_error": rate((~flag & ok)[y == 0]),
            "sens_every_invalid_call_as_miss": float(calls_right[y == 1].mean()),
            "n_claims_no_majority_unsupported": int((~ok & (y == 1)).sum())}
    for v in ("base", "sys_alt", "rubric", "claim_first", "fewshot"):
        dev = R[("dev", v)]
        res["thresholds"][v] = float(best_threshold(np.array([r["score_unsup"] for r in dev.values()], float),
                                                    np.array([dev_y[c] for c, _ in dev], int)))
    scores[judge] = (np.array([R[("B", "base")][(c, 17)]["score_unsup"] for c in ids], float), res["thresholds"]["base"], base)
    out[judge] = res
json.dump(out, open(ROOT / "data/results_revision_review2.json", "w"), indent=1)
print(json.dumps(out, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def roc(s):
    t = np.r_[np.inf, np.sort(np.unique(s))[::-1], -np.inf]
    return np.array([(s[y == 0] >= x).mean() for x in t]), np.array([(s[y == 1] >= x).mean() for x in t])


def auc(s):
    a, b = s[y == 1][:, None], s[y == 0][None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


fig, ax = plt.subplots(figsize=(5.2, 5.0))
for key, name, col in (("llama3_8b", "Llama 3 8B", "#0072B2"), ("qwen25_7b", "Qwen2.5 7B", "#E69F00")):
    s, tau, base = scores[key]
    ax.plot(*roc(s), color=col, label=f"{name} (AUROC {auc(s):.3f})")
    ax.plot((base & (y == 0)).sum() / (y == 0).sum(), base[y == 1].mean(), "o", color=col, ms=8)
    ax.plot((s[y == 0] > tau).mean(), (s[y == 1] > tau).mean(), "D", color=col, ms=7)
for f, name, col, ls in (("results_nli", "DeBERTa", "#009E73", "--"), ("results_nli_second", "BART", "#CC79A7", ":")):
    n = json.load(open(ROOT / f"data/{f}.json"))
    s = -np.array([n["claim_scores"][c]["score"] for c in ids])
    ax.plot(*roc(s), color=col, ls=ls, label=f"{name} (AUROC {auc(s):.3f})")
    fl = -s < n["dev"]["threshold"]
    ax.plot(fl[y == 0].mean(), fl[y == 1].mean(), "D", color=col, ms=7)
ax.plot([0, 1], [0, 1], color="grey", lw=0.7)
ax.set_xlabel("False positive rate (1 − specificity)")
ax.set_ylabel("Sensitivity")
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
(ROOT / "figs_r1").mkdir(exist_ok=True)
fig.savefig(ROOT / "figs_r1/fig_roc.pdf")
fig.savefig(ROOT / "figs_r1/fig_roc.png", dpi=220)
