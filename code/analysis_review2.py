#!/usr/bin/env python3
"""Post-freeze corrections requested at internal review (Protocol Amendment 6). Changes no frozen file.

  python code/analysis_review2.py --gold data/labels/gold.csv --runs data/runs/sampled_all.jsonl --out data/results_review2.json

(a) Reference-condition F1 from counts, F1 = 2TP / (2TP + FP + FN), defined whenever 2TP+FP+FN > 0 (it is 0.000, not
    undefined, when TP = 0 and FP + FN > 0). Point estimates for Sets A and B.
(b) Direct stability comparison: prompt-minus-seed pooled disagreement (difference of the two rates, valid pairs only) within each
    paired question-level bootstrap draw (2,000 draws, strata = source, seed 20261124, same resampling as analysis.py), per judge and set,
    plus the Qwen-minus-Llama difference of that contrast. No new model runs."""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import analysis as A
from analysis_extra import boot

J = ["llama3_8b", "qwen25_7b"]
ap = argparse.ArgumentParser()
ap.add_argument("--gold"); ap.add_argument("--runs"); ap.add_argument("--out"); ap.add_argument("--B", type=int, default=2000)
a = ap.parse_args()
gold = pd.read_csv(a.gold); runs = pd.read_json(a.runs, lines=True)
out = {}
for S in ["A", "B"]:
    cubes = {}
    for j in J:
        claims, cubes[j] = A.build_cubes(gold, runs, S, j)
    y = (claims["final_label"] == "unsupported").astype(int).to_numpy()
    w1 = np.ones(len(claims))
    res = {"f1_reference": {}, "stability": {}}
    for j in J:
        ref = cubes[j][:, 0, 0]
        tp = int(np.sum((y == 1) & (ref == 1))); fn = int(np.sum((y == 1) & (ref != 1))); fp = int(np.sum((y == 0) & (ref == 1)))
        den = 2 * tp + fp + fn
        res["f1_reference"][j] = {"tp": tp, "fp": fp, "fn": fn, "f1": (2 * tp / den) if den else None}
    def fn_(w):
        d = {}
        for j in J:
            p = A.disagreement(cubes[j], w, "prompt")["rate"]; s = A.disagreement(cubes[j], w, "seed")["rate"]
            d[f"{j}_prompt"], d[f"{j}_seed"], d[f"{j}_prompt_minus_seed"] = p, s, p - s
        d["qwen_minus_llama_prompt_minus_seed"] = d["qwen25_7b_prompt_minus_seed"] - d["llama3_8b_prompt_minus_seed"]
        return d
    pt = fn_(w1)
    ci = boot(claims, fn_, a.B)
    res["stability"] = {k: {"point": float(pt[k]), "ci": ci[k][:2], "n_defined": ci[k][2]} for k in pt}
    out[S] = res
json.dump(out, open(a.out, "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
