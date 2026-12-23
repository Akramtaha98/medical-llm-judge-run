#!/usr/bin/env python3
"""Revision, reviewer point 4: disagreement across the nine conditions treated as a binary error flag (stored verdicts only).
Flag = the claim's valid verdicts are not unanimous. Error = modal verdict differs from the reference (ties count as flagged unsupported).
Outputs data/results_flag.json.  Usage: python3 code/analysis_flag.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parents[1] / "data"

def wilson(k, n, z=1.959964):
    if not n: return None
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [round(float(max(c-h, 0)), 3), round(float(min(c+h, 1)), 3)]

def rate(k, n): return {"k": int(k), "n": int(n), "estimate": round(k/n, 3) if n else None, "wilson95": wilson(k, n)}

def flag_stats(runs, truth):
    """truth: Series claim_id -> bool (unsupported)."""
    g = runs[runs.claim_id.isin(truth.index)]
    assert g.groupby("claim_id").size().reindex(truth.index).eq(9).all()
    v = g[g.parsed_label.isin(["SUPPORTED", "UNSUPPORTED"])]
    nu = v.assign(u=v.parsed_label == "UNSUPPORTED").groupby("claim_id").u.sum().reindex(truth.index).fillna(0)
    nv = v.groupby("claim_id").size().reindex(truth.index).fillna(0)
    flag = (nu > 0) & (nu < nv)
    err = (nu >= nv - nu) != truth
    return {"n": len(truth), "flagged": int(flag.sum()), "modal_errors": int(err.sum()),
            "flag_rate": rate(flag.sum(), len(truth)),
            "precision": rate((flag & err).sum(), flag.sum()),
            "recall": rate((flag & err).sum(), err.sum()),
            "error_rate_unflagged": rate((~flag & err).sum(), (~flag).sum())}

def main():
    out = {}
    gold = pd.read_csv(D / "labels/gold.csv"); gold = gold[gold.set == "B"]
    t = pd.Series((gold.final_label == "unsupported").to_numpy(), index=gold.claim_id)
    runs = pd.read_json(D / "runs/sampled_all.jsonl", lines=True)
    out["set_B"] = {j: flag_stats(runs[runs.judge_id == j], t) for j in ["llama3_8b", "qwen25_7b"]}
    lab = pd.read_csv(D / "ragtruth/labels_test.csv")
    col = "final_label" if "final_label" in lab.columns else "label"
    t = pd.Series((lab[col].astype(str).str.lower() == "unsupported").to_numpy(), index=lab.claim_id)
    assert int(t.sum()) == 289, int(t.sum())
    rt = pd.read_json(D / "ragtruth/runs/sampled_all.jsonl", lines=True)
    out["ragtruth"] = {j: flag_stats(rt[rt.judge_id == j], t) for j in sorted(rt.judge_id.unique())}
    (D / "results_flag.json").write_text(json.dumps(out, indent=1))
    for s, d in out.items():
        for j, r in d.items():
            f = lambda k: f"{r[k]['k']}/{r[k]['n']}={r[k]['estimate']} {r[k]['wilson95']}"
            print(s, j, "flag", f("flag_rate"), "| prec", f("precision"), "| recall", f("recall"), "| unflagged err", f("error_rate_unflagged"))
main()
