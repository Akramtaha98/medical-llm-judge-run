#!/usr/bin/env python3
"""Outcomes of notes/medaesqa_plan.md, written before the run. Writes data/results_medaesqa.json."""
import csv, json
from collections import defaultdict
import numpy as np
from analysis_revision import ROOT, rows, auroc, ci, rate

items = {r["item_id"]: r for r in csv.DictReader(open(ROOT / "data/medaesqa/items.csv", newline="", encoding="utf-8"))}
tau = json.load(open(ROOT / "data/results_revision_review2.json"))
CONDS = [(p, s) for p in ("P1", "P2", "P3") for s in (17, 29, 43)]
out = {}
for judge in ("llama3_8b", "qwen25_7b"):
    cell = defaultdict(dict)
    for r in rows(ROOT / f"data/runs_medaesqa/{judge}.jsonl"):
        cell[r["item_id"]][(r["variant"], r["seed"])] = r
    ids = sorted(cell)
    assert all(len(cell[i]) == 11 for i in ids), "run incomplete"
    rel = np.array([items[i]["relation"] for i in ids])
    y = rel != "supporting"
    q = np.array([items[i]["question_id"] for i in ids])
    rng = np.random.default_rng(20261224)
    groups = [np.flatnonzero(q == u) for u in sorted(set(q))]
    boots = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(2000)]
    lab = np.array([[cell[i][c]["parsed_label"] or "INVALID" for c in CONDS] for i in ids])
    flag = lab == "UNSUPPORTED"
    ref = flag[:, 0]
    always = (lab == "SUPPORTED").all(1)

    def prop(f, m):
        return {"value": rate(f[m]), "k": int(f[m].sum()), "n": int(m.sum()), "ci": ci(lambda i: rate(f[i][m[i]]), boots)}

    res = {"n_items": len(ids), "invalid_rows": int((lab == "INVALID").sum())}
    for name, m in (("unsupported", y), ("contradicting", rel == "contradicting"), ("neutral", rel == "neutral")):
        res[name] = {"sensitivity": prop(ref, m), "approved_under_all_nine": prop(always, m),
                     "sensitivity_invalid_counted_as_detection": prop(lab[:, 0] != "SUPPORTED", m)}
    res["supporting"] = {"flagged": prop(ref, ~y), "flagged_invalid_as_error": prop(lab[:, 0] != "SUPPORTED", ~y)}
    for kind, pairs_ in (("prompt", [(a, b) for a in range(9) for b in range(a + 1, 9) if a % 3 == b % 3]),
                         ("seed", [(a, b) for a in range(9) for b in range(a + 1, 9) if a // 3 == b // 3])):
        valid = sum(((lab[:, a] != "INVALID") & (lab[:, b] != "INVALID")).sum() for a, b in pairs_)
        diff = sum(((lab[:, a] != lab[:, b]) & (lab[:, a] != "INVALID") & (lab[:, b] != "INVALID")).sum() for a, b in pairs_)
        res[kind + "_disagreement"] = float(diff / valid)
    for v in ("base", "claim_first"):
        sc = np.array([np.nan if cell[i][(v, 17)]["score_unsup"] is None else cell[i][(v, 17)]["score_unsup"] for i in ids])
        word = np.array([cell[i][(v, 17)]["parsed_label"] == "UNSUPPORTED" for i in ids])
        ok = ~np.isnan(sc)
        thr = sc > tau[judge]["thresholds"][v]
        res[v] = {"sensitivity": prop(word, y), "supporting_flagged": prop(word, ~y),
                  "auroc": auroc(sc[ok], y[ok].astype(int)),
                  "auroc_ci": ci(lambda i: auroc(sc[i][ok[i]], y[i][ok[i]].astype(int)), boots),
                  "transferred_threshold_sensitivity": prop(thr, y & ok), "transferred_threshold_supporting_flagged": prop(thr, ~y & ok)}
    b = np.array([cell[i][("base", 17)]["parsed_label"] == "UNSUPPORTED" for i in ids])
    c = np.array([cell[i][("claim_first", 17)]["parsed_label"] == "UNSUPPORTED" for i in ids])
    res["claim_first_minus_base_sensitivity"] = {"value": rate(c[y]) - rate(b[y]), "ci": ci(lambda i: rate(c[i][y[i]]) - rate(b[i][y[i]]), boots)}
    out[judge] = res
json.dump(out, open(ROOT / "data/results_medaesqa.json", "w"), indent=1)
print(json.dumps(out, indent=1))
