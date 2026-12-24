#!/usr/bin/env python3
"""Extra statistics for the revision runs (post-freeze, exploratory): breakdown by edit type, paired intervals for
changes from the base condition, and intervals for the development-set threshold. Writes data/results_revision_extra.json."""
import json
from collections import defaultdict
import numpy as np
from analysis_revision import ROOT, rows, table, auroc, best_threshold, boot_indices, ci, rate

TYPES = ("contradiction", "addition", "strengthening")
gold = {r["claim_id"]: r for r in table("data/labels/gold.csv") if r["set"] == "B"}
ids = sorted(gold)
y = np.array([gold[c]["final_label"].lower() == "unsupported" for c in ids], int)
typ = np.array([gold[c]["edit_type"] for c in ids])
boots = boot_indices([gold[c]["question_id"] for c in ids], [gold[c]["source"] for c in ids])
dev_y = {r["blind_id"]: r["label"].lower() == "unsupported" for r in table("data/labels_dev/completed_R1.csv")}
dev_y = {r["claim_id"]: int(dev_y[r["blind_id"]]) for r in table("data/labels_dev/claim_key.csv")}
nli = json.load(open(ROOT / "data/results_nli.json"))
nli_flag = np.array([nli["claim_scores"][c]["score"] < nli["dev"]["threshold"] for c in ids])
assert int(nli_flag[y == 1].sum()) == nli["set_B"]["sensitivity"]["k"]


def by_type(f, ok):
    return {t: [int(f[(typ == t) & (y == 1) & ok].sum()), int(((typ == t) & (y == 1) & ok).sum())] for t in TYPES}


out = {"n_unsupported_by_type": {t: int(((typ == t) & (y == 1)).sum()) for t in TYPES},
       "nli_by_type": by_type(nli_flag, np.ones(len(ids), bool)), "judges": {}}
for judge in ("llama3_8b", "qwen25_7b"):
    R = defaultdict(dict)
    for r in rows(ROOT / f"data/runs_revision/{judge}.jsonl"):
        R[(r["split"], r["variant"])][(r["claim_id"], r["seed"])] = r
    flags, res = {}, {}
    for v in sorted({v for s, v in R if s == "B"}):
        cell = R[("B", v)]
        seeds = sorted({s for _, s in cell})
        lab = np.array([[cell[(c, s)]["parsed_label"] or "INVALID" for s in seeds] for c in ids])
        nu, ns = (lab == "UNSUPPORTED").sum(1), (lab == "SUPPORTED").sum(1)
        flags[v] = (nu > ns, nu != ns)
        res[v] = {"by_type": by_type(nu > ns, nu != ns)}
        if (ids[0], 17) in cell and cell[(ids[0], 17)]["score_unsup"] is not None:
            sc = np.array([cell[(c, 17)]["score_unsup"] for c in ids], float)
            res[v]["auroc_by_type"] = {t: auroc(sc[(y == 0) | (typ == t)], y[(y == 0) | (typ == t)]) for t in TYPES}
            dev = R[("dev", v)]
            tau = best_threshold(np.array([r["score_unsup"] for r in dev.values()], float),
                                 np.array([dev_y[c] for c, _ in dev], int))
            f = sc > tau
            res[v]["dev_threshold"] = {"by_type": by_type(f, np.ones(len(ids), bool)),
                                       "sensitivity": rate(f[y == 1]), "sensitivity_ci": ci(lambda i: rate(f[i][y[i] == 1]), boots),
                                       "specificity": rate(~f[y == 0]), "specificity_ci": ci(lambda i: rate(~f[i][y[i] == 0]), boots),
                                       "k_unsup": [int(f[y == 1].sum()), int(y.sum())],
                                       "k_sup": [int((~f)[y == 0].sum()), int((y == 0).sum())]}
    bf, bok = flags["base"]
    for v, d in res.items():
        if "dev_threshold" in d:
            dev = R[("dev", v)]
            tau = best_threshold(np.array([r["score_unsup"] for r in dev.values()], float),
                                 np.array([dev_y[c] for c, _ in dev], int))
            f = np.array([R[("B", v)][(c, 17)]["score_unsup"] for c in ids], float) > tau
            d["dev_threshold"]["sens_diff_from_base_label"] = rate(f[y == 1]) - rate(bf[y == 1])
            d["dev_threshold"]["sens_diff_from_base_label_ci"] = ci(lambda i: rate(f[i][y[i] == 1]) - rate(bf[i][y[i] == 1]), boots)
    for v, (f, ok) in flags.items():
        for name, cls, a, b in (("sens", 1, f, bf), ("spec", 0, ~f, ~bf)):
            m = ok & bok & (y == cls)
            res[v][name + "_diff_from_base"] = rate(a[m]) - rate(b[m])
            res[v][name + "_diff_ci"] = ci(lambda i: rate(a[i][m[i]]) - rate(b[i][m[i]]), boots)
    out["judges"][judge] = res
json.dump(out, open(ROOT / "data/results_revision_extra.json", "w"), indent=1)

print("types", out["n_unsupported_by_type"], "nli", out["nli_by_type"])
for j, res in out["judges"].items():
    print("==", j)
    for v, d in res.items():
        print(v, "type", {t: k for t, (k, n) in d["by_type"].items()},
              "dsens %.3f [%.3f,%.3f]" % (d["sens_diff_from_base"], *d["sens_diff_ci"]),
              "dspec %.3f [%.3f,%.3f]" % (d["spec_diff_from_base"], *d["spec_diff_ci"]))
        if "dev_threshold" in d:
            t = d["dev_threshold"]
            print("    dev-thr type", {a: k for a, (k, n) in t["by_type"].items()}, "sens %.3f [%.3f,%.3f] spec %.3f [%.3f,%.3f]" % (
                t["sensitivity"], *t["sensitivity_ci"], t["specificity"], *t["specificity_ci"]), t["k_unsup"], t["k_sup"],
                "auroc_type", {a: round(b, 3) for a, b in d["auroc_by_type"].items()})
