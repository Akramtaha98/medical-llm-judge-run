#!/usr/bin/env python3
"""NLI verifiers read at each judge's specificity (post hoc, peer review; stored outputs only).
Sensitivity on the linearly interpolated empirical ROC curve; paired question-level bootstrap."""
import csv, glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B, SEED = 2000, 20261223
JUDGES = ["llama3_8b", "qwen25_7b", "llama3_70b", "qwen25_32b", "qwen25_72b"]
table = lambda p: list(csv.DictReader(open(ROOT / p, newline="", encoding="utf-8")))


def reference(patterns):
    """(judge, claim) -> flagged unsupported, sampled arm, prompt P1, seed 17."""
    out = {}
    for pat in patterns:
        for path in glob.glob(str(ROOT / pat), recursive=True):
            if not Path(path).is_file() or path.endswith("manifest.json"):
                continue
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                if r.get("arm") == "sampled" and r["prompt_id"] == "P1" and r["seed"] == 17:
                    out[(r["judge_id"], r["claim_id"])] = r["parsed_label"] == "UNSUPPORTED"
    return out


def roc(score, y):
    """score: higher = more unsupported. Returns (fpr, tpr) vertices."""
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tpr = np.r_[0, np.cumsum(t)[last] / t.sum()]
    fpr = np.r_[0, np.cumsum(1 - t)[last] / (1 - t).sum()]
    return fpr, tpr


def sens_at(score, y, spec):
    fpr, tpr = roc(score, y)
    x = 1 - spec
    keep = np.r_[fpr[1:] != fpr[:-1], True]  # highest sensitivity at each false-positive rate
    return float(np.interp(x, fpr[keep], tpr[keep]))


def auroc(score, y):
    fpr, tpr = roc(score, y)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def resamples(cluster, stratum):
    rng = np.random.default_rng(SEED)
    g = defaultdict(lambda: defaultdict(list))
    for i, (c, s) in enumerate(zip(cluster, stratum)):
        g[s][c].append(i)
    g = [[np.array(v) for v in d.values()] for _, d in sorted(g.items())]
    return [np.concatenate([d[j] for d in g for j in rng.integers(0, len(d), len(d))]) for _ in range(B)]


def pct(v):
    return [round(float(x), 6) for x in np.percentile(v, [2.5, 97.5])]


def analyse(ids, y, cluster, stratum, verifiers, flags):
    boots = resamples(cluster, stratum)
    out = {"n": len(ids), "n_unsupported": int(y.sum()), "verifiers": {}}
    for name, p_entail in verifiers.items():
        sc = -np.array([p_entail[c] for c in ids], float)
        v = {"auroc": auroc(sc, y), "auroc_ci": pct([auroc(sc[i], y[i]) for i in boots]), "vs_judges": {}}
        for j in JUDGES:
            f = np.array([flags[(j, c)] for c in ids])
            sens, spec = f[y == 1].mean(), (~f[y == 0]).mean()
            nli = sens_at(sc, y, spec)
            diff = [f[i][y[i] == 1].mean() - sens_at(sc[i], y[i], (~f[i][y[i] == 0]).mean()) for i in boots]
            v["vs_judges"][j] = {"judge_sensitivity": float(sens), "judge_specificity": float(spec),
                                 "judge_k": int(f[y == 1].sum()), "nli_sensitivity_at_judge_specificity": nli,
                                 "difference": float(sens - nli), "difference_ci": pct(diff)}
        out["verifiers"][name] = v
    return out


def main():
    gold = {r["claim_id"]: r for r in table("data/labels/gold.csv") if r["set"] == "B"}
    ids = sorted(gold)
    y = np.array([gold[c]["final_label"].lower() == "unsupported" for c in ids], int)
    scores = lambda f: {c: v["score"] for c, v in json.load(open(ROOT / f))["claim_scores"].items()}
    set_b = analyse(ids, y, [gold[c]["question_id"] for c in ids], [gold[c]["source"] for c in ids],
                    {"deberta": scores("data/results_nli.json"), "bart": scores("data/results_nli_second.json")},
                    reference(["data/runs/sampled_all.jsonl", "data/runs_scale/**/*"]))
    lab = {r["claim_id"]: r for r in table("data/ragtruth/labels_test.csv")}
    rid = sorted(lab)
    ry = np.array([lab[c]["label"] == "unsupported" for c in rid], int)
    rag = analyse(rid, ry, [lab[c]["source_id"] for c in rid], ["all"] * len(rid),
                  {n: json.load(open(ROOT / f"data/ragtruth/nli_{n}.json"))["scores"]["test"] for n in ("deberta", "bart")},
                  reference(["data/ragtruth/runs/sampled_all.jsonl"]))
    res = {"bootstrap": B, "seed": SEED, "set_B": set_b, "ragtruth": rag}
    json.dump(res, open(ROOT / "data/results_matched.json", "w"), indent=2)
    for k in ("set_B", "ragtruth"):
        for n, v in res[k]["verifiers"].items():
            print(k, n, "AUROC %.3f" % v["auroc"], v["auroc_ci"])
            for j, d in v["vs_judges"].items():
                print("   %-11s judge %.3f @spec %.3f | NLI %.3f | diff %+.3f %s" % (j, d["judge_sensitivity"], d["judge_specificity"], d["nli_sensitivity_at_judge_specificity"], d["difference"], d["difference_ci"]))


if __name__ == "__main__":
    main()
