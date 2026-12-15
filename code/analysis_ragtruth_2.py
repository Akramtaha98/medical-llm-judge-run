#!/usr/bin/env python3
"""Phase 2, second analysis: paired contrasts between judges on the RAGTruth items (reference condition, source-question bootstrap).

Same bootstrap as analysis_ragtruth.py (2,000 draws, seed 20261215, whole source questions resampled). Exploratory; not adjusted.
  python3 code/analysis_ragtruth_2.py --dir data/ragtruth --out data/results_ragtruth_2.json
"""
import argparse, csv, json
import numpy as np

SEED, B = 20261215, 2000
PAIRS = [("qwen25_7b", "llama3_8b"), ("llama3_70b", "llama3_8b"), ("qwen25_72b", "qwen25_7b"), ("qwen25_32b", "qwen25_7b"), ("llama3_70b", "qwen25_72b")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="data/ragtruth"); ap.add_argument("--out", default="data/results_ragtruth_2.json")
    a = ap.parse_args()
    L = list(csv.DictReader(open(f"{a.dir}/labels_test.csv"))); ids = [r["claim_id"] for r in L]; idx = {c: i for i, c in enumerate(ids)}
    y = np.array([r["label"] == "unsupported" for r in L], int); n = len(y)
    src = np.array([r["source_id"] for r in L]); u = np.unique(src); si = np.searchsorted(u, src)
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[si] for _ in range(B)]).astype(float)
    flag = {}
    for line in open(f"{a.dir}/runs/sampled_all.jsonl"):
        r = json.loads(line)
        if r["prompt_id"] == "P1" and r["seed"] == 17:
            flag.setdefault(r["judge_id"], np.full(n, -1))[idx[r["claim_id"]]] = -1 if r["parsed_label"] is None else int(r["parsed_label"] == "UNSUPPORTED")
    assert all((v >= 0).all() for v in flag.values())

    def m(f, w):
        s = (w @ (y * f)) / (w @ y); p = (w @ ((1 - y) * (1 - f))) / (w @ (1 - y)); return s, p, (s + p) / 2
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    one = np.ones((1, n)); res = {"n_claims": n, "bootstrap": {"B": B, "seed": SEED, "unit": "source_id"}, "contrasts": {}, "difference_in_gains": {}}
    for x, z in PAIRS:
        o = {}
        for name, k in (("sensitivity", 0), ("specificity", 1), ("balanced_accuracy", 2)):
            d0 = m(flag[x], one)[k][0] - m(flag[z], one)[k][0]; d = m(flag[x], W)[k] - m(flag[z], W)[k]
            o[name] = {"difference": float(d0), "ci95": ci(d)}
        un = y == 1; sn = y == 0
        o["pairs_unsupported_only_first_flags"] = int(((flag[x] == 1) & (flag[z] == 0) & un).sum()); o["pairs_unsupported_only_second_flags"] = int(((flag[x] == 0) & (flag[z] == 1) & un).sum())
        o["supported_only_first_wrongly_flags"] = int(((flag[x] == 1) & (flag[z] == 0) & sn).sum()); o["supported_only_second_wrongly_flags"] = int(((flag[x] == 0) & (flag[z] == 1) & sn).sum())
        res["contrasts"][f"{x}_minus_{z}"] = o
    for k, name in ((0, "sensitivity"), (1, "specificity"), (2, "balanced_accuracy")):
        g = lambda w, big, small: m(flag[big], w)[k] - m(flag[small], w)[k]
        d0 = g(one, "llama3_70b", "llama3_8b")[0] - g(one, "qwen25_72b", "qwen25_7b")[0]
        d = g(W, "llama3_70b", "llama3_8b") - g(W, "qwen25_72b", "qwen25_7b")
        res["difference_in_gains"][name] = {"llama_8b_to_70b": float(g(one, "llama3_70b", "llama3_8b")[0]), "qwen_7b_to_72b": float(g(one, "qwen25_72b", "qwen25_7b")[0]),
                                            "difference": float(d0), "ci95": ci(d)}
    json.dump(res, open(a.out, "w"), indent=1)
    for k, o in res["contrasts"].items():
        print(k, {t: f"{v['difference']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]" for t, v in o.items() if isinstance(v, dict)})
    for k, o in res["difference_in_gains"].items(): print("gains", k, f"{o['llama_8b_to_70b']:+.3f} vs {o['qwen_7b_to_72b']:+.3f}; diff {o['difference']:+.3f} [{o['ci95'][0]:+.3f},{o['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
