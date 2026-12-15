#!/usr/bin/env python3
"""Phase 2 analysis on the RAGTruth items: judges, NLI verifiers and their combination. Exploratory; nothing here is frozen.

Reference condition = sampled arm, prompt P1, seed 17 (as in the main study). An invalid call counts as incorrect.
Positive class = unsupported. Intervals: Wilson for single proportions; 2,000-draw bootstrap that resamples whole source
questions (source_id) with replacement for differences, AUROC and the combined rules. No multiplicity adjustment.

  python3 code/analysis_ragtruth.py --dir data/ragtruth --nli deberta,bart --out data/results_ragtruth.json
"""
import argparse, csv, json, os
import numpy as np

SEED, B = 20261215, 2000
JUDGES = ["llama3_8b", "qwen25_7b", "qwen25_32b", "llama3_70b", "qwen25_72b"]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def auroc(score, y):
    """Higher score -> unsupported expected for -score; here score = support score, positive = unsupported, so use -score."""
    s = -np.asarray(score, float); pos, neg = s[y == 1], s[y == 0]
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1.0
    allv = np.concatenate([pos, neg])                      # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/ragtruth")
    ap.add_argument("--runs", default=None, help="folder with sampled_all.jsonl and greedy_all.jsonl (default <dir>/runs)")
    ap.add_argument("--nli", default="deberta,bart", help="comma list of tags; files <dir>/nli_<tag>.json")
    ap.add_argument("--out", default="data/results_ragtruth.json")
    a = ap.parse_args()
    runs_dir = a.runs or f"{a.dir}/runs"

    L = list(csv.DictReader(open(f"{a.dir}/labels_test.csv")))
    ids = [r["claim_id"] for r in L]; idx = {c: i for i, c in enumerate(ids)}
    y = np.array([r["label"] == "unsupported" for r in L], dtype=int); n = len(y)
    src = np.array([r["source_id"] for r in L]); usrc = np.unique(src); sidx = np.searchsorted(usrc, src)
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, len(usrc), len(usrc)), minlength=len(usrc))[sidx] for _ in range(B)]).astype(float)
    one = np.ones((1, n))

    def sens_spec(flag, w):  # flag = 1 if the system calls the claim unsupported
        flag = np.asarray(flag, int)
        return (w @ (y * flag)) / (w @ y), (w @ ((1 - y) * (1 - flag))) / (w @ (1 - y))

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def summarise(flag, valid=None):
        """flag: system calls unsupported; valid: bool array, False = no usable verdict (counted as incorrect)."""
        valid = np.ones(n, bool) if valid is None else valid
        corr = np.where(y == 1, flag == 1, flag == 0) & valid
        flag_eff = np.where(valid, flag, 1 - y)            # invalid -> wrong class
        s, p = sens_spec(flag_eff, one); bs, bp = sens_spec(flag_eff, W)
        tp, fn = int((y * flag_eff).sum()), int((y * (1 - flag_eff)).sum())
        tn, fp = int(((1 - y) * (1 - flag_eff)).sum()), int(((1 - y) * flag_eff).sum())
        mcc = (tp * tn - fp * fn) / np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))) if min(tp + fp, tn + fn) else 0.0
        return {"sensitivity": {"k": tp, "n": tp + fn, "estimate": float(s[0]), "wilson95": wilson(tp, tp + fn), "boot95": ci(bs)},
                "specificity": {"k": tn, "n": tn + fp, "estimate": float(p[0]), "wilson95": wilson(tn, tn + fp), "boot95": ci(bp)},
                "balanced_accuracy": float((s[0] + p[0]) / 2), "mcc": float(mcc), "invalid_calls": int((~valid).sum())}, flag_eff

    res = {"n_claims": n, "n_unsupported": int(y.sum()), "n_supported": int(n - y.sum()), "n_sources": int(len(usrc)),
           "bootstrap": {"B": B, "seed": SEED, "unit": "source question (source_id)"}, "judges": {}, "nli": {}, "combined": {}}
    man = json.load(open(f"{a.dir}/manifest.json")); res["natural_unsupported_share_test_pool"] = man["test"]["natural_unsupported_share"]

    # ---- judges
    def load(path):
        rows = {}
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line); rows.setdefault(r["judge_id"], []).append(r)
        return rows
    samp, greed = load(f"{runs_dir}/sampled_all.jsonl"), load(f"{runs_dir}/greedy_all.jsonl")
    ref_flag = {}
    for j in JUDGES:
        if j not in samp:
            continue
        cube = np.full((n, 3, 3), -1)  # claim x prompt x seed ; 1 unsupported, 0 supported, -1 invalid
        for r in samp[j]:
            if r["claim_id"] in idx:
                cube[idx[r["claim_id"]], int(r["prompt_id"][1]) - 1, [17, 29, 43].index(r["seed"])] = (
                    -1 if r["parsed_label"] is None else int(r["parsed_label"] == "UNSUPPORTED"))
        ref = cube[:, 0, 0]
        out, fl = summarise((ref == 1).astype(int), ref >= 0)
        ref_flag[j] = fl
        acc_all = (cube == 0).reshape(n, -1).all(1)          # accepted as supported in all nine conditions
        out["persistent_false_acceptance"] = {"k": int((acc_all & (y == 1)).sum()), "n": int(y.sum()),
                                              "wilson95": wilson(int((acc_all & (y == 1)).sum()), int(y.sum()))}
        out["conditions_complete"] = bool((cube >= 0).all(axis=(1, 2)).mean())
        if j in greed:
            g = np.full(n, -1)
            for r in greed[j]:
                if r["claim_id"] in idx and r["prompt_id"] == "P1":
                    g[idx[r["claim_id"]]] = -1 if r["parsed_label"] is None else int(r["parsed_label"] == "UNSUPPORTED")
            out["greedy_P1"] = summarise((g == 1).astype(int), g >= 0)[0]
        res["judges"][j] = out

    # ---- NLI verifiers
    nli_flag = {}
    for tag in [t for t in a.nli.split(",") if t]:
        p = f"{a.dir}/nli_{tag}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p)); sc = np.array([d["scores"]["test"][c] for c in ids])
        o = {"model": d["model"], "revision": d["revision"], "tau_dev": d["tau_dev"], "tau_transfer_medquad": d["tau_transfer_medquad"],
             "auroc": auroc(sc, y)}
        bs = []
        for w in W[:500]:                                   # weighted AUROC via resampled claim indices
            ii = np.repeat(np.arange(n), w.astype(int))
            bs.append(auroc(sc[ii], y[ii]))
        o["auroc_boot95"] = ci(bs)
        for name, tau in (("tau_dev", d["tau_dev"]), ("tau_transfer", d["tau_transfer_medquad"])):
            o[name + "_result"], nli_flag[(tag, name)] = summarise((sc < tau).astype(int))
        res["nli"][tag] = o

    # ---- combined rules and disagreement referral (Qwen 7B with each NLI; also Llama 8B)
    for j in ("qwen25_7b", "llama3_8b"):
        if j not in ref_flag:
            continue
        for (tag, name), nf in nli_flag.items():
            jf = ref_flag[j]; either = np.maximum(jf, nf); dis = (jf != nf).astype(int)
            comb, _ = summarise(either)
            missed_judge = (y * (1 - jf)); share = (dis @ one.T)[0] / n
            def stat(w):
                share_ = (w @ dis) / w.sum()
                m_alone = w @ missed_judge
                m_ideal = w @ (y * (1 - jf) * (1 - dis))       # unsupported claims neither flagged nor referred
                m_rand = m_alone * (1 - share_)                 # random review of the same share, error-free reviewer
                return m_alone, m_ideal, m_rand, share_
            pt = [float(v[0]) if hasattr(v, "__len__") else float(v) for v in stat(one)]
            bt = [stat(w) for w in W]
            bm = np.array([[float(x) for x in b] for b in bt])
            res["combined"][f"{j}_or_{tag}_{name}"] = {
                "either_flags": comb,
                "referral": {"share": pt[3], "share_boot95": ci(bm[:, 3]), "missed_judge_alone": pt[0],
                             "missed_after_error_free_review": pt[1], "missed_ideal_boot95": ci(bm[:, 1]),
                             "missed_random_review_same_share": pt[2],
                             "ideal_minus_random": pt[1] - pt[2], "ideal_minus_random_boot95": ci(bm[:, 1] - bm[:, 2])}}
    json.dump(res, open(a.out, "w"), indent=1)

    # ---- summary
    f = lambda r: f"{r['k']}/{r['n']}={r['estimate']:.3f} [{r['boot95'][0]:.3f},{r['boot95'][1]:.3f}]"
    print(f"RAGTruth test: n={n} ({int(y.sum())} unsupported, {len(usrc)} source questions)")
    for j, o in res["judges"].items():
        print(f"{j:12s} sens {f(o['sensitivity'])}  spec {f(o['specificity'])}  persistent {o['persistent_false_acceptance']['k']}/{o['persistent_false_acceptance']['n']}  invalid {o['invalid_calls']}")
    for t, o in res["nli"].items():
        print(f"NLI {t}: AUROC {o['auroc']:.3f} [{o['auroc_boot95'][0]:.3f},{o['auroc_boot95'][1]:.3f}]  tau_dev sens {f(o['tau_dev_result']['sensitivity'])} spec {f(o['tau_dev_result']['specificity'])}")
    for k, o in res["combined"].items():
        r = o["referral"]
        print(f"{k}: either sens {f(o['either_flags']['sensitivity'])} spec {f(o['either_flags']['specificity'])}; referral {r['share']:.3f}; "
              f"missed alone {r['missed_judge_alone']:.0f} -> review {r['missed_after_error_free_review']:.0f} vs random {r['missed_random_review_same_share']:.1f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
