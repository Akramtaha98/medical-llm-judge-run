#!/usr/bin/env python3
"""Analysis of the revision runs (post-freeze, exploratory; reviewer points 1 and 2).
Reads data/runs_revision/*.jsonl, frozen gold labels and stored NLI scores; writes data/results_revision.json."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B, SEED = 2000, 20261223
SAMPLED = ("cot_s", "temp07", "temp10")


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def table(p):
    return list(csv.DictReader(open(ROOT / p, newline="", encoding="utf-8")))


def auroc(score, y):
    """y=1 unsupported; higher score = more unsupported; ties count one half."""
    pos, neg = score[y == 1], np.sort(score[y == 0])
    lo, hi = np.searchsorted(neg, pos, "left"), np.searchsorted(neg, pos, "right")
    return float((lo + hi).sum() / (2 * len(pos) * len(neg)))


def best_threshold(score, y):
    """Flag iff score > tau. Max balanced accuracy, midpoint of the first maximal plateau (rule of nli_baseline.py)."""
    s = -score  # same orientation as the NLI rule: unsupported iff s < tau
    u = np.unique(s)
    c = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    ba = np.array([(np.mean(s[y == 1] < t) + np.mean(s[y == 0] >= t)) / 2 for t in c])
    idx = np.flatnonzero(np.isclose(ba, ba.max()))
    end = idx[0]
    for i in idx[1:]:
        if i != end + 1:
            break
        end = i
    return float(-(c[idx[0]] + c[end]) / 2)


def sens_at_spec(score, y, spec):
    """Highest sensitivity over thresholds whose specificity is at least spec."""
    best = 0.0
    for t in np.concatenate([[-np.inf], np.unique(score)]):
        f = score > t
        if np.mean(~f[y == 0]) >= spec - 1e-12:
            best = max(best, float(np.mean(f[y == 1])))
    return best


def boot_indices(qid, source):
    """Question-level resamples within source strata."""
    rng = np.random.default_rng(SEED)
    strata = defaultdict(lambda: defaultdict(list))
    for i, (q, s) in enumerate(zip(qid, source)):
        strata[s][q].append(i)
    groups = [list(map(np.array, v.values())) for _, v in sorted(strata.items())]
    return [np.concatenate([g[j] for g in groups for j in rng.integers(0, len(g), len(g))]) for _ in range(B)]


def ci(stat, boots):
    v = [stat(i) for i in boots]
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def rate(x):
    return float(np.mean(x)) if len(x) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "data/runs_revision"))
    ap.add_argument("--out", default=str(ROOT / "data/results_revision.json"))
    a = ap.parse_args()

    gold = {r["claim_id"]: r for r in table("data/labels/gold.csv") if r["set"] == "B"}
    ids = sorted(gold)
    y = np.array([gold[c]["final_label"].lower() == "unsupported" for c in ids], int)
    boots = boot_indices([gold[c]["question_id"] for c in ids], [gold[c]["source"] for c in ids])
    dev_y = {r["blind_id"]: r["label"].lower() == "unsupported" for r in table("data/labels_dev/completed_R1.csv")}
    dev_y = {r["claim_id"]: int(dev_y[r["blind_id"]]) for r in table("data/labels_dev/claim_key.csv")}
    nli = json.load(open(ROOT / "data/results_nli.json"))
    nli_score = -np.array([nli["claim_scores"][c]["score"] for c in ids], float)  # stored score = P(entail)
    nli_flag = nli_score > -nli["dev"]["threshold"]
    nli_spec, nli_sens = rate(~nli_flag[y == 0]), rate(nli_flag[y == 1])
    original = {(r["judge_id"], r["claim_id"]): r["parsed_label"] for r in rows(ROOT / "data/runs/greedy_all.jsonl")
                if r["prompt_id"] == "P1"}

    assert int(nli_flag[y == 1].sum()) == nli["set_B"]["sensitivity"]["k"], "NLI verdicts do not reproduce"
    out = {"nli": {"auroc": auroc(nli_score, y), "auroc_ci": ci(lambda i: auroc(nli_score[i], y[i]), boots),
                   "sensitivity": nli_sens, "specificity": nli_spec}, "judges": {}}
    for path in sorted(Path(a.runs).glob("*.jsonl")):
        data = rows(path)
        judge = data[0]["judge_id"]
        R = defaultdict(dict)
        for r in data:
            R[(r["split"], r["variant"])][(r["claim_id"], r["seed"])] = r
        variants = sorted({v for s, v in R if s == "B"})
        flag, res = {}, {}
        for v in variants:
            cell = R[("B", v)]
            seeds = sorted({s for _, s in cell})
            missing = [(c, s) for c in ids for s in seeds if (c, s) not in cell]
            if missing:
                raise SystemExit(f"{judge}/{v}: {len(missing)} rows missing; finish the run first")
            lab = np.array([[cell[(c, s)]["parsed_label"] or "INVALID" for s in seeds] for c in ids])
            nu, ns = (lab == "UNSUPPORTED").sum(1), (lab == "SUPPORTED").sum(1)
            ok = nu != ns  # majority of valid verdicts; no majority = invalid, excluded and counted
            f = nu > ns
            flag[v] = (f, ok)
            d = {"invalid_rows": int((lab == "INVALID").sum()), "claims_without_majority": int((~ok).sum()),
                 "claims_with_seed_disagreement": int(((nu > 0) & (ns > 0)).sum())}
            for name, cls, hit in (("sensitivity", 1, f), ("specificity", 0, ~f)):
                m = ok & (y == cls)
                d[name] = rate(hit[m])
                d[name + "_k_n"] = [int(hit[m].sum()), int(m.sum())]
                d[name + "_ci"] = ci(lambda i: rate(hit[i][m[i]]), boots)
            if (ids[0], 17) in cell and cell[(ids[0], 17)]["score_unsup"] is not None:
                sc = np.array([cell[(c, 17)]["score_unsup"] for c in ids], float)
                d["auroc"] = auroc(sc, y)
                d["auroc_ci"] = ci(lambda i: auroc(sc[i], y[i]), boots)
                d["auroc_minus_nli_ci"] = ci(lambda i: auroc(sc[i], y[i]) - auroc(nli_score[i], y[i]), boots)
                d["sens_at_nli_spec"] = sens_at_spec(sc, y, nli_spec)
                d["nli_sens_at_judge_spec"] = sens_at_spec(nli_score, y, d["specificity"])
                d["sign_agrees_with_label"] = rate((sc > 0)[ok] == f[ok])
                dev = R.get(("dev", v), {})
                if dev:
                    ds = np.array([r["score_unsup"] for r in dev.values()], float)
                    dy = np.array([dev_y[c] for c, _ in dev], int)
                    tau = best_threshold(ds, dy)
                    d["dev_threshold"] = {"tau": tau, "n_dev": len(dy), "sensitivity": rate((sc > tau)[y == 1]),
                                          "specificity": rate((sc <= tau)[y == 0])}
            res[v] = d

        base, base_ok = flag["base"]
        miss = base_ok & (y == 1) & ~base
        for v, (f, ok) in flag.items():
            both = ok & base_ok
            res[v]["changed_from_base"] = [int((f != base)[both].sum()), int(both.sum())]
            res[v]["base_misses_still_accepted"] = [int((miss & ok & ~f).sum()), int((miss & ok).sum())]
        unsup = y == 1
        never = np.logical_and.reduce([ok & ~f for f, ok in flag.values()])
        out["judges"][judge] = {
            "variants": res,
            "base_misses": int(miss.sum()),
            "base_misses_accepted_under_every_variant": int((miss & never).sum()),
            "unsupported_accepted_under_every_variant": [int((unsup & never).sum()), int(unsup.sum())],
            "base_matches_original_greedy_P1": [int(sum(("UNSUPPORTED" if base[k] else "SUPPORTED") == original[(judge, c)]
                                                        for k, c in enumerate(ids))), len(ids)],
        }
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
