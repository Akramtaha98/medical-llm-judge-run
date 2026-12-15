"""Second set of post hoc, exploratory analyses on existing predictions (no new inference).

Adds to analysis_posthoc.py: reviewer-accuracy sensitivity of the referral rule, a random-review baseline,
question-level bootstrap intervals for combined rules, paired pair-accuracy contrasts, a difference-in-differences
test of the scaling effect, a prevalence sensitivity analysis and latency statistics.
Set B, reference condition (sampled arm, P1, seed 17). Usage: python3 code/analysis_posthoc_2.py -> data/results_posthoc_2.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_posthoc as ap
D, B, SEED = ap.D, ap.B, ap.RNG_SEED


def flags_and_gold():
    gold = pd.read_csv(D / "labels/gold.csv"); gold = gold[gold.set == "B"].reset_index(drop=True)
    ids, y = gold.claim_id, (gold.final_label == "unsupported").to_numpy()
    runs = ap.load_runs(); runs = runs[runs.claim_id.isin(ids)]
    nli = json.load(open(D / "results_nli.json")); tau = nli["meta"]["threshold"]
    f = {}
    for j, g in runs.groupby("judge_id"):
        ref = g[(g.prompt_id == "P1") & (g.seed == 17)].set_index("claim_id")
        f[j] = (ref.parsed_label.reindex(ids) == "UNSUPPORTED").to_numpy()
    f["nli"] = np.array([nli["claim_scores"][c]["score"] < tau for c in ids])
    return gold, y, f


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5]); return [round(float(lo), 3), round(float(hi), 3)]


def main():
    gold, y, f = flags_and_gold()
    L, Q, N = f["llama3_8b"], f["qwen25_7b"], f["nli"]
    n_u, n_s = int(y.sum()), int((~y).sum())

    # question-level resampling within source strata (claims of a question stay together)
    qid = gold.question_id.to_numpy(); src = gold.source.to_numpy()
    qs = pd.unique(qid); qclaims = {q: np.flatnonzero(qid == q) for q in qs}
    qsrc = {q: src[qclaims[q][0]] for q in qs}
    strata = [np.array([q for q in qs if qsrc[q] == s]) for s in sorted(set(qsrc.values()))]
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(B):
        chosen = np.concatenate([rng.choice(s, len(s)) for s in strata])
        draws.append(np.concatenate([qclaims[q] for q in chosen]))

    def sens(fl, i): return fl[i][y[i]].mean()
    def spec(fl, i): return (~fl[i][~y[i]]).mean()

    # ---- 1. referral rule: reviewer-accuracy sensitivity (reviewer sens = spec = a), disagreement Qwen7B vs NLI
    dis = Q != N
    u_ref, s_ref = int((y & dis).sum()), int((~y & dis).sum())
    auto_missed = int((y & ~Q & ~N).sum()); auto_fa = int((~y & Q & N).sum())
    sim = []
    for a in (0.7, 0.8, 0.9, 0.95, 1.0):
        miss = auto_missed + (1 - a) * u_ref; fa = auto_fa + (1 - a) * s_ref
        sim.append({"reviewer_accuracy": a, "expected_missed": round(miss, 2),
                    "expected_sensitivity": round(1 - miss / n_u, 3),
                    "expected_false_alarms": round(fa, 2), "expected_specificity": round(1 - fa / n_s, 3)})
    refer_share = float(dis.mean()); qwen_missed = int((y & ~Q).sum())
    random_expected = qwen_missed * (1 - refer_share)   # random review of the same share, ideal reviewer
    # random review: Qwen errors are removed with probability = review share
    rng2 = np.random.default_rng(SEED + 1)
    rand_missed_sim = [(int((y & ~Q).sum()) - rng2.binomial(qwen_missed, refer_share)) for _ in range(10000)]
    ideal_missed = auto_missed
    boot = {k: [] for k in ("hyb_sens", "hyb_spec", "refer", "missed_ideal", "missed_qwen", "reduction", "vs_random")}
    for i in draws:
        yu = y[i]; qi, ni = Q[i], N[i]; di = qi != ni
        boot["hyb_sens"].append((qi | ni)[yu].mean()); boot["hyb_spec"].append((~(qi | ni))[~yu].mean())
        boot["refer"].append(di.mean())
        mi = (yu & ~qi & ~ni).sum(); mq = (yu & ~qi).sum()
        boot["missed_ideal"].append(mi); boot["missed_qwen"].append(mq)
        boot["reduction"].append(mq - mi); boot["vs_random"].append(mi - mq * (1 - di.mean()))
    allidx = np.arange(len(y))
    hybrid_ci = {
        "qwen7b_alone": {"sensitivity": round(float(sens(Q, allidx)), 3), "sens_ci": ci([sens(Q, i) for i in draws]),
                         "specificity": round(float(spec(Q, allidx)), 3), "spec_ci": ci([spec(Q, i) for i in draws]),
                         "missed": qwen_missed, "missed_ci": ci(boot["missed_qwen"])},
        "qwen7b_or_nli": {"sensitivity": round(float(sens(Q | N, allidx)), 3), "sens_ci": ci(boot["hyb_sens"]),
                          "specificity": round(float(spec(Q | N, allidx)), 3), "spec_ci": ci(boot["hyb_spec"]),
                          "paired_sens_gain_vs_qwen": round(float(sens(Q | N, allidx) - sens(Q, allidx)), 3),
                          "paired_sens_gain_ci": ci([sens(Q | N, i) - sens(Q, i) for i in draws])},
        "referral_qwen_vs_nli": {"referred": int(dis.sum()), "share": round(refer_share, 3), "share_ci": ci(boot["refer"]),
                                 "referred_unsupported": u_ref, "referred_supported": s_ref,
                                 "auto_accepted_unsupported": auto_missed, "auto_rejected_supported": auto_fa},
        "ideal_review": {"missed": ideal_missed, "missed_ci": ci(boot["missed_ideal"]),
                         "reduction_vs_qwen": qwen_missed - ideal_missed, "reduction_ci": ci(boot["reduction"]),
                         "sensitivity": round(1 - ideal_missed / n_u, 3)},
        "random_review_same_share": {"expected_missed": round(random_expected, 2),
                                     "simulated_missed_median": float(np.median(rand_missed_sim)),
                                     "simulated_95pct_interval": [float(np.percentile(rand_missed_sim, 2.5)), float(np.percentile(rand_missed_sim, 97.5))],
                                     "disagreement_minus_random_expected": round(ideal_missed - random_expected, 2),
                                     "disagreement_minus_random_ci": ci(boot["vs_random"])},
        "referral_qwen_vs_llama8b": {"referred": int((Q != L).sum()), "share": round(float((Q != L).mean()), 3),
                                     "share_ci": ci([(Q[i] != L[i]).mean() for i in draws]),
                                     "auto_accepted_unsupported": int((y & ~Q & ~L).sum())}}

    # ---- 2. paired pair-accuracy contrasts (question-level bootstrap)
    pair_ok = {}
    for k, fl in f.items():
        ok = {}
        for q in qs:
            c = qclaims[q]
            if sorted(gold.final_label.iloc[c]) == ["supported", "unsupported"]:
                s_i = c[y[c] == False][0]; u_i = c[y[c]][0]; ok[q] = (not fl[s_i]) and fl[u_i]
        pair_ok[k] = ok
    pq = np.array(sorted(pair_ok["llama3_8b"]))
    contrasts = {}
    for a, b in [("qwen25_7b", "llama3_8b"), ("llama3_70b", "llama3_8b"), ("qwen25_72b", "qwen25_7b"),
                 ("qwen25_32b", "qwen25_7b"), ("nli", "qwen25_7b"), ("llama3_70b", "qwen25_72b")]:
        va = np.array([pair_ok[a][q] for q in pq], float); vb = np.array([pair_ok[b][q] for q in pq], float)
        pos = {q: n for n, q in enumerate(pq)}
        bs = []
        rng3 = np.random.default_rng(SEED + 2)
        for _ in range(B):
            ch = np.concatenate([rng3.choice(s, len(s)) for s in strata]); ch = np.array([pos[q] for q in ch if q in pos])
            bs.append(va[ch].mean() - vb[ch].mean())
        contrasts[f"{a}_minus_{b}"] = {"difference": round(float((va - vb).mean()), 3), "ci95": ci(bs),
                                      "a_only_correct": int(((va == 1) & (vb == 0)).sum()), "b_only_correct": int(((va == 0) & (vb == 1)).sum())}

    # ---- 3. scaling effect: difference in sensitivity (and specificity) gains across families
    def gain(big, small, fn, i): return fn(f[big], i) - fn(f[small], i)
    scal = {}
    for name, fn in (("sensitivity", sens), ("specificity", spec)):
        pt = gain("llama3_70b", "llama3_8b", fn, allidx) - gain("qwen25_72b", "qwen25_7b", fn, allidx)
        scal[name] = {"llama_70b_minus_8b": round(float(gain("llama3_70b", "llama3_8b", fn, allidx)), 3),
                      "llama_ci": ci([gain("llama3_70b", "llama3_8b", fn, i) for i in draws]),
                      "qwen_72b_minus_7b": round(float(gain("qwen25_72b", "qwen25_7b", fn, allidx)), 3),
                      "qwen_ci": ci([gain("qwen25_72b", "qwen25_7b", fn, i) for i in draws]),
                      "difference_in_gains": round(float(pt), 3),
                      "difference_ci": ci([gain("llama3_70b", "llama3_8b", fn, i) - gain("qwen25_72b", "qwen25_7b", fn, i) for i in draws])}

    # ---- 4. prevalence sensitivity (rates estimated on Set B; Set B is about half unsupported)
    rates = {"qwen7b_alone": (sens(Q, allidx), spec(Q, allidx)),
             "qwen7b_or_nli": (sens(Q | N, allidx), spec(Q | N, allidx))}
    d_u, d_s = u_ref / n_u, s_ref / n_s
    prev = []
    for p in (0.01, 0.05, 0.10, 0.25, 0.50):
        row = {"prevalence": p}
        for k, (se, sp) in rates.items():
            tp, fp = p * se, (1 - p) * (1 - sp)
            row[k] = {"missed_per_1000": round(1000 * p * (1 - se), 1), "false_alarms_per_1000": round(1000 * (1 - p) * (1 - sp), 1),
                      "ppv": round(tp / (tp + fp), 3) if tp + fp else None}
        row["referral"] = {"referred_per_1000": round(1000 * (p * d_u + (1 - p) * d_s), 1),
                           "missed_per_1000_ideal_review": round(1000 * p * auto_missed / n_u, 1),
                           "missed_per_1000_qwen_alone": round(1000 * p * (1 - rates["qwen7b_alone"][0]), 1)}
        prev.append(row)

    # ---- 5. latency
    rows = [json.loads(l) for fn in ("runs/sampled_all.jsonl", "runs/greedy_all.jsonl") for l in open(D / fn)]
    d = pd.DataFrame(rows)
    def st(s): return {"n": int(len(s)), "median": round(float(s.median()), 3), "q1": round(float(s.quantile(.25)), 3),
                       "q3": round(float(s.quantile(.75)), 3), "p95": round(float(s.quantile(.95)), 3),
                       "mean": round(float(s.mean()), 3), "max": round(float(s.max()), 2)}
    lat = {"sampled_all": st(d[d.arm == "sampled"].latency_s), "greedy_all": st(d[d.arm == "greedy"].latency_s)}
    for sd, g in d[d.arm == "sampled"].groupby("seed"): lat[f"sampled_seed_{sd}"] = st(g.latency_s)
    out = {"note": "post hoc, exploratory; Set B reference condition; no new inference", "referral_reviewer_accuracy": sim,
           "combined_rules_ci": hybrid_ci, "pair_contrasts": contrasts, "scaling_difference_in_gains": scal,
           "prevalence_sensitivity": prev, "latency_s": lat}
    (D / "results_posthoc_2.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
