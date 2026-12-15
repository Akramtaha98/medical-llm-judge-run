"""Post hoc, exploratory: does agreement across the nine sampled conditions predict correctness? (no new inference)

Set B (102 unsupported, 98 supported), sampled arm, prompts P1-P3 x seeds 17/29/43. For each claim and judge, C = max(n_unsup, n_sup)/n_valid
over the nine conditions; the modal verdict is the majority label (ties are counted as unsupported = flagged, and reported).
Outputs data/results_consistency.json. Usage: python3 code/analysis_consistency.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_posthoc as ap
D, B, SEED = ap.D, ap.B, ap.RNG_SEED
JUDGES = ["llama3_8b", "qwen25_7b"]

def auroc(score, pos):
    s1, s0 = score[pos], score[~pos]
    if len(s1) == 0 or len(s0) == 0: return float("nan")
    allv = np.concatenate([s1, s0]); ranks = pd.Series(allv).rank().to_numpy()
    return float((ranks[:len(s1)].sum() - len(s1) * (len(s1) + 1) / 2) / (len(s1) * len(s0)))

def main():
    gold = pd.read_csv(D / "labels/gold.csv"); gold = gold[gold.set == "B"].reset_index(drop=True)
    ids = gold.claim_id.tolist(); y = (gold.final_label == "unsupported").to_numpy()
    runs = ap.load_runs(); runs = runs[runs.claim_id.isin(ids) & (runs.arm == "sampled")]
    qid = gold.question_id.to_numpy(); src = gold.source.to_numpy()
    qs = pd.unique(qid); qcl = {q: np.flatnonzero(qid == q) for q in qs}
    strata = [np.array([q for q in qs if src[qcl[q][0]] == s]) for s in sorted(set(src))]
    rng = np.random.default_rng(SEED); draws = []
    for _ in range(B):
        ch = np.concatenate([rng.choice(s, len(s)) for s in strata]); draws.append(np.concatenate([qcl[q] for q in ch]))
    out = {"n_claims": len(ids), "n_unsupported": int(y.sum()), "bootstrap": {"B": B, "seed": SEED, "unit": "source question within source strata"}, "judges": {}}
    for j in JUDGES:
        g = runs[runs.judge_id == j]
        assert g.groupby("claim_id").size().reindex(ids).eq(9).all(), "need 9 conditions per claim"
        valid = g[g.parsed_label.isin(["SUPPORTED", "UNSUPPORTED"])]
        nu = (valid.assign(u=valid.parsed_label == "UNSUPPORTED").groupby("claim_id").u.sum().reindex(ids).fillna(0).to_numpy())
        nv = valid.groupby("claim_id").size().reindex(ids).fillna(0).to_numpy()
        ns = nv - nu
        C = np.maximum(nu, ns) / nv
        modal_flag = nu >= ns                       # tie -> flagged
        err = modal_flag != y                       # error of modal verdict
        ref = g[(g.prompt_id == "P1") & (g.seed == 17)].set_index("claim_id").parsed_label.reindex(ids)
        ref_err = ((ref == "UNSUPPORTED").to_numpy()) != y
        levels = sorted(set(np.round(C * 9).astype(int)))
        def table(idx):
            rows = []
            for k in range(5, 10):
                m = np.round(C[idx] * 9).astype(int) == k
                n = int(m.sum()); yy, ee = y[idx][m], err[idx][m]
                fa = int((yy & ~modal_flag[idx][m]).sum()); nun = int(yy.sum())
                rows.append({"agree_of_9": k, "n_claims": n, "n_unsupported": nun, "modal_errors": int(ee.sum()),
                             "accuracy": round(float(1 - ee.mean()), 3) if n else None,
                             "modal_false_acceptances": fa,
                             "false_acceptance_rate": round(fa / nun, 3) if nun else None})
            return rows
        full = np.arange(len(ids))
        unan_app = (nu == 0)
        k_unan_app, k_unan_app_uns = int(unan_app.sum()), int((unan_app & y).sum())
        # bootstrap: AUROC(C-based error score), unanimous-approval error rate, share of reference-condition misses persistent
        au, un, pers = [], [], []
        for d in draws:
            yy, cc, ee, ua = y[d], C[d], err[d], unan_app[d]
            au.append(auroc(1 - cc, ee))
            un.append((ua & yy).sum() / ua.sum() if ua.sum() else np.nan)
            miss_ref = yy & ref_err[d]; pers.append((miss_ref & ua).sum() / miss_ref.sum() if miss_ref.sum() else np.nan)
        ci = lambda a: [round(float(x), 3) for x in np.nanpercentile(a, [2.5, 97.5])]
        # risk-coverage on thresholds of agreement
        rc = []
        for thr in range(9, 4, -1):
            keep = np.round(C * 9).astype(int) >= thr
            rc.append({"min_agree_of_9": thr, "coverage": round(float(keep.mean()), 3), "error_rate_modal": round(float(err[keep].mean()), 3)})
        miss = y & ref_err
        out["judges"][j] = {
            "levels_present": [int(l) for l in levels],
            "by_agreement": table(full),
            "overall_modal_error_rate": round(float(err.mean()), 3),
            "auroc_error_from_disagreement": {"estimate": round(auroc(1 - C, err), 3), "boot95": ci(au)},
            "unanimously_approved": {"n_claims": k_unan_app, "n_unsupported": k_unan_app_uns,
                                      "unsupported_share": round(k_unan_app_uns / k_unan_app, 3), "boot95": ci(un)},
            "unsupported_missed_at_reference": int(miss.sum()),
            "of_those_missed_in_all_nine": int((miss & unan_app).sum()),
            "persistent_share_of_reference_misses": {"estimate": round(float((miss & unan_app).sum() / miss.sum()), 3), "boot95": ci(pers)},
            "risk_coverage": rc,
            "ties_in_modal_verdict": int((nu == ns).sum()),
            "invalid_calls": int((9 - nv).sum())}
    json.dump(out, open(D / "results_consistency.json", "w"), indent=1); print(json.dumps(out, indent=1)[:6000])

if __name__ == "__main__": main()
