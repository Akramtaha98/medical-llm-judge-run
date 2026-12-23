"""Post hoc, exploratory: agreement across the nine sampled conditions versus correctness on the RAGTruth sample (no new inference).

For each judge: modal verdict of nine conditions, agreement levels, AUROC for predicting a modal-verdict error from disagreement,
unsupported share among sentences approved in all nine conditions, risk-coverage by minimum agreement, and the share of reference-condition
misses missed in all nine. Source-question bootstrap (2,000 draws, seed 17). Outputs data/results_consistency_ragtruth.json.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_posthoc as ap
D, B, SEED = ap.D, ap.B, ap.RNG_SEED
R = D / "ragtruth"
def auroc(score, pos):
    s1, s0 = score[pos], score[~pos]
    if len(s1) == 0 or len(s0) == 0: return float("nan")
    ranks = pd.Series(np.concatenate([s1, s0])).rank().to_numpy()
    return float((ranks[:len(s1)].sum() - len(s1) * (len(s1) + 1) / 2) / (len(s1) * len(s0)))
def pct(a): return [round(float(x), 3) for x in np.nanpercentile(a, [2.5, 97.5])]
lab = pd.read_csv(R / "labels_test.csv"); ids = lab.claim_id.tolist(); y = (lab.label == "unsupported").to_numpy()
src = lab.source_id.to_numpy(); us = np.unique(src); cl = {s: np.flatnonzero(src == s) for s in us}
rng = np.random.default_rng(SEED)
draws = [np.concatenate([cl[s] for s in rng.choice(us, len(us))]) for _ in range(B)]
runs = pd.DataFrame([json.loads(l) for l in open(R / "runs/sampled_all.jsonl", encoding="utf-8")])
out = {"n_sentences": len(ids), "n_unsupported": int(y.sum()), "n_source_questions": int(len(us)), "bootstrap": {"B": B, "seed": SEED, "unit": "source question"}, "judges": {}}
for j, g in runs.groupby("judge_id"):
    assert g.groupby("claim_id").size().reindex(ids).eq(9).all()
    v = g[g.parsed_label.isin(["SUPPORTED", "UNSUPPORTED"])]
    nu = v.assign(u=v.parsed_label == "UNSUPPORTED").groupby("claim_id").u.sum().reindex(ids).fillna(0).to_numpy()
    nv = v.groupby("claim_id").size().reindex(ids).fillna(0).to_numpy()
    C = np.maximum(nu, nv - nu) / nv; modal = nu * 2 >= nv; err = modal != y
    ref = g[(g.prompt_id == "P1") & (g.seed == 17)].set_index("claim_id").parsed_label.reindex(ids).eq("UNSUPPORTED").to_numpy()
    miss = y & ~ref; unan_app = nu == 0
    lv = np.round(C * 9).astype(int)
    rows = [{"agree_of_9": k, "n_sentences": int((lv == k).sum()), "modal_errors": int(err[lv == k].sum())} for k in range(5, 10)]
    rc = []
    for k in range(9, 4, -1):
        m = lv >= k; rc.append({"min_agree": k, "coverage": round(float(m.mean()), 3), "error_rate": round(float(err[m].mean()), 3)})
    au = [auroc(1 - C[d], err[d]) for d in draws]
    ua = [(unan_app[d] & y[d]).sum() / unan_app[d].sum() if unan_app[d].sum() else np.nan for d in draws]
    pers = [((miss[d] & unan_app[d]).sum() / miss[d].sum()) if miss[d].sum() else np.nan for d in draws]
    out["judges"][j] = {"by_agreement": rows, "n_unanimous_all_nine": int((lv == 9).sum()),
        "auroc_error_from_disagreement": {"estimate": round(auroc(1 - C, err), 3), "boot95": pct(au)},
        "unanimously_approved": {"n": int(unan_app.sum()), "n_unsupported": int((unan_app & y).sum()), "share": round(float((unan_app & y).sum() / unan_app.sum()), 3), "boot95": pct(ua)},
        "unsupported_missed_at_reference": int(miss.sum()), "missed_in_all_nine": int((miss & unan_app).sum()),
        "persistent_share_of_reference_misses": {"estimate": round(float((miss & unan_app).sum() / miss.sum()), 3), "boot95": pct(pers)},
        "risk_coverage": rc, "modal_error_rate": round(float(err.mean()), 3)}
json.dump(out, open(D / "results_consistency_ragtruth.json", "w"), indent=1)
for j, x in out["judges"].items():
    print(j, x["n_unanimous_all_nine"], x["auroc_error_from_disagreement"], x["unanimously_approved"], x["missed_in_all_nine"], x["unsupported_missed_at_reference"], x["persistent_share_of_reference_misses"], x["risk_coverage"][0], x["risk_coverage"][-1])
