"""Post hoc, exploratory clustered sensitivity analyses (no new inference).

(1) RAGTruth: question-level (source_id) bootstrap intervals for persistent false acceptance, plus agreement-vs-correctness summaries.
(2) Set B: question-level sign-flip permutation tests for the paired sensitivity/specificity comparisons also tested with exact McNemar
    (discordant claims are grouped by source question; the statistic is the sum over questions of (b_q - c_q); 100,000 random sign flips).
Outputs data/results_clustered.json. Usage: python3 code/analysis_clustered.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_posthoc as ap
D, B, SEED = ap.D, ap.B, ap.RNG_SEED
rng = np.random.default_rng(SEED)
def pct(a): return [round(float(x), 3) for x in np.nanpercentile(a, [2.5, 97.5])]
out = {"seed": SEED, "bootstrap_B": B}
# ---- (1) RAGTruth
R = D / "ragtruth"
lab = pd.read_csv(R / "labels_test.csv"); ids = lab.claim_id.tolist(); y = (lab.label == "unsupported").to_numpy()
src = lab.source_id.to_numpy(); us = np.unique(src); idx = {s: np.flatnonzero(src == s) for s in us}
draws = [np.concatenate([idx[s] for s in rng.choice(us, len(us))]) for _ in range(B)]
runs = pd.DataFrame([json.loads(l) for l in open(R / "runs/sampled_all.jsonl", encoding="utf-8")])
out["ragtruth"] = {}
for j, g in runs.groupby("judge_id"):
    v = g[g.parsed_label.isin(["SUPPORTED", "UNSUPPORTED"])]
    nu = v.assign(u=v.parsed_label == "UNSUPPORTED").groupby("claim_id").u.sum().reindex(ids).fillna(0).to_numpy()
    nv = v.groupby("claim_id").size().reindex(ids).fillna(0).to_numpy()
    unan_app = nu == 0; pfa = unan_app & y
    unan_all = (nu == 0) | (nu == nv)
    ref = g[(g.prompt_id == "P1") & (g.seed == 17)].set_index("claim_id").parsed_label.reindex(ids).eq("UNSUPPORTED").to_numpy()
    miss = y & ~ref
    p = [pfa[d].sum() / y[d].sum() for d in draws]
    ps = [(pfa[d].sum() / miss[d].sum()) if miss[d].sum() else np.nan for d in draws]
    modal = nu * 2 >= nv; err = modal != y; Cc = np.maximum(nu, nv - nu) / nv
    out["ragtruth"][j] = {"persistent_false_acceptance": {"k": int(pfa.sum()), "n": int(y.sum()), "estimate": round(float(pfa.sum() / y.sum()), 3), "boot95_question_level": pct(p)},
        "persistent_share_of_reference_misses": {"k": int((miss & unan_app).sum()), "n": int(miss.sum()), "estimate": round(float((miss & unan_app).sum() / miss.sum()), 3), "boot95": pct(ps)},
        "claims_unanimous_in_all_nine": round(float(unan_all.mean()), 3),
        "modal_error_rate": round(float(err.mean()), 3)}
# ---- (2) Set B paired comparisons
gold = pd.read_csv(D / "labels/gold.csv"); gold = gold[gold.set == "B"].reset_index(drop=True)
gid = gold.claim_id.tolist(); yb = (gold.final_label == "unsupported").to_numpy(); q = gold.question_id.to_numpy()
rr = ap.load_runs(); rr = rr[rr.claim_id.isin(gid)]
fl = {}
for j, g in rr.groupby("judge_id"):
    r = g[(g.prompt_id == "P1") & (g.seed == 17)].set_index("claim_id").parsed_label.reindex(gid)
    fl[j] = (r == "UNSUPPORTED").to_numpy()
nli = json.load(open(D / "results_nli.json")); tau = nli["meta"]["threshold"]
fl["nli"] = np.array([nli["claim_scores"][c]["score"] < tau for c in gid])
def signflip(a, b, mask):
    """a,b = correct-classification indicators (flag for unsupported claims, approval for supported claims); mask selects claims. Statistic: sum over questions of (#a-correct-only - #b-correct-only); positive favours the first judge."""
    d = (a & ~b).astype(int) - (b & ~a).astype(int); d = d[mask]; qq = q[mask]
    qs, inv = np.unique(qq, return_inverse=True); dq = np.bincount(inv, weights=d, minlength=len(qs))
    obs = dq.sum(); nz = dq[dq != 0]
    if len(nz) == 0: return int(obs), 1.0, int((d != 0).sum()), 0
    s = rng.choice([-1, 1], size=(100000, len(nz))) @ nz
    p = (np.sum(np.abs(s) >= abs(obs) - 1e-9) + 1) / (len(s) + 1)
    return int(obs), float(p), int((d != 0).sum()), int(len(nz))
comps = [("llama3_70b", "llama3_8b"), ("qwen25_7b", "llama3_8b"), ("nli", "llama3_8b"), ("nli", "qwen25_7b"), ("qwen25_72b", "qwen25_7b"), ("qwen25_32b", "qwen25_7b")]
out["setB_clustered_signflip"] = []
for a, b in comps:
    for cls, m in (("sensitivity (unsupported claims)", yb), ("specificity (supported claims)", ~yb)):
        fa, fb = (fl[a], fl[b]) if cls.startswith("sens") else (~fl[a], ~fl[b])
        obs, p, nd, nq = signflip(fa, fb, m)
        out["setB_clustered_signflip"].append({"first": a, "second": b, "class": cls, "net_first_correct_only_minus_second_correct_only": obs, "discordant_claims": nd, "questions_with_discordance": nq, "p_clustered": round(p, 5)})
json.dump(out, open(D / "results_clustered.json", "w"), indent=1)
for k, v in out["ragtruth"].items(): print(k, v["persistent_false_acceptance"], v["persistent_share_of_reference_misses"])
for r in out["setB_clustered_signflip"]: print(r)
