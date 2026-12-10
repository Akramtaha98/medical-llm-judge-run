#!/usr/bin/env python3
"""Passage-to-claim NLI verifier baseline, evaluated on the frozen Set B (Set A descriptive).

Method
  * Public NLI cross-encoder (primary MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli,
    fallback cross-encoder/nli-deberta-v3-base), revision pinned and recorded.
  * Premise = a window of up to 3 consecutive passage sentences (stride 1, token-budgeted to the
    model's 512-token limit); hypothesis = claim. Support score = max over windows of P(entailment).
  * Verdict SUPPORTED if score >= tau else UNSUPPORTED (positive class = unsupported, as in analysis.py).
  * tau is fixed on DEVELOPMENT data only (data/labels_dev: 44 labelled dev claims, reviewers R1 = R2),
    maximising balanced accuracy; ties broken by the midpoint of the first maximal plateau.
    Set A / Set B are scored only after tau is fixed and are never used to choose anything.
  * Paired comparison with the two judges' reference-condition verdicts (sampled arm, prompt P1, seed 17),
    reproducing analysis.py's numbers first (60/102 and 78/102), question-level stratified paired
    bootstrap (same scheme as analysis.bootstrap) and exact McNemar.

Usage: ~/venv_nli/bin/python code/nli_baseline.py [--out data/results_nli.json] [--B 2000]
Nothing is written except --out.
"""
import argparse, hashlib, json, os, re, sys, time
import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))

MODELS = ["MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "cross-encoder/nli-deberta-v3-base"]
MAX_LEN, WIN, STRIDE, BATCH = 512, 3, 1, 8
BOOT_SEED = 20261124  # same as analysis.bootstrap


# ----------------------------------------------------------------------------- text
def split_sentences(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[])|\s+-\s+(?=[A-Za-z0-9(])", text)
    return [p.strip() for p in parts if p and p.strip()]


def make_windows(sents, tok, claim_len):
    """Windows of <= WIN consecutive sentences, stride STRIDE, within the token budget (>=1 sentence)."""
    budget = MAX_LEN - claim_len - 4
    lens = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in sents]
    wins, seen = [], set()
    for i in range(0, max(len(sents) - WIN, 0) + 1, STRIDE):
        j, tot = i, 0
        while j < len(sents) and j - i < WIN and (j == i or tot + lens[j] <= budget):
            tot += lens[j]; j += 1
        key = (i, j)
        if key not in seen:
            seen.add(key); wins.append(" ".join(sents[i:j]))
    # make sure the tail is covered when budget shrank windows
    last = max(len(sents) - 1, 0)
    if not any(w.endswith(sents[last]) for w in wins):
        wins.append(sents[last])
    return wins


class NLI:
    def __init__(self, device):
        import torch
        from huggingface_hub import model_info
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device = torch, device
        err = []
        for name in MODELS:
            try:
                rev = model_info(name).sha
                self.tok = AutoTokenizer.from_pretrained(name, revision=rev)
                self.model = AutoModelForSequenceClassification.from_pretrained(name, revision=rev).to(device).eval()
                self.name, self.revision = name, rev
                break
            except Exception as e:  # noqa
                err.append(f"{name}: {type(e).__name__}: {e}")
        else:
            raise RuntimeError("no NLI model could be loaded: " + " | ".join(err))
        self.fallback_errors = err
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.ent = [k for k, v in id2label.items() if v.startswith("entail")]
        assert len(self.ent) == 1, id2label
        self.ent = self.ent[0]; self.id2label = id2label

    def entail(self, premises, hypothesis):
        torch = self.torch; out = []
        for b in range(0, len(premises), BATCH):
            enc = self.tok(premises[b:b + BATCH], [hypothesis] * len(premises[b:b + BATCH]), truncation="only_first",
                           max_length=MAX_LEN, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                p = torch.softmax(self.model(**enc).logits.float(), -1)[:, self.ent]
            out += p.cpu().tolist()
        return out

    def score(self, passage, claim):
        clen = len(self.tok(claim, add_special_tokens=False)["input_ids"])
        wins = make_windows(split_sentences(passage), self.tok, clen)
        s = self.entail(wins, claim)
        return max(s), len(wins)


# ----------------------------------------------------------------------------- stats
def wilson(k, n, z=1.959963984540054):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def exact_ci(k, n, a=0.05):
    if n == 0: return (None, None)
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return (float(lo), float(hi))


def rate(k, n):
    return {"k": int(k), "n": int(n), "estimate": (k / n if n else None), "wilson95": wilson(k, n), "exact95": exact_ci(k, n)}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar on discordant counts b (NLI only correct) and c (judge only correct)."""
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, stats.binomtest(min(b, c), n, 0.5).pvalue))


def choose_threshold(scores, y):
    """y=1 unsupported. Verdict unsupported iff score < tau. Max balanced accuracy; midpoint of first max plateau."""
    u = np.unique(scores)
    cands = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    ba = []
    for t in cands:
        pred = scores < t
        ba.append((np.mean(pred[y == 1]) + np.mean(~pred[y == 0])) / 2)
    ba = np.array(ba); best = ba.max(); idx = np.where(np.isclose(ba, best))[0]
    run = [idx[0]]
    for i in idx[1:]:
        if i == run[-1] + 1: run.append(i)
        else: break
    tau = float((cands[run[0]] + cands[run[-1]]) / 2) if len(run) > 1 else float(cands[run[0]])
    # plateau bounds in score space, for transparency
    return tau, float(best), {"plateau_ba": float(best), "n_candidates": int(len(cands)),
                              "plateau_candidate_range": [float(cands[run[0]]), float(cands[run[-1]])]}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "results_nli.json"))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    device = a.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    D = os.path.join(ROOT, "data")

    # ---- data
    items = pd.read_csv(f"{D}/items.csv"); gold = pd.read_csv(f"{D}/labels/gold.csv")
    dev1 = pd.read_csv(f"{D}/labels_dev/completed_R1.csv"); dev2 = pd.read_csv(f"{D}/labels_dev/completed_R2.csv")
    key = pd.read_csv(f"{D}/labels_dev/claim_key.csv")
    assert set(dev1.blind_id) == set(key.blind_id) == set(dev2.blind_id) and dev1.blind_id.is_unique
    m = dev1.merge(dev2[["blind_id", "label"]], on="blind_id", suffixes=("", "_R2"))
    assert (m.label == m.label_R2).all(), "dev R1/R2 disagree; stop"
    # dev must be disjoint from the frozen items (by claim text, passage and claim_id)
    assert not m.claim.isin(items.claim).any() and not m.passage.isin(items.passage).any()
    assert not key.claim_id.isin(items.claim_id).any() and not key.claim_id.isin(gold.claim_id).any()
    dev = m.assign(y=(m.label == "unsupported").astype(int)).reset_index(drop=True)
    assert set(dev.label) <= {"supported", "unsupported"}

    nli = NLI(device)
    print(f"model {nli.name} @ {nli.revision} on {device}; id2label={nli.id2label}", flush=True)

    # ---- 1. threshold on dev only
    t0 = time.time()
    dsc = [nli.score(r.passage, r.claim) for r in dev.itertuples()]
    dev["score"] = [s for s, _ in dsc]
    tau, ba, plateau = choose_threshold(dev.score.to_numpy(), dev.y.to_numpy())
    pred_dev = dev.score.to_numpy() < tau
    dev_res = {"n_claims": int(len(dev)), "n_unsupported": int(dev.y.sum()), "n_supported": int((1 - dev.y).sum()),
               "source": "data/labels_dev/completed_R1.csv (R1==R2, kappa 1.0), joined via blind_id; pilot/items.csv is unlabelled and was not used",
               "criterion": "balanced accuracy; midpoint of first maximal plateau of candidate thresholds (midpoints between sorted dev scores)",
               "threshold": tau, "dev_balanced_accuracy": ba, **plateau,
               "dev_sensitivity": float(pred_dev[dev.y == 1].mean()), "dev_specificity": float((~pred_dev)[dev.y == 0].mean()),
               "dev_scores": [{"blind_id": r.blind_id, "label": r.label, "score": float(r.score)} for r in dev.itertuples()]}
    print(f"dev: n={len(dev)} (unsupported {int(dev.y.sum())}); tau={tau:.6f}; dev BA={ba:.3f} ({time.time()-t0:.0f}s)", flush=True)

    # ---- 2. score frozen items with the fixed threshold
    sc = {}
    for r in items.itertuples():
        sc[r.claim_id] = nli.score(r.passage, r.claim)
    g = gold.copy()
    g["score"] = g.claim_id.map(lambda c: sc[c][0]); g["n_windows"] = g.claim_id.map(lambda c: sc[c][1])
    g["nli_unsup"] = (g.score < tau).astype(int)
    g["y"] = (g.final_label == "unsupported").astype(int)
    assert g.final_label.isin(["supported", "unsupported"]).all()

    def sens_spec(df):
        pos, neg = df[df.y == 1], df[df.y == 0]
        return {"sensitivity": rate(pos.nli_unsup.sum(), len(pos)),
                "specificity": rate((1 - neg.nli_unsup).sum(), len(neg))}

    B = g[g.set == "B"].reset_index(drop=True); A = g[g.set == "A"].reset_index(drop=True)
    assert (B.y.sum(), len(B)) == (102, 200), (B.y.sum(), len(B))
    assert (A.y.sum(), len(A)) == (5, 180), (A.y.sum(), len(A))
    res_B = sens_spec(B)
    et = B[B.y == 1].edit_type.fillna("missing")
    res_B["sensitivity_by_edit_type"] = {k: rate(B.loc[et[et == k].index, "nli_unsup"].sum(), int((et == k).sum()))
                                         for k in sorted(et.unique())}
    res_A = sens_spec(A)
    res_A["confusion"] = {"tp": int(((A.y == 1) & (A.nli_unsup == 1)).sum()), "fn": int(((A.y == 1) & (A.nli_unsup == 0)).sum()),
                          "fp": int(((A.y == 0) & (A.nli_unsup == 1)).sum()), "tn": int(((A.y == 0) & (A.nli_unsup == 0)).sum())}
    res_A["note"] = "descriptive only: 5 unsupported claims"

    # ---- 3. judges: reproduce analysis.py, then paired comparison
    import analysis as AN
    runs = pd.read_json(f"{D}/runs/sampled_all.jsonl", lines=True)
    rng = np.random.default_rng(BOOT_SEED)
    questions = B.drop_duplicates("question_id")[["question_id", "source"]]
    qid = B.question_id.to_numpy(); y = B.y.to_numpy(); nli_u = B.nli_unsup.to_numpy()
    nli_correct = np.where(y == 1, nli_u == 1, nli_u == 0)
    wts = []
    for _ in range(a.B):
        qw = {}
        for _, grp in questions.groupby("source"):
            ids = grp.question_id.to_numpy(); pick = rng.choice(ids, size=len(ids), replace=True)
            for q, c in zip(*np.unique(pick, return_counts=True)): qw[q] = c
        wts.append(np.array([qw.get(q, 0) for q in qid], dtype=float))
    W = np.array(wts)  # B x n

    def sens_spec_w(correct, w):
        pos, neg = y == 1, y == 0
        return (np.sum(w * pos * correct, axis=-1) / np.sum(w * pos, axis=-1),
                np.sum(w * neg * correct, axis=-1) / np.sum(w * neg, axis=-1))

    nl_s, nl_p = sens_spec_w(nli_correct, W)
    res_B["question_clustered_bootstrap95"] = {"sensitivity": [float(np.percentile(nl_s, 2.5)), float(np.percentile(nl_s, 97.5))],
                                               "specificity": [float(np.percentile(nl_p, 2.5)), float(np.percentile(nl_p, 97.5))],
                                               "B": a.B, "seed": BOOT_SEED}
    paired = {}
    for j, (exp_tp) in (("llama3_8b", 60), ("qwen25_7b", 78)):
        cl, L = AN.build_cubes(gold, runs, "B", j)
        assert list(cl.claim_id) == list(B.claim_id), "claim order mismatch between analysis.build_cubes and gold order"
        ref = L[:, 0, 0]
        tp = int(((ref == 1) & (y == 1)).sum()); assert tp == exp_tp, f"{j}: reproduced TP {tp} != {exp_tp}; stop"
        jc = np.where(y == 1, ref == 1, ref == 0)  # invalid (-1) counts as incorrect, as in analysis.detection
        js, jp = sens_spec_w(jc, W)
        def cmp(mask):
            b = int((nli_correct & ~jc & mask).sum()); c = int((~nli_correct & jc & mask).sum())
            return b, c
        out = {"reference_condition": "sampled arm, prompt P1, seed 17",
               "reproduced": {"sensitivity": f"{tp}/102", "tp": tp, "specificity": f"{int(((ref==0)&(y==0)).sum())}/98",
                              "invalid_reference_calls": int((ref < 0).sum()), "matches_results_json": True},
               "judge": {"sensitivity": rate(tp, 102), "specificity": rate(int(((ref == 0) & (y == 0)).sum()), 98)}}
        for nm, pos, ds, dp_ in (("sensitivity", True, nl_s - js, None), ("specificity", False, nl_p - jp, None)):
            mask = (y == 1) if pos else (y == 0)
            b, c = cmp(mask); n = int(mask.sum())
            pt = (nli_correct[mask].mean() - jc[mask].mean())
            d = ds
            out[f"nli_minus_judge_{nm}"] = {"difference": float(pt), "bootstrap95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                            "n_boot": a.B, "discordant_nli_only_correct": b, "discordant_judge_only_correct": c,
                                            "concordant_both_correct": int((nli_correct & jc & mask).sum()),
                                            "concordant_both_wrong": int((~nli_correct & ~jc & mask).sum()),
                                            "mcnemar_exact_p": mcnemar_exact(b, c), "n": n}
        # exploratory per-edit-type paired comparison (unsupported claims only; uncorrected for multiplicity)
        et_all = B.edit_type.fillna("missing").to_numpy(); out["exploratory_by_edit_type"] = {}
        for k in ("contradiction", "addition", "strengthening"):
            mk = (y == 1) & (et_all == k); b, c = cmp(mk)
            out["exploratory_by_edit_type"][k] = {"n": int(mk.sum()), "judge_flagged": int(jc[mk].sum()), "nli_flagged": int(nli_correct[mk].sum()),
                                                  "discordant_nli_only": b, "discordant_judge_only": c, "mcnemar_exact_p": mcnemar_exact(b, c)}
        paired[j] = out

    # sanity vs the stored results.json
    rj = json.load(open(f"{D}/results.json"))["B"]["point"]
    for j in paired:
        assert abs(rj[j]["detection"]["sensitivity"] - paired[j]["judge"]["sensitivity"]["estimate"]) < 1e-12

    result = {
        "meta": {"model": nli.name, "revision": nli.revision, "label_map": nli.id2label, "fallback_errors": nli.fallback_errors,
                 "device": device, "torch": torch.__version__, "max_length": MAX_LEN, "window_sentences": WIN, "stride": STRIDE,
                 "score": "max over windows of P(entailment)", "verdict_rule": "SUPPORTED iff score >= threshold, else UNSUPPORTED",
                 "positive_class": "unsupported", "threshold": tau, "bootstrap": "question-level, stratified by source (as analysis.bootstrap)",
                 "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()},
        "dev": dev_res,
        "set_B": {"n": 200, "n_unsupported": 102, "n_supported": 98, **res_B},
        "set_A": {"n_scored": 180, "n_unsupported": 5, "n_supported": 175, **res_A},
        "paired_vs_judges_set_B": paired,
        "claim_scores": {c: {"score": float(s), "n_windows": int(n)} for c, (s, n) in sc.items()},
    }
    with open(a.out, "w") as f: json.dump(result, f, indent=1)

    # ---- summary
    def f(r): return f"{r['k']}/{r['n']} = {r['estimate']:.3f} (Wilson {r['wilson95'][0]:.3f}-{r['wilson95'][1]:.3f}; exact {r['exact95'][0]:.3f}-{r['exact95'][1]:.3f})"
    print(f"\n== NLI baseline: {nli.name} @ {nli.revision[:10]}; tau={tau:.4f} (dev n={len(dev)}, {int(dev.y.sum())} unsupported)")
    print("Set B sensitivity :", f(res_B["sensitivity"])); print("Set B specificity :", f(res_B["specificity"]))
    for k, v in res_B["sensitivity_by_edit_type"].items(): print(f"  sens[{k}]:", f(v))
    print("Set A (descr.) sens:", f(res_A["sensitivity"]), "| spec:", f(res_A["specificity"]))
    for j, o in paired.items():
        print(f"\nvs {j}: judge sens {o['judge']['sensitivity']['k']}/102, spec {o['judge']['specificity']['k']}/98")
        for nm in ("sensitivity", "specificity"):
            d = o[f"nli_minus_judge_{nm}"]
            print(f"  NLI-judge {nm}: {d['difference']:+.3f} [{d['bootstrap95'][0]:+.3f}, {d['bootstrap95'][1]:+.3f}]  "
                  f"discordant {d['discordant_nli_only_correct']}/{d['discordant_judge_only_correct']}  McNemar exact p={d['mcnemar_exact_p']:.4g}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
