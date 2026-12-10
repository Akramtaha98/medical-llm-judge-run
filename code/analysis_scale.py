#!/usr/bin/env python3
"""Scale ablation analysis (exploratory; added after the primary analysis, see notes/scale_ablation_plan.md).

Larger judges ran on the same frozen items, prompts, seeds and parser. For every new judge this reports
reference-condition (P1, seed 17, sampled arm) sensitivity/specificity on Set B and Set A, the number of unsupported
claims approved under all nine conditions, prompt/seed disagreement, sensitivity by edit type, a paired comparison with
its size-matched small judge (paired question-level stratified bootstrap + exact McNemar), and with the NLI baseline.

Usage (needs numpy, pandas, scipy; run on the Mac or any machine, not on the H200 job):
  python code/analysis_scale.py --new-runs data/runs_scale/sampled_all.jsonl [--new-greedy data/runs_scale/greedy_all.jsonl] \
      --pairs llama3_70b:llama3_8b,qwen25_72b:qwen25_7b,qwen25_32b:qwen25_7b --out data/results_scale.json
Nothing but --out is written.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import analysis as AN                                  # noqa: E402
from nli_baseline import rate, mcnemar_exact           # noqa: E402  (no torch needed at import)

BOOT_SEED = 20261124


def weights(B_df, n_boot):
    rng = np.random.default_rng(BOOT_SEED)
    q = B_df.drop_duplicates("question_id")[["question_id", "source"]]; qid = B_df.question_id.to_numpy(); W = []
    for _ in range(n_boot):
        qw = {}
        for _, g in q.groupby("source"):
            ids = g.question_id.to_numpy(); pick = rng.choice(ids, size=len(ids), replace=True)
            for k, c in zip(*np.unique(pick, return_counts=True)): qw[k] = c
        W.append([qw.get(x, 0) for x in qid])
    return np.array(W, dtype=float)


def correct_vec(ref, y):  # invalid (-1) counts as incorrect, as in analysis.detection
    return np.where(y == 1, ref == 1, ref == 0)


def ss(correct, y, w):
    pos, neg = y == 1, y == 0
    return np.sum(w * pos * correct, -1) / np.sum(w * pos, -1), np.sum(w * neg * correct, -1) / np.sum(w * neg, -1)


def paired(ca, cb, y, W, mask_names):
    out = {}
    sa, pa = ss(ca, y, W); sb, pb = ss(cb, y, W)
    for nm, d, m in (("sensitivity", sa - sb, y == 1), ("specificity", pa - pb, y == 0)):
        b = int((ca & ~cb & m).sum()); c = int((~ca & cb & m).sum())
        out[nm] = {"difference": float(ca[m].mean() - cb[m].mean()), "bootstrap95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                   "discordant_first_only_correct": b, "discordant_second_only_correct": c, "mcnemar_exact_p": mcnemar_exact(b, c), "n": int(m.sum())}
    return out


def judge_block(gold, runs, greedy, j, set_name):
    cl, L = AN.build_cubes(gold, runs, set_name, j)
    y = (cl.final_label == "unsupported").astype(int).to_numpy(); ref = L[:, 0, 0]; pos, neg = y == 1, y == 0
    blk = {"n_unsupported": int(pos.sum()), "n_supported": int(neg.sum()),
           "sensitivity": rate(int(((ref == 1) & pos).sum()), int(pos.sum())), "specificity": rate(int(((ref == 0) & neg).sum()), int(neg.sum())),
           "coverage": float(np.mean(ref >= 0)),
           "unsupported_approved_in_all_nine": int(((L == 0).all(axis=(1, 2)) & pos).sum()),
           "prompt_disagreement": AN.disagreement(L, np.ones(len(cl)), "prompt")["rate"], "seed_disagreement": AN.disagreement(L, np.ones(len(cl)), "seed")["rate"]}
    if set_name == "B":
        et = cl.edit_type.fillna("missing").to_numpy(); blk["by_edit_type"] = {k: rate(int(((ref == 1) & pos & (et == k)).sum()), int((pos & (et == k)).sum())) for k in ("contradiction", "addition", "strengthening")}
    if greedy is not None:
        blk["greedy"] = AN.greedy_summary(gold, greedy, set_name, j)
    return cl, L, blk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=os.path.join(ROOT, "data/labels/gold.csv"))
    ap.add_argument("--base-runs", default=os.path.join(ROOT, "data/runs/sampled_all.jsonl"))
    ap.add_argument("--new-runs", required=True); ap.add_argument("--new-greedy")
    ap.add_argument("--nli", default=os.path.join(ROOT, "data/results_nli.json"))
    ap.add_argument("--pairs", required=True, help="new_judge:small_judge,...")
    ap.add_argument("--out", default=os.path.join(ROOT, "data/results_scale.json")); ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    gold = pd.read_csv(a.gold); base = pd.read_json(a.base_runs, lines=True); new = pd.read_json(a.new_runs, lines=True)
    allruns = pd.concat([base, new], ignore_index=True).drop_duplicates(["claim_id", "judge_id", "prompt_id", "seed", "arm"])
    greedy = pd.read_json(a.new_greedy, lines=True) if a.new_greedy else None
    pairs = [p.split(":") for p in a.pairs.split(",")]
    Bd = gold[(gold.set == "B")].reset_index(drop=True); yB = (Bd.final_label == "unsupported").astype(int).to_numpy(); W = weights(Bd, a.B)
    nli = json.load(open(a.nli)); tau = nli["meta"]["threshold"]; nli_ok = np.where(yB == 1, [nli["claim_scores"][c]["score"] < tau for c in Bd.claim_id], [nli["claim_scores"][c]["score"] >= tau for c in Bd.claim_id]).astype(bool)
    res = {"meta": {"status": "exploratory, added after the primary analysis", "reference_condition": "sampled arm, prompt P1, seed 17", "bootstrap": f"question-level, stratified by source, B={a.B}, seed {BOOT_SEED}",
                    "judges": {}}, "judges": {}}
    for newj, smallj in pairs:
        if newj not in set(new.judge_id):
            print(f"skip {newj}: no rows in {a.new_runs}"); continue
        out = {"size_matched_small_judge": smallj}
        for s in ("B", "A"):
            _, L, blk = judge_block(gold, allruns, greedy, newj, s); out[f"set_{s}"] = blk
        clB, LB = AN.build_cubes(gold, allruns, "B", newj)[:2]; assert list(clB.claim_id) == list(Bd.claim_id)
        ca = correct_vec(LB[:, 0, 0], yB)
        _, Ls = AN.build_cubes(gold, allruns, "B", smallj); cb = correct_vec(Ls[:, 0, 0], yB)
        out["paired_vs_small_judge_set_B"] = paired(ca, cb, yB, W, None)
        out["paired_vs_nli_set_B"] = paired(ca, nli_ok, yB, W, None)
        res["judges"][newj] = out
        s = out["set_B"]
        print(f"{newj}: Set B sens {s['sensitivity']['k']}/{s['sensitivity']['n']}, spec {s['specificity']['k']}/{s['specificity']['n']}, "
              f"approved-in-all-nine {s['unsupported_approved_in_all_nine']}, addition {s['by_edit_type']['addition']['k']}/34; "
              f"vs {smallj} sens diff {out['paired_vs_small_judge_set_B']['sensitivity']['difference']:+.3f} "
              f"(p={out['paired_vs_small_judge_set_B']['sensitivity']['mcnemar_exact_p']:.3g})")
    json.dump(res, open(a.out, "w"), indent=1, default=float); print("wrote", a.out)


if __name__ == "__main__":
    main()
