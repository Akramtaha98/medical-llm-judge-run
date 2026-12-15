"""Post hoc, exploratory analyses on existing predictions (no new inference).

Set B reference condition (sampled arm, P1, seed 17): pair accuracy, MCC, balanced accuracy,
persistent false acceptance over 3 prompts x 3 seeds, Wilson intervals, and combined-verifier rules.
Usage: python3 code/analysis_posthoc.py   ->  data/results_posthoc.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent.parent / "data"
B, RNG_SEED, Z = 2000, 17, 1.959963984540054


def wilson(k, n):
    p, d = k / n, 1 + Z * Z / n
    c, h = (p + Z * Z / (2 * n)) / d, Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


def load_runs():
    files = [D / "runs/sampled_all.jsonl", D / "runs_scale/sampled_all.jsonl"]
    return pd.DataFrame([json.loads(l) for f in files for l in open(f, encoding="utf-8")])


def metrics(y, f):
    """y, f: boolean arrays, True = unsupported / flagged."""
    tp, tn = int((y & f).sum()), int((~y & ~f).sum())
    fp, fn = int((~y & f).sum()), int((y & ~f).sum())
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {"detected": tp, "unsupported": tp + fn, "false_alarms": fp, "supported": tn + fp,
            "sensitivity": round(tp / (tp + fn), 3), "specificity": round(tn / (tn + fp), 3),
            "specificity_wilson": wilson(tn, tn + fp),
            "balanced_accuracy": round((tp / (tp + fn) + tn / (tn + fp)) / 2, 3),
            "mcc": round((tp * tn - fp * fn) / den, 3) if den else None,
            "flagged_workload": round(float(f.mean()), 3)}


def pairs(gold, flag):
    """Questions holding exactly one supported and one unsupported Set B claim."""
    out = []
    for _, g in gold.groupby("question_id"):
        if sorted(g.final_label) != ["supported", "unsupported"]:
            continue
        s = g.claim_id[g.final_label == "supported"].iloc[0]
        u = g.claim_id[g.final_label == "unsupported"].iloc[0]
        out.append((g.source.iloc[0], bool(flag[s]), bool(flag[u])))
    return pd.DataFrame(out, columns=["source", "flag_s", "flag_u"])


def pair_summary(p):
    ok = (~p.flag_s & p.flag_u).to_numpy()
    rng = np.random.default_rng(RNG_SEED)
    strata = [np.flatnonzero(p.source.to_numpy() == s) for s in sorted(p.source.unique())]
    boot = [np.concatenate([rng.choice(i, len(i)) for i in strata]) for _ in range(B)]
    lo, hi = np.percentile([ok[i].mean() for i in boot], [2.5, 97.5])
    return {"pairs": len(p), "both_correct": int(ok.sum()),
            "both_accepted": int((~p.flag_s & ~p.flag_u).sum()),
            "both_rejected": int((p.flag_s & p.flag_u).sum()),
            "reversed": int((p.flag_s & ~p.flag_u).sum()),
            "pair_accuracy": round(float(ok.mean()), 3),
            "ci95_question_bootstrap": [round(float(lo), 3), round(float(hi), 3)]}


def holm(ps):
    """Holm step-down adjusted p values, in the input order."""
    order, adj, running = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def multiplicity(nli):
    """Holm adjustment within four families of exploratory exact McNemar tests."""
    scale = json.load(open(D / "results_scale.json"))["judges"]
    name = {"llama3_8b": "Llama 3 8B", "qwen25_7b": "Qwen2.5 7B", "llama3_70b": "Llama 3 70B",
            "qwen25_32b": "Qwen2.5 32B", "qwen25_72b": "Qwen2.5 72B"}
    fam = {k: [] for k in ("A", "B", "C", "D")}
    for j in ("llama3_70b", "qwen25_32b", "qwen25_72b"):
        for m in ("sensitivity", "specificity"):
            fam["A"].append((f"{name[j]} vs smaller same-family judge, {m}",
                             scale[j]["paired_vs_small_judge_set_B"][m]["mcnemar_exact_p"]))
            fam["C"].append((f"{name[j]} vs NLI verifier, {m}",
                             scale[j]["paired_vs_nli_set_B"][m]["mcnemar_exact_p"]))
    for j in ("llama3_8b", "qwen25_7b"):
        r = nli["paired_vs_judges_set_B"][j]
        for m in ("sensitivity", "specificity"):
            fam["B"].append((f"NLI verifier vs {name[j]}, {m}", r[f"nli_minus_judge_{m}"]["mcnemar_exact_p"]))
        for t, v in r["exploratory_by_edit_type"].items():
            fam["D"].append((f"NLI verifier vs {name[j]}, {t}", v["mcnemar_exact_p"]))
    return [{"family": f, "comparison": c, "p": p, "p_holm": a}
            for f, rows in fam.items() for (c, p), a in zip(rows, holm([p for _, p in rows]))]


def main():
    gold = pd.read_csv(D / "labels/gold.csv")
    gold = gold[gold.set == "B"].reset_index(drop=True)
    ids, y = gold.claim_id, (gold.final_label == "unsupported").to_numpy()
    runs = load_runs()
    runs = runs[runs.claim_id.isin(ids)]
    nli = json.load(open(D / "results_nli.json"))
    tau = nli["meta"]["threshold"]

    flags, persistent = {}, {}
    for j, g in runs.groupby("judge_id"):
        ref = g[(g.prompt_id == "P1") & (g.seed == 17)].set_index("claim_id")
        flags[j] = (ref.parsed_label.reindex(ids) == "UNSUPPORTED").to_numpy()
        wide = g.pivot_table(index="claim_id", columns=["prompt_id", "seed"],
                             values="parsed_label", aggfunc="first").reindex(ids)
        assert wide.shape[1] == 9 and not wide.isna().any().any(), j
        k = int((wide == "SUPPORTED").all(axis=1).to_numpy()[y].sum())
        persistent[j] = {"accepted_all_9": k, "unsupported": int(y.sum()),
                         "rate": round(k / int(y.sum()), 3), "wilson": wilson(k, int(y.sum()))}
    flags["nli"] = np.array([nli["claim_scores"][c]["score"] < tau for c in ids])

    L, Q, N = flags["llama3_8b"], flags["qwen25_7b"], flags["nli"]
    hybrid = {"llama8b_OR_qwen7b": L | Q, "qwen7b_OR_nli": Q | N, "llama8b_OR_nli": L | N,
              "majority_2_of_3": (L.astype(int) + Q + N) >= 2}

    single = {k: metrics(y, v) for k, v in flags.items()}
    paired = {k: pair_summary(pairs(gold, dict(zip(ids, v)))) for k, v in flags.items()}

    # Escalation: agreement is accepted automatically, disagreement goes to a human reviewer.
    escalate = {}
    for name, a, b in [("qwen7b_vs_nli", Q, N), ("qwen7b_vs_llama8b", Q, L)]:
        dis = a != b
        escalate[name] = {"referred": int(dis.sum()), "referred_share": round(float(dis.mean()), 3),
                          "unsupported_auto_accepted": int((y & ~a & ~b).sum()),
                          "supported_auto_rejected": int((~y & a & b).sum())}

    out = {"note": "post hoc, exploratory, uncorrected; Set B; no new inference",
           "single": single, "pair_level": paired, "persistent_false_acceptance": persistent,
           "hybrid": {k: metrics(y, v) for k, v in hybrid.items()}, "escalation": escalate, "multiplicity": multiplicity(nli)}
    (D / "results_posthoc.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, separators=(",", ":")).replace('},"', '},\n"'))


if __name__ == "__main__":
    main()
