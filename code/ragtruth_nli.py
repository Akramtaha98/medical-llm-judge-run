#!/usr/bin/env python3
"""Score the RAGTruth items with an NLI checkpoint (same windowing and scoring as nli_baseline.py).

Threshold policy (stated in advance, two variants reported):
  tau_dev      chosen on the RAGTruth development items (train split, disjoint sources) by balanced accuracy;
  tau_transfer the threshold fixed earlier on the MedQuAD development claims (read from --transfer-results), not re-tuned.
Output: data/ragtruth/nli_<tag>.json with per-claim scores for development and evaluation items.

  python3 code/ragtruth_nli.py --model MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli --tag deberta --transfer-results data/results_nli.json --device cuda
"""
import argparse, csv, json, os, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nli_baseline as nb

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--dir", default="data/ragtruth")
ap.add_argument("--transfer-results", required=True)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
nb.MODELS = [a.model]
nli = nb.NLI(a.device)
print("loaded", nli.name, nli.revision, flush=True)


def score(name):
    items = list(csv.DictReader(open(f"{a.dir}/items_{name}.csv", newline="", encoding="utf-8")))
    out = {}
    for i, r in enumerate(items):
        out[r["claim_id"]] = float(nli.score(r["passage"], r["claim"])[0])
        if i % 100 == 0:
            print(name, i, len(items), flush=True)
    return out


sc = {n: score(n) for n in ("dev", "test")}
lab = {n: {r["claim_id"]: r["label"] for r in csv.DictReader(open(f"{a.dir}/labels_{n}.csv"))} for n in ("dev", "test")}
ids = list(sc["dev"])
x = np.array([sc["dev"][c] for c in ids]); y = np.array([lab["dev"][c] == "unsupported" for c in ids], dtype=int)
tau_dev, ba, plateau = nb.choose_threshold(x, y)
tau_tr = json.load(open(a.transfer_results))["meta"]["threshold"]
res = {"model": nli.name, "revision": nli.revision, "tag": a.tag, "tau_dev": tau_dev, "dev_balanced_accuracy": ba,
       "tau_transfer_medquad": tau_tr, "scores": sc}
json.dump(res, open(f"{a.dir}/nli_{a.tag}.json", "w"))
print(f"{a.tag}: tau_dev={tau_dev:.4f} (dev BA {ba:.3f}), tau_transfer={tau_tr:.4f}")
