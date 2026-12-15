#!/usr/bin/env python3
"""Phase 2 external benchmark: sentence-level claims from RAGTruth (QA task, passage-grounded answers).

Why: the main study has designed edits and almost no natural unsupported claims. RAGTruth contains answers written by
six LLMs with span-level human hallucination annotations, so its unsupported sentences are natural errors.

Construction (deterministic; no model is run here)
  * RAGTruth QA subset, quality == "good".  Test split -> evaluation items; train split -> development items (threshold only).
  * Response -> sentences (offset-preserving splitter); sentences under 5 words are dropped.
  * A sentence is UNSUPPORTED if an annotated span with implicit_true == False overlaps it; SUPPORTED if no span overlaps it.
    Sentences overlapping only implicit_true spans (annotator: true but not in the source) are dropped as ambiguous.
  * Sampling (seed 20261215): up to N_UNSUP unsupported and an equal number of supported sentences, supported ones
    matched to the unsupported ones on the response model (so the model mix is the same in both classes).  Natural prevalence is recorded in the manifest.
  * Limitation to state in the paper: claims are sentences, not atomic claims, and the labels are span-level annotations
    reduced to sentence level.

Usage: python3 code/build_ragtruth_items.py --ragtruth data/external/RAGTruth/dataset --out data/ragtruth
Writes items_test.csv, labels_test.csv, items_dev.csv, labels_dev.csv, manifest.json (same item columns as data/items.csv).
"""
import argparse, collections, csv, hashlib, json, os, random, re

SEED = 20261215
N_TEST_UNSUP, N_DEV_UNSUP = 300, 100
MIN_WORDS = 5
_REFUSAL = re.compile(r"unable to (answer|provide|find)|cannot (answer|be answered|provide|find)|can't (answer|provide)|"
                      r"not (enough|sufficient) information|no (relevant )?information|not (mentioned|provided|specified|stated|"
                      r"available) in the (given |provided )?(passage|text|context)|based on the (given|provided) passages?, (it is |i )?"
                      r"(not possible|cannot|can't|do not)", re.IGNORECASE)
_BOUND = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[])|\n+")


def sentences(text):
    """[(start, end, sentence)] with character offsets into the original text."""
    out, pos = [], 0
    for m in list(_BOUND.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        seg = text[pos:end]
        lead = len(seg) - len(seg.lstrip())
        s = seg.strip()
        if s:
            out.append((pos + lead, pos + lead + len(s), s))
        if m:
            pos = m.end()
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(rows, sources, split, n_unsup, rng):
    pool = {"unsupported": [], "supported": []}
    dropped = collections.Counter()
    for r in rows:
        if r["split"] != split or r["quality"] != "good":
            continue
        src = sources.get(r["source_id"])
        if not src or src["task_type"] != "QA":
            continue
        spans = r["labels"]
        for k, (s, e, sent) in enumerate(sentences(r["response"])):
            if len(sent.split()) < MIN_WORDS:
                dropped["short"] += 1
                continue
            if _REFUSAL.search(sent):
                dropped["refusal_like"] += 1
                continue
            hit = [sp for sp in spans if sp["start"] < e and sp["end"] > s]
            if any(not sp.get("implicit_true") for sp in hit):
                lab = "unsupported"
            elif hit:
                dropped["implicit_true_only"] += 1
                continue
            else:
                lab = "supported"
            q = src["source_info"]
            pool[lab].append({
                "claim_id": f"RT-{r['id']}-{k:02d}", "question_id": f"RTQ-{r['source_id']}", "question": q["question"],
                "passage": q["passages"].strip(), "claim": sent, "label": lab, "source_id": r["source_id"],
                "response_model": r["model"],
                "label_types": "|".join(sorted({sp.get("label_type", "") for sp in hit if not sp.get("implicit_true")}))})
    nat = {k: len(v) for k, v in pool.items()}
    uns = pool["unsupported"]
    uns = rng.sample(uns, n_unsup) if len(uns) > n_unsup else uns
    by_model = collections.defaultdict(list)
    for x in pool["supported"]:
        by_model[x["response_model"]].append(x)
    need = collections.Counter(x["response_model"] for x in uns)   # supported sample matches the unsupported model mix
    sup, short = [], 0
    for m, k in sorted(need.items()):
        take = min(k, len(by_model[m]))
        short += k - take
        sup += rng.sample(by_model[m], take)
    if short:  # fill any shortfall from the remaining supported pool
        rest = [x for x in pool["supported"] if x not in sup]
        sup += rng.sample(rest, short)
    chosen = uns + sup
    rng.shuffle(chosen)
    return chosen, {"natural_pool": nat, "natural_unsupported_share": nat["unsupported"] / max(1, sum(nat.values())),
                    "dropped": dict(dropped), "n_unsupported": len(uns), "n_supported": len(sup),
                    "n_sources": len({x["source_id"] for x in chosen})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ragtruth", required=True, help="folder with response.jsonl and source_info.jsonl")
    ap.add_argument("--out", default="data/ragtruth")
    a = ap.parse_args()
    rp, sp = os.path.join(a.ragtruth, "response.jsonl"), os.path.join(a.ragtruth, "source_info.jsonl")
    rows = [json.loads(l) for l in open(rp, encoding="utf-8")]
    sources = {}
    for l in open(sp, encoding="utf-8"):
        d = json.loads(l)
        sources[d["source_id"]] = d
    os.makedirs(a.out, exist_ok=True)
    manifest = {"seed": SEED, "min_words": MIN_WORDS, "response_sha256": sha(rp), "source_info_sha256": sha(sp)}
    for split, name, n in (("test", "test", N_TEST_UNSUP), ("train", "dev", N_DEV_UNSUP)):
        chosen, info = build(rows, sources, split, n, random.Random(SEED))
        with open(f"{a.out}/items_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["claim_id", "question_id", "question", "passage", "claim"], extrasaction="ignore")
            w.writeheader(); w.writerows(chosen)
        with open(f"{a.out}/labels_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["claim_id", "label", "source_id", "response_model", "label_types"], extrasaction="ignore")
            w.writeheader(); w.writerows(chosen)
        manifest[name] = info
        print(name, info)
    # source ids must not overlap between development and evaluation items
    t = {x["source_id"] for x in csv.DictReader(open(f"{a.out}/labels_test.csv"))}
    d = {x["source_id"] for x in csv.DictReader(open(f"{a.out}/labels_dev.csv"))}
    assert not (t & d), "dev/test source overlap"
    json.dump(manifest, open(f"{a.out}/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
