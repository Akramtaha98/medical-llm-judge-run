#!/usr/bin/env python3
"""Select the MedAESQA sentence-abstract pairs (notes/medaesqa_plan.md). Deterministic. No model is run here.
Usage: python code/build_medaesqa_items.py path/to/medaesqa_v1.json"""
import csv, hashlib, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED, SHA = 20261224, "a062742c1678b4379121ad030a06bda574afd376f331df41575938dd9849c383"
TARGET = {"contradicting": 76, "neutral": 224, "supporting": 300}
RESERVE = {"contradicting": 0, "neutral": 60, "supporting": 80}
LABEL = {"supporting": "SUPPORTED", "neutral": "UNSUPPORTED", "contradicting": "UNSUPPORTED"}

raw = Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(raw).hexdigest() == SHA, "not the file the plan was written for"
pairs, questions = defaultdict(set), {}
for q in json.loads(raw):
    questions[q["question_id"]] = q["question"].strip()
    for a in q["machine_generated_answers"].values():
        S = a["answer_sentences"]
        for s in (S.values() if isinstance(S, dict) else S):
            text = re.sub(r"\s*\[[\d,;\s]+\]", "", s["answer_sentence"]).strip()
            C = s.get("citation_assessment") or []
            for c in (C.values() if isinstance(C, dict) else C):
                pairs[(q["question_id"], text, str(c["cited_pmid"]).strip())].add(c["evidence_relation"])
single = {k: next(iter(v)) for k, v in pairs.items() if len(v) == 1}
print("unique pairs", len(pairs), "conflicting dropped", len(pairs) - len(single), Counter(single.values()))

out = []
for rel in TARGET:
    rng = random.Random(f"{SEED}-{rel}")
    by_q = defaultdict(list)
    for k in sorted(k for k, v in single.items() if v == rel and k[2].isdigit() and len(k[1].split()) >= 5):
        by_q[k[0]].append(k)
    for v in by_q.values():
        rng.shuffle(v)
    order, seen = [], set()
    while any(by_q.values()):                      # one pair per question in turn, so no question dominates
        qs = sorted(q for q in by_q if by_q[q])
        rng.shuffle(qs)
        for q in qs:
            while by_q[q]:
                k = by_q[q].pop()
                if (k[0], k[1]) not in seen:       # a sentence enters a class once
                    seen.add((k[0], k[1])); order.append(k); break
    n, extra = min(TARGET[rel], len(order)), RESERVE[rel]
    for i, (qid, text, pmid) in enumerate(order[:n + extra]):
        out.append({"item_id": f"MAE-{rel[:3]}-{i:04d}", "role": "main" if i < n else "reserve", "relation": rel,
                    "gold": LABEL[rel], "question_id": qid, "pmid": pmid, "question": questions[qid], "claim": text})
    print(rel, "available", len(order), "main", n, "reserve", max(0, min(extra, len(order) - n)))
dest = ROOT / "data/medaesqa/items.csv"
dest.parent.mkdir(parents=True, exist_ok=True)
with open(dest, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
m = [r for r in out if r["role"] == "main"]
print("main", len(m), "questions", len({r["question_id"] for r in m}), "pmids", len({r["pmid"] for r in out}),
      "sha256", hashlib.sha256(dest.read_bytes()).hexdigest())
