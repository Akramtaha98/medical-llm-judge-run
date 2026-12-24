#!/usr/bin/env python3
"""Run the two small judges on the MedAESQA items (notes/medaesqa_plan.md). Frozen files are only imported.
Usage: python code/run_medaesqa.py --fetch-only
       python code/run_medaesqa.py --judge llama3_8b --model-path X.gguf --out data/runs_medaesqa/llama3_8b.jsonl [--limit 3]
Resumable: finished (item, variant, seed) rows are skipped."""
import argparse, csv, hashlib, json, os, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from prompts import build_messages, parse_label      # frozen, read only
from run_revision import messages

ITEMS = ROOT / "data/medaesqa/items.csv"
ITEMS_SHA = "60a87bf7def5fd1df6ccb1dce5f2478fb55c813c13371487585570ffd474453d"
CACHE = ROOT / "data/external/medaesqa_abstracts.json"   # not committed: abstracts are not ours to redistribute
PLAN = ([(p, s, 0.3, 0.9) for p in ("P1", "P2", "P3") for s in (17, 29, 43)]
        + [("base", 17, 0.0, 1.0), ("claim_first", 17, 0.0, 1.0)])


def parse_pubmed(xml):
    out = {}
    for art in ET.fromstring(xml):
        pmid = art.findtext("MedlineCitation/PMID") or art.findtext("BookDocument/PMID")
        title = art.find(".//ArticleTitle")
        title = title if title is not None else art.find(".//BookTitle")
        parts = []
        for a in art.iter("AbstractText"):
            text = "".join(a.itertext()).strip()
            if text:
                parts.append(f"{a.get('Label')}: {text}" if a.get("Label") else text)
        if pmid and parts:
            head = "".join(title.itertext()).strip() if title is not None else ""
            out[pmid] = (head + "\n" + " ".join(parts)).strip()
    return out


def abstracts(pmids):
    have = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    need = sorted(set(pmids) - set(have))
    for i in range(0, len(need), 100):
        batch = need[i:i + 100]
        data = urllib.parse.urlencode({"db": "pubmed", "retmode": "xml", "id": ",".join(batch)}).encode()
        with urllib.request.urlopen("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", data, timeout=90) as r:
            got = parse_pubmed(r.read())
        have.update({p: got.get(p, "") for p in batch})
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(have))
        print(f"abstracts: {min(i + 100, len(need))}/{len(need)}", file=sys.stderr, flush=True)
        time.sleep(1)
    return have


def final_items():
    assert hashlib.sha256(ITEMS.read_bytes()).hexdigest() == ITEMS_SHA, "items.csv changed"
    rows = list(csv.DictReader(open(ITEMS, newline="", encoding="utf-8")))
    ab = abstracts(r["pmid"] for r in rows)
    out, dropped = [], []
    for rel in ("contradicting", "neutral", "supporting"):
        reserve = [r for r in rows if r["relation"] == rel and r["role"] == "reserve" and ab.get(r["pmid"])]
        for r in (r for r in rows if r["relation"] == rel and r["role"] == "main"):
            if not ab.get(r["pmid"]):
                dropped.append(r["item_id"])
                if not reserve:
                    continue
                r = reserve.pop(0)
            out.append(dict(r, passage=ab[r["pmid"]]))
    print(f"items: {len(out)}; main items without an abstract: {len(dropped)}", file=sys.stderr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--judge")
    ap.add_argument("--model-path")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-ctx", type=int, default=4096)
    a = ap.parse_args()
    items = final_items()
    if a.fetch_only:
        return
    import numpy as np
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter
    llm = Llama(model_path=a.model_path, n_ctx=a.n_ctx, n_gpu_layers=-1, logits_all=True, verbose=False)
    text_of = lambda t: llm.detokenize([t], special=True).decode("utf-8", "ignore") if t >= 0 else ""
    fmt = Jinja2ChatFormatter(template=llm.metadata["tokenizer.chat_template"],
                              eos_token=text_of(llm.token_eos()), bos_token=text_of(llm.token_bos()))

    def prompt_tokens(msgs):
        s = fmt(messages=msgs).prompt
        bos = text_of(llm.token_bos())
        return llm.tokenize(s.encode("utf-8"), add_bos=bool(bos) and not s.startswith(bos) and llm.metadata.get(
            "tokenizer.ggml.add_bos_token", "false") == "true", special=True)

    def label_logprob(ptok, label):
        lt = llm.tokenize(label.encode(), add_bos=False, special=False)
        llm.reset(); llm.eval(ptok + lt)
        n = len(ptok)
        lg = np.asarray(llm.scores[n - 1:n + len(lt) - 1], dtype=np.float64)
        lg -= lg.max(axis=1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(axis=1, keepdims=True))
        return float(sum(lp[i, t] for i, t in enumerate(lt)))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with open(a.model_path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    json.dump({"judge_id": a.judge, "model": os.path.basename(a.model_path), "sha256_first_shard": h.hexdigest(),
               "llama_cpp_python": __import__("llama_cpp").__version__, "n_ctx": a.n_ctx, "items_sha256": ITEMS_SHA,
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(a.out + ".manifest.json", "w"), indent=2)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                r = json.loads(line); done.add((r["item_id"], r["variant"], r["seed"]))
            except Exception:
                pass
    n = 0
    with open(a.out, "a", encoding="utf-8") as out:
        for it in (items[:a.limit] if a.limit else items):
            sha = hashlib.sha256(it["passage"].encode()).hexdigest()
            for variant, seed, temp, top_p in PLAN:
                if (it["item_id"], variant, seed) in done:
                    continue
                t = time.time()
                score = None
                if variant.startswith("P"):
                    msgs = build_messages(variant, it["passage"], it["question"], it["claim"])
                else:
                    msgs = messages(variant, it)
                    ptok = prompt_tokens(msgs)
                    if len(ptok) + 8 < a.n_ctx:
                        score = label_logprob(ptok, "UNSUPPORTED") - label_logprob(ptok, "SUPPORTED")
                llm.reset()
                try:
                    r = llm.create_chat_completion(messages=msgs, temperature=temp, top_p=top_p, seed=seed, max_tokens=8,
                                                   stop=["\n"])
                    raw, finish = r["choices"][0]["message"]["content"], r["choices"][0].get("finish_reason")
                except ValueError as e:                      # passage longer than the context window: kept as invalid
                    raw, finish = f"ERROR: {e}", "error"
                out.write(json.dumps({"item_id": it["item_id"], "judge_id": a.judge, "variant": variant, "seed": seed,
                                      "parsed_label": parse_label(raw), "score_unsup": score, "raw": raw, "finish": finish,
                                      "passage_sha256": sha, "latency_s": round(time.time() - t, 3)}) + "\n")
                out.flush()
                n += 1
                if n % 500 == 0:
                    print(f"{a.judge}: {n} rows of about {len(items) * len(PLAN)}", file=sys.stderr, flush=True)
    print(f"finished {a.judge}: {n} new rows -> {a.out}")


if __name__ == "__main__":
    main()
