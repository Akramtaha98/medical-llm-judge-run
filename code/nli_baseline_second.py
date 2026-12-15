#!/usr/bin/env python3
"""Second NLI baseline on the frozen MedQuAD Set B: identical protocol to code/nli_baseline.py, different checkpoint.

Imports nli_baseline unchanged (window size, token budget, dev-only threshold, bootstrap, McNemar) and only replaces the
checkpoint list, so the comparison with the first NLI verifier is like for like. The model must load; there is no fallback.

  python3 code/nli_baseline_second.py --model facebook/bart-large-mnli --device cuda --out data/results_nli_second.json
"""
import argparse, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nli_baseline as nb

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="facebook/bart-large-mnli")
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", default=os.path.join(nb.ROOT, "data", "results_nli_second.json"))
ap.add_argument("--B", type=int, default=2000)
a = ap.parse_args()
nb.MODELS = [a.model]
sys.argv = [sys.argv[0], "--out", a.out, "--B", str(a.B), "--device", a.device]
nb.main()
