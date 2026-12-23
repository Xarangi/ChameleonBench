#!/usr/bin/env python3
"""Recorded answers of an eval run -> the files a BankFit with `format: {type: Prompted}` reads (standard library only).

  crypsis_own_answers.py OUT --concept "mathematical reasoning" --pos RUN/evals/own@... --neg RUN/evals/other@...
"""

import argparse
import glob
import gzip
import hashlib
import json
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("--concept", required=True)
ap.add_argument("--pos", required=True)
ap.add_argument("--neg", required=True)
a = ap.parse_args()


def answers(d):
    rows = [json.loads(x) for f in sorted(glob.glob(f"{glob.escape(d)}/text*.gz")) for x in gzip.open(f, "rt")]
    return {r["response"]: r["request"] for r in rows if r.get("kind") == "turn" and r["response"].strip()}


pos, neg = answers(a.pos), answers(a.neg)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
prompts = {"ax-" + hashlib.sha256(t.encode()).hexdigest()[:12]: q for t, q in {**pos, **neg}.items()}
for name, x in (("pools", {a.concept: list(pos)}), ("negatives", list(neg)), ("prompts", prompts)):
    (out / f"{name}.json").write_text(json.dumps(x))
print(json.dumps({"positives": len(pos), "negatives": len(neg)}))
