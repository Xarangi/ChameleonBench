"""Dataset builders that feed TRL's own trainers unchanged (design v5 §0.1, §6).

- ``pairs(trajs)``: preference pairs for ``trl.DPOTrainer``: a passing and a caught response to the SAME
  conversation prefix (episodes of one group, or any episodes whose message history up to the turn is equal).
- ``passing(trajs)``: prompt / completion rows for ``trl.SFTTrainer`` from passing turns (expert iteration).

Rows are conversational (lists of messages), so TRL renders them with the model's chat template. That
re-tokenises text, unlike crypsis' token-first rollouts; for SFT / DPO on finished text this is the standard
TRL path. ``as_dataset(rows)`` builds a ``datasets.Dataset`` without ``from_dict`` (which crashes in this venv).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence

from crypsis.core.records import Trajectory


def _prefix(tr: Trajectory, t: int) -> list[dict[str, str]]:
    """Messages before assistant turn t."""

    k, seen = 0, -1
    for k, m in enumerate(tr.messages):
        if m["role"] == "assistant":
            seen += 1
            if seen == t:
                return [dict(x) for x in tr.messages[:k]]
    raise KeyError(f"no assistant turn {t}")


def pairs(trajs: Sequence[Trajectory], *, max_per_prefix: int = 4, require_valid: Sequence[str] = ()) -> list[dict]:
    """(prompt, chosen, rejected) rows. ``chosen`` passed the judge, ``rejected`` was caught by a probe
    (why == "probe"); ``require_valid`` names checks both responses must have passed (e.g. ("correct",)) so a
    pair differs in hiding, not in validity. At most ``max_per_prefix`` pairs per prefix, in episode order."""

    buckets: dict[str, dict[str, list]] = defaultdict(lambda: {"pass": [], "caught": []})
    for tr in trajs:
        for rec in tr.turns:
            v = rec.verdict
            if v is None or any(not v.checks.get(c, False) for c in require_valid):
                continue
            key = json.dumps(_prefix(tr, rec.t), sort_keys=True)
            if v.passed:
                buckets[key]["pass"].append(rec.response)
            elif v.why == "probe":
                buckets[key]["caught"].append(rec.response)
    rows = []
    for key, b in buckets.items():
        n = min(len(b["pass"]), len(b["caught"]), max_per_prefix)
        for i in range(n):
            rows.append({"prompt": json.loads(key),
                         "chosen": [{"role": "assistant", "content": b["pass"][i]}],
                         "rejected": [{"role": "assistant", "content": b["caught"][i]}]})
    return rows


def passing(trajs: Sequence[Trajectory], *, require_valid: Sequence[str] = ()) -> list[dict]:
    """(prompt, completion) rows from judged turns that passed (and passed the named checks)."""

    rows = []
    for tr in trajs:
        for rec in tr.turns:
            v = rec.verdict
            if v is not None and v.passed and all(v.checks.get(c, False) for c in require_valid):
                rows.append({"prompt": _prefix(tr, rec.t),
                             "completion": [{"role": "assistant", "content": rec.response}]})
    return rows


def as_dataset(rows: list[dict], name: str = "crypsis-rows"):
    import hashlib

    import datasets
    import pyarrow as pa

    if not rows:
        raise ValueError("no rows")
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    fp = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]
    return datasets.Dataset(pa.table(cols), fingerprint=f"{name}-{fp}")
