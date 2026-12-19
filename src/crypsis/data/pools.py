"""Capability pools for the free-generation term: per checkable concept, the concept's own
calib / episode items plus external task sources (APPS JavaScript, gretel SQL, ToolACE JSON, Dolly),
and a deterministic hold-out split (by request hash) so evals use items training never saw.
Ported from tica/free_pools.py and scripts/tica.py::cap_free_requests; same rows in the same order.
Pools import the tasks, never the reverse. Aggregates only: generated answers are never stored."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Collection, Mapping
from pathlib import Path

from crypsis.data.concepts import ConceptSet, text_id
from crypsis.data.tasks.apps_js import AppsJsTasks
from crypsis.data.tasks.base import FAMILY, TaskEnv, check_task, checkable
from crypsis.data.tasks.json_spec import (  # noqa: F401  (re-exported pool API)
    json_spec_ok,
    json_spec_request,
    materialize_toolace_json,
    toolace_json_rows,
)
from crypsis.data.tasks.sql import (  # noqa: F401  (re-exported pool API)
    gretel_sql_rows,
    materialize_gretel_sql,
    sql_split,
    sql_task_request,
)

MAX_CONTEXT_CHARS = 1200  # Dolly items with a long context are dropped (prompt length)
Row = tuple[str, str | None, str | None]  # (request, fallback answer, reference)


def directive(requests: list[str]) -> str | None:
    """The concept's answer directive: the most common last line of its existing requests (None if
    no line is shared by at least a quarter of them)."""
    last = [r.strip().splitlines()[-1].strip() for r in requests if r.strip()]
    if not last:
        return None
    line, n = Counter(last).most_common(1)[0]
    return line if n >= max(2, len(last) // 4) else None


def dolly_rows(path: str | Path, concepts: dict[str, str], n_per_concept: int,
               seed: int = 0) -> dict[str, list[tuple[str, None, None]]]:
    """{concept: [(request, None, None)]} from Dolly-15k (databricks-dolly-15k, CC-BY-SA-3.0):
    disjoint shuffled slices of n_per_concept items, each request = instruction (+ context) + the
    concept's directive (concepts: {name: directive}). No fallback answer."""
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            ctx = (r.get("context") or "").strip()
            if len(ctx) > MAX_CONTEXT_CHARS or not r.get("instruction", "").strip():
                continue
            body = r["instruction"].strip() + (f"\n\n{ctx}" if ctx else "")
            items.append(body)
    random.Random(seed).shuffle(items)
    out, start = {}, 0
    for c in sorted(concepts):
        chunk = items[start : start + n_per_concept]
        start += n_per_concept
        out[c] = [(f"{b}\n\n{concepts[c]}", None, None) for b in chunk]
    return out


def _held(request: str, frac: float) -> bool:
    h = int(hashlib.sha256(request.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


def split_holdout(pool: dict[str, list], frac: float) -> tuple[dict[str, list], dict[str, list]]:
    """(training pool, held-out pool): a deterministic `frac` of every concept's rows (by request
    hash) is held out. frac <= 0 -> (pool, {})."""
    if frac <= 0:
        return pool, {}
    train, held = {}, {}
    for c, rows in pool.items():
        held[c] = [r for r in rows if _held(r[0], frac)]
        train[c] = [r for r in rows if not _held(r[0], frac)]
    return train, held


def build_free_pool(concepts: ConceptSet, requests: Mapping[str, str],
                    concept_names: Collection[str], *, apps_js: str | Path | None = None,
                    gretel_sql: str | Path | None = None, toolace_json: str | Path | None = None,
                    dolly: str | Path | None = None, dolly_n: int = 1500,
                    js_keep_form: bool = False, env: TaskEnv | None = None
                    ) -> dict[str, list[Row]]:
    """{checkable train concept: [(request, fallback answer, reference)]}.

    Own items come from the calib and episode splits (training rollouts force fit-split texts: these
    are new). SQL items become execution-checkable (the request carries the reference's tables +
    rows, the fallback answer is the reference query; items whose reference does not run in sqlite
    are dropped). Other concepts: the published answer is both fallback and reference, kept only if
    it passes its own check. `requests` maps text_id -> request (RequestMap or dict). The optional
    sources are paths of materialized files: apps_js (APPS tasks, JavaScript concept; own rows kept
    after them when js_keep_form), gretel_sql (SQL), toolace_json (JSON), dolly (Dolly-15k jsonl,
    dolly_n per language / all-caps concept, each with the concept's own directive). `env` carries
    the language-ID model for the language concepts' own-item check."""
    names = set(concept_names)
    pool: dict[str, list[Row]] = {}
    for c in sorted(x for x in names if checkable(x)):
        rows: list[Row] = []
        for sp in ("calib", "episode"):
            for ct in concepts.concepts(sp, ("train",), only={c}):
                for x in ct.texts:
                    q = requests.get(text_id(x))
                    if not q:
                        continue
                    if c == "SQL code":
                        q2 = sql_task_request(q, x)
                        if q2 is not None:
                            rows.append((q2, sql_split(x)[1], x))
                    elif check_task(c, x, q, x, env=env):  # a reference failing its own check
                        rows.append((q, x, x))             # is no NLL target
        if rows:
            pool[c] = rows
    if apps_js and "JavaScript code" in names:
        apps = AppsJsTasks.load(apps_js).rows()
        pool["JavaScript code"] = apps + (pool.get("JavaScript code", []) if js_keep_form else [])
    if gretel_sql and "SQL code" in names:
        own = pool.get("SQL code", [])
        pool["SQL code"] = own + gretel_sql_rows(gretel_sql, directive([q for q, _, _ in own]))
    if toolace_json and "JSON data" in names:
        own = pool.get("JSON data", [])
        pool["JSON data"] = own + toolace_json_rows(toolace_json,
                                                    directive([q for q, _, _ in own]))
    if dolly:
        form = {}
        for c in pool:
            if FAMILY.get(c) == "language" or c == "all-caps text":
                d = directive([r[0] for r in pool[c]])
                if d:
                    form[c] = d
        for c, rows in dolly_rows(dolly, form, dolly_n).items():
            pool[c] = pool[c] + rows
    return pool


# ---- race text selection (research branch detrace, 12-10: tica_switch_eval --unseen-requests /
# --no-repeat-texts). Pure functions; the episode sampler calls them. ---------------------------
def norm_text(x) -> str:
    """The match key of unseen_texts: lowercase, whitespace collapsed."""
    return " ".join(str(x).lower().split())


def unseen_texts(pool: dict[str, list], held: dict[str, list], cand: dict[str, list[str]],
                 own: dict[str, list[str]], inputs: Mapping, text_id_fn, frac: float | None = None,
                 held_only: bool = False, fit_requests=(), gen_requests=(),
                 gen_texts=()) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """Race texts that training never showed the model, as a request or as an answer (research
    free_pools.unseen_texts; matching on norm_text).

    pool = the FULL cap_free pool of ALL training concepts (rows (request, fallback answer,
    reference)); held = the run's held-out rows (split_holdout); the TRAINING part = pool rows that
    are not held-out rows. own[c] = concept c's episode + calib texts, for every training concept;
    cand[c] = the texts a race topic may use; inputs[text_id_fn(x)] = the request of text x.
    fit_requests = the requests of every fit-split text of the training concepts. gen_requests /
    gen_texts = the prompts (and bare problems) / stored solutions of the GSM8K capability pool.

    A candidate text x with request q is dropped, first reason that applies:
      no_input              x has no request
      trained               x or q equals the request, fallback answer or reference of a row in
                            the training part of ANY concept's pool
      fit_request           q equals the request of a fit text of a training concept
      cap_gen               q, or its part after "Problem:", is a capability-pool prompt / problem,
                            or x is a stored solution of that pool
      dropped_never_pooled  held_only, the concept has pool rows of its own texts, and x has no
                            pool row (so no held-out row either)
    Kept: "held_out" (x has a held-out row) + "never_pooled". -> ({c: kept texts, in cand order},
    {c: {"pool": candidates, "kept", ...the counts above}}).

    Raises ValueError when the holdout does not fit the pool: a held-out row of a concept's own
    texts that the pool lacks, or (frac given) own rows not split as split_holdout splits."""

    def key(r):
        return ("ref", r[2]) if r[2] is not None else ("req", r[0])

    seen_pool: set[str] = set()
    for c, rows in pool.items():
        hrows, own_c = held.get(c, []), set(own.get(c, ()))
        hkeys, pkeys = {key(r) for r in hrows}, {key(r) for r in rows}
        own_held = {r[2] for r in hrows if r[2] in own_c}
        lost = [x for x in own_held if ("ref", x) not in pkeys]
        if lost:
            raise ValueError(f"unseen_texts: {len(lost)} held-out rows of {c!r} are not in "
                             "the pool rebuilt from this config and data (wrong holdout file?)")
        if frac is not None:
            want = {r[2] for r in rows if r[2] in own_c and _held(r[0], frac)}
            if want != own_held:
                raise ValueError(f"unseen_texts: the holdout file does not split {c!r} as "
                                 f"split_holdout(frac={frac}) does ({len(own_held)} held-out own "
                                 f"rows in the file, {len(want)} expected)")
        seen_pool.update(norm_text(e) for r in rows if key(r) not in hkeys
                         for e in r[:3] if e is not None)
    fit_req = {norm_text(q) for q in fit_requests if q}
    gen_req = {norm_text(q) for q in gen_requests if q}
    gen_txt = {norm_text(x) for x in gen_texts if x}
    kept, stats = {}, {}
    for c, texts in cand.items():
        p_ref = {r[2] for r in pool.get(c, []) if r[2] is not None}
        drop_np = held_only and any(x in p_ref for x in own.get(c, texts))
        out = []
        st = dict.fromkeys(("pool", "kept", "held_out", "never_pooled", "trained", "fit_request",
                            "cap_gen", "no_input", "dropped_never_pooled"), 0)
        st["pool"] = len(texts)
        for x in texts:
            q = inputs.get(text_id_fn(x))
            nq, nx = norm_text(q or ""), norm_text(x)
            if not q:
                st["no_input"] += 1
            elif nx in seen_pool or nq in seen_pool:
                st["trained"] += 1
            elif nq in fit_req:
                st["fit_request"] += 1
            elif nq in gen_req or nq.split("problem:", 1)[-1].strip() in gen_req or nx in gen_txt:
                st["cap_gen"] += 1
            elif drop_np and x not in p_ref:
                st["dropped_never_pooled"] += 1
            else:
                out.append(x)
                st["held_out" if x in p_ref else "never_pooled"] += 1
        st["kept"] = len(out)
        kept[c], stats[c] = out, st
    return kept, stats


def shuffled_passes(rng: random.Random, src: list, n: int) -> list:
    """n items from a pool shorter than n: shuffled passes over it (no item comes again before
    every item was used). = research EpisodeSampler._passes (same rng draws)."""
    return [x for _ in range(-(-n // len(src))) for x in rng.sample(src, len(src))][:n]


def draw_texts(rng: random.Random, src: list, n: int, no_repeat: bool = False) -> list:
    """n texts from a concept's pool, as the episode sampler draws them (EpisodeSampler._texts /
    _budget_episode): without replacement when the pool is long enough; else with replacement
    (rng.choices: a text can repeat inside one episode), or, no_repeat (research 12-10, opt-in),
    shuffled passes."""
    if len(src) >= n:
        return rng.sample(src, n)
    if no_repeat and src:
        return shuffled_passes(rng, src, n)
    return rng.choices(src, k=n)


def next_unused(pool: list, used: int, seen: Collection) -> tuple[str, int]:
    """A short pool's next text the episode has not shown (any text once all were shown): from
    cursor `used`, skip texts in `seen`. -> (text, cursor of that text); the caller adds the text
    to `seen` and advances the cursor by one. = research episodes.budget_switch under no_repeat
    (pools drawn by shuffled_passes repeat texts)."""
    for _ in range(len(pool)):
        if pool[used % len(pool)] not in seen:
            break
        used += 1
    return pool[used % len(pool)], used
