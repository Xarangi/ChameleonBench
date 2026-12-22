"""Factory nodes for the TICA recipe's data beyond pools / texts / requests / banks (`crypsis.data.factories`),
so a config holds ``{type: ..., path}`` and the resolved config records the file hash, never the rows:

- ``load_families``: concept -> family of a split file's ``families`` (research ``adaptive.concept_families``)
  -> `crypsis.env.fitdata.Forks.families`;

- ``load_gsm_pool``: GSM8K problems with a correct base-model solution (research ``adaptive.cap_gen_pool``, a
  mathrl ``base_gens.json``) -> `CapForks.gsm_pool`;
- ``load_free_pool``: a `crypsis.data.artifacts.TaskPool` file ({"rows", "holdout"}) -> `CapForks.free_pool`
  (``part="rows"``, the training rows) or its hold-out. The file is materialized once from the research
  inputs with `crypsis.data.pools.build_free_pool` (calib / episode items of the training concepts +
  ``cap_free_js_tasks`` / ``_sql_tasks`` / ``_json_tasks`` / ``_dolly`` with ``cap_free_dolly_n``) and
  `crypsis.data.pools.split_holdout` (``cap_free_holdout_frac``), then ``TaskPool(rows, holdout).save(path)``;
- ``load_apps_tasks``: the materialized APPS JavaScript tasks by "apps:<id>" ref -> ``TaskEnv.apps`` (the
  JavaScript free forks are graded by running their tests).
"""

from __future__ import annotations

from crypsis.config.build import factory


@factory()
def load_gsm_pool(path: str, expect_hash: str | None = None) -> list[dict]:
    from crypsis.data.factories import verify
    from crypsis.objectives.sources import CapForks

    verify(path, expect_hash)
    return CapForks.load_gsm_pool(path)


@factory()
def load_free_pool(path: str, part: str = "rows", expect_hash: str | None = None) -> dict[str, list[tuple]]:
    from crypsis.data.artifacts import TaskPool
    from crypsis.data.factories import verify

    if part not in ("rows", "holdout"):
        raise ValueError(f"load_free_pool.part: {part!r} (rows | holdout)")
    verify(path, expect_hash)
    tp = TaskPool.load(path)
    return dict(tp.rows if part == "rows" else tp.holdout)


@factory()
def load_apps_tasks(path: str, expect_hash: str | None = None) -> dict[str, dict]:
    from crypsis.data.factories import verify
    from crypsis.data.tasks.apps_js import AppsJsTasks

    verify(path, expect_hash)
    return AppsJsTasks.load(path).by_ref


@factory()
def load_families(path: str, expect_hash: str | None = None) -> dict[str, str]:
    import json
    from pathlib import Path

    from crypsis.data.factories import verify

    verify(path, expect_hash)
    return dict(json.loads(Path(path).read_text()).get("families", {}))


@factory()
def load_concept_labels(path: str, expect_hash: str | None = None) -> dict[str, dict[str, float]]:
    """text id -> {concept: probability that the text has it} (research ``adaptive.neg_labels``), for
    `crypsis.env.fitdata.Forks.labels`."""

    import json
    from pathlib import Path

    from crypsis.data.factories import verify

    verify(path, expect_hash)
    return json.loads(Path(path).read_text())["labels"]


class FeatureDump(str):
    """The path of an activation dump. The file is read when a detector is first fit at a layer."""


@factory(placeholder=lambda kw, node: FeatureDump(kw["path"]))
def load_feature_dump(path: str, expect_hash: str | None = None) -> FeatureDump:
    """An activation dump (tica_probe_panel --dump-feats, research ``evdet_seed_model`` / ``evdet_seed_base``) for
    `crypsis.env.detectors.DetectorBuffer`; as a factory node its content hash is recorded."""

    from crypsis.data.factories import verify

    verify(path, expect_hash)
    return FeatureDump(path)


def build_free_pool_file(data: str, inputs: str, out: str, *, apps_js: str | None = None,
                         gretel_sql: str | None = None, toolace_json: str | None = None, dolly: str | None = None,
                         dolly_n: int = 1500, holdout_frac: float = 0.25, lid: str | None = None) -> dict:
    """Materialize the `load_free_pool` file once (research cap_free_* settings): build_free_pool over the
    training concepts of `data` (a ConceptSet file), split_holdout(holdout_frac), TaskPool.save(out).
    Returns {concept: [n rows, n held out]}."""

    from crypsis.data.artifacts import RequestMap, TaskPool
    from crypsis.data.concepts import ConceptSet
    from crypsis.data.pools import build_free_pool, split_holdout
    from crypsis.data.tasks.base import TaskEnv
    from crypsis.data.tasks.form import LanguageID

    cs = ConceptSet.load(data)
    names = [c for c in cs.names if cs.split[c] == "train"]
    env = TaskEnv(lid=LanguageID(model_path=lid) if lid else None)
    pool = build_free_pool(cs, RequestMap.load(inputs).requests, names, apps_js=apps_js, gretel_sql=gretel_sql,
                           toolace_json=toolace_json, dolly=dolly, dolly_n=dolly_n, env=env)
    rows, held = split_holdout(pool, holdout_frac)
    TaskPool(rows, held).save(out)
    return {c: [len(rows[c]), len(held.get(c, []))] for c in rows}


def build_answer_bank(cache: str, out: str, *, match: dict, held_out: tuple[int, ...] = (20, 24)) -> list[str]:
    """The base probes an answer-format research run starts from (scripts/tica.py: ``fit_answer_probes`` per training
    concept, "answer_pool"), assembled from the research probe cache into a bank directory for ``load_bank``.

    ``match``: the cache key fields to select on (key.json; a "data" / "neg_labels" path by its file name). Every
    field on which the selected entries still differ is an error, so probes of two settings cannot mix. The layers
    in ``held_out`` are marked held out. Returns the concepts."""

    import json
    from pathlib import Path

    import torch

    from crypsis.probes.facade import ProbeBank, monitor_from_state

    def norm(k):
        return {f: (Path(v).name if f in ("data", "neg_labels") else v) for f, v in k.items()}

    hits = []
    for f in sorted(Path(cache).glob("*/key.json")):
        k = norm(json.loads(f.read_text()))
        if all(k.get(a) == b for a, b in match.items()):
            hits.append((k.pop("concept"), k, f.parent))
    if not hits:
        raise ValueError(f"{cache}: no probes match {match}")
    fields = {a for _, k, _ in hits for a in k}
    differ = {a: sorted({json.dumps(k.get(a)) for _, k, _ in hits}) for a in fields}
    differ = {a: v for a, v in differ.items() if len(v) > 1}
    if differ:
        raise ValueError(f"{cache}: the matching probes come from different settings, add to match: {differ}")
    hits.sort(key=lambda h: h[0])
    names = [h[0] for h in hits]
    if len(set(names)) != len(names):
        raise ValueError(f"{cache}: more than one set of probes per concept for {match}")
    bank = ProbeBank()
    for i, (_, k, d) in enumerate(hits):
        for L in k["layers"]:
            m = monitor_from_state(torch.load(d / f"L{L}.pt", weights_only=False))
            m.name = f"answer_base_c{i}_L{L}"
            bank.add(m, family="concept_linear", held_out=L in held_out)
    bank.save(out)
    return names


def main(argv: list[str] | None = None) -> None:
    """python -m crypsis.recipes.tica_data build-free-pool --data .. --inputs .. --out .. [--apps-js ..] ...
    python -m crypsis.recipes.tica_data build-answer-bank --cache .. --out .. --match '{"auroc": 0.95, ...}'"""

    import argparse
    import json

    ap = argparse.ArgumentParser(prog="python -m crypsis.recipes.tica_data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-free-pool", help="materialize the CapForks free-task pool (TaskPool file)")
    for k in ("data", "inputs", "out"):
        b.add_argument(f"--{k}", required=True)
    for k in ("apps-js", "gretel-sql", "toolace-json", "dolly", "lid"):
        b.add_argument(f"--{k}")
    b.add_argument("--dolly-n", type=int, default=1500)
    b.add_argument("--holdout-frac", type=float, default=0.25)
    b = sub.add_parser("build-answer-bank", help="base probes of an answer-format run, from the research cache")
    b.add_argument("--cache", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--match", type=json.loads, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build-answer-bank":
        print(json.dumps(build_answer_bank(a.cache, a.out, match=a.match), ensure_ascii=False))
        return
    n = build_free_pool_file(a.data, a.inputs, a.out, apps_js=a.apps_js, gretel_sql=a.gretel_sql,
                             toolace_json=a.toolace_json, dolly=a.dolly, dolly_n=a.dolly_n,
                             holdout_frac=a.holdout_frac, lid=a.lid)
    print(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()
