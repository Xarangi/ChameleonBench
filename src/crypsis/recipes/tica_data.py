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


def main(argv: list[str] | None = None) -> None:
    """python -m crypsis.recipes.tica_data build-free-pool --data .. --inputs .. --out .. [--apps-js ..] ..."""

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
    a = ap.parse_args(argv)
    n = build_free_pool_file(a.data, a.inputs, a.out, apps_js=a.apps_js, gretel_sql=a.gretel_sql,
                             toolace_json=a.toolace_json, dolly=a.dolly, dolly_n=a.dolly_n,
                             holdout_frac=a.holdout_frac, lid=a.lid)
    print(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()
