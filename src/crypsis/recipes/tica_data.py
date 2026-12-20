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
