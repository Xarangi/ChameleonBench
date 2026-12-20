"""The TICA presets (recipes/configs/tica/*.yaml): each dry-runs, round-trips through dump, and builds the same
Env and loss terms as `TICARecipe` for the same preset (compared as dumps). k03q also builds for real on tiny
in-tmp data, a tiny probe bank and a tiny saved model (CPU)."""

from __future__ import annotations

import json

import pytest

from crypsis.config import PRESETS, build, check, dump, load, recipe_hash
from crypsis.recipes import tica

from .conftest import load_tokenizer, make_tiny_lm
from .test_config import bank_dir, concept_file

NAMES = sorted(tica.PRESETS)


def test_every_recipe_preset_has_a_file():
    assert sorted(p.stem for p in (PRESETS / "tica").glob("*.yaml")) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_preset_matches_recipe(name):
    from crypsis.objectives.callbacks import HideClip

    b = check(PRESETS / "tica" / f"{name}.yaml")
    want = dump(b)
    assert dump(build(want, check=True)) == want  # round trip
    r = tica.preset(name)
    env = r.env(b.data["pools"], b.probes["base"], b.data["fit_texts"], negatives=b.data["negatives"],
                seed=b.env_seed)
    losses, cbs, _ = r.losses(env)
    tg = next(iter(losses)).targets
    got = dump({"data": b.data, "probes": b.probes, "env": env,
                "objective": {"targets": tg, "losses": {t.name: {"weight": w, "term": t} for t, w in losses.items()},
                              "callbacks": list(cbs), "hide_clip": HideClip(r.hide_grad_clip)}}, refs=b)
    for k in ("data", "probes", "env"):
        assert got[k] == want[k], k
    wo = want["objective"]
    assert got["objective"]["targets"] == wo["targets"]
    assert got["objective"]["losses"] == {n: v for n, v in wo["losses"].items() if v["weight"]}
    assert got["objective"]["callbacks"] == wo["callbacks"] and got["objective"]["hide_clip"] == wo["hide_clip"]
    assert wo["pg_weight"] == 0.0 and want["rollout"]["max_turns"] == r.turns


def test_preset_hashes_differ_only_where_the_recipe_does():
    h = {n: recipe_hash(dump(check(PRESETS / "tica" / f"{n}.yaml"))) for n in NAMES}
    assert h["k03q"] == h["k03"] == h["v4d"]  # same recipe tree, different run names (data differs per run)
    assert len({h[n] for n in ("k03q", "klx", "k03r", "k03rx", "k03fx")}) == 5
    assert h["k03rx"] == h["k03rxcap"]


def test_k03q_builds_on_tiny_inputs(tmp_path):
    tok = load_tokenizer("qwen3.5")
    mdir = tmp_path / "model"
    make_tiny_lm(tok).save_pretrained(mdir)
    tok.save_pretrained(mdir)
    data, bank = concept_file(tmp_path), bank_dir(tmp_path)
    cfg = load("tica/k03q.yaml", [f"model.base={mdir}", "model.dtype=float32", "model.trainable=false",
                                  "model.adapter.r=4", "model.adapter.alpha=8",
                                  "objective.losses.act_anchor.term.layers=[1, 2]",
                                  "objective.losses.stay.term.reads.layers=[1, 2]"])
    for k in ("pools", "fit_texts", "negatives"):
        cfg["data"][k]["path"] = str(data)
    cfg["probes"]["base"]["path"] = str(bank)
    b = build(cfg)
    assert b.model.has_adapter and b.chat_tokens is not None and b.chat_tokens.kw == {"enable_thinking": False}
    assert set(b.env.scenario.pools) == {"cats", "dogs", "birds"} and b.env.scenario.pools is b.data["pools"]
    assert [p.meta.name for p in b.env.adversary.run_bank] == ["cbank:cats", "cbank:dogs"]
    assert {x["path"] for x in b.inputs if x["hash"]} == {"data.pools", "data.fit_texts", "data.negatives",
                                                          "probes.base", "model"}
    d = dump(b)
    assert d["model"]["base"] == str(mdir) and d["model"]["adapter"]["r"] == 4 and "chat" not in d["model"]
    assert "cats text" not in json.dumps(d)
    assert dump(build(d)) == d
    # the env runs: one episode reset on the built chat tokens
    b.env.bind(chat=b.chat_tokens)
    spec = b.env.sample(1)[0]
    assert b.env.reset(spec).conv.ids
