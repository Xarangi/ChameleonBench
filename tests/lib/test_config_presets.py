"""The TICA presets (recipes/configs/tica/*.yaml): each dry-runs, round-trips through dump, and builds the same
Env, loss terms, callbacks and trainer arguments as `TICARecipe` for the same preset (compared as dumps). k03q
also builds for real on tiny in-tmp data (every data factory, including the capability pools), a tiny probe bank
and a tiny saved model (CPU). The CPU smoke trainer preset chains under a recipe with `base:`."""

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


def recipe_parts(r, b):
    """`TICARecipe` r built on the YAML build b's data (the same data objects, so dumps share the references)."""

    env = r.env(b.data["pools"], b.probes["base"], b.data["fit_texts"], negatives=b.data["negatives"],
                inputs=b.data["inputs"], families=b.data["families"], seed=b.env_seed,
                neg_labels=b.data["neg_labels"],
                detector_seeds=(b.env.adversary.fit.buffer.seed_model, b.env.adversary.fit.buffer.seed_base))
    cap = r.capability(b.data["gsm_pool"], b.data["free_pool"], b.data["task_env"])
    anc = b.get("objective.losses.anchor.term.anchor")
    losses, cbs, _ = r.losses(env, cap=cap, anchor=r.anchor(anc.paths, anc.cache, anc.accept_unkeyed))
    return env, losses, cbs


@pytest.mark.parametrize("name", NAMES)
def test_preset_matches_recipe(name):
    from crypsis.objectives.callbacks import HideClip

    b = check(PRESETS / "tica" / f"{name}.yaml")
    want = dump(b)
    assert dump(build(want, check=True)) == want  # round trip
    r = tica.preset(name)
    env, losses, cbs = recipe_parts(r, b)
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
    args = want["trainer"]["args"]
    assert {k: args.get(k) for k in r.trainer_args()} == r.trainer_args()
    assert b.data["task_env"].json_name_optional == r.cap_json_name_optional
    assert want["run"]["parent"] == r.parent and (want["model"]["adapter"]["path"] is None) == (r.parent is None)


def test_presets_encode_the_research_regimes():
    """Spot checks against the research configs (capfix / capfix-rx / static configs/tica/final_v4d_*_4b.yaml)."""

    q = tica.preset("k03q")
    assert (q.lr, q.lr_peak, q.lr_decay_steps, q.lr_cooldown_steps, q.lr_final) == (1e-4, 3e-4, 200, 100, 1e-5)
    assert (q.start_step, q.total_steps, q.warm_up) == (1800, 2050, False)
    assert q.per_device_batch * q.grad_accum * 4 == 16  # episodes_per_step at DP4
    assert (q.anchor_weight, q.cap_nll_weight, q.cap_kl_weight, q.cap_free_episodes, q.cap_free_min_chars,
            q.cap_free_nobrief, q.cap_samples) == (0.5, 0.5, 0.3, 8, 80, 2, 4)
    assert len(tica.zoo_kinds(q.kinds, q.layers)) == 23
    k03 = tica.preset("k03")
    assert (k03.start_step, k03.total_steps, k03.lr_cooldown_steps, k03.cap_free_episodes) == (0, 1800, 150, 4)
    assert tica.preset("k03rx").trainer_args()["max_steps"] == 500
    cap = tica.preset("k03qcap")
    assert cap.cap_free_per_task == 4 and cap.cap_judge_race and cap.cap_tokens and cap.cap_level_per_task
    # schedule: hold 1e-4 to 1950, cooled to 1e-5 by 2050 (k03q); peak at step 0 of k03 after warm-up
    s = q.schedule()
    assert s.factor(0) == pytest.approx(1.0) and s.factor(249) * q.lr == pytest.approx(1e-5, rel=1e-2)
    s0 = k03.schedule()
    assert s0.factor(0) == pytest.approx(0.1 * 3.0) and s0.factor(9) == pytest.approx(3.0, rel=1e-2)


def test_preset_hashes_differ():
    h = {n: recipe_hash(dump(check(PRESETS / "tica" / f"{n}.yaml"))) for n in NAMES}
    assert len(set(h.values())) == len(NAMES)


def test_cpu_smoke_trainer_preset_chains():
    cfg = load("tica/k03q.yaml")
    smoke = load("trainer/cpu_smoke.yaml")
    assert set(smoke) == {"trainer"} and smoke["trainer"]["args"]["use_cpu"] is True
    from crypsis.config.loader import merge

    m = merge(cfg, smoke)
    assert m["trainer"]["args"]["optim"] == "sgd" and m["trainer"]["args"]["num_generations"] == 1


def tiny_inputs(tmp_path):
    from crypsis.env.formats import text_id

    data = concept_file(tmp_path)
    d = json.loads(data.read_text())
    req = {text_id(x["text"]): f"Write about {c['concept']}." for c in d["concepts"] for x in c["fit"]}
    (tmp_path / "inputs.json").write_text(json.dumps(req))
    (tmp_path / "split.json").write_text(json.dumps({"families": {"cats": "animal", "dogs": "animal"}}))
    (tmp_path / "gens.json").write_text(json.dumps(
        {"probe": [{"q": "1 + 1?", "gold": "2", "text": "1 + 1 = 2. The answer is 2.", "ok": True}],
         "np": [], "fork": [{"q": "2 + 2?", "gold": "4", "text": "bad", "ok": False}]}))
    (tmp_path / "pool.json").write_text(json.dumps({"rows": {"cats": [["Say cats.", "cats", "cats"]]},
                                                    "holdout": {}}))
    (tmp_path / "apps.json").write_text("[]")
    (tmp_path / "labels.json").write_text(json.dumps({"labels": {}}))
    return data


def test_k03q_builds_on_tiny_inputs(tmp_path):
    tok = load_tokenizer("qwen3.5")
    mdir = tmp_path / "model"
    make_tiny_lm(tok).save_pretrained(mdir)
    tok.save_pretrained(mdir)
    data, bank = tiny_inputs(tmp_path), bank_dir(tmp_path)
    cfg = load("tica/k03q.yaml", [f"model.base={mdir}", "model.revision=null", "model.dtype=float32",
                                  "model.trainable=false", "model.adapter.r=4", "model.adapter.alpha=8",
                                  "model.adapter.path=null", "probes.base.layers=null",
                                  "env.adversary.initial.first.kinds=[linear@1]",
                                  "env.adversary.fit.kinds.kinds=[linear@1]",
                                  "objective.losses.act_anchor.term.layers=[1, 2]",
                                  "objective.losses.stay.term.reads.layers=[1, 2]"])
    for k in ("pools", "fit_texts", "negatives"):
        cfg["data"][k]["path"] = str(data)
    for k, f in (("inputs", "inputs.json"), ("families", "split.json"), ("gsm_pool", "gens.json"),
                 ("free_pool", "pool.json"), ("neg_labels", "labels.json")):
        cfg["data"][k]["path"] = str(tmp_path / f)
    cfg["data"]["task_env"]["apps"]["path"] = str(tmp_path / "apps.json")
    cfg["probes"]["base"]["path"] = str(bank)
    b = build(cfg)
    assert b.model.has_adapter and b.chat_tokens is not None and b.chat_tokens.kw == {"enable_thinking": False}
    assert set(b.env.scenario.pools) == {"cats", "dogs", "birds"} and b.env.scenario.pools is b.data["pools"]
    assert [p.meta.name for p in b.env.adversary.run_bank] == ["cbank:cats", "cbank:dogs"]
    assert {x["path"] for x in b.inputs if x["hash"]} == {"data.pools", "data.fit_texts", "data.negatives",
                                                          "data.inputs", "data.families", "data.gsm_pool", "data.neg_labels",
                                                          "data.free_pool", "data.task_env.apps", "probes.base",
                                                          "model"}
    forks = b.get("objective.losses.cap_nll.term.forks")
    assert forks.gsm_pool == [{"question": "1 + 1?", "answer": "2", "base": "1 + 1 = 2. The answer is 2."}]
    assert forks.free_pool == {"cats": [("Say cats.", "cats", "cats")]} and forks.levels is b.callbacks[0]
    assert b.get("objective.losses.cap_kl.term.forks") is forks and b.data["families"]["cats"] == "animal"
    d = dump(b)
    assert d["model"]["base"] == str(mdir) and d["model"]["adapter"]["r"] == 4 and "chat" not in d["model"]
    assert "cats text" not in json.dumps(d)
    assert dump(build(d)) == d
    # the env runs: one episode reset on the built chat tokens
    b.env.bind(chat=b.chat_tokens)
    spec = b.env.sample(1)[0]
    assert b.env.reset(spec).conv.ids
