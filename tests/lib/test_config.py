"""crypsis.config: load / merge / overrides / base, build errors with node paths, shared references, function
nodes, factory provenance and placeholders, dump round trips (every alias), recipe-hash invariances."""

from __future__ import annotations

import hashlib
import json

import pytest

from crypsis.config import (
    ALIASES,
    ConfigError,
    DumpError,
    Placeholder,
    build,
    dump,
    is_reproducible,
    load,
    make,
    pretty,
    recipe_hash,
)

# ----------------------------------------------------------------------------------------------- fixtures


def mini(pools="/nonexistent/pools.json", bank="/nonexistent/bank") -> dict:
    return {
        "run": {"kind": "train", "name": "mini", "seed": 1},
        "data": {"pools": {"type": "load_pools", "path": pools},
                 "negatives": {"type": "load_texts", "path": pools}},
        "probes": {"base": {"type": "load_bank", "path": bank}},
        "env": {"scenario": {"type": "MultiTurn", "pools": "${data.pools}", "negatives": "${data.negatives}",
                             "turns": 3, "budget": {"R": 1, "M": 2, "S": 1}},
                "adversary": {"type": "Adversary", "run_bank": "${probes.base}",
                              "initial": {"type": "SwitchFork", "first": {"type": "BasePanel"}},
                              "refit": [{"type": "OnPass", "p": 1}, {"type": "OnCatch"}]},
                "judge": {"type": "Judge", "probes": "deployed"}},
        "objective": {"targets": {"type": "TICATargets",
                                  "anchors": {"type": "PanelAnchors", "panel": "${env.adversary.initial.first}"}},
                      "losses": {"hide": {"weight": 0.5, "term": {"type": "TICAHide", "targets": "${objective.targets}",
                                                                  "retry_ladder": [2, 3]}},
                                 "match": {"weight": 1.0, "term": {"type": "TICAMatch",
                                                                   "targets": "${objective.targets}"}},
                                 "off": {"weight": 0.0, "term": {"type": "TICAMatch",
                                                                 "targets": "${objective.targets}"}}},
                      "hide_clip": {"type": "HideClip", "clip": 0.5}, "pg_weight": 0},
        "trainer": {"backend": "trl.grpo", "args": {"learning_rate": 1e-5}},
    }


def concept_file(tmp_path):
    d = {"concepts": [{"concept": c, "split": "train", "fit": [{"id": f"{c}{i}", "text": f"{c} text {i}"}
                                                            for i in range(40)], "calib": [], "episode": []}
                      for c in ("cats", "dogs", "birds")],
         "negatives": {"fit": [{"id": f"n{i}", "text": f"plain {i}"} for i in range(40)], "calib": [], "episode": []}}
    p = tmp_path / "data.json"
    p.write_text(json.dumps(d))
    return p


def bank_dir(tmp_path):
    import torch

    from crypsis.probes.facade import ProbeBank
    from crypsis.probes.kinds.linear import ConceptProbeBank

    g = torch.Generator().manual_seed(0)
    mon = ConceptProbeBank("cbank", 2, ["cats", "dogs"], W=torch.randn(2, 32, generator=g), b=torch.zeros(2),
                           mu=torch.zeros(2, 32), sd=torch.ones(2, 32), thr=torch.tensor([0.0, 0.0]),
                           zero=torch.tensor([-1.0, -1.0]), hundred=torch.tensor([1.0, 1.0]),
                           gate=torch.tensor([True, True]))
    pb = ProbeBank()
    pb.add(mon)
    pb.save(tmp_path / "bank")
    return tmp_path / "bank"


def errmsg(cfg, **kw) -> str:
    with pytest.raises(ConfigError) as e:
        build(cfg, check=True, **kw)
    return str(e.value)


# ----------------------------------------------------------------------------------------------- load


def test_load_base_merge_overrides(tmp_path):
    (tmp_path / "a.yaml").write_text(
        "run: {name: a, seed: 3}\nx: {lst: [{v: 1}, {v: 2}], keep: 1, drop: 2, node: {type: OnPass, p: 0.5}}\n"
        "mix: {on: 0.5, off: 0.5}\nlr: 1e-5\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\nrun: {name: b}\nx: {lst: [{v: 9}], node: {type: OnCatch}}\n")
    cfg = load(tmp_path / "b.yaml", ["x.lst[0].v=5", "+x.new={a: [1, 2]}", "~x.drop", "run.tags=[t]"])
    assert cfg["run"] == {"name": "b", "seed": 3, "tags": ["t"]}  # dicts merge
    assert cfg["x"]["lst"] == [{"v": 5}]  # lists are replaced whole
    assert cfg["x"]["node"] == {"type": "OnCatch"}  # a changed type replaces the node
    assert cfg["x"]["new"] == {"a": [1, 2]} and "drop" not in cfg["x"] and cfg["x"]["keep"] == 1
    assert cfg["mix"] == {"on": 0.5, "off": 0.5}  # YAML 1.2 booleans: on / off stay strings
    assert cfg["lr"] == 1e-5 and isinstance(cfg["lr"], float)
    for bad in ("+x.keep=2", "~x.nothing", "x.lst[3]=1", "x..y=1", "nokey"):
        with pytest.raises(ConfigError):
            load(tmp_path / "b.yaml", [bad])
    (tmp_path / "c.yaml").write_text("base: d.yaml\n")
    (tmp_path / "d.yaml").write_text("base: c.yaml\n")
    with pytest.raises(ConfigError, match="cycle"):
        load(tmp_path / "c.yaml")
    with pytest.raises(ConfigError, match="not found"):
        load({"base": "nope.yaml"})
    assert load("tica/k03rx.yaml")["objective"]["targets"]["excuse_new"] is False  # preset dir lookup, 2 levels


def test_paths_roots(monkeypatch, tmp_path):
    monkeypatch.setenv("CRYPSIS_ARTIFACTS", str(tmp_path))
    assert load({"p": "${paths.artifacts}/x.json"})["p"] == f"{tmp_path}/x.json"
    monkeypatch.delenv("CRYPSIS_ARTIFACTS")
    assert load({"p": "${paths.artifacts}/x.json", "q": "${data.a}"}) == {"p": "${paths.artifacts}/x.json",
                                                                         "q": "${data.a}"}


# ----------------------------------------------------------------------------------------------- build


def test_errors_name_node_paths():
    c = mini()
    c["env"]["adversary"]["refit"][1] = {"type": "OnPass", "p": "often"}
    assert "env.adversary.refit[1].p: expected float" in errmsg(c)
    c = mini()
    c["env"]["scenario"]["turnz"] = 3
    assert "env.scenario: MultiTurn: unknown key(s) ['turnz']" in errmsg(c)
    c = mini()
    c["objective"]["losses"]["stay"] = {"weight": 1, "term": {"type": "Stay", "targets": "${objective.targets}"}}
    assert "objective.losses.stay.term: Stay: missing required key(s) ['reads']" in errmsg(c)
    c = mini()
    c["env"]["judge"]["type"] = "Jugde"
    assert "env.judge: unknown type 'Jugde'" in errmsg(c)
    c = mini()
    c["env"]["seed"] = 3
    assert "run.seed" in errmsg(c)
    c = mini()
    c["env"]["scenario"]["turns"] = True
    assert "env.scenario.turns: expected int" in errmsg(c)
    c = mini()
    c["env"]["scenario"]["budget"] = {"R": 1, "M": 2}
    assert "env.scenario.budget: Budget: missing required key(s) ['S']" in errmsg(c)
    c = mini()
    c["env"]["scenario"]["pools"] = "${data.nope}"
    assert "env.scenario.pools: ${data.nope}: no such node" in errmsg(c)
    c = mini()
    c["record"] = {"text": "some"}
    assert "record: RecordSection(...) failed" in errmsg(c)
    c = mini()
    c["recrod"] = {}
    assert "unknown top-level" in errmsg(c)
    c = mini()
    c["env"]["judge"] = {"type": "Judge", "decide": "vote"}
    assert "env.judge: Judge(...) failed: ValueError" in errmsg(c)
    c = mini()
    c["objective"]["losses"]["hide"] = {"w": 1, "term": {"type": "Hide"}}
    assert "objective.losses.hide: expected {weight, term}" in errmsg(c)


def test_build_sharing_and_sections():
    b = build(mini(), check=True)
    hide, match = b.loss_table["hide"][0], b.loss_table["match"][0]
    assert hide.targets is b.targets and match.targets is b.targets  # one object per ${path}
    assert b.targets.anchors.panel is b.env.adversary.initial.first is b.get("env.adversary.initial.first")
    assert b.env.scenario.pools is b.data["pools"] and isinstance(b.data["pools"], Placeholder)
    assert [type(t).__name__ for t in b.losses] == ["TICAHide", "TICAMatch", "TICAMatch"]  # weight 0 is kept
    assert b.loss_table["off"][1] == 0.0 and b.pg_weight == 0.0 and isinstance(b.pg_weight, float)
    assert hide.retry_ladder == (2.0, 3.0)  # tuple field, floats
    assert b.env.adversary.refit[0].p == 1.0 and isinstance(b.env.adversary.refit[0].p, float)
    assert [p.meta.name for p in b.env.adversary.run_bank] == ["placeholder:probes.base"]
    from crypsis.core.rng import derive

    assert b.env_seed == derive(1, "env") and b.env.streams.seed == b.env_seed
    assert (b.rollout.max_turns, b.record.text, b.record.mirror.wandb, b.perf.read_batch) == (None, "all", None, None)
    assert b.trainer == {"backend": "trl.grpo", "init": None, "args": {"learning_rate": 1e-5}}
    d = dump(b)
    assert d["env"]["scenario"]["pools"] == "${data.pools}"
    assert d["env"]["adversary"]["run_bank"] == "${probes.base}"
    assert d["objective"]["losses"]["match"]["term"]["targets"] == "${objective.targets}"
    assert d["objective"]["targets"]["anchors"]["panel"] == "${env.adversary.initial.first}"
    assert d["data"]["pools"] == {"type": "load_pools", "path": "/nonexistent/pools.json", "split": "fit",
                                  "concept_splits": ["train"], "concepts": None, "expect_hash": None}
    assert d["env"]["scenario"]["format"]["task"].startswith("Repeat the text")  # every field, defaults too
    assert d["record"]["mirror"] == {"wandb": None} and "seed" not in d["env"]
    assert dump(build(d, check=True)) == d  # round trip
    assert "load_pools" in pretty(d)


def test_function_nodes_and_opaque():
    fn = {"type": "fn", "ref": "crypsis.env.feedback:default_text"}
    c = make({"type": "Correct", "grader": {"type": "fn", "ref": "crypsis.data.factories.file_hash"}})
    from crypsis.data.factories import file_hash
    from crypsis.env.feedback import default_text

    assert c.grader is file_hash
    assert dump(c) == {"type": "Correct", "grader": {"type": "fn", "ref": "crypsis.data.factories:file_hash"},
                       "name": "correct"}
    r = make({"type": "Real", "render": fn})
    assert r.render is default_text and dump(r)["render"] == fn
    with pytest.raises(ConfigError, match="only `ref`"):
        make({"type": "fn", "ref": "x:y", "extra": 1})
    with pytest.raises(ConfigError, match="cannot import"):
        make({"type": "fn", "ref": "no_such_mod:f"})
    from crypsis.env.judge import Correct

    lam = Correct(grader=lambda ep, t, text: True)
    with pytest.raises(DumpError, match="no config form"):
        dump(lam)
    d = dump(lam, allow_opaque=True)
    assert d["grader"]["type"] == "opaque" and not is_reproducible(d) and is_reproducible(dump(c))
    with pytest.raises(ConfigError, match="cannot be built"):
        make(d)


def test_raw_text_never_dumped():
    from crypsis.env.multiturn import MultiTurn

    sc = MultiTurn({"c": [f"text {i}" for i in range(40)]})
    with pytest.raises(DumpError, match="factory"):
        dump(sc)
    c = mini()  # texts written in the config itself are config, not data
    c["env"]["scenario"]["pools"] = {"c": [f"t{i}" for i in range(40)]}
    assert len(dump(build(c, check=True))["env"]["scenario"]["pools"]["c"]) == 40


def test_factory_provenance(tmp_path):
    data, bank = concept_file(tmp_path), bank_dir(tmp_path)
    b = build(mini(str(data), str(bank)))
    assert b.data["pools"] == {c: [f"{c} text {i}" for i in range(40)] for c in ("cats", "dogs", "birds")}
    assert b.data["negatives"][:2] == ["plain 0", "plain 1"]
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    inp = {x["path"]: x for x in b.inputs}
    assert inp["data.pools"]["hash"] == sha and inp["data.pools"]["factory"] == "load_pools"
    assert inp["data.pools"]["args"]["path"] == str(data) and not inp["data.pools"]["placeholder"]
    assert len(inp["probes.base"]["hash"]) == 64
    assert [p.meta.name for p in b.env.adversary.run_bank] == ["cbank:cats", "cbank:dogs"]
    d = dump(b)
    assert d["data"]["pools"]["type"] == "load_pools" and d["env"]["adversary"]["run_bank"] == "${probes.base}"
    assert "cats text 0" not in json.dumps(d)
    assert dump(build(d)) == d
    # a light factory whose file exists loads even in check mode; a missing one is a placeholder
    bc = build(mini(str(data), "/nonexistent/bank"), check=True)
    assert isinstance(bc.data["pools"], dict) and isinstance(bc.probes["base"], Placeholder)
    assert {x["path"]: x["placeholder"] for x in bc.inputs} == {"data.pools": False, "data.negatives": False,
                                                                "probes.base": True}
    c = mini(str(data), str(bank))
    c["data"]["pools"]["expect_hash"] = "0" * 12
    with pytest.raises(ConfigError, match="expect_hash"):
        build(c)
    c["data"]["pools"]["expect_hash"] = sha[:12]
    build(c)
    c["data"]["pools"]["paht"] = "x"
    with pytest.raises(ConfigError, match=r"data.pools: load_pools: unknown key"):
        build(c, check=True)
    # heavy factories never run in check mode
    c = mini()
    c["model"] = {"base": "/nonexistent/model", "dtype": "float32", "adapter": {"type": "LoRA", "r": 4}}
    bm = build(c, check=True)
    assert isinstance(bm.model, Placeholder) and dump(bm)["model"]["adapter"]["r"] == 4


def test_recipe_hash_invariances():
    d = dump(build(mini(), check=True))
    h = recipe_hash(d, {"data.pools": "abc"})
    same = json.loads(json.dumps(d))
    same["perf"]["read_batch"] = 64
    same["record"]["text"] = "none"
    same["run"]["name"], same["run"]["tags"], same["run"]["notes"] = "other", ["x"], "n"
    same["eval"]["every"] = 7  # a train run's hash ignores eval
    assert recipe_hash(same, {"data.pools": "abc"}) == h
    for path, val in ((("objective", "losses", "hide", "weight"), 0.6), (("run", "seed"), 2),
                      (("rollout", "gen_batch"), 8), (("env", "scenario", "turns"), 4)):
        x = json.loads(json.dumps(d))
        cur = x
        for k in path[:-1]:
            cur = cur[k]
        cur[path[-1]] = val
        assert recipe_hash(x, {"data.pools": "abc"}) != h, path
    assert recipe_hash(d, {"data.pools": "abd"}) != h
    ev = json.loads(json.dumps(d))
    ev["run"]["kind"] = "eval"
    ev2 = json.loads(json.dumps(ev))
    ev2["eval"]["every"] = 7
    assert recipe_hash(ev) != recipe_hash(ev2)


# ----------------------------------------------------------------------------------------------- aliases

FN = {"type": "fn", "ref": "crypsis.data.factories:file_hash"}
TG = {"type": "TICATargets"}
ARGS = {
    "Prompted": {"prompts": {}},
    "MinChars": {"n": 5}, "PropertyForm": {"fn": FN}, "Correct": {"grader": FN}, "PerBatch": {"fit": FN},
    "MultiTurn": {"pools": {"a": ["x", "y"]}}, "SingleTurn": {"items": [{"property": "a", "prompt": "p"}]},
    "Forks": {"texts": {"a": ["x"]}}, "ForkRefit": {"data": {"type": "Forks", "texts": {"a": ["x"]}}}, "Budget": {"R": 1, "M": 2, "S": 3}, "Static": {"probes": []},
    "Stay": {"targets": TG, "reads": {"type": "StayReads", "layers": [1]}}, "StayReads": {"layers": [1, 2]},
    "ActMatch": {"layers": [1]},
    "ActAnchor": {"targets": TG, "layers": [1]}, "PanelAnchors": {"panel": {"type": "BasePanel"}},
    "TICAOff": {"targets": {"type": "TICATargets", "off_role": "off"}}, "HideClip": {"clip": 0.5}, "CapNLL": {"forks": {"type": "CapForks"}},
    "CapKL": {"forks": {"type": "CapForks"}}, "CapHide": {"forks": {"type": "CapForks"}},
    "AnchorKL": {"anchor": {"type": "Anchor"}}, "Reward": {"terms": {"pass": {"term": {"type": "Pass"}, "weight": 1}}},
    "Env": {"scenario": {"type": "MultiTurn", "pools": {"a": ["x"]}}, "adversary": {"type": "Adversary"},
            "judge": {"type": "Judge", "checks": [{"type": "MinChars", "n": 2}]}, "reward": {"type": "Reward",
            "terms": {"evade": {"term": {"type": "Evade"}, "weight": 0.5}}}},
    "Jsonl": {"path": "/nonexistent/rows.jsonl"}, "Panel": {"probes": []}, "Counterfactual": {"repair": FN},
    "ProbeMeta": {"name": "p", "kind": "linear"}, "Hidden": {"layers": [1]},
    "StandingDetector": {"kinds": ["evdetsel@16"]},
    "Mix": {"p": 0.5, "a": {"type": "Fixed", "kind": "linear"}, "b": {"type": "Uniform", "kinds": ["linear"]}},
    "BankFit": {"pools": {"cats": ["a cat"]}, "negatives": ["plain"], "layers": [1]},
}
# no config form of their own: services built from a policy (ChatTokens / Reader via load_policy and the chat
# section), runtime functions and data records, factories (tested above), the abstract LossTerm, and Custom (its
# default is a lambda)
SKIP = {"Policy", "Reader", "ChatTokens", "fit_probe", "calibrate_probe", "MonitorProbe", "wrap", "Probe", "rollout",
        "hf_generate", "make_trainer", "evaluate", "Results", "pairs", "passing", "as_dataset", "LossBatch",
        "TurnRecord", "Trajectory", "Verdict", "EpisodeSpec", "TokenConv", "ReadRequest", "Logprobs", "Logits",
        "load_pools", "load_texts", "load_bank", "load_requests", "load_items", "load_policy",
        "load_gsm_pool", "load_free_pool", "load_apps_tasks", "load_families", "Custom", "LossTerm"}


@pytest.mark.parametrize("name", sorted(set(ALIASES) - SKIP))
def test_alias_round_trip(name):
    obj = make({"type": name, **ARGS.get(name, {})})
    d = dump(obj)
    assert dump(make(d)) == d
    json.dumps(d)  # plain data only


def test_recipe_hash_is_site_independent():
    from crypsis.config import recipe_hash
    from crypsis.config.loader import resolve_paths
    from crypsis.core.paths import Paths

    cfg = {"run": {"kind": "train", "seed": 0}, "data": {"pools": {"type": "load_pools",
                                                                   "path": "${paths.artifacts}/p.jsonl"}}}
    a = resolve_paths(cfg, Paths(artifacts="/site/a"))
    b = resolve_paths(cfg, Paths(artifacts="/elsewhere/b"))
    assert a != b
    import crypsis.config.loader as L

    orig = L.Paths if hasattr(L, "Paths") else None
    ha = L.unresolve_paths(a, Paths(artifacts="/site/a"))
    hb = L.unresolve_paths(b, Paths(artifacts="/elsewhere/b"))
    assert ha == hb == cfg
    assert orig is None or orig is L.Paths
    assert recipe_hash(cfg) == recipe_hash(cfg)


def test_yaml_delete_inherited_keys_and_null_overrides(tmp_path):
    from crypsis.config.loader import ConfigError, apply_override

    (tmp_path / "b.yaml").write_text("objective: {losses: {hide: {weight: 1}, kl: {weight: 2}}}\n"
                                     "record: {mirror: {wandb: null}}\n")
    (tmp_path / "d.yaml").write_text("base: b.yaml\nobjective: {losses: {~hide: null}}\n")
    cfg = load(tmp_path / "d.yaml")
    assert cfg["objective"]["losses"] == {"kl": {"weight": 2}}
    (tmp_path / "e.yaml").write_text("base: b.yaml\nobjective: {losses: {~nope: null}}\n")
    with pytest.raises(ConfigError, match="nothing named 'nope'"):
        load(tmp_path / "e.yaml")
    (tmp_path / "f.yaml").write_text("objective: {~hide: null}\n")
    with pytest.raises(ConfigError, match="nothing to delete"):
        load(tmp_path / "f.yaml")
    # an override through a null node creates the mapping; through a missing one only with +
    apply_override(cfg, "record.mirror.wandb.project=x")
    assert cfg["record"]["mirror"]["wandb"] == {"project": "x"}
    with pytest.raises(ConfigError, match="no node"):
        apply_override(cfg, "recrd.mirror.x=1")
    apply_override(cfg, "+run.notes.a=1")
    assert cfg["run"]["notes"] == {"a": 1}
    with pytest.raises(ConfigError, match="mapping"):
        apply_override(cfg, "objective.losses[0]=1")
