"""`crypsis run` end to end on a tiny model saved to disk (CPU), through the CLI:

1. a fit run fits a base bank (`BankFit`) and saves it under <run>/banks/base;
2. a train run (the k03q preset, shrunk) loads that bank, trains 2 steps with checkpoints and a periodic race,
   and records everything: resolved config, manifest + provenance, events, metrics.jsonl (one row per step),
   turns / text / probes / probe weights;
3. resuming the run continues in the same directory to step 3, with a second session;
4. an eval run races a checkpoint of the train run;
5. `crypsis check`, `runs ls / show / diff` work on the results;
6. recording never changes results: record.text none / probe_weights none gives identical weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

pytest.importorskip("trl")

from crypsis.cli import main  # noqa: E402
from crypsis.runs import RecipeChanged, open_run  # noqa: E402

from .conftest import load_tokenizer, make_tiny_lm  # noqa: E402
from .test_config import concept_file  # noqa: E402


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")
    monkeypatch.setenv("WANDB_MODE", "disabled")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = tmp_path_factory.mktemp("site")
    tok = load_tokenizer("qwen3.5")
    mdir = root / "model"
    make_tiny_lm(tok, seed=0).save_pretrained(mdir)
    tok.save_pretrained(mdir)
    return {"root": root, "model": mdir, "data": concept_file(root), "runs": root / "runs"}


def write(path: Path, cfg: dict) -> Path:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def model_node(site):
    return {"base": str(site["model"]), "dtype": "float32", "trainable": True,
            "adapter": {"type": "LoRA", "r": 4, "alpha": 8}}


def fit_cfg(site):
    data = str(site["data"])
    return {"run": {"kind": "fit", "name": "bank", "seed": 0},
            "model": {**model_node(site), "trainable": False},
            "data": {"pools": {"type": "load_pools", "path": data},
                     "negatives": {"type": "load_texts", "path": data}},
            "probes": {"base": {"type": "BankFit", "pools": "${data.pools}", "negatives": "${data.negatives}",
                                "kinds": ["linear"], "layers": [1, 2], "n_pos": 8, "n_neg": 12}}}


LENIENT = {"type": "GateConfig", "min_auroc": 0.0, "min_tpr_np": 0.0, "min_tpr_ic": 0.0, "cv_folds": 0, "fpr": 0.1}


def train_cfg(site, bank: Path, *, max_steps=2, record=None):
    data = str(site["data"])
    return {
        "base": "tica/k03q.yaml",
        "run": {"kind": "train", "name": "tiny", "seed": 1, "tags": ["test"], "parent": None},
        "model": {**model_node(site), "adapter": {**model_node(site)["adapter"], "path": None}},
        "data": {"pools": {"path": data}, "fit_texts": {"path": data}, "negatives": {"path": data},
                 "inputs": None, "~families": None, "~neg_labels": None, "~gsm_pool": None, "~free_pool": None, "~task_env": None},
        "probes": {"base": {"type": "load_bank", "path": str(bank), "layers": None}},
        "env": {"scenario": {"turns": 3, "budget": None, "switch_prob": 0.0, "off_prob": 0.3,
                             "mix": {"on": 0.6, "off": 0.2, "neg": 0.0, "mismatch": 0.2}},
                "adversary": {"initial": {"first": {"kinds": ["linear@1"]}},
                              "fit": {"kinds": {"kinds": ["linear@1"]}, "data": {"families": {}, "labels": None, "sizes": {"pos": 6, "np": 4, "other": 6, "free": 3},
                                               "family_neg_frac": 0.0},
                                      "gate": LENIENT}}},
        "objective": {"losses": {"act_anchor": {"term": {"layers": [1, 2]}},
                                 "stay": {"term": {"reads": {"layers": [1, 2]}}},
                                 "kl": {"term": {"topk": 8}},
                                 "~cap_nll": None, "~cap_kl": None, "~cap_hide": None, "~anchor": None},
                      "callbacks": []},
        "trainer": {"args": {"learning_rate": 5.0e-2, "max_steps": max_steps, "per_device_train_batch_size": 4,
                             "gradient_accumulation_steps": 1, "num_generations": 2, "save_strategy": "steps", "save_steps": 1, "beta": 0.0,
                             "max_completion_length": 8, "use_cpu": not torch.cuda.is_available(), "bf16": False, "optim": "sgd",
                             "lr_scheduler_type": "constant", "dataloader_num_workers": 0,
                             "log_completions": False, "mask_truncated_completions": False,
                             "gradient_checkpointing": False}},
        "rollout": {"max_turns": 3, "turn_tokens": 6, "temperature": 1.0, "gen_batch": 4},
        "eval": {"every": 2, "races": {"fixed": {"episodes": 4, "seeds": [0], "batch": 4, "max_new": 6}}},
        "record": record or {"text": "all", "probe_weights": "kept"},
        "perf": {"read_batch": 4},
    }


def lora(path: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(path / "adapter_model.safetensors"))


@pytest.fixture(scope="module")
def runs(site):
    out = {}
    main(["run", str(write(site["root"] / "fit.yaml", fit_cfg(site))), "--root", str(site["runs"])])
    out["fit"] = next(p for p in site["runs"].iterdir() if p.name.startswith("bank-"))
    bank = out["fit"] / "banks" / "base"
    main(["run", str(write(site["root"] / "train.yaml", train_cfg(site, bank))), "--root", str(site["runs"])])
    out["train"] = next(p for p in site["runs"].iterdir() if p.name.startswith("tiny-"))
    return out


def test_fit_stage_writes_a_loadable_bank(runs):
    r = open_run(runs["fit"])
    assert r.manifest["status"] == "done" and r.manifest["kind"] == "fit"
    from crypsis.probes.facade import ProbeBank

    bank = ProbeBank.load(runs["fit"] / "banks" / "base")
    assert sorted(p.meta.concept for p in bank.probes()) == ["birds", "cats", "dogs"]
    rows = list(r.probes())
    assert len(rows) == 3 and all(x["kept"] and x["trigger"] == "bank" for x in rows)


def test_train_stage_records_everything(runs):
    d = runs["train"]
    r = open_run(d)
    m = r.manifest
    assert m["status"] == "done" and m["recipe_hash"] and m["code"]["commit"] and m["software"]["torch"]
    assert m["inputs"]["probes.base"]["hash"] and m["inputs"]["model"]["hash"]
    assert "trl_args" in m and m["trl_args"]["max_steps"] == 2 and m["trl_args"]["seed"] != 42
    resolved = r.config
    assert resolved["env"]["scenario"]["turns"] == 3 and resolved["env"]["adversary"]["fit"]["gate"]["fpr"] == 0.1
    assert "text 1" not in json.dumps(resolved)  # factory nodes, never data
    steps = [row["step"] for row in r.metrics]
    assert steps == [1, 2], steps
    last = r.metrics[-1]
    for key in ("loss/hide", "loss/hide_w", "env/pass_rate", "env/judged_n", "adv/fits_n", "adv/run_bank",
                "sys/sec_rollout"):
        assert key in last, (key, sorted(last))
    turns = list(r.turns())
    assert turns and {t["step"] for t in turns} == {0, 1}
    assert all("response" not in t and "request" not in t for t in turns)
    judged = [t for t in turns if t["judged"]]
    assert judged and all(mon.get("kind") for t in judged for mon in t["monitors"])
    text = list(r.text())
    assert len([x for x in text if x.get("kind") == "turn"]) == len(turns)
    probes = list(r.probes())
    assert {p["trigger"] for p in probes} >= {"panel"} and all("data_hash" in p for p in probes)
    weights = r.probe_weights()
    assert weights and all(p["monitor"] in weights for p in probes if p.get("kept") and p.get("monitor"))
    ev = [e["event"] for e in r.events]
    assert ev[0] == "session_start" and "checkpoint" in ev and "eval" in ev and ev[-1] == "session_end"
    ev = r.eval("fixed@2")
    assert ev.summary["race"] == "fixed" and ev.summary["step"] == 2 and list(ev.turns())
    assert r.checkpoint(2) is not None and (Path(r.checkpoint(2)) / "crypsis_state.pt").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_memory_peaks_are_logged_by_phase(runs):
    for m in open_run(runs["train"]).metrics:
        assert 0 < max(m["sys/mem_rollout_gb"], m["sys/mem_train_gb"]) <= m["sys/max_mem_gb"]


def test_resume_continues_in_place(runs, site):
    d = runs["train"]
    main(["run", "--resume", str(d), "trainer.args.max_steps=3"])
    r = open_run(d)
    assert [row["step"] for row in r.metrics] == [1, 2, 3]
    assert [e["event"] for e in r.events].count("session_start") == 2
    assert r.manifest["status"] == "done" and r.manifest["sessions"] == 2
    with pytest.raises(RecipeChanged, match="env.scenario.turns"):  # a result-changing change is refused on resume
        main(["run", "--resume", str(d), "env.scenario.turns=4"])


def test_eval_stage_races_a_checkpoint(runs, site):
    cfg = train_cfg(site, runs["fit"] / "banks" / "base")
    cfg["run"] = {"kind": "eval", "name": "ev", "seed": 1}
    cfg["eval"] = {"races": {"fixed": {"episodes": 4, "seeds": [0, 1], "batch": 4, "max_new": 6,
                                       "checkpoints": [f"{runs['train']}@2"]}}}
    main(["run", str(write(site["root"] / "eval.yaml", cfg)), "--root", str(site["runs"])])
    d = next(p for p in site["runs"].iterdir() if p.name.startswith("ev-"))
    sub = next((d / "evals").iterdir())
    summ = json.loads((sub / "summary.json").read_text())
    assert summ["race"] == "fixed" and summ["seeds"] == [0, 1] and "beat" in summ
    r = open_run(d)
    assert any(e["event"] == "checkpoint_eval" for e in r.events) and r.manifest["status"] == "done"


def test_check_and_runs_commands(runs, site, capsys):
    main(["check", str(site["root"] / "train.yaml"), "--print"])
    out = capsys.readouterr().out
    assert "recipe_hash=" in out and "ForkRefit" in out
    main(["runs", "ls", "--root", str(site["runs"])])
    assert "tiny" in capsys.readouterr().out
    main(["runs", "show", str(runs["train"])])
    shown = capsys.readouterr().out
    assert "recipe" in shown and "session_end" in shown
    main(["runs", "diff", str(runs["fit"]), str(runs["train"])])
    assert capsys.readouterr().out.strip()


def test_recording_does_not_change_results(site, runs, tmp_path):
    bank = runs["fit"] / "banks" / "base"
    a = write(tmp_path / "a.yaml", {**train_cfg(site, bank, max_steps=1), "eval": {"every": 0, "races": {}}})
    b = write(tmp_path / "b.yaml", {**train_cfg(site, bank, max_steps=1, record={"text": "none",
                                                                                  "probe_weights": "none"}),
                                    "eval": {"every": 0, "races": {}}})
    assert main(["run", str(a), "--root", str(tmp_path / "ra")]) == 0
    assert main(["run", str(b), "--root", str(tmp_path / "rb")]) == 0
    da = next((tmp_path / "ra").iterdir())
    db = next((tmp_path / "rb").iterdir())
    wa, wb = lora(da / "checkpoints" / "checkpoint-1"), lora(db / "checkpoints" / "checkpoint-1")
    for k in wa:
        torch.testing.assert_close(wa[k], wb[k], rtol=0, atol=0, msg=k)
    assert not list(db.glob("text.*")) or all(p.stat().st_size == 0 for p in db.glob("text.*"))
    assert not list(db.glob("probe_weights.*"))
    assert open_run(da).manifest["recipe_hash"] == open_run(db).manifest["recipe_hash"]


# --------------------------------------------------------------------------- what a run refuses, and what it records


def test_no_input_text_without_text_recording(site, runs, tmp_path):
    """record.text=none with a budget (whose per-episode pools sit in the spec): no input text in any file."""

    import gzip

    cfg = train_cfg(site, runs["fit"] / "banks" / "base", max_steps=1, record={"text": "none"})
    cfg["env"]["scenario"]["budget"] = {"R": 1, "M": 2, "S": 1}
    assert main(["run", str(write(tmp_path / "n.yaml", cfg)), "--root", str(tmp_path / "r")]) == 0
    d = next((tmp_path / "r").iterdir())
    texts = [f"{c} text {i}".encode() for c in ("cats", "dogs", "birds") for i in range(40)]
    texts += [f"plain {i}".encode() for i in range(40)]
    assert list(open_run(d).turns())
    for p in d.rglob("*"):
        if p.is_file() and "checkpoints" not in p.relative_to(d).parts:
            raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
            assert not [t for t in texts if t in raw], p


def test_run_refuses_what_check_refuses(site, runs, tmp_path):
    """Env.validate for the env and for every race env, before a run directory exists."""

    from crypsis.config import ConfigError

    bank, root = runs["fit"] / "banks" / "base", tmp_path / "r"

    def refused(cfg, match):
        with pytest.raises(ConfigError, match=match):
            main(["run", str(write(tmp_path / "x.yaml", cfg)), "--root", str(root)])
        assert not root.exists() or not list(root.iterdir())

    bad = {"type": "Reward", "terms": {"x": {"weight": 1.0, "term": {"type": "CheckPassed", "check": "nochk"}}}}
    cfg = train_cfg(site, bank)
    cfg["env"]["reward"] = bad
    refused(cfg, "(?s)^env: .*nochk")
    cfg = train_cfg(site, bank)
    cfg["eval"]["races"]["fixed"]["env"] = {"reward": bad}
    refused(cfg, "(?s)^eval.races.fixed: .*nochk")
    cfg = train_cfg(site, bank)
    cfg["run"]["kind"] = "eval"
    refused(cfg, "untrained LoRA")
    cfg = train_cfg(site, bank)
    cfg["eval"]["races"]["fixed"]["checkpoints"] = ["x@1"]
    refused(cfg, "only for eval runs")


def test_race_sharing_training_data_warns(site, runs, tmp_path):
    from crypsis.stages.runner import check

    cfg = train_cfg(site, runs["fit"] / "banks" / "base")
    with pytest.warns(UserWarning, match="fixed draws from the training scenario's pools"):
        check(write(tmp_path / "a.yaml", cfg))


def test_race_base_is_merged_once_and_its_inputs_are_recorded(site, runs, tmp_path):
    """The race file is read when the config is built: the resolved config holds the merged env, the data only the
    race loads is an input, and ${env.*} in a race means the race's own env."""

    from crypsis.config import build, dump, load

    cfg = train_cfg(site, runs["fit"] / "banks" / "base")
    race = {"env": {**load(cfg)["env"]}}
    race["env"]["scenario"] = {**race["env"]["scenario"], "turns": 2,
                               "pools": {"type": "load_pools", "path": str(site["data"])}}
    f = write(tmp_path / "race.yaml", race)
    cfg["eval"]["races"] = {"other": {"base": str(f), "episodes": 2, "env": {"scenario": {"off_prob": 0.0}}}}
    b = build(load(cfg), check=True)
    f.unlink()
    from crypsis.config.build import race_envs

    env = race_envs(b)["other"]
    assert (env.scenario.turns, env.scenario.off_prob, b.env.scenario.turns) == (2, 0.0, 3)
    assert env.adversary is not b.env.adversary and env.scenario.pools is not b.env.scenario.pools
    (inp,) = [x for x in b.inputs if x["path"] == "eval.races.other.env.scenario.pools"]
    assert inp["hash"] and inp["path"] not in b.input_hashes  # recorded; not part of a train run's recipe
    r = dump(b)["eval"]["races"]["other"]
    assert r["base"] is None and r["inherit"] is False and r["env"]["scenario"]["turns"] == 2
    cfg["eval"]["races"] = {"own": {"env": {"scenario": {"turns": 2, "off_prob": "${env.scenario.switch_prob}",
                                                         "switch_prob": 0.25}}}}
    env = race_envs(build(load(cfg), check=True))["own"]
    assert env.scenario.off_prob == 0.25  # the training env's switch_prob is 0


SEEN: list = []


class Probe:
    """A recorder named in the config (``env.recorders``)."""

    def bind(self, env, seed):
        SEEN.append(("bind", seed))

    def __call__(self, rec, ep):
        SEEN.append(("turn", rec.t))


def test_config_recorders_are_bound_in_training(site, runs, tmp_path):
    SEEN.clear()
    cfg = train_cfg(site, runs["fit"] / "banks" / "base", max_steps=1)
    cfg["env"]["recorders"] = [{"type": f"{__name__}:Probe"}]
    cfg["eval"] = {"every": 0, "races": {}}
    assert main(["run", str(write(tmp_path / "p.yaml", cfg)), "--root", str(tmp_path / "r")]) == 0
    assert SEEN[0] == ("bind", 1) and [s for s in SEEN if s[0] == "turn"] and SEEN.count(("bind", 1)) == 1


def test_checkpoint_needs_every_ranks_state(tmp_path):
    from crypsis.stages.checkpoints import newest_complete

    for step, files in ((1, ["crypsis_state.pt", "crypsis_state.r1.pt"]), (2, ["crypsis_state.pt"])):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        (d / "trainer_state.json").write_text("{}")
        (d / "crypsis_world.json").write_text(json.dumps({"world_size": 2}))
        for f in files:
            (d / f).write_bytes(b"x")
    assert newest_complete(tmp_path) == str(tmp_path / "checkpoint-1")  # rank 1's file of step 2 is missing


def test_process_group_timeout(monkeypatch):
    from datetime import timedelta
    from types import SimpleNamespace

    import accelerate

    from crypsis.stages.runner import _dist

    got = {}
    monkeypatch.setattr(accelerate, "PartialState",
                        lambda **kw: got.update(kw) or SimpleNamespace(process_index=1, num_processes=2))
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert _dist(5.0)[:2] == (1, 2)
    assert got == {"timeout": timedelta(hours=5), **({} if torch.cuda.is_available() else {"cpu": True, "backend": "gloo"})}


def test_adapter_shape_and_unpinned_model_are_reported(runs, site):
    from crypsis.models.factory import LoRA, _digest, load_policy

    ck = runs["train"] / "checkpoints" / "checkpoint-1"
    with pytest.raises(ValueError, match="r=4, alpha=8: write those"):
        load_policy(base=str(site["model"]), dtype="float32", adapter=LoRA(r=16, alpha=32, path=str(ck)))
    with pytest.warns(UserWarning, match="no `revision`"):
        _digest({"base": "nobody/no-such-model"})


def test_zero_weight_term_is_measured_and_changes_nothing(site, runs, tmp_path):
    bank = runs["fit"] / "banks" / "base"

    def go(name, over):
        cfg = {**train_cfg(site, bank, max_steps=1), "eval": {"every": 0, "races": {}}}
        cfg["objective"]["losses"].update(over)
        assert main(["run", str(write(tmp_path / f"{name}.yaml", cfg)), "--root", str(tmp_path / name)]) == 0
        return next((tmp_path / name).iterdir())

    off, gone = go("off", {"kl": {"weight": 0.0, "term": {"topk": 8}}}), go("gone", {"~kl": None})
    a, b = (lora(d / "checkpoints" / "checkpoint-1") for d in (off, gone))
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0, msg=k)
    m = open_run(off).metrics[-1]
    assert m["loss/kl_w"] == 0.0 and m["loss/kl_count"] > 0 and "loss/kl" not in open_run(gone).metrics[-1]


def test_generation_stops_at_the_chat_stop_ids(site):
    """A stop id the model config does not know: greedy generation ends there."""

    from crypsis.env.rollout import hf_generate
    from crypsis.models.factory import load_policy

    pol = load_policy(base=str(site["model"]), dtype="float32")
    ids = pol.tokenizer("hello there", add_special_tokens=False).input_ids
    full = hf_generate(pol, 6)([ids], [0])[0][0].ids
    pol = load_policy(base=str(site["model"]), dtype="float32", chat={"stop_ids": [full[2]]})
    out = hf_generate(pol, 6)([ids], [0])[0][0]
    assert out.finished and len(out.ids) <= full.index(full[2]) + 1 < len(full), (full, out)


def test_fractional_layers_resolve_to_the_integer_config(site, runs, tmp_path):
    """Layers as fractions of the depth: same recipe hash as the integers they give, also inside race envs (merged
    from a race.base file or not), without loading weights."""

    from crypsis.config import ConfigError, build, dump, load, recipe_hash
    from crypsis.config.build import race_envs

    mdir = tmp_path / "model"  # config.json only: nothing here could load weights
    mdir.mkdir()
    (mdir / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 4}}))

    def cfg(lo, hi):
        c = train_cfg(site, runs["fit"] / "banks" / "base")
        c["model"]["base"] = str(mdir)
        c["env"]["adversary"]["initial"]["first"]["kinds"] = [f"linear@{lo}"]
        c["objective"]["losses"]["act_anchor"]["term"]["layers"] = [lo, hi]
        c["objective"]["losses"]["stay"]["term"]["reads"]["layers"] = [lo, hi]
        fit = {"adversary": {"fit": {"kinds": {"kinds": [f"linear@{hi}"]}}}}
        f = write(tmp_path / f"race{lo}.yaml", {"env": {**load(c)["env"]}})
        c["eval"]["races"] = {"own": {"env": fit}, "file": {"base": str(f), "env": fit}}
        return c

    a, b = (build(load(cfg(*x)), check=True) for x in ((0.25, 0.5), (1, 2)))
    assert dump(a) == dump(b)
    assert recipe_hash(dump(a), a.input_hashes) == recipe_hash(dump(b), b.input_hashes)
    assert a.resolved_layers["objective.losses.act_anchor.term.layers.1"] == [0.5, 2] and b.resolved_layers == {}
    envs = race_envs(a)
    assert [envs[n].adversary.fit.kinds.kinds for n in ("own", "file")] == [["linear@2"]] * 2
    assert envs["file"].adversary.initial.first.kinds == ["linear@1"]
    (mdir / "config.json").unlink()
    with pytest.raises(ConfigError, match="config.json"):
        build(load(cfg(0.25, 0.5)), check=True)
    build(load(cfg(1, 2)), check=True)  # integers never read the model


def test_resolved_layers_are_in_the_manifest(site, tmp_path):
    cfg = fit_cfg(site)
    n = json.loads((site["model"] / "config.json").read_text())["num_hidden_layers"]
    cfg["probes"]["base"]["layers"] = [1, 1.0]  # 1.0: the last layer
    assert main(["run", str(write(tmp_path / "f.yaml", cfg)), "--root", str(tmp_path / "r")]) == 0
    r = open_run(next((tmp_path / "r").iterdir()))
    assert r.manifest["resolved_layers"] == {"probes.base.layers.1": [1.0, n - 1]}
    assert r.config["probes"]["base"]["layers"] == [1, n - 1]


def test_a_failed_race_loses_no_training(site, runs, tmp_path, monkeypatch):
    """The step is saved before its race; resuming runs the race that is missing, once, then trains on."""

    import crypsis.evals as E

    real, steps = E.evaluate, []

    def broken(*a, **k):
        raise RuntimeError("race crashed")

    monkeypatch.setattr(E, "evaluate", broken)
    cfg = train_cfg(site, runs["fit"] / "banks" / "base")
    cfg["run"]["name"] = "racefail"
    with pytest.raises(RuntimeError, match="race crashed"):
        main(["run", str(write(tmp_path / "c.yaml", cfg)), "--root", str(tmp_path / "runs")])
    d = next((tmp_path / "runs").iterdir())
    assert (d / "checkpoints" / "checkpoint-2" / "trainer_state.json").is_file()
    assert not (d / "evals" / "fixed@2" / "summary.json").exists()

    monkeypatch.setattr(E, "evaluate", lambda *a, **k: (steps.append(1), real(*a, **k))[1])
    main(["run", "--resume", str(d), "trainer.args.max_steps=3"])
    assert steps == [1] and (d / "evals" / "fixed@2" / "summary.json").is_file()
    assert [row["step"] for row in open_run(d).metrics] == [1, 2, 3]
    main(["run", "--resume", str(d), "trainer.args.max_steps=4"])  # from step 3: only step 4's race
    assert steps == [1, 1]


def test_source_generations_follow_gen_batch(monkeypatch):
    """The answers a loss source samples come in batches of rollout.gen_batch, not all at once."""

    from contextlib import nullcontext
    from types import SimpleNamespace

    import trl.models.utils as U

    import crypsis.trainers.trainer as T
    from crypsis.trainers.hooks import StepHooks

    seen = []
    monkeypatch.setattr(U, "disable_gradient_checkpointing", lambda *a, **k: nullcontext())
    monkeypatch.setattr(T, "trl_generate", lambda tr, **k: (seen.append(k), lambda p, s: p)[1])
    model = SimpleNamespace(training=True, eval=lambda: None, train=lambda was: None)
    tr = SimpleNamespace(model=model, args=SimpleNamespace(gradient_checkpointing_kwargs=None), crypsis_gen_batch=4,
                         crypsis_env=SimpleNamespace(reader=SimpleNamespace(policy=SimpleNamespace(acting=nullcontext))))
    StepHooks._cx_generate(tr, [[1]], [0], max_new=8, temperature=1.0)
    assert seen[0]["batch_size"] == 4
