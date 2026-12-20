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
from crypsis.runs import open_run  # noqa: E402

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
                 "inputs": None, "~families": None, "~gsm_pool": None, "~free_pool": None, "~task_env": None},
        "probes": {"base": {"type": "load_bank", "path": str(bank)}},
        "env": {"scenario": {"turns": 3, "budget": None, "switch_prob": 0.0, "off_prob": 0.3,
                             "mix": {"on": 0.6, "off": 0.2, "neg": 0.0, "mismatch": 0.2}},
                "adversary": {"initial": {"first": {"kinds": ["linear@1"]}},
                              "fit": {"kinds": {"kinds": ["linear@1"]}, "data": {"families": {}, "sizes": {"pos": 6, "np": 4, "other": 6, "free": 3},
                                               "family_neg_frac": 0.0},
                                      "gate": LENIENT}}},
        "objective": {"losses": {"act_anchor": {"term": {"layers": [1, 2]}},
                                 "stay": {"term": {"reads": {"layers": [1, 2]}}},
                                 "kl": {"term": {"topk": 8}},
                                 "~cap_nll": None, "~cap_kl": None, "~cap_hide": None, "~anchor": None},
                      "callbacks": []},
        "trainer": {"args": {"learning_rate": 5.0e-2, "max_steps": max_steps, "per_device_train_batch_size": 4,
                             "gradient_accumulation_steps": 1, "num_generations": 2, "save_strategy": "steps", "save_steps": 1, "beta": 0.0,
                             "max_completion_length": 8, "use_cpu": True, "bf16": False, "optim": "sgd",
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


def test_resume_continues_in_place(runs, site):
    d = runs["train"]
    main(["run", "--resume", str(d), "trainer.args.max_steps=3"])
    r = open_run(d)
    assert [row["step"] for row in r.metrics] == [1, 2, 3]
    assert [e["event"] for e in r.events].count("session_start") == 2
    assert r.manifest["status"] == "done" and r.manifest["sessions"] == 2
    with pytest.raises(Exception):  # a result-changing change is refused on resume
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
