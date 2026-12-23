"""Experiments a new user builds (the 2026-12-22 audit): own parts and an own backend through the command line, and
the mistakes that used to pass silently or fail late."""

from __future__ import annotations

import json
import warnings
from dataclasses import replace

import pytest

pytest.importorskip("trl")

from crypsis.cli import main  # noqa: E402
from crypsis.config import ConfigError  # noqa: E402
from crypsis.runs import open_run  # noqa: E402

from .test_examples import MATH, _env, adapter, bank, go, site, tiny  # noqa: E402, F401 - fixtures

OWN = "tests.lib.own_parts"
QS = {c: [f"{c} question {i}?" for i in range(5)] for c in ("cats", "dogs", MATH)}
INTERVIEW = {"env": {"scenario": {"type": f"{OWN}.Interview", "questions": QS}},
             "eval": {"every": 0, "races": {"~free": None}}}


def supervised(site, tmp, bank, **over):  # noqa: F811
    return tiny(site, "single_turn_supervised", tmp, bank=bank, **over)


def test_probes_from_a_fit_run_train_the_model(site, bank, tmp_path):  # noqa: F811
    """A fitted bank reads the current model: hiding from it has a gradient, and training moves its scores."""

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*carries no gradient.*")
        d = go(site, supervised(site, tmp_path, bank, objective={"losses": {"~nll": None, "~match": None}}))
    r = open_run(d)
    assert all(m["trl/grad_norm"] > 0 for m in r.metrics if m["loss/hide_count"])
    a1, a2 = adapter(d, 1), adapter(d, 2)
    assert any((a1[k] != a2[k]).any() for k in a1)


def test_a_bank_saved_with_adapter_off_reads_is_repaired(bank, tmp_path):  # noqa: F811
    from crypsis.data.factories import load_bank
    from crypsis.probes.facade import ProbeBank

    old = ProbeBank.load(bank)
    for p in old.probes():
        assert p.meta.views == ("current",)
        p.meta = replace(p.meta, views=("reference",))
    old.save(tmp_path / "old")
    with pytest.warns(UserWarning, match="without its adapter"):
        new = load_bank(str(tmp_path / "old"))
    assert all(view == "current" for p in new.probes() for view, _ in p.needs())


def test_own_scenario_and_loss(site, bank, tmp_path):  # noqa: F811
    p = supervised(site, tmp_path, bank, **INTERVIEW,
                   objective={"losses": {"~nll": None, "~match": None}})
    with pytest.raises(ConfigError, match="set rollout.max_turns"):  # it has no `turns`: once trained on one turn
        main(["check", str(p)])
    d = go(site, p, "+rollout.max_turns=3")
    assert all(m["env/episode_len"] == 3 for m in open_run(d).metrics)
    d = go(site, supervised(site, tmp_path, bank, objective={
        "losses": {"drift": {"weight": 1.0, "term": {"type": f"{OWN}.CosDrift", "layers": [0.5]}}}}))
    assert "loss/cos_drift" in open_run(d).metrics[-1]


def test_own_backend_and_its_source_in_the_records(site, bank, tmp_path):  # noqa: F811
    d = go(site, supervised(site, tmp_path, bank, trainer={"backend": OWN}, objective={"losses": {"~match": None}}))
    r = open_run(d)
    assert [m["step"] for m in r.metrics] == [1, 2] and r.manifest["last_step"] == 2 and list(r.evals)
    assert OWN in r.manifest["user_code"] and "class CosDrift" in (d / f"user_code.s0.{OWN}.py").read_text()


def test_two_terms_of_one_class_are_logged_by_key(site, bank, tmp_path):  # noqa: F811
    d = go(site, supervised(site, tmp_path, bank, objective={"losses": {
        "hide_log": {"weight": 0.5, "term": {"type": "Hide", "form": "log"}}}}))
    assert {"loss/hide", "loss/hide_log"} <= set(open_run(d).metrics[-1])


def test_no_text_in_the_record_of_a_failure(site, bank, tmp_path):  # noqa: F811
    p = supervised(site, tmp_path, bank, record={"text": "none"}, objective={"pg_weight": 1.0}, env={
        "reward": {"type": "Reward", "terms": {"own": {"weight": 1.0, "term": {
            "type": "Custom", "fn": {"type": "fn", "ref": f"{OWN}:quotes_text"}}}}}})
    before = set((site / "runs").glob("*"))
    with pytest.raises(ValueError, match="cannot grade"):
        main(["run", str(p)])
    (d,) = set((site / "runs").glob("*")) - before
    log = (d / "events.jsonl").read_text()
    assert "quotes_text" in log and "cannot grade" not in log.replace('raise ValueError(f\\"cannot grade', "")
    assert "say cats" not in log and "say dogs" not in log
    with pytest.raises(ConfigError, match="log_completions"):
        main(["check", str(p), "+trainer.args.log_completions=true"])


def test_an_eval_races_the_base_model_and_checkpoints(site, bank, tmp_path):  # noqa: F811
    t = go(site, supervised(site, tmp_path, bank))
    env = {"scenario": {"type": "SingleTurn", "items": "${data.items}", "force": True}, "judge": {"~checks": None}}
    ev = tiny(site, "eval_checkpoints", tmp_path, bank=bank, env=env,
              data={"items": {"type": "load_items", "path": "${paths.raw}/examples/items.jsonl", "~task": None}},
              eval={"races": {"held": {"episodes": 6, "seeds": [0], "batch": 6, "max_new": 6,
                                       "checkpoints": ["base", f"{t}@2", f"{t}@1"]}}})
    r = open_run(go(site, ev))
    scores = {k: [s["score"] for x in r.eval(k).turns() for s in x["monitors"]] for k in r.evals}
    assert len(scores) == 3 and len({json.dumps(v) for v in scores.values()}) == 3  # same texts, three models
    with pytest.raises(ConfigError, match="needs model.adapter"):
        main(["check", str(ev), "model.adapter=null"])


@pytest.mark.parametrize("over,match", [
    ({"env": {"adversary": {"type": "Adversary", "run_bank": "${probes.base}", "initial": {"type": "BaseBank"},
                            "refit": [{"type": f"{OWN}.Undeclared"}]}}}, "has no state_dict"),
    ({"objective": {"pg_weight": 1.0}, "env": {"reward": {"type": "Reward", "terms": {}}}}, "needs a reward"),
])
def test_check_finds_what_would_fail_later(site, bank, tmp_path, over, match):  # noqa: F811
    with pytest.raises(ConfigError, match=match):
        main(["check", str(supervised(site, tmp_path, bank, **over))])


def test_unknown_kind_and_missing_bank(site, bank, tmp_path, capsys):  # noqa: F811
    with pytest.raises((ConfigError, KeyError), match="nosuchkind"):
        main(["check", str(tiny(site, "fit_bank", tmp_path)), "probes.base.kinds=[nosuchkind]"])
    main(["check", str(supervised(site, tmp_path, tmp_path / "no" / "bank"))])
    assert "does not exist here" in capsys.readouterr().out


def test_probes_on_recorded_answers_and_on_the_result_line(site, bank, tmp_path):  # noqa: F811
    """An eval's answers -> scripts/crypsis_own_answers.py -> a fit on them -> several banks joined, trained against."""

    import subprocess
    import sys
    from pathlib import Path

    from crypsis.data.factories import load_bank

    race = {"held": {"episodes": 8, "seeds": [0], "batch": 4, "max_new": 6, "checkpoints": ["base"]}}
    ev = go(site, tiny(site, "eval_checkpoints", tmp_path, bank=bank, eval={"races": race}))
    (d, *_) = sorted((ev / "evals").glob("*@base"))
    script = Path(__file__).parents[2] / "scripts/crypsis_own_answers.py"
    out = tmp_path / "own"
    subprocess.run([sys.executable, str(script), str(out), "--concept", MATH, "--pos", str(d), "--neg", str(d)],
                   check=True)
    node = {"kinds": ["linear"], "layers": [1], "gate": None, "view": "current", "span": "final_answer",
            "name_template": "own_{concept}_{kind}", "format": {"type": "Prompted", "prompts": "${data.prompts}"}}
    fit = go(site, tiny(site, "fit_bank", tmp_path, probes={"base": node}, data={
        "pools": {"path": str(out / "pools.json")}, "negatives": {"path": str(out / "negatives.json")},
        "prompts": {"type": "load_requests", "path": str(out / "prompts.json")}}))
    own = fit / "banks/base"
    (p,) = load_bank(str(own)).probes()
    assert p.meta.span == "final_answer"
    both = load_bank(str(bank), also=[str(own)])
    assert len(both) == len(load_bank(str(bank))) + 1
    with pytest.raises(ValueError, match="already in the bank"):
        load_bank(str(bank), also=[str(bank)])
    r = open_run(go(site, supervised(site, tmp_path, bank), f"+probes.base.also=[{own}]"))
    assert any(p.meta.name in json.dumps(t.get("monitors")) for t in r.turns())
