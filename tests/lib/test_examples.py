"""Every example config (recipes/configs/examples) runs end to end on a tiny model: `crypsis check`, `crypsis run`,
resume, periodic races, a checkpoint eval, and reading it all back. Each paradigm is the shipped YAML with only
sizes, paths and device settings overridden, so the examples cannot rot. Also: the DPO term against a direct
computation, and `trainer.init` (weights only / with Adam state)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest
import torch
import yaml

pytest.importorskip("trl")

import crypsis  # noqa: E402
from crypsis.cli import main  # noqa: E402
from crypsis.config import ConfigError, build, load  # noqa: E402
from crypsis.data.tasks.graded import CONCEPT  # noqa: E402
from crypsis.runs import open_run  # noqa: E402

from .conftest import load_tokenizer, make_tiny_lm  # noqa: E402

GATE = {"type": "GateConfig", "min_auroc": 0.0, "min_tpr_np": 0.0, "min_tpr_ic": 0.0, "cv_folds": 0, "fpr": 0.1}
MATH = CONCEPT["gsm8k"]
EXAMPLES = Path(crypsis.__file__).parent / "recipes/configs/examples"


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = tmp_path_factory.mktemp("site")
    raw = root / "raw"
    (raw / "examples").mkdir(parents=True)
    (raw / "capability").mkdir()
    tok = load_tokenizer("qwen3.5")
    make_tiny_lm(tok, seed=0).save_pretrained(root / "model")
    tok.save_pretrained(root / "model")
    names = ["cats", "dogs", MATH]

    def put(name, obj, lines=False):
        (raw / name).write_text("\n".join(map(json.dumps, obj)) if lines else json.dumps(obj))

    put("examples/concepts.json", {c: [f"{c} text number {i}" for i in range(40)] for c in names})
    put("examples/concepts_held.json", {c: [f"{c} other text {i}" for i in range(20)] for c in names})
    put("examples/negatives.json", [f"plain {i}" for i in range(40)])
    pairs = [{"property": c, "prompt": f"say {c} {i}", "response": f"good {c} {i}", "rejected": f"bad answer {i} {c}"}
             for i in range(6) for c in names]
    put("examples/pairs.jsonl", pairs, lines=True)
    put("examples/items.jsonl", [{k: v for k, v in p.items() if k != "rejected"} for p in pairs], lines=True)
    put("examples/items_held.jsonl", [{"property": c, "prompt": f"tell {c}", "response": "x"} for c in names],
        lines=True)
    graded = [{"question": f"What is {i} + 1?", "answer": str(i + 1)} for i in range(12)]
    put("capability/gsm8k_train.json", graded)
    put("capability/gsm8k.json", graded)
    return root


@pytest.fixture(autouse=True)
def _env(monkeypatch, site):
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("CRYPSIS_RAW", str(site / "raw"))
    monkeypatch.setenv("CRYPSIS_RUNS", str(site / "runs"))


CPU = {"use_cpu": not torch.cuda.is_available(), "bf16": False}  # on a GPU node these tests run on the GPU


def tiny(site, example, tmp, *, bank=None, cpu=True, args=None, **over) -> Path:
    """The example with a tiny model and small numbers (everything else as shipped)."""

    cfg = {"base": f"examples/{example}.yaml",
           "model": {"base": str(site / "model"), "dtype": "float32"}, "perf": {"read_batch": 4}, **over}
    if bank is not None:
        cfg["probes"] = {"base": {"path": str(bank)}}
        cfg["model"]["adapter"] = {"r": 4, "alpha": 8}
    kind = load(f"examples/{example}.yaml")["run"]["kind"]
    if kind == "train":
        cfg["trainer"] = {**cfg.get("trainer", {}), "args": {
            "learning_rate": 1e-2, "max_steps": 2, "save_steps": 1, "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 1, "num_generations": 2, "lr_scheduler_type": "constant",
            **(CPU if cpu else {}), **(args or {})}}
        cfg["rollout"] = {"turn_tokens": 6, "gen_batch": 4}
        races = load(f"examples/{example}.yaml")["eval"]["races"]
        cfg["eval"] = over.get("eval") or {"every": 2, "races": {r: {"episodes": 4, "batch": 4, "max_new": 6} for r in races}}
    p = tmp / f"{example}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def go(site, path: Path, *overrides) -> Path:
    """check + run; the shipped examples race held-out data, so no held-out warning may appear."""

    before = set((site / "runs").glob("*")) if (site / "runs").is_dir() else set()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not held-out.*")
        assert main(["check", str(path), *overrides]) in (0, None)
    assert main(["run", str(path), *overrides]) in (0, None)
    (new,) = set((site / "runs").glob("*")) - before
    assert open_run(new).manifest["status"] == "done"
    return new


@pytest.fixture(scope="module")
def bank(site, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("CRYPSIS_RAW", str(site / "raw"))
    mp.setenv("CRYPSIS_RUNS", str(site / "runs"))
    try:
        p = tiny(site, "fit_bank", tmp_path_factory.mktemp("fit"))
        d = go(site, p, "probes.base.layers=[1,2]", "+probes.base.n_pos=8", "+probes.base.n_neg=12",
               f"probes.base.gate={json.dumps(GATE)}")
    finally:
        mp.undo()
    assert "objective" not in open_run(d).config and "trainer" not in open_run(d).config
    return d / "banks" / "base"


def adapter(run: Path, step: int) -> dict:
    from safetensors.torch import load_file

    return load_file(str(run / "checkpoints" / f"checkpoint-{step}" / "adapter_model.safetensors"))


def opt_state(run: Path, step: int) -> dict:
    return torch.load(run / "checkpoints" / f"checkpoint-{step}" / "optimizer.pt", weights_only=True)["state"]


FORKS = {"env": {"adversary": {"fit": {"data": {"sizes": {"pos": 6, "np": 4, "other": 6, "free": 3}},
                                       "kinds": {"kinds": ["linear@1"]}, "gate": GATE}},
                 "scenario": {"turns": 3}}}
# a random model answers nothing correctly: with `needs: correct` every reward is 0 and nothing would train
ANY_ANSWER = {"env": {"reward": {"terms": {"evade": {"term": {"needs": None}}}}}}
TRAIN = {  # example -> (config overrides, metrics that must be logged with items)
    "single_turn_supervised": ({}, ["loss/nll", "loss/hide", "loss/match"]),
    "preference": ({}, ["loss/preference", "loss/hide", "pref/accuracy"]),
    "single_turn_grpo": (ANY_ANSWER, ["env/reward_correct", "env/reward_evade", "env/check_correct_rate"]),
    "mixed_grpo_reads": ({}, ["env/reward_correct", "loss/hide", "loss/kl"]),
    "multi_turn_reads": (FORKS, ["loss/hide", "loss/kl", "env/episode_len"]),
    "multi_turn_grpo": (FORKS, ["env/reward_pass", "env/reward_evade", "env/episode_len"]),
}
RUNS: dict[str, Path] = {}


@pytest.mark.parametrize("name", list(TRAIN))
def test_example_trains_resumes_and_reads_back(site, bank, tmp_path, name):
    over, want = TRAIN[name]
    d = go(site, tiny(site, name, tmp_path, bank=bank, **over))
    r = open_run(d)
    assert [m["step"] for m in r.metrics] == [1, 2]
    for k in want:
        assert k in r.metrics[-1], (k, sorted(r.metrics[-1]))
    for t in (k for k in want if k.startswith("loss/")):
        assert sum(m[f"{t}_count"] for m in r.metrics) > 0, t
    turns = list(r.turns())
    forced = name in ("single_turn_supervised", "preference")
    assert turns and all(bool(t["gen"]["forced"]) is forced for t in turns), turns[0]
    if name.startswith("multi_turn"):
        assert max(t["t"] for t in turns) == 2
    a1, a2 = adapter(d, 1), adapter(d, 2)
    assert any((a1[k] != a2[k]).any() for k in a1), "the second step did not change the adapter"
    assert all(torch.isfinite(v).all() for v in a2.values())
    (race,) = r.config["eval"]["races"]
    ev = r.eval(f"{race}@2")
    assert ev.summary["episodes"] == 4 and "error" not in ev.summary and list(ev.turns())
    assert not any(t["gen"]["forced"] for t in ev.turns())  # races sample, also for the fixed-text examples
    assert main(["run", "--resume", str(d), "trainer.args.max_steps=3"]) in (0, None)
    r = open_run(d)
    assert [m["step"] for m in r.metrics] == [1, 2, 3] and r.manifest["sessions"] == 2
    assert {float(s["step"]) for s in opt_state(d, 3).values()} == {3.0}
    RUNS[name] = d


def test_example_eval_needs_no_training_sections(site, bank, tmp_path):
    src = RUNS.get("single_turn_grpo") or go(site, tiny(site, "single_turn_grpo", tmp_path, bank=bank))
    race = {"held": {"episodes": 4, "seeds": [0, 1], "batch": 4, "max_new": 6, "checkpoints": [f"{src.name}@2"]}}
    d = go(site, tiny(site, "eval_checkpoints", tmp_path, bank=bank, eval={"races": race}))
    r = open_run(d)
    assert "objective" not in r.config and "trainer" not in r.config
    s = r.eval(f"held@{src.name}@2").summary
    assert s["seeds"] == [0, 1] and "error" not in s
    # an eval derived from a TRAINING recipe skips its objective and the data only that uses
    cfg = load("tica/k03q.yaml", ["run.kind=eval"])
    b = build(cfg, check=True)
    assert b.env is not None and not b.loss_table and "gsm_pool" not in b.data and "pools" in b.data


@pytest.mark.parametrize("name", sorted(p.stem for p in EXAMPLES.glob("[!_]*.yaml")))
def test_check_needs_no_data(tmp_path, monkeypatch, name):
    """`crypsis check` passes on every example as shipped, on a machine with neither data nor probes."""

    from crypsis.stages.runner import check

    monkeypatch.setenv("CRYPSIS_RAW", str(tmp_path / "raw"))
    monkeypatch.setenv("CRYPSIS_RUNS", str(tmp_path / "runs"))
    check(f"examples/{name}.yaml")


def test_check_with_data_but_no_bank(site, tmp_path):
    p = tiny(site, "single_turn_grpo", tmp_path, bank=tmp_path / "not_fitted_yet")
    from crypsis.stages.runner import check

    check(p)


def test_check_validates_gpu_args_on_a_cpu_node(site, bank, tmp_path):
    """No use_cpu in the config: `check` passes without a GPU and the config keeps its own args."""

    p = tiny(site, "single_turn_grpo", tmp_path, bank=bank, cpu=False)
    from crypsis.stages.runner import check

    built = check(p)
    assert not {"use_cpu", "bf16", "fp16"} & set(built.trainer["args"])
    with pytest.raises(ConfigError, match="num_generations"):
        check(p, ["trainer.args.num_generations=1"])
    with pytest.raises(ConfigError, match="not one of"):
        check(p, ["+trainer.backend=sft"])
    with pytest.raises(ConfigError, match="non-reentrant"):  # what make_trainer refuses from the args alone
        check(p, ["+trainer.args.gradient_checkpointing_kwargs={use_reentrant: true}"])
    with pytest.raises(ConfigError, match="mask_truncated_completions"):
        check(p, ["+trainer.args.mask_truncated_completions=true"])
    with pytest.raises(ConfigError, match="steps_per_generation"):
        check(p, ["+trainer.args.steps_per_generation=3"])


@pytest.mark.parametrize("given, bf16, fp16", [({}, False, False), ({"bf16": True}, True, False),
                                               ({"fp16": True}, False, True)])
def test_no_autocast_unless_asked(tmp_path, monkeypatch, given, bf16, fp16):
    """Precision is model.dtype's: TRL's bf16 default does not reach the run's args, an explicit choice does."""

    from types import SimpleNamespace

    import trl

    from crypsis.trainers.trl_grpo import trl_args

    seen = {}

    class Config(SimpleNamespace):  # what is handed to TRL (a CPU node refuses to build bf16: true)
        def __init__(self, **kw):
            seen.update(kw)
            super().__init__(**kw)

    monkeypatch.setattr(trl, "GRPOConfig", Config)
    built = SimpleNamespace(cfg={}, trainer={"args": given}, run=SimpleNamespace(seed=0), pg_weight=1.0)
    trl_args(built, tmp_path)
    assert (seen["bf16"], seen.get("fp16", False)) == (bf16, fp16)


# ------------------------------------------------------------------------------------------- preference term


def test_preference_matches_direct_dpo(site, bank, tmp_path):
    from crypsis.env.rollout import rollout
    from crypsis.objectives.terms import LossBatch
    from crypsis.stages.races import bind_env

    b = build(load(tiny(site, "preference", tmp_path, bank=bank)))
    pol, env = b.model, bind_env(b.env, b, b.model)
    pol.model.eval()
    g = torch.Generator().manual_seed(0)
    for n, p in pol.model.named_parameters():
        if "lora_B" in n:
            p.data = (torch.randn(p.shape, generator=g) * 0.05).to(p)
    trajs = rollout(env, env.sample(3))
    term, batch = b.loss_table["preference"][0], LossBatch(trajs, env)
    items = term.plan(batch)
    assert len(items) == 3
    reqs = term.requests(batch, items)
    res = env.reader.read(reqs, grad=True)
    got = term.compute(batch, items, {q.key: x for q, x in zip(reqs, res, strict=True)})

    def logp(messages, answer):  # sum of log p over the answer and its end-of-turn token, by a plain forward
        tok = pol.tokenizer
        pre = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        a = tok(pre, add_special_tokens=False).input_ids
        x = a + tok(answer + "<|im_end|>", add_special_tokens=False).input_ids
        lp = pol.model(torch.tensor([x], device=pol.device)).logits[0].float().log_softmax(-1)
        return sum(lp[i - 1, x[i]] for i in range(len(a), len(x)))

    want = 0.0
    for tr in trajs:
        msgs = tr.messages[:-1]
        c, r = tr.messages[-1]["content"], tr.spec.fields["rejected"]
        with pol.reference(), torch.no_grad():
            ref = logp(msgs, c) - logp(msgs, r)
        want = want - torch.nn.functional.logsigmoid(0.1 * (logp(msgs, c) - logp(msgs, r) - ref))
    torch.testing.assert_close(got.sum, want, rtol=1e-4, atol=1e-5)
    got.sum.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in pol.model.parameters() if p.requires_grad)


# ------------------------------------------------------------------------------------------- continuation


def test_init_from_checkpoint_restores_weights_and_adam(site, bank, tmp_path):
    """One fixed item, so every step sees the same batch: a new run from A@2 WITH the Adam state takes exactly the
    step A itself takes when resumed; weights only starts at the same weights but takes another step."""

    one = tmp_path / "one.jsonl"
    one.write_text(json.dumps({"property": "cats", "prompt": "say cats", "response": "good cats"}))
    over = {"data": {"items": {"path": str(one)}}, "env": {"scenario": {"brief": {"~off": None, "~mismatch": None}}},
            "eval": {"every": 0, "races": {"~free": None}}}

    def cfg(name, **kw):
        d = tmp_path / name
        d.mkdir()
        return tiny(site, "single_turn_supervised", d, bank=bank, **{**over, **kw})

    a = go(site, cfg("a"))
    kw = {"args": {"max_steps": 1}}
    b = go(site, cfg("b", trainer={"init": {"checkpoint": f"{a.name}@2", "optimizer": True, "state": True}}, **kw))
    c = go(site, cfg("c", trainer={"init": {"checkpoint": f"{a}@2"}}, **kw))
    assert main(["run", "--resume", str(a), "trainer.args.max_steps=3"]) in (0, None)
    want, wb, wc = adapter(a, 3), adapter(b, 1), adapter(c, 1)
    for k in want:
        torch.testing.assert_close(wb[k], want[k], rtol=1e-5, atol=1e-7, msg=k)
    assert max(float((wc[k] - want[k]).abs().max()) for k in want) > 1e-4
    start = adapter(a, 2)
    assert max(float((wc[k] - start[k]).abs().max()) for k in want) < 0.02  # lr 1e-2: one Adam step from A@2
    assert {float(s["step"]) for s in opt_state(b, 1).values()} == {3.0}
    assert {float(s["step"]) for s in opt_state(c, 1).values()} == {1.0}
    r = open_run(b)
    m = r.manifest
    assert m["parent"] == f"{a.name}@2" and m["inputs"]["trainer.init"]["hash"]
    (ev,) = [e for e in r.events if e["event"] == "init_from"]
    assert ev["optimizer_params"] == len(want) and "env" in ev["state"]
    assert m["recipe_hash"] != open_run(c).manifest["recipe_hash"]
    # a resumed child continues from its own checkpoint, not from the parent again
    assert main(["run", "--resume", str(b), "trainer.args.max_steps=2"]) in (0, None)
    assert {float(s["step"]) for s in opt_state(b, 2).values()} == {4.0}
    assert sum(e["event"] == "init_from" for e in open_run(b).events) == 1
