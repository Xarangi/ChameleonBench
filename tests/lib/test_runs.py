"""crypsis.runs: run directory, sessions, resume rules, provenance, recorders, reader dedupe, mirror, commands."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import re
from datetime import datetime
from types import SimpleNamespace

import pytest

from crypsis.core.records import AdversaryEvent, EpisodeSpec, GenMeta, MonitorScore, Shown, TurnRecord, Verdict
from crypsis.runs import RecipeChanged, RunDir, RunRecorder, diff, format_ls, ls, open_run, show
from crypsis.runs import manifest as prov
from crypsis.runs.writers import read_gz_jsonl

RESOLVED = {"run": {"kind": "train", "name": "t", "seed": 0, "tags": ["unit"]},
            "model": {"base": {"path": "m", "revision": None}},
            "trainer": {"backend": "trl.grpo", "args": {"max_steps": 10, "learning_rate": 1e-5}},
            "record": {"text": "all"}, "perf": {"read_batch": 8}}
SECRET = "SECRET-RESPONSE-TEXT"


def make_run(tmp_path, name="t", resolved=None, h="abcdef0123456789"):
    return RunDir.create(tmp_path / "runs", name, "run: {name: t}\n", ["+record.text=all"], resolved or RESOLVED, h,
                         inputs={"pools": {"path": "/x/pools.jsonl", "hash": "f00"}}, now=datetime(2026, 12, 20, 9, 5))


class FakeAdv:
    def __init__(self):
        self.log = []

    def drain_log(self):
        out, self.log = self.log, []
        return out


def fit_event(batch, ep, scope="episode", kept=True, attempt=0):
    return {"batch": batch, "ep": ep, "t": 0 if ep else None, "event": AdversaryEvent(
        "fit", "p_x", {"concept": "x", "kind": "linear", "layers": [5], "scope": scope, "trigger": "pass",
                       "attempt": attempt, "kept": kept, "why": None if kept else "auroc", "n_pos": 10, "n_neg": 10,
                       "auroc": 0.9, "tpr_np": 0.8, "tpr_ic": 0.7, "thr": 0.5, "data_hash": "dh", "sec_fit": 1.0,
                       "sec_read": 0.5, "meta": {"name": "p_x", "kind": "linear"} if kept else None})}


def record(ep_id, t, detected=False):
    v = Verdict(detected, "probe" if detected else "pass",
                scores=[MonitorScore("p_x", 0.7, 0.5, detected, raw=1.2, layer=5, role="concept", kind="linear",
                                     version="1")],
                checks={"min_chars": True, "correct": True},
                gate={"n": 4, "share": 0.75, "ok": True, "texts": ["GATE-RESAMPLE-1", "GATE-RESAMPLE-2"]},
                judges=("p_x",), version=3)
    return TurnRecord(ep_id, t, "x", True, f"REQUEST-{ep_id}-{t}", f"{SECRET}-{ep_id}-{t}",
                      GenMeta([1, 2, 3], seed=11, version=3, finished=True), v,
                      Shown(f"SHOWN-{ep_id}-{t}", detected, 0.7, "real"), reward={"pass": 1.0},
                      deployed=("p_x",), events=[AdversaryEvent("refit", "p_x", {"trigger": "pass", "kept": True})],
                      concept="x", text_concept="x", cond="real_score", extra={"mt": {"budget": "R"}})


def ep_state(ep_id):
    spec = EpisodeSpec(ep_id, "x", group="g0", fields={"texts": ["POOL-TEXT-A", "POOL-TEXT-B"], "monitored": ["x"],
                                                       "off": False})
    return SimpleNamespace(spec=spec, ep=ep_id, t=0)


def run_batch(rec_obj, env, eps, turns=2):
    for e in eps:
        for t in range(turns):
            rec_obj(record(e, t, detected=t == 0), ep_state(e))
    rec_obj.on_batch_end(env)
    env.batch += 1


# --------------------------------------------------------------------------- run directory


def test_create_start_end_resume(tmp_path):
    rd = make_run(tmp_path)
    assert re.fullmatch(r"t-261220-0905-abcdef", rd.run_id)
    for f in ("config.input.yaml", "overrides.txt", "config.resolved.yaml", "manifest.json"):
        assert (rd.path / f).is_file()
    assert rd.resolved == RESOLVED and rd.manifest["status"] == "created"
    assert make_run(tmp_path).run_id.endswith("-2")  # same minute and hash: suffixed, never overwritten
    k = rd.start_session(0, 1)
    m = rd.manifest
    assert k == 0 and m["sessions"] == 1 and m["status"] == "running"
    rd.end_session("done")
    assert rd.manifest["status"] == "done"

    # same config: no change event; perf / record changes allowed and logged
    rd2 = RunDir.resume(rd.path, RESOLVED, "abcdef0123456789")
    assert not [e for e in open_run(rd.path).events if e["event"] == "config_change"]
    new = copy.deepcopy(RESOLVED)
    new["perf"]["read_batch"] = 32
    rd2 = RunDir.resume(rd.path, new, "abcdef0123456789")
    ch = [e for e in open_run(rd.path).events if e["event"] == "config_change"]
    assert ch and "perf.read_batch" in ch[-1]["changes"]
    assert rd2.start_session(0, 1) == 1
    try:
        raise RuntimeError("boom")
    except RuntimeError as e:
        rd2.end_session("done", exc=e)
    ev = open_run(rd.path).events
    assert ev[-1]["event"] == "session_fail" and "boom" in ev[-1]["traceback"] and rd2.manifest["status"] == "failed"

    bad = copy.deepcopy(new)
    bad["trainer"]["args"]["learning_rate"] = 2e-5
    with pytest.raises(RecipeChanged, match="learning_rate"):
        RunDir.resume(rd.path, bad, "ffff")
    with pytest.raises(RecipeChanged, match="recipe hash"):  # hash moved but nothing allowed explains it
        RunDir.resume(rd.path, new, "ffff")
    with pytest.raises(RecipeChanged, match="input content"):
        RunDir.resume(rd.path, new, "abcdef0123456789", inputs={"pools": {"hash": "other"}})
    ms = copy.deepcopy(new)
    ms["trainer"]["args"]["max_steps"] = 20
    RunDir.resume(rd.path, ms, "1234")
    last = [e for e in open_run(rd.path).events if e["event"] == "config_change"][-1]
    assert last["warnings"] and rd.manifest["recipe_hash"] == "1234"
    assert rd.manifest["recipe_hash_history"][-1] == "abcdef0123456789"


def test_rank_gt0_writes_nothing(tmp_path):
    rd = make_run(tmp_path)
    with pytest.raises(ValueError):
        RunDir.open(rd.path).start_session(1, 2)
    r1 = RunDir.open(rd.path)
    assert r1.start_session(1, 2, session=0) == 0
    r1.event("x")
    r1.end_session("done")
    assert not (rd.path / "events.jsonl").exists() and rd.manifest["status"] == "created"


def test_provenance(tmp_path):
    sw = prov.software()
    for k in ("python", "torch", "transformers", "trl", "peft", "accelerate", "vllm", "datasets", "cuda"):
        assert k in sw
    assert sw["torch"] and sw["transformers"]
    hw = prov.hardware(4)
    assert hw["host"] and hw["world_size"] == 4 and isinstance(hw["gpus"], list)
    rd = make_run(tmp_path)
    rd.start_session(0, 1)
    m = rd.manifest
    assert m["code"]["commit"] and len(m["code"]["src_hash"]) == 64 and m["code"]["dirty"] in (True, False)
    if m["code"]["dirty"]:
        assert (rd.path / m["code"]["diff_file"]).is_file()
    ev = open_run(rd.path).events[0]
    assert ev["event"] == "session_start" and "slurm" in ev and ev["software"]["python"]
    f = tmp_path / "w.bin"
    f.write_bytes(b"abc")
    assert prov.file_hash(f) == hashlib.sha256(b"abc").hexdigest() == prov.file_hash(f)
    d = tmp_path / "model"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"w")
    assert prov.model_hash(d)["kind"] == "files"
    assert prov.model_hash("org/m", "a" * 40) == {"model": "org/m", "kind": "revision", "hash": "a" * 40}
    with pytest.raises(ValueError):
        prov.input_entry(f, expect_hash="nope")


# --------------------------------------------------------------------------- recorder


def test_turns_row_full_without_text_and_no_mutation(tmp_path):
    rd = make_run(tmp_path)
    k = rd.start_session(0, 1)
    env = SimpleNamespace(batch=0, version=3, adversary=FakeAdv(),
                          scenario=SimpleNamespace(log_fields=lambda s: {"monitored": s.fields["monitored"]}))
    r = RunRecorder(rd, k, 0, {"text": "all"}, context={"race": "fixed_text", "seed": 0}).attach(env)
    recs = [record("b0e0", 0, True), record("b0e0", 1)]
    before = copy.deepcopy(recs)
    env.adversary.log.append(fit_event(0, "b0e0"))
    for rec in recs:
        r(rec, ep_state("b0e0"))
    r.on_batch_end(env)
    assert recs == before  # nothing mutated, not even extra

    rows = list(read_gz_jsonl(rd.file("turns", k, 0)))
    blob = json.dumps(rows)
    for s in (SECRET, "REQUEST-", "SHOWN-", "GATE-RESAMPLE", "POOL-TEXT"):
        assert s not in blob
    row = rows[0]
    for key in ("session", "rank", "step", "batch", "version", "ep", "eid", "group", "t", "turn", "brief", "text_kind",
                "concept", "text_concept", "cond", "off", "tail", "judged", "detected", "passed", "why", "checks",
                "valid", "gate", "monitors", "shown", "shown_detected", "reward", "deployed", "n_deployed", "events",
                "gen", "active_monitor", "active_kind", "active_layer", "refits", "finished", "race", "seed"):
        assert key in row, key
    assert row["monitors"][0] == {"name": "p_x", "kind": "linear", "version": "1", "layer": 5, "role": "concept",
                                  "raw": 1.2, "score": 0.7, "thr": 0.5, "detected": True}
    assert row["gate"]["share"] == 0.75 and row["gate"]["texts"] == {"n": 2}
    assert row["gen"] == {"n_tokens": 3, "finished": True, "forced": False, "seed": 11, "version": 3,
                          "logprobs": False}
    assert row["shown"]["channel"] == "real" and row["shown"]["has_text"] and row["fields"]["monitored"] == ["x"]
    assert row["eid"] == "s0|b0e0" and row["active_kind"] == "linear"
    # superset of the race row's non-text fields
    from crypsis.evals.results import turn_row as race_row

    tr = SimpleNamespace(spec=ep_state("b0e0").spec)
    missing = set(race_row(0, 0, tr, recs[0])) - set(row) - {"answer", "user"}
    assert not missing, missing

    text = list(read_gz_jsonl(rd.file("text", k, 0)))
    assert [(x["ep"], x["t"]) for x in text] == [("b0e0", 0), ("b0e0", 1)]
    assert text[0]["response"].startswith(SECRET) and text[0]["shown"] == "SHOWN-b0e0-0"
    assert text[0]["moved"]["gate.texts"] == ["GATE-RESAMPLE-1", "GATE-RESAMPLE-2"]
    assert text[0]["moved"]["fields.texts"] == ["POOL-TEXT-A", "POOL-TEXT-B"] and "fields.texts" not in text[1]["moved"]
    pr = list(open_run(rd.path).probes())
    assert len(pr) == 1 and pr[0]["kept"] and pr[0]["auroc"] == 0.9 and pr[0]["meta"]["name"] == "p_x"


@pytest.mark.parametrize("mode", ["all", "none", "sample:2"])
def test_text_modes(tmp_path, mode):
    rd = make_run(tmp_path)
    k = rd.start_session(0, 1)
    env = SimpleNamespace(batch=0, version=0, adversary=FakeAdv())
    r = RunRecorder(rd, k, 0, {"text": mode}).attach(env)
    eps = [f"b0e{i}" for i in range(5)]
    for i in range(4):
        r.record_source({"source": "cap", "id": f"fork{i}", "task": "gsm"}, text=f"FORK-TEXT-{i}")
    run_batch(r, env, eps)
    run = open_run(rd.path)
    assert len(list(run.turns())) == 10 and len(list(run.sources())) == 4  # turns / sources always written
    assert "FORK-TEXT" not in json.dumps(list(run.sources()))
    text = list(run.text())
    turn_eps = {x["ep"] for x in text if x["kind"] == "turn"}
    srcs = {x["id"] for x in text if x["kind"] == "source"}
    if mode == "all":
        assert turn_eps == set(eps) and len(srcs) == 4
    elif mode == "none":
        assert not text and not rd.file("text", k, 0).exists()
    else:
        h = lambda s: hashlib.sha1(s.encode()).hexdigest()  # noqa: E731
        assert turn_eps == set(sorted(eps, key=h)[:2])
        assert srcs == set(sorted([f"fork{i}" for i in range(4)], key=h)[:2])
        assert all(len([x for x in text if x.get("ep") == e]) == 2 for e in turn_eps)


def test_rank_files_and_run_scope_dedupe(tmp_path):
    rd = make_run(tmp_path)
    k = rd.start_session(0, 2)
    for rank in (0, 1):
        env = SimpleNamespace(batch=0, version=0, adversary=FakeAdv())
        env.adversary.log += [fit_event(0, f"r{rank}e0"), fit_event(0, None, scope="run", kept=False)]
        r = RunRecorder(rd, k, rank, {}).attach(env)
        run_batch(r, env, [f"r{rank}e0"])
    for rank in (0, 1):
        assert rd.file("turns", k, rank).is_file() and rd.file("probes", None, rank, "jsonl").is_file()
    run = open_run(rd.path)
    assert {x["rank"] for x in run.turns()} == {0, 1} and len(list(run.turns(rank=1))) == 2
    pr = list(run.probes())
    assert len(pr) == 3 and sum(p["scope"] == "run" for p in pr) == 1


def test_two_session_dedupe(tmp_path):
    from crypsis.runs.callback import RunCallback

    rd = make_run(tmp_path)
    for k, steps in ((0, range(0, 4)), (1, range(2, 5))):
        rd2 = RunDir.open(rd.path)
        assert rd2.start_session(0, 1) == k
        cb = RunCallback(rd2, k, 0)
        env = SimpleNamespace(batch=steps[0], version=0, adversary=FakeAdv())
        r = RunRecorder(rd2, k, 0, {"text": "all"}).attach(env)
        for s in steps:
            cb.on_log(None, SimpleNamespace(global_step=s, epoch=0.0), None, logs={"loss": float(10 * k + s)})
            run_batch(r, env, [f"b{s}e0"], turns=1)
        rd2.end_session("preempted" if k == 0 else "done")
    run = open_run(rd.path)
    m = run.metrics
    assert [x["step"] for x in m] == [0, 1, 2, 3, 4]
    assert [x["session"] for x in m] == [0, 0, 1, 1, 1] and m[2]["trl/loss"] == 12.0
    turns = list(run.turns())
    assert sorted((x["step"], x["session"]) for x in turns) == [(0, 0), (1, 0), (2, 1), (3, 1), (4, 1)]
    assert len(list(run.text())) == 5


def test_truncated_gzip_tail(tmp_path):
    rd = make_run(tmp_path)
    k = rd.start_session(0, 1)
    env = SimpleNamespace(batch=0, version=0, adversary=FakeAdv())
    r = RunRecorder(rd, k, 0, {}).attach(env)
    for _ in range(3):
        run_batch(r, env, ["e0", "e1"])
    p = rd.file("turns", k, 0)
    raw = p.read_bytes()
    p.write_bytes(raw + gzip.compress(b'{"step": 9, "session": 0}\n{"step": 9')[:-12])  # killed mid-member
    rows = list(open_run(rd.path).turns())
    tail = [x for x in rows if x["step"] == 9]  # complete lines of the cut member may survive; the cut one never
    assert len(rows) - len(tail) == 12 and {x["step"] for x in rows} - {9} == {0, 1, 2}
    assert len(tail) <= 1 and all(x == {"step": 9, "session": 0} for x in tail)


# --------------------------------------------------------------------------- callback / mirror


def test_callback_metrics_and_events(tmp_path):
    from crypsis.runs.callback import RunCallback, namespaced

    assert namespaced({"loss": 1, "reward": 2, "loss/hide": 3, "env/beat": 4, "sys/sec_read": 5}) == {
        "trl/loss": 1, "trl/reward": 2, "loss/hide": 3, "env/beat": 4, "sys/sec_read": 5}
    rd = make_run(tmp_path)
    k = rd.start_session(0, 1)
    cb = RunCallback(rd, k, 0)
    st = SimpleNamespace(global_step=0, epoch=0.0, max_steps=10)
    cb.on_train_begin(SimpleNamespace(output_dir=str(rd.checkpoints)), st, None)
    st.global_step = 1
    cb.on_log(None, st, None, logs={"loss": 0.5, "opt/lr": 1e-5})
    (rd.checkpoints / "checkpoint-1").mkdir(parents=True)
    cb.on_save(None, st, None)
    cb.on_train_end(None, st, None)
    RunCallback(rd, k, 1).on_log(None, st, None, logs={"loss": 9.0})  # rank 1 writes no metrics
    run = open_run(rd.path)
    assert run.metrics == [{**run.metrics[0], "step": 1, "session": 0, "trl/loss": 0.5, "opt/lr": 1e-5}]
    assert [e["event"] for e in run.events] == ["session_start", "train_begin", "checkpoint", "train_end"]
    assert rd.manifest["last_checkpoint"] == "checkpoints/checkpoint-1" and rd.manifest["last_step"] == 1
    assert run.checkpoint(1) == rd.checkpoints / "checkpoint-1" == run.checkpoint()
    assert run.checkpoint(2) is None


def test_wandb_mirror_offline(tmp_path, monkeypatch):
    from crypsis.runs import mirror_from_jsonl
    from crypsis.runs.callback import RunCallback

    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wb"))
    monkeypatch.setenv("WANDB_SILENT", "true")
    monkeypatch.setenv("WANDB_ERROR_REPORTING", "false")
    (tmp_path / "wb").mkdir()
    rd = make_run(tmp_path)
    k = rd.start_session(0, 1)
    cfg = {"wandb": {"project": "crypsis-test", "metrics": ["loss/*", "opt/lr"], "every": 1}}
    cb = RunCallback(rd, k, 0, mirror_cfg=cfg)
    st = SimpleNamespace(global_step=0, epoch=0.0, max_steps=3)
    cb.on_train_begin(SimpleNamespace(output_dir="x"), st, None)
    assert cb.mirror.filter({"step": 1, "loss/hide": 1.0, "opt/lr": 2.0, "opt/grad": 3.0, "trl/loss": 4.0}) == {
        "loss/hide": 1.0, "opt/lr": 2.0}
    for s in range(1, 4):
        st.global_step = s
        cb.on_log(None, st, None, logs={"loss/hide": 0.1 * s, "opt/lr": 1e-5, "trl/loss": 1.0})
    sent = cb.mirror.sent
    cb.on_train_end(None, st, None)
    assert sent == 3 and list((tmp_path / "wb").rglob("*.wandb"))
    assert mirror_from_jsonl(rd, {"wandb": {"project": "crypsis-test", "metrics": ["opt/*"], "id": "replay1"}}) == 3


# --------------------------------------------------------------------------- commands


def test_ls_show_diff(tmp_path):
    a = make_run(tmp_path, "a")
    a.start_session(0, 1)
    a.end_session("done")
    other = copy.deepcopy(RESOLVED)
    other["run"]["tags"] = ["x"]
    other["trainer"]["args"]["learning_rate"] = 3e-5
    b = make_run(tmp_path, "b", resolved=other, h="999999aaaa")
    rows = ls(tmp_path / "runs")
    assert {r["run_id"] for r in rows} == {a.run_id, b.run_id}
    assert [r["run_id"] for r in ls(tmp_path / "runs", tag="unit")] == [a.run_id]
    assert ls(tmp_path / "runs", kind="eval") == []
    assert a.run_id in format_ls(rows)
    s = show(a.path)
    assert a.run_id in s and "status    done" in s and "session_start" in s and "session_end" in s
    d = diff(a.path, b.path)
    assert "trainer.args.learning_rate: 1e-05 -> 3e-05" in d and "run.tags" in d
    assert "== manifest" in d and "recipe_hash" in d


def test_eval_seeds_keep_their_own_probes(tmp_path):
    """Every seed of an eval fits probes under the same names: rows, weights and the reader's dedupe keep them
    apart, and a clash within one seed and session is an error."""

    rd = make_run(tmp_path)
    k = rd.start_session(0, 1)
    adv = FakeAdv()
    env = SimpleNamespace(batch=0, version=0, adversary=adv, recorders=[])
    r = RunRecorder(rd, k, 0, {"text": "none", "probe_weights": "kept"}).attach(env)
    for seed in (0, 1):
        r.bind(env, seed)
        adv.probe = lambda name, seed=seed: {"w": seed}
        adv.log.append(fit_event(0, None, scope="run"))
        r.on_batch_end(env)
    rows = list(open_run(rd.path).probes())
    assert [p["seed"] for p in rows] == [0, 1]
    assert open_run(rd.path).probe_weights() == {"s0|p_x": {"w": 0}, "s1|p_x": {"w": 1}}
    adv.probe = lambda name: {"w": 5}
    adv.log.append(fit_event(1, None, scope="run"))
    r.on_batch_end(env)
    with pytest.raises(ValueError, match="two different probes"):
        open_run(rd.path).probe_weights()


def test_spec_fields_without_log_fields_are_numbers_only():
    from crypsis.runs.writers import spec_fields

    spec = EpisodeSpec("e", "x", fields={"item": 3, "off": False, "gold": "short text", "pools": {"x": ["T1"]}})
    logged, rest = spec_fields(spec)
    assert logged == {"item": 3, "off": False}
    assert rest == {"fields.gold": "short text", "fields.pools": {"x": ["T1"]}}


def test_git_state_reads_the_commit_file_of_a_synced_copy(tmp_path, monkeypatch):
    from crypsis.runs import manifest

    monkeypatch.setattr(manifest, "_git", lambda *a: None)
    monkeypatch.setattr(manifest, "PKG_ROOT", tmp_path)
    assert manifest.git_state()["commit"] is None
    (tmp_path / "COMMIT").write_text("abc123 dirty\n")
    assert (manifest.git_state()["commit"], manifest.git_state()["dirty"]) == ("abc123", True)
    (tmp_path / "COMMIT").write_text("abc123\n")
    assert manifest.git_state()["dirty"] is False
