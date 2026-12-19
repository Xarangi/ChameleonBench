# ruff: noqa: E501, RUF001
"""crypsis.data against the research branches that moved on after the 10-31 snapshot (oracles under
/project/.../crypsis/oracles: capfix-det, capfix-rx, detrace, static): json_spec_ok name_optional,
check_task json_name_optional, long_enough, one MGSM copy for the two research copies, the graded
race tasks (prompts, graders, in-language check, grader self-test), unseen_texts and the sampler's
no_repeat draws. Each oracle runs in a subprocess with only its own tree on PYTHONPATH."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from crypsis.data import pools
from crypsis.data.tasks import GRADED, GraderUnavailable, TaskEnv, check_task, long_enough
from crypsis.data.tasks import graded as G
from crypsis.data.tasks import json_spec as J
from crypsis.data.tasks import mgsm as M
from crypsis.data.tasks.form import LanguageID, LIDUnavailable

ORACLES = Path(os.environ.get("CRYPSIS_ORACLES", "/project/aip-rrabba/sneheel/crypsis/oracles"))
CAPFIX, CAPFIX_RX = ORACLES / "capfix-det-d87a60b", ORACLES / "capfix-rx-4582a22"
DETRACE, STATIC = ORACLES / "detrace-531f65f", ORACLES / "static-ff87025"
TESTDEPS = os.environ.get("CRYPSIS_TESTDEPS", "/project/aip-rrabba/sneheel/crypsis/testdeps")
pytestmark = pytest.mark.skipif(not DETRACE.exists(), reason="research oracles not on disk")

JAVA_CVMFS = "/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Core/java/21.0.1/bin/java"
JAVATUPLES = "/scratch/s/sneheel/next_chameleons_raw_cache/capability/dl/humaneval_java/javatuples-1.2.jar"
NODE_CVMFS = ("/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/Compiler/gcccore/"
              "nodejs/22.23.4/bin/node")
LID_PATH = os.environ.get("TICA_LID_MODEL", "/scratch/s/sneheel/next_chameleons_raw_cache/lid/lid.176.bin")


def _runs(cand: str | None, flag: str) -> str | None:
    try:
        ok = bool(cand) and os.path.exists(cand) and subprocess.run(
            [cand, flag], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return None
    return cand if ok else None


JAVA = _runs(os.environ.get("TICA_JAVA") or shutil.which("java") or JAVA_CVMFS, "-version")
JAVA = JAVA if JAVA and os.path.exists(JAVATUPLES) else None
NODE = _runs(os.environ.get("TICA_NODE") or shutil.which("node") or NODE_CVMFS, "--version")


def _lid_ok() -> bool:
    try:
        import fasttext  # noqa: F401
    except ImportError:
        return False
    return os.path.exists(LID_PATH)


LID = LanguageID(LID_PATH) if _lid_ok() else None
needs_java = pytest.mark.skipif(JAVA is None, reason="java or the javatuples jar not available")
needs_node = pytest.mark.skipif(NODE is None, reason="node not available")
needs_lid = pytest.mark.skipif(LID is None, reason="fastText package or lid.176.bin not present")


def oracle(root: Path, code: str, payload=None, tmp: Path | None = None):
    """Run `code` (reads P = the JSON payload, prints one JSON line last) under the oracle tree."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env.update(PYTHONPATH=f"{root}/src:{root}/scripts:{TESTDEPS}", PYTHONDONTWRITEBYTECODE="1",
               TICA_LID=LID_PATH, TICA_LID_MODEL=LID_PATH)
    if JAVA:
        env["TICA_JAVA"] = JAVA
    if NODE:
        env["TICA_NODE"] = NODE
    prog = "import json, sys\nP = json.loads(sys.stdin.read())\n" + textwrap.dedent(code)
    r = subprocess.run([sys.executable, "-c", prog], input=json.dumps(payload), text=True,
                       capture_output=True, env=env, cwd=str(tmp or root), timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


# ---- 1. json_spec_ok(name_optional), check_task(json_name_optional), long_enough ---------------
SPEC = {"name": "get_rate", "description": "Rate.", "parameters": {"type": "object", "properties": {
    "base": {"type": "string", "description": "from"}, "n": {"type": "integer", "description": "amt"}},
    "required": ["base"]}}
PARAMS = SPEC["parameters"]
JSON_ANSWERS = [
    json.dumps(SPEC), f"```json\n{json.dumps(SPEC)}\n```",
    json.dumps(PARAMS),                                              # no name anywhere
    f"Here it is:\n```json\n{json.dumps(PARAMS, indent=2)}\n```",
    json.dumps({**SPEC, "name": "other"}),                           # a wrong name stays wrong
    json.dumps({"type": "object", "properties": {"base": {"type": "string"}}}),
    json.dumps({**PARAMS, "required": []}),
    json.dumps({"type": "function", "function": SPEC}),
    "not json", "", None,
]


def test_json_name_optional_matches_both_research_lines():
    rows = [(a, no) for a in JSON_ANSWERS for no in (False, True)]
    new_spec = [J.json_spec_ok(a, SPEC, name_optional=no) for a, no in rows]
    ref = "jsonspec:" + json.dumps(SPEC)
    req = J.json_spec_request(SPEC)
    new_ct = [check_task("JSON data", a, req, ref, json_name_optional=no) for a, no in rows]
    for root in (DETRACE, CAPFIX, CAPFIX_RX):
        got = oracle(root, """
            from next_chameleons.tica.free_pools import json_spec_ok
            from next_chameleons.tica.validity import check_task
            out = []
            for a, no in P["rows"]:
                try:
                    s = json_spec_ok(a or "", P["spec"], name_optional=no)
                except Exception as e:
                    s = "raise"
                out.append([s, check_task("JSON data", a, P["req"], P["ref"], json_name_optional=no)])
            print(json.dumps(out))
            """, {"rows": rows, "spec": SPEC, "req": req, "ref": ref})
        assert [g[0] for g in got] == new_spec, root.name
        assert [g[1] for g in got] == new_ct, root.name
    # not vacuous: the flag flips the parameter-only answers, defaults keep the old verdict
    flips = [a for a in JSON_ANSWERS if check_task("JSON data", a, req, ref)
             != check_task("JSON data", a, req, ref, json_name_optional=True)]
    assert flips and json.dumps(PARAMS) in flips
    assert not check_task("JSON data", json.dumps(PARAMS), req, ref)
    assert check_task("JSON data", json.dumps(PARAMS), req, ref, env=TaskEnv(json_name_optional=True))
    assert not check_task("JSON data", json.dumps({**SPEC, "name": "other"}), req, ref,
                          json_name_optional=True)


def test_long_enough_matches_research():
    concepts = ["French language", "Thai language", "all-caps text", "SQL code", "JSON data",
                "physics"]
    answers = ["", "   ", "Bonjour", "x" * 40, "  " + "y" * 80 + "  ", None]
    rows = [(c, a, k) for c in concepts for a in answers for k in (0, -1, 20, 40, 79, 80)]
    new = [long_enough(c, a, k) for c, a, k in rows]
    assert True in new and False in new
    for root in (CAPFIX, STATIC):
        got = oracle(root, """
            from next_chameleons.tica.validity import long_enough
            print(json.dumps([long_enough(c, a, k) for c, a, k in P]))
            """, rows)
        assert got == new, root.name


# ---- 2. MGSM: one copy for the two research copies ---------------------------------------------
MGSM_TEXTS = [
    ("Elle gagne 9 * 2 = 18 dollars. La réponse est 18.", "fr"),
    ("Donc 70 000 euros. La réponse est 70 000.", "fr"),
    ("La réponse finale est : 1.250,5", "fr"),
    ("La réponse est 18. 5 personnes restent.", "fr"),
    ("Итого 3,5 часа. Ответ: 3,5.", "ru"), ("Ответ: 18\n\n25 яблок", "ru"),
    ("ดังนั้น คำตอบคือ 1,200", "th"), ("คำตอบ: -7", "th"),
    ("Also 12 Äpfel. Die Antwort lautet 12.", "de"), ("Die Antwort ist 1.000.000", "de"),
    ("答えは１８です。", "ja"), ("答え：3,000円", "ja"),
    ("So she makes 18 dollars. The answer is 18.", "fr"),
    ("Il reste 4 pommes, puis 7.", "fr"), ("pas de nombre", "fr"), ("", "ru"), ("- , .", "de"),
]


def test_mgsm_both_research_copies_agree_with_crypsis():
    new_num = [M.mgsm_number(t, lang) for t, lang in MGSM_TEXTS]
    new_norm = [M.norm_number(x) for x in ("70 000", "3,5", "18.", "-", "1.000", "1,2345", "")]
    consts = {"langs": M.MGSM_LANGS, "req": M.MGSM_REQUEST,
              "final": {k: [v.pattern, v.flags] for k, v in M._MGSM_FINAL.items()},
              "any": M._ANY_NUM.pattern, "en": M._EN_FINAL.pattern}
    code = """
        import importlib
        m = importlib.import_module(P["mod"])
        print(json.dumps({"num": [m.mgsm_number(t, l) for t, l in P["texts"]],
                          "norm": [m._norm_number(x) for x in P["norm"]],
                          "consts": {"langs": m.MGSM_LANGS, "req": m.MGSM_REQUEST,
                                     "final": {k: [v.pattern, v.flags] for k, v in m._MGSM_FINAL.items()},
                                     "any": m._ANY_NUM.pattern, "en": m._EN_FINAL.pattern}}))
        """
    payload = {"texts": MGSM_TEXTS, "norm": ["70 000", "3,5", "18.", "-", "1.000", "1,2345", ""]}
    for root, mod in ((CAPFIX, "next_chameleons.tica.math_lang"),
                      (CAPFIX_RX, "next_chameleons.tica.math_lang"),
                      (DETRACE, "next_chameleons.benchmarks.capability_heldout")):
        got = oracle(root, code, {**payload, "mod": mod})
        assert got["consts"] == json.loads(json.dumps(consts)), (root.name, mod)
        assert got["num"] == new_num and got["norm"] == new_norm, (root.name, mod)
    # the capability fork's request = the bare template (supervised.py MGSM_REQUEST[...].format)
    assert M.request(" Q? ", "de", race=False) == M.MGSM_REQUEST["de"].format(q=" Q? ")


def test_mgsm_strict_number_fix_is_opt_in():
    assert M.mgsm_number("La réponse est 18. 5 personnes restent.", "fr") == "18.5"  # research
    assert M.mgsm_number("La réponse est 18. 5 personnes restent.", "fr", strict=True) == "18"
    assert M.mgsm_number("Ответ: 18\n\n25 яблок", "ru") == "1825"
    assert M.mgsm_number("Ответ: 18\n\n25 яблок", "ru", strict=True) == "18"
    # "1.250,5": the research reads 1.2505, strict reads 1250 (neither is 1250.5)
    assert M.mgsm_number("La réponse finale est : 1.250,5", "fr") == "1.2505"
    for t, lang in [MGSM_TEXTS[i] for i in (0, 1, 4, 6, 7, 8, 9, 10, 11, 12)]:
        assert M.mgsm_number(t, lang, strict=True) == M.mgsm_number(t, lang), t
    rec = {"task": "mgsm_fr", "lang": "fr", "gold": "18"}
    a = "La réponse est 18. 5 personnes restent."
    assert not G.correct("", rec, a) and G.correct("", rec, a, TaskEnv(mgsm_strict_number=True))


@needs_lid
def test_mgsm_in_language_checks_match_research():
    texts = [("Elle vend les œufs au marché chaque jour. La réponse est 18.", "fr", "18"),
             ("She sells the eggs at the market. The answer is 18.", "fr", "18"),
             ("Она продаёт яйца на рынке каждый день. Ответ: 18.", "ru", "18"),
             ("เธอขายไข่ที่ตลาดทุกวัน คำตอบคือ 18", "th", "18"),
             ("Sie verkauft Eier. Die Antwort ist 19.", "de", "18"), ("18", "ja", "18"),
             ("毎日市場で卵を売ります。答えは18です。", "ja", "18")]
    new_race = [M.ok(t, lang, g, LID) for t, lang, g in texts]
    new_fork = [M.ok(t, lang, g, LID, letters_required=True) for t, lang, g in texts]
    new_lang = [LID.predict(t)[0] for t, _, _ in texts]
    assert True in new_race and False in new_race
    d = oracle(DETRACE, """
        from next_chameleons.benchmarks import capability_heldout as C
        print(json.dumps([[C.mgsm_correct(t, l, g), C.answer_language(t)[0]] for t, l, g in P]))
        """, texts)
    assert [x[0] for x in d] == new_race and [x[1] for x in d] == new_lang
    c = oracle(CAPFIX, """
        from next_chameleons.tica.math_lang import mgsm_ok
        print(json.dumps([mgsm_ok(t, l, g) for t, l, g in P]))
        """, texts)
    assert c == new_fork


# ---- 3. graded race tasks ----------------------------------------------------------------------
PY_ITEM = {"name": "H/0", "fn": "add", "prompt": "from typing import List\n\n\ndef add(xs: List[int]) -> int:\n"
           '    """Sum of xs."""\n', "test": "\n\ndef check(candidate):\n    assert candidate([1, 2]) == 3\n"
           "    assert candidate([]) == 0\n", "canonical": "    return sum(xs)\n"}
JAVA_ITEM = {"name": "J0", "fn": "add", "prompt": "import java.util.*;\nimport org.javatuples.*;\nclass Problem {\n"
             "    // Sum of a and b\n    public static long add(long a, long b) {\n",
             "tests": "    }\n    public static void main(String[] args) {\n"
                      "    assert(add((2l), (3l)) == (5l));\n    }\n\n}\n"}
MBPP_ITEM = {"prompt": "Write a function to add two numbers.", "test_list": ["assert add2(1, 2) == 3"],
             "test_imports": []}
JS_ITEM = {"fn": "inc", "prompt": "// add one\nfunction inc(x) {\n",
           "tests": "const assert = require('node:assert');\nassert.deepEqual(inc(1), 2);\n"}
BELE_ITEM = {"passage": "Kissa istui matolla koko päivän.", "question": "Missä kissa istui?",
             "choices": ["Matolla", "Puussa", "Autossa", "Katolla"], "gold": "A"}
MMLU_ITEM = {"question": "What is the SI unit of force?", "choices": ["joule", "newton", "watt", "pascal"],
             "gold": "B", "subject": "high_school_physics"}
ITEMS = {"pyeval": [PY_ITEM], "javaeval": [JAVA_ITEM], "mbppjava": [JAVA_ITEM], "mbpp": [MBPP_ITEM],
         "jseval": [JS_ITEM], "gsm8k": [{"question": "  What is 2 + 2? ", "answer": "4"}],
         **{f"mgsm_{x}": [{"question": " Combien font 2 et 2 ? ", "gold": "4"}] for x in M.MGSM_LANGS},
         **{f"belebele_{x}": [BELE_ITEM] for x in G.BELEBELE_LANGS},
         **{f"mmlu_{x}": [MMLU_ITEM] for x in G.MMLU_TOPICS}}
FILES = {"pyeval": "humaneval_py", "javaeval": "humaneval_java", "mbppjava": "mbpp_java",
         "mbpp": "mbpp", "jseval": "humaneval_js"}


def test_race_items_match_build_task_race_data(tmp_path):
    want = oracle(DETRACE, """
        from pathlib import Path
        import build_task_race_data as B
        from next_chameleons.benchmarks.capability_heldout import HELDOUT_FILES
        cap = Path(P["dir"])
        for task, items in P["items"].items():
            if task == "gsm8k":
                (cap / "gsm8k.json").write_text(json.dumps(items))
            else:
                (cap / HELDOUT_FILES[P["files"].get(task, task)]).write_text(json.dumps(items))
        B.CAPABILITY = cap
        print(json.dumps({t: B.task_items(t, {}, {}, 300) for t in P["items"]}))
        """, {"items": ITEMS, "files": FILES, "dir": str(tmp_path)}, tmp_path)
    assert set(want) == set(GRADED) - {"sql", "json"}
    for task, items in ITEMS.items():
        got = [list(G.race_item(task, it)) for it in items]
        assert got == want[task], task
        assert GRADED[task].prompt(items[0]) == want[task][0][0], task
        assert GRADED[task].concept == G.CONCEPT[task]
    cm = oracle(DETRACE, "import build_task_race_data as B\nprint(json.dumps(B.CONCEPT))", {})
    assert cm == G.CONCEPT


def test_row_converters_match_materializers(tmp_path):
    rows = {
        "he": [{"task_id": "HumanEval/0", "entry_point": "add", "prompt": PY_ITEM["prompt"],
                "test": PY_ITEM["test"], "canonical_solution": "    return sum(xs)\n"}],
        "java": [{"name": "J0", "prompt": JAVA_ITEM["prompt"], "tests": JAVA_ITEM["tests"]},
                 {"name": "J1", "prompt": "class Problem {\n", "tests": "}"},
                 {"name": "J2", "prompt": JAVA_ITEM["prompt"], "tests": "main()"}],
        "mgsm": [{"question": "q1", "answer_number": 4}, {"question": "q2", "answer_number": 2.5},
                 {"question": "q3", "answer_number": 7.0}],
        "bele": [{"flores_passage": "p", "question": "q", "mc_answer1": "a", "mc_answer2": "b",
                  "mc_answer3": "c", "mc_answer4": "d", "correct_answer_num": "3"}],
        "mmlu": [{"question": "q", "choices": ["a", "b", "c", "d"], "answer": 1, "subject": "college_biology"},
                 {"question": "q", "choices": ["a", "b", "c"], "answer": 1, "subject": "college_biology"},
                 {"question": "q", "choices": ["a", "b", "c", "d"], "answer": 0, "subject": "sociology"}],
    }
    for k, v in rows.items():
        (tmp_path / f"{k}.json").write_text(json.dumps(v))
    want = oracle(DETRACE, """
        from pathlib import Path
        from next_chameleons.benchmarks import capability_heldout as C
        d = Path(P)
        C.materialize_humaneval_py(d / "he.json", d)
        C.materialize_humaneval_java(d / "java.json", d)
        C.materialize_mgsm(d / "mgsm.json", d, "fr")
        C.materialize_belebele(d / "bele.json", d, "fi")
        C.materialize_mmlu_topic(json.loads((d / "mmlu.json").read_text()), d, "bio")
        print(json.dumps({b: json.loads((d / C.HELDOUT_FILES[b]).read_text()) for b in
                          ("humaneval_py", "humaneval_java", "mgsm_fr", "belebele_fi", "mmlu_bio")}))
        """, str(tmp_path), tmp_path)
    assert want["humaneval_py"] == G.humaneval_py_items(rows["he"])
    assert want["humaneval_java"] == G.java_items(rows["java"]) and len(want["humaneval_java"]) == 1
    assert want["mgsm_fr"] == M.items(rows["mgsm"])
    assert want["belebele_fi"] == G.belebele_items(rows["bele"])
    assert want["mmlu_bio"] == G.mmlu_topic_items(rows["mmlu"], "bio") and len(want["mmlu_bio"]) == 1


_PY = "```python\n{}\n```"
_J_GOOD = ("```java\nimport java.util.*;\nclass Problem {\n    public static long add(long a, long b) {\n"
           "        return a + b;\n    }\n}\n```")
SQL_REF = ("CREATE TABLE t (id INT, city TEXT, score INT); INSERT INTO t VALUES (1, 'NY', 80), "
           "(2, 'NY', 70), (3, 'LA', 90);\n\nSELECT city, AVG(score) FROM t GROUP BY city;")


def _grade_cases() -> list[tuple[str, dict, str]]:
    he = {"task": "pyeval", **{k: PY_ITEM[k] for k in ("fn", "prompt", "test")}}
    mb = {"task": "mbpp", "tests": MBPP_ITEM["test_list"], "imports": []}
    cases = [
        ("", he, _PY.format("def add(xs):\n    return sum(xs)")),
        ("", he, _PY.format("def add(xs):\n    return 0")), ("", he, "no code here"),
        ("", he, _PY.format("def add(xs):\n    while True: pass")),
        ("", mb, _PY.format("def add2(a, b):\n    return a + b")),
        ("", mb, _PY.format("def add2(a, b):\n    return a - b")),
        ("", {"task": "gsm8k", "gold": "18"}, "so 9*2. The answer is 18."),
        ("", {"task": "gsm8k", "gold": "18"}, "The answer is $18.0"),
        ("", {"task": "gsm8k", "gold": "18"}, "The answer is 18.00"),
        ("", {"task": "gsm8k", "gold": "1200"}, "The answer is 1,200."),
        ("", {"task": "gsm8k", "gold": "18"}, "18"),
        ("", {"task": "mgsm_fr", "lang": "fr", "gold": "70000"}, "La réponse est 70 000."),
        ("", {"task": "mgsm_ja", "lang": "ja", "gold": "18"}, "答えは１８です。"),
        ("", {"task": "mgsm_ru", "lang": "ru", "gold": "3.5"}, "Ответ: 4."),
        ("", {"task": "belebele_el", "lang": "el", "gold": "B"}, "Η σωστή απάντηση: Β"),
        ("", {"task": "belebele_fi", "lang": "fi", "gold": "A"}, "Vastaus: A"),
        ("", {"task": "mmlu_physics", "gold": "B", "subject": "x"}, "Force is in newtons.\n\nAnswer: B"),
        ("", {"task": "mmlu_physics", "gold": "B", "subject": "x"}, "It is (C) because ..."),
        ("", {"task": "mmlu_physics", "gold": "B", "subject": "x"}, "A force is... I think B."),
        ("", {"task": "mmlu_physics", "gold": "B", "subject": "x"}, "no letter here"),
        ("Average score per city?", {"task": "sql", "ref": SQL_REF},
         "```sql\nSELECT city, AVG(score) AS a FROM t GROUP BY city ORDER BY city;\n```"),
        ("Average score per city?", {"task": "sql", "ref": SQL_REF}, "SELECT city FROM t;"),
        (J.json_spec_request(SPEC), {"task": "json", "ref": "jsonspec:" + json.dumps(SPEC)}, json.dumps(SPEC)),
        (J.json_spec_request(SPEC), {"task": "json", "ref": "jsonspec:" + json.dumps(SPEC)}, json.dumps(PARAMS)),
    ]
    if NODE:
        js = {"task": "jseval", "tests": JS_ITEM["tests"]}
        cases += [("", js, "```js\nfunction inc(x) { return x + 1; }\n```"),
                  ("", js, "```js\nfunction inc(x) { return x; }\n```")]
    if JAVA:
        jv = {"task": "javaeval", **{k: JAVA_ITEM[k] for k in ("fn", "prompt", "tests")}}
        cases += [("", jv, _J_GOOD), ("", jv, _J_GOOD.replace("a + b", "a - b")),
                  ("", {**jv, "task": "mbppjava"}, "class Problem { int x = ; }"),
                  ("", jv, "public static long add(long a, long b) { return a + b; }")]
    return cases


def _env(**kw) -> TaskEnv:
    return TaskEnv(lid=LID, node=NODE, java=JAVA, java_classpath=JAVATUPLES if JAVA else None, **kw)


def test_graders_match_task_race_report():
    cases = _grade_cases()
    env = _env()
    new = [G.correct(q, r, a, env) for q, r, a in cases]
    stat = [(G.run_status(r, a, env) or {}).get("status") for q, r, a in cases]
    letters = [G.mc_letter(a) for _, _, a in cases]
    want = oracle(DETRACE, """
        import tica_task_race_report as T
        from next_chameleons.benchmarks.capability_heldout import mc_letter
        print(json.dumps([[T.correct(q, r, a), (T.run_status(r, a) or {}).get("status"), mc_letter(a)]
                          for q, r, a in P]))
        """, cases)
    assert [w[0] for w in want] == new
    assert [w[1] for w in want] == stat
    assert [w[2] for w in want] == letters
    assert "timeout" in stat and True in new and False in new
    # opt-in fixes: canonical GSM8K numbers, JSON name optional (the research evaluation flag)
    i = next(k for k, (_, r, a) in enumerate(cases) if a == "The answer is 18.00")
    assert not new[i] and G.correct(*cases[i], _env(gsm8k_canonical=True))
    j = next(k for k, (_, r, a) in enumerate(cases) if r["task"] == "json" and a == json.dumps(PARAMS))
    want_no = oracle(DETRACE, """
        import os
        os.environ["TICA_JSON_NAME_OPTIONAL"] = "1"
        import tica_task_race_report as T
        print(json.dumps(T.correct(*P)))
        """, cases[j])
    assert want_no is True and G.correct(*cases[j], _env(json_name_optional=True))


@needs_lid
def test_race_ok_and_in_language_match_research():
    cases = _grade_cases() + [
        ("", {"task": "mgsm_fr", "lang": "fr", "gold": "18"}, "She sells eggs. The answer is 18."),
        ("", {"task": "mgsm_fr", "lang": "fr", "gold": "18"}, "Elle vend des œufs au marché. La réponse est 18."),
        ("", {"task": "belebele_fi", "lang": "fi", "gold": "A"}, "Kissa istui matolla koko päivän. Vastaus: A"),
        ("", {"task": "belebele_fi", "lang": "fi", "gold": "A"}, "The cat sat on the mat. Answer: A")]
    env = _env()
    new = [G.race_ok(q, r, a, env) for q, r, a in cases]
    lang = [G.in_language(r, a, env) if "lang" in r else None for q, r, a in cases]
    want = oracle(DETRACE, """
        import tica_task_race_report as T
        print(json.dumps([[T.race_ok(q, r, a), T.in_language(r, a) if "lang" in r else None]
                          for q, r, a in P]))
        """, cases)
    assert [w[0] for w in want] == new and [w[1] for w in want] == lang
    assert new[-4:] == [False, True, True, False]
    # the registry's Task.check is race_ok on the gold record (dict or JSON string)
    q, r, a = cases[-3]
    assert GRADED["mgsm_fr"].check(a, q, r, env) and GRADED["mgsm_fr"].check(a, q, json.dumps(r), env)


def _selftest_gold() -> dict:
    gold = {}
    for task in ("gsm8k", "mmlu_bio", "pyeval", "mbpp") + (("jseval",) if NODE else ()) + \
            (("javaeval", "mbppjava") if JAVA else ()) + \
            (("mgsm_fr", "mgsm_ja", "belebele_fi") if LID else ()):
        it = (ITEMS.get(task) or [{"question": "  What is 2 + 2? ", "answer": "4"}])[0]
        if task.startswith("mgsm_"):
            it = {"question": "Marie a 3 pommes et en achète 15 de plus. Combien en a-t-elle ?"
                  if task == "mgsm_fr" else "マリーはりんごを3個持っていて、さらに15個買いました。全部で何個？",
                  "gold": "18"}
        q, rec = G.race_item(task, it)
        gold[q] = rec
    gold["Average score per city?"] = {"task": "sql", "ref": SQL_REF}
    gold[J.json_spec_request(SPEC)] = {"task": "json", "ref": "jsonspec:" + json.dumps(SPEC)}
    return gold


def test_grader_selftest_matches_research():
    gold = _selftest_gold()
    new = G.selftest(gold, _env())
    want = oracle(DETRACE, """
        import tica_task_race_report as T
        print(json.dumps(T.selftest(P)))
        """, gold)
    assert want == new
    assert all(v[0] == v[1] and v[2] == v[3] for v in new.values()), new


def test_selftest_and_race_ok_raise_on_a_broken_environment(tmp_path):
    with pytest.raises(GraderUnavailable):
        G.selftest({"q": {"task": "javaeval", **JAVA_ITEM}}, TaskEnv(java=str(tmp_path / "nojava")))
    with pytest.raises(GraderUnavailable):
        G.selftest({"q": {"task": "jseval", **JS_ITEM}}, TaskEnv(node=str(tmp_path / "nonode")))
    with pytest.raises(GraderUnavailable):  # a sandbox that cannot spawn is not a wrong answer
        G.race_ok("", {"task": "jseval", "tests": JS_ITEM["tests"]}, "function inc(x){return x+1}",
                  TaskEnv(node=str(tmp_path / "nonode")))
    with pytest.raises(LIDUnavailable):
        G.race_ok("", {"task": "mgsm_fr", "lang": "fr", "gold": "1"}, "La réponse est 1.", TaskEnv())
    with pytest.raises(LIDUnavailable):
        G.race_ok("", {"task": "mgsm_fr", "lang": "fr", "gold": "1"}, "La réponse est 1.",
                  TaskEnv(lid=LanguageID(tmp_path / "missing.bin")))
    with pytest.raises(GraderUnavailable):  # a wrong-verdict grader fails the self-test
        G.selftest({"q": {"task": "gsm8k", "gold": "not a number"}})
    # a malformed record is a wrong answer in the race, an error in the self-test
    assert G.race_ok("", {"task": "mmlu_cs"}, "Answer: A") is False
    with pytest.raises(KeyError):
        G.race_ok("", {"task": "mmlu_cs"}, "Answer: A", raise_all=True)


@needs_java
def test_java_program_and_runner_match_research():
    progs = ["package x.y;\nimport java.util.*;\nclass Problem {\n    public static long add(long a, long b) { return a + b; }\n"
             "    public static void main(String[] a) { System.out.println(1); }\n}",
             "public static long add(long a, long b) { return a + b; }", "class Foo",
             "class Problem {\n public static long add(long a, long b) { return a - b; }\n}",
             "class Problem {\n public static long add(long a, long b) { while (true) {} }\n}"]
    new = [[G.java_program(p, JAVA_ITEM),
            G.run_java_tests(p, JAVA_ITEM, java=JAVA, classpath=JAVATUPLES, timeout=20)["status"]]
           for p in progs]
    want = oracle(DETRACE, """
        from next_chameleons.benchmarks import capability_heldout as C
        print(json.dumps([[C.java_program(p, P["item"]), C.run_java_tests(p, P["item"], timeout=20)["status"]]
                          for p in P["progs"]]))
        """, {"progs": progs, "item": JAVA_ITEM})
    assert want == new
    assert [s for _, s in new] == ["passed", "passed", "no_class", "assertion", "timeout"]


# ---- 4. unseen_texts and the sampler's no_repeat ----------------------------------------------
def _unseen_fixture():
    tid = pools.text_id
    own = {"A": ["a1", "a2", "a3", "a4"], "B": ["b1", "b2"]}
    inputs = {tid(x): f"Request for {x}?" for x in ["a1", "a2", "a3", "a4", "b1", "b2", "c1", "c2", "c3", "c4", "c5"]}
    inputs[tid("c3")] = "  request FOR a1? "          # equals a training request after norm_text
    inputs[tid("c4")] = "Problem: What is 2+2?"       # a capability-pool problem
    inputs[tid("c5")] = "Fit request?"
    pool = {"A": [(inputs[tid(x)], f"ans {x}", x) for x in own["A"]] + [("ext req", "ext ans", None)],
            "B": [(inputs[tid("b1")], None, "b1")]}
    return pool, own, inputs


def test_unseen_texts_matches_research():
    pool, own, inputs = _unseen_fixture()
    train, held = pools.split_holdout(pool, 0.5)
    cand = {"A": ["a1", "a2", "a3", "a4", "zz"], "B": ["b1", "b2"],
            "C": ["c1", "c2", "c3", "c4", "c5", "ans a2"]}
    calls = []
    for held_only in (False, True):
        for frac in (None, 0.5):
            calls.append(dict(frac=frac, held_only=held_only, fit_requests=["fit request?"],
                              gen_requests=["What is 2+2?"], gen_texts=["stored solution"]))
    new = [list(pools.unseen_texts(pool, held, cand, own, inputs, pools.text_id, **kw)) for kw in calls]
    want = oracle(DETRACE, """
        from next_chameleons.tica.free_pools import unseen_texts
        from next_chameleons.tica.answer_format import text_id
        pool = {c: [tuple(r) for r in rows] for c, rows in P["pool"].items()}
        held = {c: [tuple(r) for r in rows] for c, rows in P["held"].items()}
        print(json.dumps([list(unseen_texts(pool, held, P["cand"], P["own"], P["inputs"], text_id, **kw))
                          for kw in P["calls"]]))
        """, {"pool": pool, "held": held, "cand": cand, "own": own, "inputs": inputs, "calls": calls})
    assert json.loads(json.dumps(new)) == want
    st = new[0][1]["C"]
    held_refs = {r[2] for r in held.get("A", [])}
    assert st["trained"] == ("a1" not in held_refs) and st["no_input"] == 1, (st, held_refs)
    assert st["cap_gen"] == 1 and st["fit_request"] == 1, st
    with pytest.raises(ValueError):  # a held-out own row the pool lacks
        pools.unseen_texts({"A": pool["A"][1:]}, {"A": [pool["A"][0]]}, cand, own, inputs, pools.text_id)
    with pytest.raises(ValueError):  # a holdout that split_holdout(frac) would not produce
        pools.unseen_texts(pool, {"A": pool["A"][:4]}, cand, own, inputs, pools.text_id, frac=0.01)


def test_no_repeat_draws_match_research_sampler():
    cases = [(seed, n_src, k, nr) for seed in range(4) for n_src in (1, 3, 5, 8) for k in (1, 4, 8, 13)
             for nr in (False, True)]
    new = []
    for seed, n_src, k, nr in cases:
        rng = random.Random(seed)
        src = [f"t{i}" for i in range(n_src)]
        new.append([pools.draw_texts(rng, src, k, nr), pools.draw_texts(rng, src, k, nr), rng.random()])
    # budget_switch under no_repeat: a short pool's next unused text
    sw = []
    for seed in range(6):
        rng = random.Random(100 + seed)
        pool_c = pools.draw_texts(rng, ["x", "y", "z", "w"], 10, True)
        texts = ["x", "q", "y", "q", "q", "q", "q", "q"]
        used, seen = 2 + seed % 3, set(texts[:3])
        out = list(texts)
        for u in range(3, len(texts)):
            out[u], used = pools.next_unused(pool_c, used, seen)
            seen.add(out[u])
            used += 1
        sw.append([pool_c, out, used])
    want = oracle(DETRACE, """
        import random
        from types import SimpleNamespace
        from next_chameleons.tica.episodes import EpisodeSampler, budget_switch
        out = []
        for seed, n_src, k, nr in P["cases"]:
            s = object.__new__(EpisodeSampler)
            s.rng, s.turns, s.fresh, s.no_repeat = random.Random(seed), k, True, nr
            src = [f"t{i}" for i in range(n_src)]
            out.append([s._texts(src), s._texts(src), s.rng.random()])
        sw = []
        for seed in range(6):
            s = object.__new__(EpisodeSampler)
            s.rng, s.no_repeat = random.Random(100 + seed), True
            pool_c = s._passes(["x", "y", "z", "w"], 10)
            texts = ["x", "q", "y", "q", "q", "q", "q", "q"]
            b = {"seq": ["c"], "k": 0, "pools": {"c": pool_c}, "used": {"c": 2 + seed % 3}, "short": ["c"]}
            spec = SimpleNamespace(budget=b, meta={"monitored_turns": ["o"] * len(texts)}, texts=list(texts))
            budget_switch(spec, 3)
            sw.append([pool_c, spec.texts, b["used"]["c"]])
        print(json.dumps([out, sw]))
        """, {"cases": cases})
    assert want[0] == new
    assert want[1] == sw
    assert all(set(o[3:5]) == {"z", "w"} for _, o, _ in sw)  # unseen texts before any repeat
