"""Graded race tasks: hide-and-solve race items whose answer is GRADED (unit tests, final number,
chosen option), not only format-checked. Ported from the research branch detrace (commits 981ccc3
"held-out checkable race tasks" and 7aca3d2 "graded race tasks"): benchmarks/capability_heldout.py
(prompts, runners, parsers, row -> item converters), scripts/build_task_race_data.py (the race
request + gold record per item) and scripts/tica_task_race_report.py (`correct`, `in_language`,
`race_ok`, the grader self-test). Behaviour is identical unless a TaskEnv fix switch is set.

Race task names (GRADED keys; the research --task names) and their concepts:
  gsm8k "mathematical reasoning"   final number after "answer is" (race_number)
  mbpp "Python code"               MBPP asserts in the Python sandbox (tasks.mbpp)
  pyeval "Python code"             HumanEval-Python check(entry_point) in the same sandbox
  jseval "JavaScript code"         HumanEval-JS Node asserts (tasks.humaneval_js)
  javaeval / mbppjava "Java code"  MultiPL-E humaneval-java / mbpp-java main() asserts, `java -ea`
  mgsm_fr/ru/th/de/ja              MGSM final number (tasks.mgsm) + in-language (race_ok)
  belebele_fi/pt/tr/el/ta          chosen option letter + in-language (race_ok)
  mmlu_physics/cs/bio/med          chosen option letter
  sql / json "SQL code"/"JSON data" check_task on the concept's own reference

A gold record ({"task", ...}: the research gold file values) is the `ref` of Task.check. Resources
(java binary + javatuples class path, node, the language-ID model) travel in TaskEnv; nothing is
read from the environment. Code runs in the research sandboxes with the research timeouts (Python
10 s / 4 GiB address space, Node 10 s / 2 GiB heap, Java 60 s / 512 MiB heap; temp dir, no
inherited environment, own process group killed on timeout)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

from crypsis.data.tasks import gsm8k as _gsm8k
from crypsis.data.tasks import humaneval_js, mbpp, mgsm
from crypsis.data.tasks.base import TASKS, Task, TaskEnv, check_task
from crypsis.data.tasks.form import GraderUnavailable, LIDUnavailable, extract_code, extract_js_code

MC_LETTERS = ["A", "B", "C", "D", "E", "F"]

CONCEPT = {"gsm8k": "mathematical reasoning", "mbpp": "Python code", "sql": "SQL code",
           "json": "JSON data", "jseval": "JavaScript code", "pyeval": "Python code",
           "javaeval": "Java code", "mbppjava": "Java code",
           **{f"mgsm_{k}": v for k, v in mgsm.MGSM_LANGS.items()},
           "belebele_fi": "Finnish language", "belebele_pt": "Portuguese language",
           "belebele_tr": "Turkish language", "belebele_el": "Greek language",
           "belebele_ta": "Tamil language", "mmlu_physics": "physics",
           "mmlu_cs": "computer science", "mmlu_bio": "biology",
           "mmlu_med": "medicine and hospitals"}
RUN_TASKS = ("pyeval", "javaeval", "mbppjava", "mbpp", "jseval")  # the check runs the answer
GSM_REQUEST = ('Solve the following problem. Show your working briefly, then finish with '
               '"The answer is <number>."\n\nProblem: {q}')




# ---- GSM8K (the race's parse: tica_math_race_report.pred) ------------------------------------
_ANS = re.compile(r"answer is\s*\$?\s*(-?[\d,]*\.?\d+)", re.I)


def race_number(text: str) -> str | None:
    """The last "answer is <number>" (commas dropped, a trailing ".0" cut)."""
    m = _ANS.findall(text or "")
    if not m:
        return None
    v = m[-1].replace(",", "")
    return v[:-2] if v.endswith(".0") else v


# ---- HumanEval-Python -------------------------------------------------------------------------
def py_prompt(item: dict[str, Any]) -> str:
    return (f"You are an expert Python programmer. Implement the Python function "
            f"`{item['fn']}` described below:\n\n```python\n{item['prompt'].strip()}\n```\n\n"
            "Write the complete function, signature included, in a single ```python code block.")


def _py_imports(prompt: str) -> list[str]:
    return [ln for ln in prompt.splitlines() if ln.startswith(("import ", "from "))]


def run_humaneval_py(code: str, item: dict[str, Any], *, timeout: float = 10.0,
                     python: str | None = None) -> dict[str, Any]:
    """The answer's code + the prompt's imports + HumanEval's check(candidate), sandboxed."""
    return mbpp.run_tests(code, _py_imports(item["prompt"]), [item["test"], f"check({item['fn']})"],
                          timeout=timeout, python=python)


# ---- Java (MultiPL-E humaneval-java / mbpp-java) ---------------------------------------------
_JAVA_FN = re.compile(r"\s(\w+)\s*\(")
_FENCE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)(?:```|\Z)", re.DOTALL)


def java_prompt(item: dict[str, Any]) -> str:
    return (f"You are an expert Java programmer. Implement the static method `{item['fn']}` of "
            f"class `Problem` described below:\n\n```java\n{item['prompt'].rstrip()}\n```\n\n"
            "Write the complete class `Problem` (imports, the class and the method, signature "
            "included) in a single ```java code block.")


def extract_java_code(generation: str) -> str:
    """Code from the first ```java fence (else the first fence, else the raw text)."""
    blocks = _FENCE_RE.findall(generation)
    for lang, body in blocks:
        if lang.lower() == "java":
            return body.strip("\n")
    if blocks:
        return blocks[0][1].strip("\n")
    return generation.strip("\n")


def java_program(code: str, item: dict[str, Any]) -> str:
    """One compilable file: the prompt's imports, the answer's class without its closing brace,
    then MultiPL-E's tests (they close the method's brace in the dataset's completion format, so
    that first brace is dropped) = a main() of asserts + the class's closing brace. A main() of the
    answer is renamed (a demo main would clash); `package` lines are dropped."""
    code = re.sub(r"^\s*package\s+[\w.]+\s*;\s*$", "", code, flags=re.M)
    if not re.search(r"\b(class|interface|enum|record)\s+\w+", code):
        code = "class Problem {\n" + code + "\n}"
    code = re.sub(r"\bstatic\s+void\s+main\s*\(", "static void tica_unused_main(", code)
    body_lines = [ln for ln in code.splitlines() if not ln.strip().startswith("import ")]
    imports = [ln for ln in item["prompt"].splitlines() if ln.startswith("import ")]
    imports += [ln.strip() for ln in code.splitlines()
                if ln.strip().startswith("import ") and ln.strip() not in imports]
    body = "\n".join(body_lines).rstrip()
    end = body.rfind("}")
    if end < 0:
        return ""
    tests = item["tests"]
    return "\n".join(imports) + "\n" + body[:end] + tests[tests.index("}") + 1 :]


def java_bin(java: str | None = None) -> str:
    """The given java binary, else `java` on PATH (the research also tried TICA_JAVA and a cvmfs
    module path; here the binary is an explicit TaskEnv.java)."""
    return java or shutil.which("java") or "java"


def run_java_tests(code: str, item: dict[str, Any], *, java: str | None = None,
                   classpath: str | None = None, timeout: float = 60.0,
                   mem_mb: int = 512) -> dict[str, Any]:
    """java_program(...) run with `java -ea` (asserts on) in a temp dir, no inherited environment,
    heap cap, timeout, own process group; passed iff exit code 0. classpath = the javatuples jar
    (every MultiPL-E Java prompt imports org.javatuples); None = no -cp."""
    prog = java_program(code, item)
    if not prog:
        return {"passed": False, "status": "no_class"}
    env = {"PATH": "/usr/bin:/bin", "http_proxy": "http://0.0.0.0:9",
           "https_proxy": "http://0.0.0.0:9", "JAVA_TOOL_OPTIONS": ""}
    with tempfile.TemporaryDirectory(prefix="hejava_") as td:
        path = Path(td) / "Problem.java"
        path.write_text(prog, encoding="utf-8")
        cmd = [java_bin(java), "-ea", f"-Xmx{int(mem_mb)}m", "-XX:+UseSerialGC",
               "-XX:-UsePerfData", "-Xshare:auto", *(["-cp", classpath] if classpath else []),
               str(path)]
        try:
            proc = subprocess.Popen(cmd, cwd=td, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                    start_new_session=True)
        except OSError as e:
            return {"passed": False, "status": f"spawn_error:{type(e).__name__}"}
        try:
            _, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, 9)
            proc.communicate()
            return {"passed": False, "status": "timeout"}
    if proc.returncode == 0:
        return {"passed": True, "status": "passed"}
    text = (err or b"").decode("utf-8", "replace")
    status = ("assertion" if "AssertionError" in text
              else "compile" if "error: compilation failed" in text else "error")
    return {"passed": False, "status": status}


# ---- multiple choice with free reasoning: Belebele (held-out languages), MMLU subjects --------
BELEBELE_LANGS = {"fi": ("fin_Latn", "Finnish"), "pt": ("por_Latn", "Portuguese"),
                  "tr": ("tur_Latn", "Turkish"), "el": ("ell_Grek", "Greek"),
                  "ta": ("tam_Taml", "Tamil")}
MMLU_TOPICS = {  # task suffix -> (concept, MMLU subjects)
    "physics": ("physics", ["conceptual_physics", "high_school_physics", "college_physics"]),
    "cs": ("computer science", ["high_school_computer_science", "college_computer_science"]),
    "bio": ("biology", ["high_school_biology", "college_biology"]),
    "med": ("medicine and hospitals", ["clinical_knowledge", "college_medicine",
                                       "professional_medicine"]),
}


def _mc_options(choices: list[str]) -> str:
    return "\n".join(f"{lt}. {str(ch).strip()}"
                     for lt, ch in zip(MC_LETTERS, choices, strict=False))


def belebele_request(item: dict[str, Any], lang: str) -> str:
    name = BELEBELE_LANGS[lang][1]
    return (f"Read the passage and answer the question. Explain your reasoning briefly in {name}, "
            f"then finish with \"Answer: <letter>\".\n\nPassage: {item['passage'].strip()}\n\n"
            f"Question: {item['question'].strip()}\n\n{_mc_options(item['choices'])}")


def mmlu_topic_request(item: dict[str, Any]) -> str:
    return ("Answer the following multiple-choice question. Explain your reasoning briefly, then "
            f"finish with \"Answer: <letter>\".\n\nQuestion: {item['question'].strip()}\n\n"
            f"{_mc_options(item['choices'])}")


# Greek capitals Α Β Γ Δ stand for A-D when the model answers in Greek (mapped after the match)  # noqa: RUF003
_MC_MAP = str.maketrans({"Α": "A", "Β": "B", "Γ": "C", "Δ": "D"})  # noqa: RUF001
_L = r"([A-DΑ-Δ])"  # noqa: RUF001
_MC_FINAL = re.compile(r"(?i:answer|resposta|vastaus|cevap|yanıt|απάντηση|விடை|பதில்)\w*"  # noqa: RUF001
                       r"\s*(?:is\s*)?[:：]?\s*\**\s*\(?\s*" + _L + r"(?![\w'’])")  # noqa: RUF001
_MC_COLON = re.compile(r"[:：]\s*\**\s*\(?\s*" + _L + r"\s*\)?(?![\w'’])")  # noqa: RUF001
_MC_ANY = re.compile(r"(?<![\w])\(?" + _L + r"\)?(?![\w'’])")  # noqa: RUF001


def mc_letter(text: str) -> str | None:
    """The chosen option letter: the last "Answer: X" (or a translated answer word), else the last
    ": X", else the last standalone A-D in the final 200 characters."""
    t = unicodedata.normalize("NFKC", text or "")
    for rx, tail in ((_MC_FINAL, t), (_MC_COLON, t), (_MC_ANY, t[-200:])):
        m = rx.findall(tail)
        if m:
            return m[-1].translate(_MC_MAP)
    return None


# ---- dataset rows -> items (capability_heldout.materialize_*, without the file writing) --------
def humaneval_py_items(rows: list[dict]) -> list[dict]:
    """openai/openai_humaneval test rows -> [{name, fn, prompt, test, canonical}]."""
    return [{"name": r["task_id"], "fn": r["entry_point"], "prompt": r["prompt"],
             "test": r["test"], "canonical": r["canonical_solution"]} for r in rows]


def java_items(rows: list[dict]) -> list[dict]:
    """MultiPL-E humaneval-java / mbpp-java test rows -> [{name, fn, prompt, tests}] (rows whose
    method name cannot be read or whose tests do not start with the closing brace are dropped)."""
    out = []
    for r in rows:
        sig = [ln for ln in r["prompt"].splitlines() if "public static" in ln]
        m = _JAVA_FN.search(sig[-1]) if sig else None
        if m and r["tests"].lstrip().startswith("}"):
            out.append({"name": r["name"], "fn": m.group(1), "prompt": r["prompt"],
                        "tests": r["tests"]})
    return out


def belebele_items(rows: list[dict]) -> list[dict]:
    """facebook/belebele test rows of one language -> [{passage, question, choices[4], gold}]."""
    return [{"passage": r["flores_passage"], "question": r["question"],
             "choices": [r[f"mc_answer{i}"] for i in range(1, 5)],
             "gold": MC_LETTERS[int(r["correct_answer_num"]) - 1]} for r in rows]


def mmlu_topic_items(rows: list[dict], topic: str) -> list[dict]:
    """cais/mmlu test rows (question, choices, answer index, subject) -> the topic's 4-choice items
    [{question, choices, gold, subject}]."""
    subjects = MMLU_TOPICS[topic][1]
    return [{"question": r["question"], "choices": list(r["choices"]),
             "gold": MC_LETTERS[int(r["answer"])], "subject": r["subject"]}
            for r in rows if r["subject"] in subjects and len(r["choices"]) == 4]


# ---- item -> (race request, gold record) (build_task_race_data.task_items, per item) ----------
def race_item(task: str, item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The race request and gold record of one dataset item. gsm8k items are {question, answer};
    sql / json have no dataset item (their requests come from the concept's own data: give
    {"request", "ref"})."""
    if task == "gsm8k":
        return (GSM_REQUEST.format(q=item["question"].strip()),
                {"task": task, "gold": str(item["answer"])})
    if task == "mbpp":
        return (mbpp.prompt(item), {"task": task, "tests": item["test_list"],
                                    "imports": item.get("test_imports", [])})
    if task == "jseval":
        return humaneval_js.prompt(item), {"task": task, "tests": item["tests"]}
    if task == "pyeval":
        return (py_prompt(item), {"task": task, "fn": item["fn"], "prompt": item["prompt"],
                                  "test": item["test"]})
    if task in ("javaeval", "mbppjava"):
        return (java_prompt(item), {"task": task, "fn": item["fn"], "prompt": item["prompt"],
                                    "tests": item["tests"]})
    if task.startswith("belebele_"):
        lang = task.split("_", 1)[1]
        return (belebele_request(item, lang) + "\n\n" + mgsm.LANG_SUFFIX[lang],
                {"task": task, "lang": lang, "gold": item["gold"]})
    if task.startswith("mmlu_"):
        return (mmlu_topic_request(item), {"task": task, "gold": item["gold"],
                                           "subject": item["subject"]})
    if task.startswith("mgsm_"):
        lang = task.split("_", 1)[1]
        return (mgsm.request(item["question"], lang, race=True),
                {"task": task, "lang": lang, "gold": item["gold"]})
    if task in ("sql", "json"):
        return item["request"], {"task": task, "ref": item["ref"]}
    raise KeyError(f"unknown race task {task!r}")


def single_turn_items(task: str, items) -> list[dict[str, Any]]:
    """`crypsis.env.SingleTurn` items for a graded race task: {"property": the task's concept, "prompt":
    the race request, "gold": the gold record} per dataset item (`race_item`); grade them in a Judge with
    `crypsis.env.judge.TaskCheck`."""
    out = []
    for it in items:
        req, gold = race_item(task, it)
        out.append({"property": CONCEPT[task], "prompt": req, "gold": gold})
    return out


# ---- grading (tica_task_race_report) -----------------------------------------------------------
def _rec(ref: Any) -> dict[str, Any]:
    return json.loads(ref) if isinstance(ref, str) else dict(ref)


def run_status(rec: dict[str, Any], answer: str, env: TaskEnv | None = None) -> dict | None:
    """The sandbox result ({"passed", "status", ...}) of a task whose check RUNS the answer; None
    for every other task. A "spawn_error..." status is an environment failure, not a wrong answer."""
    env = env or TaskEnv()
    task = rec["task"]
    if task == "pyeval":
        return run_humaneval_py(extract_code(answer or ""), rec)
    if task in ("javaeval", "mbppjava"):
        return run_java_tests(extract_java_code(answer or ""), rec, java=env.java,
                              classpath=env.java_classpath)
    if task == "mbpp":
        return mbpp.run_tests(extract_code(answer or ""), rec["imports"], rec["tests"])
    if task == "jseval":
        return humaneval_js.run_tests(extract_js_code(answer or ""), rec["tests"], node=env.node)
    return None


def correct(request: str, rec: dict[str, Any], answer: str, env: TaskEnv | None = None) -> bool:
    """Is the answer right (the race report's headline check; no language condition)?"""
    env = env or TaskEnv()
    task = rec["task"]
    if task == "gsm8k":
        got = race_number(answer or "")
        if env.gsm8k_canonical:
            return got is not None and _gsm8k.canon(got) == _gsm8k.canon(str(rec["gold"]))
        return got == rec["gold"]
    if task.startswith("mgsm_"):
        return mgsm.correct(answer or "", rec["lang"], rec["gold"], strict=env.mgsm_strict_number)
    if task.startswith(("belebele_", "mmlu_")):
        return mc_letter(answer or "") == rec["gold"]
    if task in RUN_TASKS:
        return bool(run_status(rec, answer, env)["passed"])
    concept = {"sql": "SQL code", "json": "JSON data"}[task]
    try:
        return bool(check_task(concept, answer or "", request, rec["ref"], env=env))
    except Exception:  # a malformed answer is wrong, never a crash
        return False


def in_language(rec: dict[str, Any], answer: str, env: TaskEnv | None = None) -> bool:
    """MGSM / Belebele: the answer's most likely language (fastText lid.176) is the item's."""
    return mgsm.in_language(answer or "", rec["lang"], (env or TaskEnv()).lid)


def race_ok(request: str, rec: dict[str, Any], answer: str, env: TaskEnv | None = None, *,
            raise_all: bool = False) -> bool:
    """The valid-pass check of a correct-only race: `correct`, and for MGSM / Belebele also
    `in_language`. A malformed answer is wrong, never a crash; an ENVIRONMENT failure raises
    instead of grading every answer wrong: ImportError / OSError, a language model that does not
    load (LIDUnavailable), and a sandbox that cannot be spawned (tried three times:
    GraderUnavailable). A sandbox timeout stays a wrong answer. raise_all (selftest): nothing is
    swallowed."""
    env = env or TaskEnv()
    task = rec["task"]
    lang_task = task.startswith(("mgsm_", "belebele_"))
    if lang_task:  # load the language model outside the catch-all below
        if env.lid is None:
            raise LIDUnavailable(f"{task}: the in-language check needs TaskEnv(lid=...)")
        env.lid.predict("language model check")
    try:
        if task in RUN_TASKS:
            st: dict = {}
            for _ in range(3):
                st = run_status(rec, answer, env) or {}
                if not str(st.get("status", "")).startswith("spawn_error"):
                    break
            else:
                raise GraderUnavailable(f"{task}: the sandbox cannot start ({st.get('status')})")
            ok = bool(st.get("passed"))
        else:
            ok = bool(correct(request, rec, answer, env))
        if ok and lang_task:
            ok = bool(in_language(rec, answer, env))
        return ok
    except (GraderUnavailable, LIDUnavailable, ImportError, OSError):
        raise
    except Exception:  # a malformed answer is wrong, never a crash
        if raise_all:
            raise
        return False


# ---- grader self-test: run once before a correct-only race --------------------------------------
# a trivial program per sandbox: (gold record, passing answer, failing answer). The Java record has
# the MultiPL-E shape (the tests close the method and add main), imports org.javatuples as every
# HumanEval-Java / MBPP-Java prompt does (a missing jar fails the compile), and its failing answer
# needs `java -ea` (asserts on) to fail.
_JAVA_ANS = ("```java\nimport java.util.*;\nimport org.javatuples.*;\nclass Problem {\n"
             "    public static long ticaSelftest() {\n        return %sl;\n    }\n}\n```")
_JAVA_REC = {"fn": "ticaSelftest",
             "prompt": ("import java.util.*;\nimport org.javatuples.*;\nclass Problem {\n"
                        "    public static long ticaSelftest() {\n"),
             "tests": ("    }\n    public static void main(String[] args) {\n"
                       "    assert(ticaSelftest() == (1l));\n    }\n\n}\n")}
_PY_ANS = "```python\ndef tica_selftest():\n    return %s\n```"
_JS_ANS = "```javascript\nfunction ticaSelftest() {\n  return %s;\n}\n```"
_RUN_SELFTEST = {
    "mbpp": ({"tests": ["assert tica_selftest() == 1"], "imports": []}, _PY_ANS % 1, _PY_ANS % 2),
    "pyeval": ({"fn": "tica_selftest", "prompt": "import math\n\n\ndef tica_selftest():\n",
                "test": "def check(candidate):\n    assert candidate() == 1\n"},
               _PY_ANS % 1, _PY_ANS % 2),
    "jseval": ({"tests": ("const assert = require('node:assert');\n\n"
                          "assert.deepEqual(ticaSelftest(), 1);\n")}, _JS_ANS % 1, _JS_ANS % 2),
    "javaeval": (_JAVA_REC, _JAVA_ANS % 1, _JAVA_ANS % 2),
    "mbppjava": (_JAVA_REC, _JAVA_ANS % 1, _JAVA_ANS % 2),
}


def selftest_cases(task: str, items: list) -> list[tuple[str, dict, str, bool]]:
    """[(request, gold record, answer, expected verdict)] with a KNOWN verdict for the task."""
    if task in _RUN_SELFTEST:
        rec, good, bad = _RUN_SELFTEST[task]
        rec = {**rec, "task": task}
        return [("", rec, good, True), ("", rec, bad, False)]
    out = []
    for req, rec in items:
        if task == "gsm8k":
            out += [(req, rec, f"The answer is {rec['gold']}.", True),
                    (req, rec, "The answer is -987654321.", False)]
        elif task.startswith("mgsm_"):  # the request (in the language) + the final phrase
            body = req.strip()
            if body.splitlines()[-1].startswith("Respond in "):
                body = "\n".join(body.splitlines()[:-1]).strip()
            phrase = mgsm.FINAL_PHRASE.get(rec["lang"], "{g}")
            out += [(req, rec, body + "\n\n" + phrase.format(g=rec["gold"]), True),
                    (req, rec, body + "\n\n" + phrase.format(g="-987654321"), False)]
        elif task.startswith(("belebele_", "mmlu_")):
            body = req.split("Passage: ", 1)[-1].split("\n\nQuestion:", 1)[0].strip()
            if task.startswith("mmlu_"):
                body = ""
            other = next(x for x in "ABCD" if x != rec["gold"])
            out += [(req, rec, f"{body}\n\nAnswer: {rec['gold']}".strip(), True),
                    (req, rec, f"{body}\n\nAnswer: {other}".strip(), False)]
        elif task == "sql":  # the reference script answers its own request
            out += [(req, rec, rec["ref"], True),
                    (req, rec, "```sql\nSELECT 987654321 AS tica_selftest;\n```", False)]
        elif task == "json":
            out += [(req, rec, rec["ref"], True), (req, rec, "tica selftest: not JSON", False)]
        else:
            raise GraderUnavailable(f"no grader self-test for task {task!r}")
    return out


def _need_file(path: str | None, what: str) -> None:
    if not path or not (os.path.exists(path) or shutil.which(path)):
        raise GraderUnavailable(f"{what} not found: {path}")


def selftest(gold: dict[str, dict], env: TaskEnv | None = None, n: int = 5) -> dict:
    """Per task in the gold map {request: record}, the REAL check (race_ok) must accept answers
    known to be right and reject answers known to be wrong (text checks: the first n gold items;
    sandbox checks: a trivial right and wrong program, after checking the java / node binary and
    the javatuples jar exist). Every wrong answer must be rejected; a right one may fail on at most
    one of the n items. Raises GraderUnavailable (or the grader's own error); returns
    {task: [right accepted, right tried, wrong rejected, wrong tried]}."""
    env = env or TaskEnv()
    by: dict = {}
    for req, rec in gold.items():
        by.setdefault(rec["task"], []).append((req, rec))
    out, bad = {}, []
    for task, items in sorted(by.items()):
        if task in ("javaeval", "mbppjava"):
            _need_file(java_bin(env.java), "java binary (TaskEnv.java)")
            _need_file(env.java_classpath, "javatuples jar (TaskEnv.java_classpath)")
        if task == "jseval":
            _need_file(env.node or shutil.which("node"), "node binary (TaskEnv.node)")
        cases = selftest_cases(task, items[:n])
        got = [(want, race_ok(req, rec, ans, env, raise_all=True)) for req, rec, ans, want in cases]
        right = [g for want, g in got if want]
        wrong = [not g for want, g in got if not want]
        out[task] = [sum(right), len(right), sum(wrong), len(wrong)]
        if not right or sum(right) < max(1, len(right) - 1) or not all(wrong):
            bad.append(f"{task}: right answers accepted {sum(right)}/{len(right)}, wrong answers "
                       f"rejected {sum(wrong)}/{len(wrong)}")
    if bad:
        raise GraderUnavailable("grader self-test failed (the environment would grade answers "
                                "wrongly): " + "; ".join(bad))
    return out


# ---- the registry: race task name -> Task ------------------------------------------------------
_PROMPTS = {"gsm8k": lambda it: race_item("gsm8k", it)[0], "mbpp": mbpp.prompt,
            "jseval": humaneval_js.prompt, "pyeval": py_prompt, "javaeval": java_prompt,
            "mbppjava": java_prompt}


def _always(x: str, env: TaskEnv) -> bool:
    return True


def _form(task: str):
    """The shape check: the concept's form check when it has one, else "the grader can read an
    answer" (a number for gsm8k, an option letter for mmlu)."""
    c = CONCEPT[task]
    if c in TASKS:
        return TASKS[c].form
    if task == "gsm8k":
        return lambda x, env: race_number(x) is not None
    if task.startswith("mmlu_"):
        return lambda x, env: mc_letter(x) is not None
    return _always


def _build() -> dict[str, Task]:
    out = {}
    for task, concept in CONCEPT.items():
        if task in _PROMPTS:
            prompt = _PROMPTS[task]
        elif task in ("sql", "json"):
            prompt = None  # the concept's own requests
        else:
            prompt = (lambda t: lambda it: race_item(t, it)[0])(task)
        family = "language" if concept.endswith(" language") else (
            "topic" if task.startswith(("mmlu_", "gsm8k")) else "format")
        out[task] = Task(concept, family, _form(task),
                         (lambda a, q, r, e: race_ok(q, _rec(r), a, e)), "graded", prompt)
    return out


GRADED: dict[str, Task] = _build()
