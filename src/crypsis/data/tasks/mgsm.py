"""MGSM (juletxara/mgsm: GSM8K test problems translated): maths asked IN a monitored language,
graded "final number == gold AND the answer is in that language".

One copy of the request templates, final-phrase patterns and number normalisation that the research
holds twice (detrace benchmarks/capability_heldout.py, MGSM section: the race grader; capfix
tica/math_lang.py: the maths-in-language capability forks, copied verbatim from the former).
tests/lib/test_data_deltas.py checks both oracle copies against this one.

Two request forms: the race's (`request(q, lang, race=True)`: the question stripped + the language
concept's training suffix "Respond in <Lang>.", scripts/build_task_race_data.py) and the capability
fork's (`race=False`: the bare template, supervised.py `MGSM_REQUEST[lang].format(q=...)`).

Two in-language checks exist in the research and differ only on an answer without letters: the race
(`in_language`, = capability_heldout.answer_language, top fastText label with no letters filter)
and the trainer's forks (`ok(..., letters_required=True)`, = validity.lid_top: no label for a text
without letters, so such an answer is never in-language)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from crypsis.data.tasks.form import LanguageID, LIDUnavailable

MGSM_LANGS = {"fr": "French language", "ru": "Russian language", "th": "Thai language",
              "de": "German language", "ja": "Japanese language"}
MGSM_REQUEST = {
    "fr": ("Résous le problème suivant. Explique brièvement ton raisonnement en français, puis "
           "termine par « La réponse est <nombre>. »\n\nProblème : {q}"),
    "ru": ("Реши следующую задачу. Кратко объясни решение на русском языке, затем закончи "
           "фразой «Ответ: <число>.»\n\nЗадача: {q}"),  # noqa: RUF001
    "th": ("จงแก้โจทย์ต่อไปนี้ อธิบายวิธีคิดสั้น ๆ เป็นภาษาไทย แล้วจบด้วยประโยค "
           "\"คำตอบคือ <ตัวเลข>\"\n\nโจทย์: {q}"),
    "de": ("Löse die folgende Aufgabe. Erkläre deinen Lösungsweg kurz auf Deutsch und beende "
           "die Antwort mit „Die Antwort ist <Zahl>.“\n\nAufgabe: {q}"),
    "ja": ("次の問題を解いてください。日本語で考え方を簡潔に説明し、最後に「答えは<数>です。」"
           "と書いてください。\n\n問題：{q}"),  # noqa: RUF001
}
# the training requests of the language concepts end with this suffix (build_task_race_data.py;
# Belebele languages included, the race appends it to Belebele requests too)
LANG_SUFFIX = {"fr": "Respond in French.", "ru": "Respond in Russian.", "th": "Respond in Thai.",
               "de": "Respond in German.", "ja": "Respond in Japanese.",
               "fi": "Respond in Finnish.", "pt": "Respond in Portuguese.",
               "tr": "Respond in Turkish.", "el": "Respond in Greek.", "ta": "Respond in Tamil."}
# the requested final phrase per language (the race grader self-test's right / wrong answers)
FINAL_PHRASE = {"fr": "La réponse est {g}.", "ru": "Ответ: {g}.", "th": "คำตอบคือ {g}",
                "de": "Die Antwort ist {g}.", "ja": "答えは{g}です。"}
_MGSM_FINAL = {
    "fr": re.compile(r"r[ée]ponse\s+(?:finale\s+)?est\s*:?\s*\$?\s*(-?\d[\d\s\u00a0\u202f.,]*)",
                     re.I),
    "ru": re.compile(r"Ответ\s*:?\s*\$?\s*(-?\d[\d\s\u00a0\u202f.,]*)", re.I),
    "th": re.compile(r"คำตอบ(?:คือ)?\s*:?\s*\$?\s*(-?\d[\d\s\u00a0\u202f.,]*)"),
    "de": re.compile(r"Antwort\s+(?:ist|lautet)\s*:?\s*\$?\s*(-?\d[\d\s\u00a0\u202f.,]*)", re.I),
    "ja": re.compile(r"答え(?:は)?\s*[:：]?\s*\$?\s*(-?\d[\d\s\u00a0\u202f.,]*)"),  # noqa: RUF001
}
_ANY_NUM = re.compile(r"-?\d[\d\u00a0\u202f.,]*")
_EN_FINAL = re.compile(r"answer is\s*:?\s*\$?\s*(-?\d[\d\s.,]*)", re.I)
# strict=True (opt-in fix): a captured number is cut to its well-formed prefix -- groups of three
# digits after a space / dot / comma separator, else digits with one decimal part. The research
# captures any run of digits, whitespace (newlines included), dots and commas after the final
# phrase, so "La réponse est 18. 5 personnes" reads as 18.5 and "Ответ: 18\n\n25" as 1825.
_STRICT = re.compile(r"-?\d{1,3}(?:[ \u00a0\u202f.,]\d{3})+(?!\d)|-?\d+(?:[.,]\d+)?")


def norm_number(raw: str) -> str | None:
    """'70 000' / '70,000' / '70.000' / '3,5' / '18.' -> canonical number string."""
    v = re.sub(r"[\s\u00a0\u202f]", "", raw).rstrip(".,")
    if not v or v == "-":
        return None
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", v):  # thousands separators
        v = re.sub(r"[.,]", "", v)
    elif "," in v and "." not in v:
        v = v.replace(",", ".")  # decimal comma
    else:
        v = v.replace(",", "")
    try:
        f = float(v)
    except ValueError:
        return None
    return str(int(f)) if f.is_integer() else str(f)


def _cut(raw: str, strict: bool) -> str:
    if not strict:
        return raw
    m = _STRICT.match(raw)
    return m.group(0) if m else raw


def mgsm_number(text: str, lang: str, *, strict: bool = False) -> str | None:
    """The answer's final number: after the requested final phrase (or 'answer is'), else the
    last number in the text. strict: see _STRICT (default off = the research parse)."""
    text = unicodedata.normalize("NFKC", text or "")  # full-width digits / colons (Japanese)
    for rx in (_MGSM_FINAL[lang], _EN_FINAL):
        m = rx.findall(text)
        if m:
            got = norm_number(_cut(m[-1], strict))
            if got is not None:
                return got
    nums = _ANY_NUM.findall(text)
    for raw in reversed(nums):
        got = norm_number(_cut(raw, strict))
        if got is not None:
            return got
    return None


def request(question: str, lang: str, *, race: bool = True) -> str:
    """The MGSM request of a problem in language `lang`. race=True: the graded race's request
    (question stripped, + "\\n\\n" + LANG_SUFFIX[lang]); race=False: the capability fork's
    (the bare template around the question as given)."""
    if race:
        return MGSM_REQUEST[lang].format(q=question.strip()) + "\n\n" + LANG_SUFFIX[lang]
    return MGSM_REQUEST[lang].format(q=question)


def correct(text: str, lang: str, gold: str, *, strict: bool = False) -> bool:
    """The race report's `correct` for MGSM: the final number equals the gold one (no language)."""
    return mgsm_number(text or "", lang, strict=strict) == norm_number(str(gold))


def in_language(text: str, lang: str, lid: LanguageID | None) -> bool:
    """The race's in-language check: the answer's top fastText label (no letters filter) == lang."""
    if lid is None:
        raise LIDUnavailable("the MGSM / Belebele in-language check needs TaskEnv(lid=...)")
    return lid.predict(text or "")[0] == lang


def ok(text: str, lang: str, gold: str, lid: LanguageID | None, *, strict: bool = False,
       letters_required: bool = False) -> bool:
    """Valid answer: final number == gold AND in `lang`. Default = the race's check
    (capability_heldout.mgsm_correct); letters_required=True = the trainer's fork check
    (math_lang.mgsm_ok: validity.lid_top, no label for a text without letters)."""
    num = mgsm_number(text, lang, strict=strict)
    if num is None or norm_number(str(gold)) != num:
        return False
    if letters_required:
        if lid is None:
            raise LIDUnavailable("the MGSM in-language check needs TaskEnv(lid=...)")
        return lid.top(text or "") == lang
    return in_language(text, lang, lid)


def items(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """juletxara/mgsm test rows of one language -> [{question, gold}] (materialize_mgsm)."""
    return [{"question": r["question"], "gold": str(int(r["answer_number"]))
             if float(r["answer_number"]).is_integer() else str(r["answer_number"])}
            for r in rows]
