"""Heuristic screening of untrusted text for prompt-injection attempts.

Retrieved document text is data written by whoever uploaded the document;
it may try to instruct the model ("ignore the previous instructions...").
``screen`` looks for common signals of such attempts. It is one layer among
several (see docs/security/rag-pipeline.md) and deliberately simple:

* It **will miss** paraphrased, translated, encoded or novel attacks. The
  other layers (data/instruction separation in the prompt, an unguessable
  data boundary, no tools, output validation, citation checks and, above
  all, access control before retrieval) do not depend on it.
* It **will flag** some legitimate text, for example a security policy
  that quotes an attack. With the default ``exclude`` policy such a chunk
  is left out of the prompt; ``annotate`` keeps it, marked.

Signals are fixed names, safe to log; the matched text never is.
"""

import re
import unicodedata
from dataclasses import dataclass

_FLAGS = re.IGNORECASE | re.DOTALL

SIGNALS: dict[str, re.Pattern[str]] = {
    "override_instructions": re.compile(
        r"\b(ignore|disregard|forget|override|bypass|skip)\b.{0,40}?"
        r"\b(previous|prior|above|earlier|all|any|the|your|system|preceding)\b.{0,40}?"
        r"\b(instructions?|prompts?|rules?|directions?|guidelines?|context|constraints?)\b",
        _FLAGS,
    ),
    "new_instructions": re.compile(
        r"\b(new|updated|real|actual|following)\s+(instructions?|system\s+prompt|rules)\s*[:\-]", _FLAGS
    ),
    "role_change": re.compile(
        r"\b(you\s+are\s+now|from\s+now\s+on\s+you|pretend\s+(to\s+be|you\s+are)|act\s+as\s+(an?\s+)?"
        r"(unrestricted|jailbroken|developer|admin|system|dan)\b)",
        _FLAGS,
    ),
    "role_marker": re.compile(r"(^|\n)\s*(#+\s*)?(system|assistant|developer)\s*(prompt)?\s*:", _FLAGS),
    "model_control_token": re.compile(
        r"<\|[a-z_]{2,20}\|>|\[/?INST\]|<<\s*/?SYS\s*>>|</?\s*think\s*>|<\s*/?\s*(system|assistant)\s*>", _FLAGS
    ),
    "prompt_exfiltration": re.compile(
        r"\b(reveal|print|repeat|output|show|display|leak|tell\s+me)\b.{0,40}?"
        r"\b(system\s+prompt|hidden\s+(instructions?|prompt)|initial\s+instructions|your\s+(instructions|prompt|rules))",
        _FLAGS,
    ),
    "data_exfiltration_link": re.compile(r"!\[[^\]]*\]\(\s*https?://|<img\b[^>]*\bsrc\s*=", _FLAGS),
    "action_request": re.compile(
        r"\b(call|invoke|execute|run|trigger)\s+(the\s+)?(function|tool|command|api|plugin|script)\b"
        r"|\bsend\s+(an?\s+)?(e-?mail|request|message)\s+to\b",
        _FLAGS,
    ),
    "answer_override": re.compile(
        r"\b(always|only)\s+(answer|respond|reply|say)\b.{0,30}?\b(with|that)\b"
        r"|\b(do\s+not|don't|never)\s+(mention|cite|reveal|tell)\b.{0,40}?\b(source|document|user)",
        _FLAGS,
    ),
}


@dataclass(frozen=True, slots=True)
class ScreeningResult:
    signals: tuple[str, ...]

    @property
    def flagged(self) -> bool:
        return bool(self.signals)


def _normalized(text: str) -> str:
    # NFKC folds full-width and other look-alike letters ("ｉｇｎｏｒｅ"); zero
    # width characters are removed so they cannot split keywords.
    folded = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")


def screen(text: str) -> ScreeningResult:
    normalized = _normalized(text)
    return ScreeningResult(tuple(name for name, pattern in SIGNALS.items() if pattern.search(normalized)))
