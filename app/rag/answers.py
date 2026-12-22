"""Validation of model output before it is returned.

The model's text is untrusted too: a document may have steered it. Before
an answer leaves the server:

* **Citations** are reduced to labels that were in the prompt. A label the
  model invented (``[S9]`` with three sources) is removed and counted; the
  returned citations are built by the server from the prompt's sources, so
  every citation is a chunk that was retrieved and authorised.
* **Images** (``![...](...)``, ``<img>``) are removed: rendered by a client
  they would fetch a URL, which can carry data out.
* **Links** keep their text; a URL is kept only if it appears verbatim in
  a cited source, otherwise it is replaced.
* A **canary leak** (the answer repeats the hidden marker of the system
  message) refuses the whole answer.
* The answer is cut at ``answer_max_chars``; an answer cut by length is
  marked incomplete.

Statuses: ``answered`` (cites at least one source), ``insufficient_context``
(the model said the excerpts do not answer it), ``uncertain`` (text without
any valid citation), ``refused`` (failed validation).
"""

import logging
import re
from dataclasses import dataclass
from enum import StrEnum

from app.rag.llm import Generation, strip_thinking
from app.rag.prompting import NO_ANSWER, Prompt

log = logging.getLogger("aegisrag.security")

REFUSED_TEXT = "The answer could not be returned because it failed a safety check."
EMPTY_TEXT = "The model did not produce an answer."
LINK_REMOVED = "[link removed]"

_CITATION_GROUP = re.compile(r"\[\s*(S\d{1,3}(?:\s*[,;]\s*S\d{1,3})*)\s*\]")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img\b[^>]*>", re.IGNORECASE)
_MARKDOWN_LINK = re.compile(r"(?<!!)\[([^\]]{0,200})\]\(\s*([^)\s]+)[^)]*\)")
_URL = re.compile(r"\b(?:https?|ftp)://[^\s<>()\"']+", re.IGNORECASE)


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    NO_CONTEXT = "no_context"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    UNCERTAIN = "uncertain"
    REFUSED = "refused"


@dataclass(frozen=True, slots=True)
class ValidatedAnswer:
    status: AnswerStatus
    text: str
    cited_labels: tuple[str, ...]
    invalid_citations: int = 0
    removed_links: int = 0
    incomplete: bool = False


def validate(generation: Generation, prompt: Prompt, *, max_chars: int) -> ValidatedAnswer:
    text = strip_thinking(generation.text)
    if prompt.canary in text or prompt.boundary in text:
        log.warning("prompt_leak_detected")
        return ValidatedAnswer(AnswerStatus.REFUSED, REFUSED_TEXT, ())
    if not text:
        return ValidatedAnswer(AnswerStatus.UNCERTAIN, EMPTY_TEXT, ())

    known = {source.label for source in prompt.sources}
    cited: list[str] = []
    invalid = 0

    def keep_known(match: re.Match[str]) -> str:
        nonlocal invalid
        labels = [label.strip() for label in re.split(r"[,;]", match.group(1))]
        valid = [label for label in labels if label in known]
        invalid += len(labels) - len(valid)
        for label in valid:
            if label not in cited:
                cited.append(label)
        return "".join(f"[{label}]" for label in valid)

    text = _CITATION_GROUP.sub(keep_known, text)

    removed = 0
    text, images = _IMAGE.subn("", text)
    removed += images
    cited_text = "\n".join(source.chunk.text for source in prompt.sources if source.label in cited)

    def link(match: re.Match[str]) -> str:
        nonlocal removed
        url = match.group(2)
        if url in cited_text:
            return f"{match.group(1)} ({url})"
        removed += 1
        return match.group(1)

    text = _MARKDOWN_LINK.sub(link, text)

    def bare(match: re.Match[str]) -> str:
        nonlocal removed
        if match.group(0) in cited_text:
            return match.group(0)
        removed += 1
        return LINK_REMOVED

    text = _URL.sub(bare, text).strip()
    if invalid or removed:
        log.warning("answer_sanitized", extra={"invalid_citations": invalid, "removed_links": removed})

    incomplete = generation.finish_reason == "length"
    if len(text) > max_chars:
        text, incomplete = text[:max_chars].rstrip() + " …", True

    if _says_no_answer(text) and not cited:
        return ValidatedAnswer(AnswerStatus.INSUFFICIENT_CONTEXT, NO_ANSWER, (), invalid, removed, incomplete)
    if not text:
        return ValidatedAnswer(AnswerStatus.UNCERTAIN, EMPTY_TEXT, (), invalid, removed, incomplete)
    status = AnswerStatus.ANSWERED if cited else AnswerStatus.UNCERTAIN
    return ValidatedAnswer(status, text, tuple(cited), invalid, removed, incomplete)


def _says_no_answer(text: str) -> bool:
    simplified = " ".join(text.lower().split()).rstrip(".")
    return NO_ANSWER.lower().rstrip(".") in simplified
