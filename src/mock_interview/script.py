"""Question scripts: parsing, selecting questions, and building Whisper's vocabulary."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Question:
    num: str
    text: str
    section: str = ""
    reference: list[str] = field(default_factory=list)


QUESTION_RE = re.compile(r"^#{2,4}\s+(\d+)[.)]\s+(.+?)\s*$")
HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
CAMEL_RE = re.compile(r"\b[A-Z][A-Za-z0-9.]*[A-Z][A-Za-z0-9.]*\b")
MAX_VOCAB = 100


def clean_question(text: str) -> str:
    text = re.sub(r"[*_`]", "", text)
    text = text.strip().strip('"“”').strip()
    return text


def parse_script(path: Path) -> list[Question]:
    """Read a .md script (numbered headings) or any other file (one question per line)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if path.suffix.lower() not in (".md", ".markdown"):
        qs = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]
        return [Question(str(i + 1), clean_question(q)) for i, q in enumerate(qs)]

    questions: list[Question] = []
    section = ""
    current: Question | None = None
    for line in lines:
        m = QUESTION_RE.match(line)
        if m:
            current = Question(m.group(1), clean_question(m.group(2)), section)
            questions.append(current)
            continue
        h = HEADING_RE.match(line)
        if h:
            if len(h.group(1)) == 2:
                section = h.group(2).strip()
            current = None  # a non-question heading ends the previous question
            continue
        if current is not None and line.startswith(">"):
            current.reference.append(line[1:].strip())
    return questions


def parse_only(only: str) -> set[str]:
    """Turn "1,5,9-11" into {"1", "5", "9", "10", "11"}. Raises ValueError on bad input."""
    wanted: set[str] = set()
    for part in only.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if lo > hi:
                raise ValueError(f"range {part!r} goes backwards")
            wanted.update(str(n) for n in range(lo, hi + 1))
        elif part:
            wanted.add(str(int(part)))
    return wanted


def select_questions(qs: list[Question], only: str | None) -> list[Question]:
    if not only:
        return qs
    wanted = parse_only(only)
    return [q for q in qs if q.num in wanted]


def vocab_from(qs: list[Question], base: list[str]) -> list[str]:
    """The base terms plus any CamelCase words in the questions, capped for Whisper's prompt."""
    words = set(base)
    for q in qs:
        for w in CAMEL_RE.findall(q.text):
            words.add(w.strip("."))
    return sorted(words)[:MAX_VOCAB]
