"""The Markdown transcript, rewritten whenever an answer arrives or is transcribed."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .script import Question
from .ui import fmt_duration


@dataclass
class Entry:
    q: Question | None = None
    line: str = ""            # for plain "Interviewer: ..." lines
    skipped: bool = False
    seconds: float = 0.0
    audio: Path | None = None
    answer: str | None = None
    live: bool = False        # still answering


def words_per_minute(words: int, seconds: float) -> int | None:
    """Speaking pace, or None when the answer is too short to measure."""
    if seconds > 5 and words:
        return round(words / (seconds / 60))
    return None


class Transcript:
    def __init__(self, path: Path, script: Path, voice: str, include_reference: bool,
                 now: datetime | None = None):
        self.path = path
        self.include_reference = include_reference
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        now = now or datetime.now()
        try:
            shown = script.resolve().relative_to(Path.cwd())
        except ValueError:
            shown = script
        self.header = (
            f"# Mock Interview - {now:%A, %B} {now.day}, {now.year}, "
            f"{now.hour % 12 or 12}:{now:%M %p}\n\n"
            f"Script: `{shown}` · Voice: {voice}\n"
        )
        self.entries: list[Entry] = []
        self.save()

    def add_line(self, speaker: str, text: str) -> None:
        self.entries.append(Entry(line=f"**{speaker}:** {text}\n"))
        self.save()

    def add(self, entry: Entry) -> None:
        self.entries.append(entry)
        self.save()

    def remove(self, entry: Entry) -> None:
        self.entries.remove(entry)
        self.save()

    def _audio_link(self, audio: Path) -> str:
        return Path(os.path.relpath(audio, self.path.parent)).as_posix()

    def _render(self, e: Entry) -> str:
        if e.q is None:
            return e.line
        parts = [f"## {e.q.num}. {e.q.text}\n"]
        if e.q.section:
            parts.append(f"*{e.q.section}*\n")
        if e.skipped:
            parts.append("**Me:** *(skipped)*\n")
        else:
            meta = f"*{fmt_duration(e.seconds)}"
            if e.answer is not None:
                words = len(e.answer.split())
                meta += f" · {words} words"
                wpm = words_per_minute(words, e.seconds)
                if wpm is not None:
                    meta += f" · {wpm} words/min"
            if e.audio:
                meta += f" · [audio]({self._audio_link(e.audio)})"
            parts.append(meta + "*\n")
            if e.live:
                parts.append(f"**Me:** {e.answer} *(still answering…)*\n")
            else:
                parts.append(f"**Me:** {e.answer or '*(nothing recognized)*'}\n")
        if self.include_reference and e.q.reference:
            ref = "\n".join(f"> {l}" if l else ">" for l in e.q.reference)
            parts.append(f"**Prepared answer:**\n\n{ref}\n")
        return "\n".join(parts)

    def render(self) -> str:
        answered = [e for e in self.entries if e.q and not e.skipped]
        summary = ""
        if answered:
            secs = sum(e.seconds for e in answered)
            words = sum(len(e.answer.split()) for e in answered if e.answer)
            summary = f"\n{len(answered)} answers · {fmt_duration(secs)} speaking · {words} words\n"
        body = "\n---\n\n".join(self._render(e) for e in self.entries)
        return self.header + summary + "\n---\n\n" + body

    def save(self) -> None:
        with self.lock:
            self.path.write_text(self.render(), encoding="utf-8")
