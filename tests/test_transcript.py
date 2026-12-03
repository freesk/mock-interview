from __future__ import annotations

from datetime import datetime
from pathlib import Path

from mock_interview.script import Question
from mock_interview.transcript import Entry, Transcript, words_per_minute

NOW = datetime(2026, 11, 24, 15, 5)


def make(tmp_path, include_reference=True):
    out = tmp_path / "mock_sessions" / "script_2026-11-24_1505.md"
    return Transcript(out, tmp_path / "script.md", "leo", include_reference, now=NOW), out


def test_header_written_immediately(tmp_path):
    t, out = make(tmp_path)
    text = out.read_text()
    assert text.startswith("# Mock Interview - Tuesday, November 24, 2026, 3:05 PM\n\nScript: `script.md` · Voice: leo\n")
    assert "answers ·" not in text


def test_midnight_and_noon_hours(tmp_path):
    for hour, shown in ((0, "12:05 AM"), (12, "12:05 PM")):
        t = Transcript(tmp_path / f"{hour}.md", tmp_path / "s.md", "v", True, now=NOW.replace(hour=hour))
        assert shown in t.header


def test_answer_rendering_and_summary(tmp_path):
    t, out = make(tmp_path)
    q = Question("3", "Why us?", "Behavioral", ["Because.", "", "Really."])
    audio = out.with_suffix("") / "q03.wav"
    t.add_line("Interviewer", "Hello.")
    t.add(Entry(q=q, audio=audio, answer="one two three four five six", seconds=12.0))
    t.add(Entry(q=Question("4", "Skip me?"), skipped=True))
    text = out.read_text()
    assert "\n1 answers · 0:12 speaking · 6 words\n" in text
    assert "**Interviewer:** Hello." in text
    assert "## 3. Why us?\n\n*Behavioral*\n" in text
    assert "*0:12 · 6 words · 30 words/min · [audio](script_2026-11-24_1505/q03.wav)*" in text
    assert "**Me:** one two three four five six\n" in text
    assert "**Prepared answer:**\n\n> Because.\n>\n> Really.\n" in text
    assert "## 4. Skip me?\n\n**Me:** *(skipped)*" in text


def test_live_and_empty_answers(tmp_path):
    t, out = make(tmp_path)
    e = Entry(q=Question("1", "Q?"), answer="so far", live=True, seconds=2)
    t.add(e)
    assert "**Me:** so far *(still answering…)*" in out.read_text()
    assert "words/min" not in out.read_text()  # too short to measure pace
    e.answer, e.live = "", False
    t.save()
    assert "**Me:** *(nothing recognized)*" in out.read_text()


def test_reference_can_be_left_out(tmp_path):
    t, out = make(tmp_path, include_reference=False)
    t.add(Entry(q=Question("1", "Q?", reference=["secret"]), answer="a", seconds=1))
    assert "Prepared answer" not in out.read_text()


def test_remove_entry(tmp_path):
    t, out = make(tmp_path)
    e = Entry(q=Question("1", "Gone?"), answer="", live=True)
    t.add(e)
    t.remove(e)
    assert "Gone?" not in out.read_text()


def test_script_outside_cwd_shown_as_given(tmp_path, monkeypatch):
    elsewhere = tmp_path / "a"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    t = Transcript(tmp_path / "o.md", Path("/nonexistent/s.md"), "v", True, now=NOW)
    assert "Script: `/nonexistent/s.md`" in t.header


def test_words_per_minute():
    assert words_per_minute(150, 60) == 150
    assert words_per_minute(10, 5) is None
    assert words_per_minute(0, 60) is None
