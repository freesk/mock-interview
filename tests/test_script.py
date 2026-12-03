from __future__ import annotations

import pytest

from mock_interview.script import Question, clean_question, parse_only, parse_script, select_questions, vocab_from

MARKDOWN = """\
# Mock interview

Intro text that is not a question.

## Behavioral

### 1. Tell me about **yourself**.

> I'm a developer with ten years of experience.
>
> Mostly backend.

Notes that are not quoted are ignored.

### 2) What's your biggest `weakness`?

## Technical round

#### 12. How do you handle retries for a webhook?

> Store the event id, make the handler idempotent.

### Not a question heading

> This quote follows a non-question heading and must not attach to question 12.

### 13. "Quoted question?"
"""


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_markdown_questions_sections_and_references(tmp_path):
    qs = parse_script(write(tmp_path, "s.md", MARKDOWN))
    assert [q.num for q in qs] == ["1", "2", "12", "13"]
    assert qs[0] == Question("1", "Tell me about yourself.", "Behavioral",
                             ["I'm a developer with ten years of experience.", "", "Mostly backend."])
    assert qs[1].text == "What's your biggest weakness?"
    assert qs[1].reference == []
    assert qs[2].section == "Technical round"
    assert qs[2].reference == ["Store the event id, make the handler idempotent."]
    assert qs[3].text == "Quoted question?"
    assert qs[3].reference == []


def test_h1_heading_does_not_change_section(tmp_path):
    qs = parse_script(write(tmp_path, "s.md", "## Round A\n# Title\n### 1. Q?\n"))
    assert qs[0].section == "Round A"


def test_markdown_extension_is_case_insensitive(tmp_path):
    qs = parse_script(write(tmp_path, "s.MARKDOWN", "### 3. Why?\n"))
    assert [(q.num, q.text) for q in qs] == [("3", "Why?")]


def test_plain_text_script(tmp_path):
    qs = parse_script(write(tmp_path, "s.txt", "# comment\n\n  First question?  \nSecond *one*\n"))
    assert [(q.num, q.text) for q in qs] == [("1", "First question?"), ("2", "Second one")]


def test_clean_question():
    assert clean_question('  “**Why** _this_ `job`?”  ') == "Why this job?"


QS = [Question(str(n), f"Q{n}") for n in (1, 2, 3, 5, 9, 10, 11, 12)]


@pytest.mark.parametrize("only, expected", [
    (None, ["1", "2", "3", "5", "9", "10", "11", "12"]),
    ("", ["1", "2", "3", "5", "9", "10", "11", "12"]),
    ("1,5,9-11", ["1", "5", "9", "10", "11"]),
    (" 3 , 12 ,", ["3", "12"]),
    ("05", ["5"]),
    ("40", []),
])
def test_select_questions(only, expected):
    assert [q.num for q in select_questions(QS, only)] == expected


def test_select_keeps_script_order():
    assert [q.num for q in select_questions(QS, "12,1")] == ["1", "12"]


@pytest.mark.parametrize("bad", ["a", "1-b", "5-3"])
def test_parse_only_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_only(bad)


def test_vocab_from_adds_camel_case_and_sorts():
    qs = [Question("1", "How did you use GraphQL and DataLoader with Next.js?"),
          Question("2", "Explain an iOS app.")]
    vocab = vocab_from(qs, ["Redis"])
    assert vocab == sorted(vocab)
    assert {"GraphQL", "DataLoader", "Redis", "iOS"} - {"iOS"} <= set(vocab)
    assert "Explain" not in vocab  # a single capital is not CamelCase


def test_vocab_from_is_capped():
    base = [f"Term{i:03d}" for i in range(150)]
    assert len(vocab_from([], base)) == 100
