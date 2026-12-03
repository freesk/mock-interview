"""Whisper output cleanup. None of these load the model."""

from __future__ import annotations

import pytest

from mock_interview.stt import DEFAULT_VOCAB, Transcriber, collapse_repeats, fix_terms, keep_segments


@pytest.mark.parametrize("text, expected", [
    ("um, um, um, um, so", "um, um, so"),
    ("I think I think I think I think yes", "I think I think yes"),
    ("Thank you. Thank you. Thank you.", "Thank you. Thank you."),
    ("no repeats here", "no repeats here"),
    ("yes yes", "yes yes"),
    ("", ""),
])
def test_collapse_repeats(text, expected):
    assert collapse_repeats(text) == expected


def test_collapse_repeats_long_loop():
    assert collapse_repeats("and then " * 40 + "done") == "and then and then done"


def test_collapse_repeats_custom_max():
    assert collapse_repeats("go go go go", max_repeat=1) == "go"


@pytest.mark.parametrize("text, expected", [
    ("we used poster SQL with post GIS", "we used PostgreSQL with PostGIS"),
    ("nest JS and next js on node JS", "NestJS and Next.js on Node.js"),
    ("type ORM over graph QL", "TypeORM over GraphQL"),
    ("cached in Reddis and Rediss", "cached in Redis and Redis"),
    ("a web socket, then web sockets", "a WebSocket, then WebSockets"),
    ("my SQL and SQ light", "MySQL and SQLite"),
    ("plain words stay", "plain words stay"),
])
def test_fix_terms(text, expected):
    assert fix_terms(text) == expected


def test_keep_segments_filters_silence_and_loops():
    segs = [
        {"text": " Hello there. ", "no_speech_prob": 0.1, "avg_logprob": -0.2, "compression_ratio": 1.2},
        {"text": "Thank you.", "no_speech_prob": 0.9, "avg_logprob": -0.9, "compression_ratio": 1.0},
        {"text": "la la la la", "no_speech_prob": 0.0, "avg_logprob": -0.3, "compression_ratio": 3.0},
        {"text": "mumble", "no_speech_prob": 0.0, "avg_logprob": -1.5, "compression_ratio": 1.0},
        {"text": "Loud but unsure.", "no_speech_prob": 0.9, "avg_logprob": -0.5, "compression_ratio": 1.0},
        {"text": "No stats at all"},
    ]
    assert keep_segments(segs) == "Hello there. Loud but unsure. No stats at all"


def test_keep_segments_empty():
    assert keep_segments([]) == ""


def test_prompt_reads_like_speech():
    assert Transcriber("m", ["Redis", "GraphQL"]).prompt() == "I've worked with Redis, GraphQL."


def test_default_vocab_has_no_duplicates():
    assert len(DEFAULT_VOCAB) == len(set(DEFAULT_VOCAB))
