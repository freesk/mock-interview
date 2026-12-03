"""TTS logic that doesn't need LM Studio, SNAC or audio playback."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from mock_interview import tts as tts_mod
from mock_interview.tts import OrpheusTTS, Speaker, TTSUnavailable, frames_to_codes, parse_audio_tokens, split_sentences


def test_split_sentences_short_text_is_one_chunk():
    assert split_sentences("Hello. How are you?") == ["Hello. How are you?"]


def test_split_sentences_groups_up_to_limit():
    s = "This is a sentence. " * 20
    chunks = split_sentences(s, limit=60)
    assert all(len(c) <= 60 for c in chunks)
    assert " ".join(chunks) == s.strip()


def test_split_sentences_breaks_long_sentence_on_commas():
    s = ", ".join(["clause number %d" % i for i in range(30)]) + "."
    chunks = split_sentences(s, limit=50)
    assert len(chunks) > 1
    assert all(c.endswith(",") for c in chunks[:-1])
    assert " ".join(chunks) == s


def test_split_sentences_empty():
    assert split_sentences("   ") == []


def tok(slot, code):
    return f"<custom_token_{10 + slot * 4096 + code}>"


def test_parse_audio_tokens_whole_frames_only():
    frame = "".join(tok(i, 100 + i) for i in range(7))
    raw = frame + frame + tok(0, 5) + tok(1, 6)  # two full frames and a partial one
    assert parse_audio_tokens(raw) == [100, 101, 102, 103, 104, 105, 106] * 2


def test_parse_audio_tokens_drops_out_of_range_and_text():
    raw = "noise " + tok(1, 3) + tok(0, 0) + "".join(tok(i, 7) for i in range(1, 7)) + " <custom_token_3>"
    # tok(1, 3) is in the wrong slot for position 0 -> dropped; then a valid frame.
    assert parse_audio_tokens(raw) == [0, 7, 7, 7, 7, 7, 7]


def test_frames_to_codes_layers():
    ids = list(range(14))
    c0, c1, c2 = frames_to_codes(ids)
    assert c0 == [0, 7]
    assert c1 == [1, 4, 8, 11]
    assert c2 == [2, 3, 5, 6, 9, 10, 12, 13]
    assert frames_to_codes([]) == ([], [], [])


def test_orpheus_prompt():
    assert OrpheusTTS("http://x/", "m", "tara", None).prompt("Hi.") == "<|audio|>tara: Hi.<|eot_id|>"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_orpheus_request_shape(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data)
        return FakeResponse(json.dumps({"choices": [{"text": "".join(tok(i, 1) for i in range(7))}]}).encode())

    monkeypatch.setattr(tts_mod.urllib.request, "urlopen", fake_urlopen)
    engine = OrpheusTTS("http://localhost:1234/", "orpheus-3b", "leo", "secret")
    assert engine._tokens("Hello.") == [1] * 7
    assert seen["url"] == "http://localhost:1234/v1/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "orpheus-3b"
    assert seen["body"]["prompt"] == "<|audio|>leo: Hello.<|eot_id|>"


def http_error(code):
    return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(b"model not loaded"))


@pytest.mark.parametrize("exc, needle", [
    (http_error(401), "API token is required"),
    (http_error(404), "lms load m"),
    (urllib.error.URLError("refused"), "Can't reach LM Studio"),
])
def test_orpheus_check_errors(monkeypatch, exc, needle):
    def boom(req, timeout):
        raise exc

    monkeypatch.setattr(tts_mod.urllib.request, "urlopen", boom)
    with pytest.raises(TTSUnavailable, match=needle):
        OrpheusTTS("http://x", "m", "leo", None, token_hint="/tmp/token").check()


class CountingTTS:
    def __init__(self):
        self.calls = []

    def synthesize(self, text, out):
        self.calls.append(text)
        out.write_bytes(b"RIFF")


def test_speaker_caches_by_tag_and_text(tmp_path):
    engine = CountingTTS()
    sp = Speaker(engine, "orpheus|m|leo", tmp_path / "cache")
    p = sp.prefetch("Question one?").result()
    assert p.exists() and p.parent == tmp_path / "cache" and p.suffix == ".wav"
    assert sp.prefetch("Question one?").result() == p  # same job
    sp.shutdown()

    sp2 = Speaker(engine, "orpheus|m|leo", tmp_path / "cache")
    assert sp2.prefetch("Question one?").result() == p  # from disk
    assert engine.calls == ["Question one?"]
    assert Speaker(engine, "orpheus|m|dan", tmp_path / "cache").path_for("Question one?") != p
    assert not list((tmp_path / "cache").glob("*.tmp.wav"))


def test_speaker_cache_key_is_stable(tmp_path):
    # Must match the original tool so audio cached by earlier versions is reused.
    sp = Speaker(CountingTTS(), "orpheus|orpheus-3b-0.1-ft|leo", tmp_path)
    import hashlib
    expected = hashlib.sha1(b"orpheus|orpheus-3b-0.1-ft|leo|Hi.").hexdigest()[:16]
    assert sp.path_for("Hi.").name == f"{expected}.wav"
