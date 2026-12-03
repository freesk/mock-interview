from __future__ import annotations

import wave

import numpy as np
import pytest

from mock_interview.audio import MAX_PIECE, MIN_LEAD, MIN_PIECE, REC_RATE, boost, find_cut, is_speech, noise_floor, write_wav

RATE = REC_RATE
rng = np.random.default_rng(0)


def tone(seconds, amp=0.3, freq=220.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def hiss(seconds, amp=0.001):
    return (amp * rng.standard_normal(int(seconds * RATE))).astype(np.float32)


def test_write_wav_roundtrip(tmp_path):
    p = tmp_path / "a.wav"
    samples = np.array([0.0, 0.5, -0.5, 2.0, -2.0], dtype=np.float32)
    write_wav(p, samples, 24000)
    with wave.open(str(p)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 24000, 5)
        pcm = np.frombuffer(w.readframes(5), dtype=np.int16)
    assert pcm.tolist() == [0, 16383, -16383, 32767, -32767]  # clipped to -1..1


def test_noise_floor_of_short_audio_is_default():
    assert noise_floor(np.zeros(100, dtype=np.float32)) == 1e-3


def test_noise_floor_tracks_quiet_parts():
    audio = np.concatenate([hiss(2, 0.002), tone(2, 0.5)])
    assert 0.0005 < noise_floor(audio) < 0.01


def test_noise_floor_never_zero():
    assert noise_floor(np.zeros(RATE, dtype=np.float32)) == 1e-4


def test_is_speech():
    floor = 0.002
    assert is_speech(np.concatenate([hiss(1, floor), tone(0.5)]), floor)
    assert not is_speech(hiss(2, floor), floor)
    assert not is_speech(tone(0.4), floor)  # too short to bother
    assert not is_speech(np.concatenate([hiss(1, floor), tone(0.2)]), floor)  # under ~0.3 s of sound


def test_boost():
    out = boost(np.array([0.0, 0.1, -0.05], dtype=np.float32))
    assert np.isclose(np.abs(out).max(), 0.9)
    quiet = boost(np.array([0.0, 0.001], dtype=np.float32))
    assert np.isclose(quiet.max(), 0.03)  # gain capped at 30x
    assert boost(np.zeros(4, dtype=np.float32)).tolist() == [0, 0, 0, 0]
    assert boost(np.zeros(0, dtype=np.float32)).size == 0


def test_find_cut_waits_for_min_piece():
    assert find_cut(tone(MIN_PIECE - 0.5)) is None


def test_find_cut_at_pause():
    audio = np.concatenate([tone(4.5), hiss(0.6, 0.0005), tone(1.0)])
    cut = find_cut(audio)
    assert cut is not None
    assert 4.5 * RATE <= cut <= 5.1 * RATE
    assert cut >= MIN_LEAD * RATE


def test_find_cut_ignores_pauses_before_min_lead():
    audio = np.concatenate([tone(1.0), hiss(0.6, 0.0005), tone(3.0)])
    assert find_cut(audio) is None


def test_find_cut_without_pause_until_max_piece():
    assert find_cut(tone(MAX_PIECE - 1)) is None
    cut = find_cut(tone(MAX_PIECE + 0.1))
    assert cut is not None and MIN_LEAD * RATE <= cut < len(tone(MAX_PIECE + 0.1))


@pytest.mark.parametrize("rate", [16000, 8000])
def test_find_cut_respects_rate(rate):
    t = np.arange(int(4.5 * rate)) / rate
    speech = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    audio = np.concatenate([speech, np.zeros(int(0.6 * rate), dtype=np.float32), speech[: rate]])
    cut = find_cut(audio, rate)
    assert cut is not None and 4.5 * rate <= cut <= 5.1 * rate
