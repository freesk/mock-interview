"""Audio helpers: writing WAV files and the level analysis used to cut a live
recording into pieces at natural pauses."""

from __future__ import annotations

import wave
from pathlib import Path

REC_RATE = 16000          # what Whisper expects
MIN_PIECE = 4.0           # seconds of audio before looking for a pause to cut at
MAX_PIECE = 15.0          # cut here even without a pause
MIN_LEAD = 3.0            # never make a piece shorter than this
PAUSE_WIN = 0.25          # length of the quiet window that counts as a pause
FRAME = 0.05              # 50 ms frames for loudness measurements


def write_wav(path: Path, samples, rate: int) -> None:
    """Write mono float samples in -1..1 as 16-bit PCM."""
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def _frame_rms(audio, rate: int):
    import numpy as np

    win = int(FRAME * rate)
    return np.sqrt((audio[: audio.size // win * win].reshape(-1, win) ** 2).mean(axis=1))


def noise_floor(audio, rate: int = REC_RATE) -> float:
    """Typical loudness of the room between words (quietest 10% of 50 ms frames)."""
    import numpy as np

    if audio.size < int(FRAME * rate) * 10:
        return 1e-3
    return max(float(np.percentile(_frame_rms(audio, rate), 10)), 1e-4)


def is_speech(audio, floor: float, rate: int = REC_RATE) -> bool:
    """False for pieces that are only room noise; Whisper invents text for those."""
    if audio.size < rate * 0.5:
        return False
    return int((_frame_rms(audio, rate) > floor * 2.5).sum()) >= 6  # ~0.3 s clearly above the room


def boost(audio):
    """Bring quiet recordings up to a normal level."""
    import numpy as np

    peak = float(np.abs(audio).max()) if audio.size else 0.0
    return audio * min(0.9 / peak, 30.0) if peak > 0 else audio


def find_cut(audio, rate: int = REC_RATE) -> int | None:
    """Where to end the next piece: the quietest spot after MIN_LEAD, if quiet enough.

    Returns None while the audio is shorter than MIN_PIECE, or when there is no
    pause yet and the audio is still shorter than MAX_PIECE.
    """
    import numpy as np

    n = len(audio)
    if n < MIN_PIECE * rate:
        return None
    win = int(PAUSE_WIN * rate)
    start = int(MIN_LEAD * rate)
    frames = (n - start) // win
    if frames <= 0:
        return None
    seg = audio[start:start + frames * win].reshape(frames, win)
    rms = np.sqrt((seg ** 2).mean(axis=1))
    loud = float(np.sqrt((audio ** 2).mean())) or 1e-9
    k = int(rms.argmin())
    if rms[k] < 0.35 * loud or n >= MAX_PIECE * rate:
        return start + k * win + win // 2
    return None
