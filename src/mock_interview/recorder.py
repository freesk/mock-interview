"""Live answer: record from the microphone and transcribe at the same time.

Whisper works on finished audio, so the recording is cut into pieces at
natural pauses (every few seconds) and each piece is transcribed while you
keep talking. Text appears in the terminal and the transcript file as you go.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Callable

from .audio import REC_RATE, boost, find_cut, is_speech, noise_floor, write_wav
from .stt import Transcriber, fix_terms
from .ui import C_DIM, C_OFF, C_RED, fmt_duration, print_lock

# Enter/Space finish the answer; r/s/q are commands.
KEYS = {"\r": "", "\n": "", " ": "", "r": "r", "s": "s", "q": "q"}


def read_key() -> str:
    """Wait for a single key press: Enter/Space = done, r/s/q = command.

    Reads the terminal directly in cbreak mode, so no Enter is needed after
    r/s/q, and keys typed while the question was playing are dropped first.
    Falls back to line input when there is no terminal.
    """
    try:
        tty_file = open("/dev/tty", "rb", buffering=0)
    except OSError:
        line = input().strip().lower()
        return line[:1] if line[:1] in ("r", "s", "q") else ""

    import termios
    import tty

    fd = tty_file.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)  # keys arrive one by one, no echo; Ctrl-C still works
        termios.tcflush(fd, termios.TCIFLUSH)
        while True:
            ch = os.read(fd, 1).decode(errors="ignore").lower()
            if ch == "\x04":  # Ctrl-D
                return "q"
            if ch in KEYS:
                return KEYS[ch]
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        tty_file.close()


def record_answer(out: Path, tr: Transcriber, on_text: Callable[[str], None]) -> tuple[float, float, str, str]:
    """Record until a key is pressed, transcribing as you speak; save a WAV.

    on_text(text_so_far) is called after every transcribed piece.
    Returns (seconds, peak level 0..1, command key, full text).
    """
    import numpy as np
    import sounddevice as sd

    chunks: list = []
    buf_lock = threading.Lock()
    level = [0.0]
    stop = threading.Event()
    started = time.time()
    pieces: list[str] = []

    def on_audio(indata, frames, t, status):
        with buf_lock:
            chunks.append(indata[:, 0].copy())
        level[0] = max(level[0] * 0.85, float(np.abs(indata).max()))

    def snapshot():
        with buf_lock:
            return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def meter_line() -> str:
        bars = min(20, int(level[0] * 60))
        return (f"\r\033[K  {C_RED}●{C_OFF} {fmt_duration(time.time() - started)}  "
                f"{C_DIM}{'█' * bars}{'·' * (20 - bars)}{C_OFF}  ")

    def meter():
        while not stop.wait(0.1):
            with print_lock:
                print(meter_line(), end="", flush=True)

    def emit(audio) -> None:
        if not is_speech(audio, noise_floor(snapshot())):
            return  # silence: Whisper tends to invent "Thank you." here
        text = fix_terms(tr.transcribe(boost(audio)))
        if not text:
            return
        pieces.append(text)
        with print_lock:
            print(f"\r\033[K  {text}", flush=True)
            if not stop.is_set():
                print(meter_line(), end="", flush=True)
        on_text(" ".join(pieces))

    def worker():
        pos = 0
        while not stop.wait(0.3):
            audio = snapshot()
            cut = find_cut(audio[pos:], REC_RATE)
            if cut is not None:
                emit(audio[pos:pos + cut])
                pos += cut
        emit(snapshot()[pos:])  # whatever was said after the last cut

    with sd.InputStream(samplerate=REC_RATE, channels=1, dtype="float32", callback=on_audio):
        threading.Thread(target=meter, daemon=True).start()
        w = threading.Thread(target=worker, daemon=True)
        w.start()
        try:
            cmd = read_key()
        except EOFError:
            cmd = "q"
        with print_lock:
            stop.set()
            print("\r\033[K", end="", flush=True)  # clear the meter line

    audio = snapshot()
    if cmd not in ("r", "s"):
        w.join()  # wait for the last piece to be transcribed
    seconds = len(audio) / REC_RATE
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    write_wav(out, audio, REC_RATE)
    return seconds, peak, cmd, " ".join(pieces)
