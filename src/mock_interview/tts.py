"""Text to speech: Orpheus via LM Studio (decoded with SNAC), or the macOS `say` voice.

Generated audio is cached on disk, so repeat runs of the same script start
right away.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import threading
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from .audio import write_wav
from .ui import C_DIM, C_OFF

SAMPLE_RATE = 24000
ORPHEUS_VOICES = ["tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"]
SNAC_MODEL = "hubertsiuzdak/snac_24khz"
CODEBOOK = 4096
FRAME_TOKENS = 7          # Orpheus emits 7 audio tokens per SNAC frame


class TTSUnavailable(Exception):
    """The voice engine can't be used; the message says how to fix it."""


def split_sentences(text: str, limit: int = 220) -> list[str]:
    """Orpheus degrades on long inputs, so speak a sentence (or two) at a time."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    buf = ""
    for p in parts:
        if not p:
            continue
        if buf and len(buf) + 1 + len(p) > limit:
            chunks.append(buf)
            buf = p
        else:
            buf = f"{buf} {p}".strip()
    if buf:
        chunks.append(buf)
    # Very long single sentences: split on commas.
    out: list[str] = []
    for c in chunks:
        while len(c) > limit * 1.5 and "," in c[:limit]:
            cut = c.rfind(",", 0, limit) + 1
            out.append(c[:cut].strip())
            c = c[cut:].strip()
        out.append(c)
    return out


def parse_audio_tokens(raw: str) -> list[int]:
    """Turn Orpheus output ("<custom_token_N>...") into SNAC codes, whole frames only.

    Each position in a 7-token frame uses its own 4096-wide slice of the
    vocabulary, offset by 10. Tokens outside their slot's range are dropped.
    """
    ids: list[int] = []
    for n in re.findall(r"<custom_token_(\d+)>", raw):
        tid = int(n) - 10 - ((len(ids) % FRAME_TOKENS) * CODEBOOK)
        if 0 <= tid < CODEBOOK:
            ids.append(tid)
    return ids[: len(ids) // FRAME_TOKENS * FRAME_TOKENS]


def frames_to_codes(ids: list[int]) -> tuple[list[int], list[int], list[int]]:
    """Split 7-token frames into SNAC's three codebook layers (1, 2 and 4 codes per frame)."""
    c0, c1, c2 = [], [], []
    for i in range(0, len(ids) - FRAME_TOKENS + 1, FRAME_TOKENS):
        f = ids[i:i + FRAME_TOKENS]
        c0.append(f[0])
        c1 += [f[1], f[4]]
        c2 += [f[2], f[3], f[5], f[6]]
    return c0, c1, c2


class OrpheusTTS:
    """Orpheus 3B served by LM Studio; audio tokens decoded with SNAC."""

    def __init__(self, base_url: str, model: str, voice: str, token: str | None, token_hint: str = ""):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.voice = voice
        self.token = token
        self.token_hint = token_hint
        self._snac = None
        self._lock = threading.Lock()

    def check(self) -> None:
        """Make one tiny request so setup problems show up before the interview starts."""
        try:
            self._post("/v1/completions", {"model": self.model, "prompt": self.prompt("Hi."), "max_tokens": 8})
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code in (401, 403):
                raise TTSUnavailable(
                    "LM Studio rejected the request: an API token is required.\n"
                    f"Set LM_API_TOKEN, or put the token in {self.token_hint or 'a token file'}."
                ) from e
            raise TTSUnavailable(
                f"LM Studio error {e.code}: {body[:400]}\nIs the model loaded? Try:  lms load {self.model}"
            ) from e
        except urllib.error.URLError as e:
            raise TTSUnavailable(
                f"Can't reach LM Studio at {self.base_url}: {e.reason}\n"
                "Start the server in LM Studio (Developer tab) or run:  lms server start\n"
                "Or use the built-in macOS voice:  --tts say"
            ) from e

    def prompt(self, text: str) -> str:
        return f"<|audio|>{self.voice}: {text}<|eot_id|>"

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.token}"} if self.token else {})},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())

    def _tokens(self, text: str) -> list[int]:
        data = self._post("/v1/completions", {
            "model": self.model,
            "prompt": self.prompt(text),
            "max_tokens": 2400,
            "temperature": 0.6,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "stream": False,
        })
        return parse_audio_tokens(data["choices"][0]["text"])

    def _load_snac(self):
        if self._snac is None:
            import warnings

            warnings.filterwarnings("ignore", category=FutureWarning)
            from huggingface_hub.utils import logging as hf_logging

            hf_logging.set_verbosity_error()
            from snac import SNAC

            self._snac = SNAC.from_pretrained(SNAC_MODEL).eval()
        return self._snac

    def _decode(self, ids: list[int]):
        import numpy as np
        import torch

        snac = self._load_snac()
        if not ids:
            return np.zeros(0, dtype=np.float32)
        codes = [torch.tensor(c, dtype=torch.int32).unsqueeze(0) for c in frames_to_codes(ids)]
        with torch.inference_mode():
            audio = snac.decode(codes)
        return audio.squeeze().cpu().numpy()

    def synthesize(self, text: str, out: Path) -> None:
        import numpy as np

        with self._lock:
            pieces = []
            gap = np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32)
            for chunk in split_sentences(text):
                audio = self._decode(self._tokens(chunk))
                if audio.size:
                    pieces += [audio, gap]
            if not pieces:
                raise RuntimeError(f"Orpheus returned no audio for: {text[:60]}")
            write_wav(out, np.concatenate(pieces), SAMPLE_RATE)


class SayTTS:
    """Fallback: the built-in macOS voice."""

    def __init__(self, voice: str | None):
        self.voice = voice

    def check(self) -> None:
        pass

    def synthesize(self, text: str, out: Path) -> None:
        aiff = out.with_suffix(".aiff")
        cmd = ["say", "-o", str(aiff)] + (["-v", self.voice] if self.voice else []) + [text]
        subprocess.run(cmd, check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", str(aiff), str(out)], check=True)
        aiff.unlink(missing_ok=True)


class Speaker:
    """Caches audio on disk and generates upcoming lines in the background."""

    def __init__(self, tts, tag: str, cache: Path):
        self.tts = tts
        self.tag = tag
        self.cache = cache
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.jobs: dict[str, Future] = {}
        cache.mkdir(parents=True, exist_ok=True)

    def path_for(self, text: str) -> Path:
        h = hashlib.sha1(f"{self.tag}|{text}".encode()).hexdigest()[:16]
        return self.cache / f"{h}.wav"

    def _make(self, text: str) -> Path:
        p = self.path_for(text)
        if not p.exists():
            tmp = p.with_suffix(".tmp.wav")
            self.tts.synthesize(text, tmp)
            tmp.replace(p)
        return p

    def prefetch(self, text: str) -> Future:
        if text not in self.jobs:
            self.jobs[text] = self.pool.submit(self._make, text)
        return self.jobs[text]

    def say(self, text: str) -> None:
        fut = self.prefetch(text)
        if not fut.done():
            print(f"{C_DIM}  (generating voice…){C_OFF}", end="\r", flush=True)
        path = fut.result()
        print("\033[K", end="", flush=True)
        subprocess.run(["afplay", str(path)], check=False)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
