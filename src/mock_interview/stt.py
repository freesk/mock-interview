"""Speech to text: Whisper large-v3-turbo on-device via MLX, plus cleanup of its output."""

from __future__ import annotations

import re
from pathlib import Path

from .audio import REC_RATE
from .config import lmstudio_models_dir

# Tech terms Whisper is told to expect. Add your own (company names, products,
# people) with `vocab = [...]` in the config file or with --vocab FILE.
DEFAULT_VOCAB = [
    "NestJS", "Next.js", "React", "React Native", "Vue", "TypeScript", "JavaScript", "Node.js",
    "PostgreSQL", "PostGIS", "TypeORM", "Prisma", "SQL Server", "SQLite", "Redis", "GraphQL",
    "REST", "WebSocket", "WebSockets", "Azure", "App Service", "Service Bus", "Google Cloud",
    "AWS", "CloudFormation", "Kubernetes", "Docker", "Electron", "Stripe", "HubSpot",
    "QuickBooks", "Twilio", "Agora", "Firebase", "OpenAI", "Claude Code", "Codex", "Copilot",
    "LM Studio", "multi-tenant", "DataLoader", "BullMQ", "webhook", "webhooks", "idempotent",
    "Socket.IO", "SignalR", "Web PubSub", "Key Vault", "Application Insights", "Azure Functions",
    "elastic pool", "rowversion", "Query Store", "Bull Board", "Redis Streams", "server-sent events", "Bicep",
]

# Downloaded through LM Studio, like the Orpheus voice. LM Studio can't run
# Whisper itself; MLX loads the files straight from LM Studio's models folder.
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
WHISPER_DOWNLOAD = f"lms get https://huggingface.co/{WHISPER_MODEL}"


class WhisperMissing(Exception):
    """The Whisper model isn't in LM Studio's models folder."""


def whisper_model_path() -> Path:
    path = lmstudio_models_dir() / WHISPER_MODEL
    if not (path / "weights.safetensors").is_file():
        raise WhisperMissing(f"Whisper isn't in LM Studio's models folder: {path}\n"
                             f"Download it with:  {WHISPER_DOWNLOAD}")
    return path


def keep_segments(segments: list[dict]) -> str:
    """Join Whisper segments, dropping ones it thinks were silence or that look like loops."""
    kept = []
    for seg in segments:
        if seg.get("no_speech_prob", 0) > 0.6 and seg.get("avg_logprob", 0) < -0.7:
            continue  # Whisper thinks this was silence
        if seg.get("compression_ratio", 0) > 2.4 or seg.get("avg_logprob", 0) < -1.2:
            continue  # looping or low-confidence output
        kept.append(seg["text"].strip())
    return " ".join(kept).strip()


def collapse_repeats(text: str, max_repeat: int = 2) -> str:
    """Cut runs like "um, um, um, um" or a phrase said 40 times down to max_repeat."""
    words = text.split()

    def norm(ws: list[str]) -> list[str]:
        return [w.strip(",.").lower() for w in ws]

    for n in range(1, 13):  # phrase length in words
        out: list[str] = []
        i = 0
        while i < len(words):
            phrase = words[i:i + n]
            j = i + n
            count = 1
            while len(phrase) == n and norm(words[j:j + n]) == norm(phrase):
                count += 1
                j += n
            if count > max_repeat:
                out += phrase * max_repeat
                i = j
            else:
                out.append(words[i])
                i += 1
        words = out
    return " ".join(words)


# Whisper usually gets these right with the prompt; this catches the leftovers.
FIXUPS = [
    (r"\bposter ?SQL\b|\bpostgres ?QL\b|\bpost gress? ?SQL\b", "PostgreSQL"),
    (r"\bpost ?GIS\b", "PostGIS"),
    (r"\bnest ?JS\b|\bnest\.js\b", "NestJS"),
    (r"\bnext ?JS\b", "Next.js"),
    (r"\bnode ?JS\b", "Node.js"),
    (r"\btype ?ORM\b", "TypeORM"),
    (r"\bgraph ?QL\b", "GraphQL"),
    (r"\bRed[iu]s+\b|\bReddis\b", "Redis"),
    (r"\bweb ?sockets?\b", lambda m: "WebSockets" if m.group(0).lower().endswith("s") else "WebSocket"),
    (r"\bmy SQL\b", "MySQL"),
    (r"\bSQ light\b|\bsequel light\b", "SQLite"),
]


def fix_terms(text: str) -> str:
    for pattern, repl in FIXUPS:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    return text


class Transcriber:
    """Whisper large-v3-turbo on-device via MLX.

    Each piece is transcribed on its own, with only a list of tech terms as the
    prompt. Feeding in earlier text or the question makes Whisper copy or loop
    on quiet audio, so neither is used.
    """

    def __init__(self, model: Path, vocab: list[str]):
        self.model = model
        self.vocab = vocab

    def prompt(self) -> str:
        # Phrased like speech: a label such as "Glossary:" gets copied into the text.
        return "I've worked with " + ", ".join(self.vocab) + "."

    def transcribe(self, audio) -> str:
        import mlx_whisper

        result = mlx_whisper.transcribe(
            str(audio) if isinstance(audio, Path) else audio,
            path_or_hf_repo=str(self.model),
            language="en",
            initial_prompt=self.prompt(),
            condition_on_previous_text=False,
            temperature=0.0,  # no retries: they are slow and produce garbage
        )
        return collapse_repeats(keep_segments(result["segments"]))

    def warm_up(self) -> None:
        import numpy as np

        self.transcribe(np.zeros(REC_RATE, dtype=np.float32))
