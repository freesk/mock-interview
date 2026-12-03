"""User settings, file locations and the LM Studio token.

Settings come from, in order of precedence: command-line options, environment
variables, ``~/.config/mock-interview/config.toml``, then built-in defaults.
"""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

APP = "mock-interview"


class ConfigError(Exception):
    pass


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    return (Path(base) if base else Path.home() / ".config") / APP


def config_path() -> Path:
    env = os.environ.get("MOCK_INTERVIEW_CONFIG")
    return Path(env).expanduser() if env else config_dir() / "config.toml"


def cache_dir() -> Path:
    """Where generated question audio is kept between runs."""
    env = os.environ.get("MOCK_INTERVIEW_CACHE")
    if env:
        return Path(env).expanduser()
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / APP


def lmstudio_home() -> Path:
    """LM Studio's home folder, following its own pointer file if it was moved."""
    pointer = Path.home() / ".lmstudio-home-pointer"
    if pointer.is_file():
        target = pointer.read_text(encoding="utf-8").strip()
        if target:
            return Path(target).expanduser()
    return Path.home() / ".lmstudio"


def lmstudio_models_dir() -> Path:
    """The folder LM Studio downloads models into (its "downloadsFolder" setting)."""
    home = lmstudio_home()
    settings = home / "settings.json"
    if settings.is_file():
        try:
            folder = json.loads(settings.read_text(encoding="utf-8")).get("downloadsFolder")
        except json.JSONDecodeError as e:
            raise ConfigError(f"Can't read LM Studio settings {settings}: {e}") from e
        if isinstance(folder, str) and folder:
            return Path(folder).expanduser()
    return home / "models"


def token_paths() -> list[Path]:
    """Files checked for the LM Studio API token, first match wins."""
    return [config_dir() / "lmstudio_token", Path.cwd() / ".lmstudio_token"]


def read_token() -> str | None:
    tok = os.environ.get("LM_API_TOKEN") or os.environ.get("LMSTUDIO_API_TOKEN")
    if tok and tok.strip():
        return tok.strip()
    for p in token_paths():
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


@dataclass
class Settings:
    name: str | None = None              # candidate's name, used by --intro
    voice: str = "leo"
    model: str = "orpheus-3b-0.1-ft"
    url: str = "http://localhost:1234"
    vocab: list[str] = field(default_factory=list)  # extra terms for Whisper


def _check_types(data: dict, path: Path) -> None:
    known = {f.name for f in fields(Settings)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"{path}: unknown setting(s): {', '.join(unknown)}. Known: {', '.join(sorted(known))}")
    for key, value in data.items():
        if key == "vocab":
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ConfigError(f"{path}: 'vocab' must be a list of strings")
        elif not isinstance(value, str):
            raise ConfigError(f"{path}: '{key}' must be a string")


def load_settings(path: Path | None = None) -> Settings:
    path = path or config_path()
    settings = Settings()
    if path.is_file():
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{path}: {e}") from e
        _check_types(data, path)
        for key, value in data.items():
            setattr(settings, key, value)
    env_url = os.environ.get("LMSTUDIO_URL")
    if env_url:
        settings.url = env_url
    env_name = os.environ.get("MOCK_INTERVIEW_NAME")
    if env_name:
        settings.name = env_name
    return settings


def read_vocab_file(path: Path) -> list[str]:
    """One term per line; blank lines and lines starting with # are ignored."""
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            terms.append(line)
    return terms
