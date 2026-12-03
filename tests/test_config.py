from __future__ import annotations

import json
from pathlib import Path

import pytest

from mock_interview import config
from mock_interview.config import ConfigError, Settings, load_settings, read_token, read_vocab_file


def write_config(text):
    p = config.config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults_without_config_file():
    assert load_settings() == Settings()


def test_config_file_values():
    write_config('name = "Sam"\nvoice = "dan"\nvocab = ["Acme", "Widgetron"]\n')
    s = load_settings()
    assert (s.name, s.voice, s.vocab) == ("Sam", "dan", ["Acme", "Widgetron"])
    assert s.model == "orpheus-3b-0.1-ft"


def test_env_overrides_config(monkeypatch):
    write_config('url = "http://a:1"\nname = "Sam"\n')
    monkeypatch.setenv("LMSTUDIO_URL", "http://b:2")
    monkeypatch.setenv("MOCK_INTERVIEW_NAME", "Alex")
    s = load_settings()
    assert (s.url, s.name) == ("http://b:2", "Alex")


def test_config_path_env(tmp_path, monkeypatch):
    p = tmp_path / "other.toml"
    p.write_text('voice = "mia"\n')
    monkeypatch.setenv("MOCK_INTERVIEW_CONFIG", str(p))
    assert load_settings().voice == "mia"


@pytest.mark.parametrize("text, needle", [
    ('colour = "red"\n', "unknown setting"),
    ('vocab = "Acme"\n', "list of strings"),
    ("vocab = [1, 2]\n", "list of strings"),
    ("voice = 3\n", "must be a string"),
    ('tts = "say"\n', "unknown setting"),
    ('whisper = "x"\n', "unknown setting"),
    ("name = \n", "config.toml"),
])
def test_bad_config(text, needle):
    write_config(text)
    with pytest.raises(ConfigError, match=needle):
        load_settings()


def test_cache_dir(tmp_path, monkeypatch):
    assert config.cache_dir() == tmp_path / "cache" / "mock-interview"
    monkeypatch.setenv("MOCK_INTERVIEW_CACHE", str(tmp_path / "x"))
    assert config.cache_dir() == tmp_path / "x"


def test_token_precedence(tmp_path, monkeypatch):
    assert read_token() is None
    (tmp_path / ".lmstudio_token").write_text("from-cwd\n")
    assert read_token() == "from-cwd"
    cfg_token = config.config_dir() / "lmstudio_token"
    cfg_token.parent.mkdir(parents=True)
    cfg_token.write_text("  from-config  ")
    assert read_token() == "from-config"
    monkeypatch.setenv("LMSTUDIO_API_TOKEN", "from-env-2")
    assert read_token() == "from-env-2"
    monkeypatch.setenv("LM_API_TOKEN", "from-env")
    assert read_token() == "from-env"


def test_blank_token_file_is_skipped(tmp_path):
    cfg_token = config.config_dir() / "lmstudio_token"
    cfg_token.parent.mkdir(parents=True)
    cfg_token.write_text("\n")
    (tmp_path / ".lmstudio_token").write_text("real")
    assert read_token() == "real"


def test_read_vocab_file(tmp_path):
    p = tmp_path / "v.txt"
    p.write_text("# my terms\nAcme Corp\n\n  Widgetron  \n")
    assert read_vocab_file(p) == ["Acme Corp", "Widgetron"]


def test_lmstudio_models_dir_default():
    assert config.lmstudio_models_dir() == Path.home() / ".lmstudio" / "models"


def test_lmstudio_models_dir_from_settings(tmp_path):
    home = Path.home() / ".lmstudio"
    home.mkdir(parents=True)
    (home / "settings.json").write_text(json.dumps({"downloadsFolder": str(tmp_path / "big-disk")}))
    assert config.lmstudio_models_dir() == tmp_path / "big-disk"


def test_lmstudio_settings_without_downloads_folder():
    home = Path.home() / ".lmstudio"
    home.mkdir(parents=True)
    (home / "settings.json").write_text('{"language": "en"}')
    assert config.lmstudio_models_dir() == home / "models"


def test_lmstudio_home_pointer(tmp_path):
    moved = tmp_path / "elsewhere"
    moved.mkdir()
    Path.home().mkdir(parents=True)
    (Path.home() / ".lmstudio-home-pointer").write_text(f"{moved}\n")
    assert config.lmstudio_home() == moved
    assert config.lmstudio_models_dir() == moved / "models"


def test_lmstudio_bad_settings():
    home = Path.home() / ".lmstudio"
    home.mkdir(parents=True)
    (home / "settings.json").write_text("{not json")
    with pytest.raises(ConfigError, match="LM Studio settings"):
        config.lmstudio_models_dir()
