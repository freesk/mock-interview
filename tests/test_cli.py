"""CLI wiring, with the voice engine faked so no LM Studio or microphone is needed."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from mock_interview import cli, config
from mock_interview.config import Settings
from mock_interview.stt import DEFAULT_VOCAB

SCRIPT = "## Round\n\n### 1. First?\n\n### 2. Second?\n\n### 3. Third?\n"


@pytest.fixture
def script(tmp_path):
    p = tmp_path / "interview.md"
    p.write_text(SCRIPT)
    return p


class FakeTTS:
    made: list[str] = []

    def __init__(self, *a, **k):
        pass

    def check(self):
        pass

    def synthesize(self, text, out: Path):
        FakeTTS.made.append(text)
        out.write_bytes(b"RIFF")


@pytest.fixture
def fake_tts(monkeypatch):
    FakeTTS.made = []
    monkeypatch.setattr(cli, "OrpheusTTS", FakeTTS)
    return FakeTTS


def test_greeting_with_and_without_name():
    intro, outro = cli.greeting("Sam")
    assert intro.startswith("Hi Sam, thanks for joining us today.")
    assert outro == "That's all our questions. Thanks for your time, Sam."
    intro, outro = cli.greeting(None)
    assert intro.startswith("Hi, thanks for joining")
    assert outro.endswith("Thanks for your time.")


def test_default_out(tmp_path):
    assert cli.default_out(tmp_path / "s.md", datetime(2026, 1, 2, 3, 4)) == tmp_path / "mock_sessions" / "s_2026-01-02_0304.md"


def test_parser_uses_settings_as_defaults():
    args = cli.build_parser(Settings(voice="dan", name="Sam")).parse_args(["s.md"])
    assert (args.voice, args.name) == ("dan", "Sam")


def test_no_whisper_option():
    with pytest.raises(SystemExit):
        cli.build_parser(Settings()).parse_args(["s.md", "--whisper", "tiny"])


def test_prepare_generates_all_lines(script, fake_tts, capsys):
    cli.main([str(script), "--prepare", "--intro", "--name", "Sam", "--only", "1,3"])
    assert fake_tts.made[0].startswith("Hi Sam")
    assert fake_tts.made[1:3] == ["First?", "Third?"]
    assert fake_tts.made[3].endswith("Thanks for your time, Sam.")
    assert "Audio ready." in capsys.readouterr().out
    assert len(list((config.cache_dir()).glob("*.wav"))) == 4


def test_prepare_limit_and_cache_reuse(script, fake_tts):
    cli.main([str(script), "--prepare", "--limit", "2"])
    assert fake_tts.made == ["First?", "Second?"]
    cli.main([str(script), "--prepare"])
    assert fake_tts.made == ["First?", "Second?", "Third?"]  # first two came from the cache


def test_unknown_orpheus_voice(script, fake_tts):
    with pytest.raises(SystemExit, match="Unknown Orpheus voice"):
        cli.main([str(script), "--prepare", "--voice", "bob"])


def test_no_tts_option():
    with pytest.raises(SystemExit):
        cli.build_parser(Settings()).parse_args(["s.md", "--tts", "say"])


def test_make_tts_orpheus_tag():
    args = cli.build_parser(Settings()).parse_args(["s.md"])
    engine, tag = cli.make_tts(args)
    assert tag == "orpheus|orpheus-3b-0.1-ft|leo" and engine.voice == "leo"


@pytest.mark.parametrize("argv, needle", [
    (["missing.md", "--prepare"], "Script not found"),
    (["{script}", "--prepare", "--only", "x"], "Bad --only value"),
    (["{script}", "--prepare", "--only", "99"], "No questions found"),
])
def test_input_errors(script, fake_tts, argv, needle):
    argv = [a.format(script=script) for a in argv]
    with pytest.raises(SystemExit, match=needle):
        cli.main(argv)


def test_tts_unavailable_exits_cleanly(script, monkeypatch):
    class Down(FakeTTS):
        def check(self):
            raise cli.TTSUnavailable("LM Studio is down")

    monkeypatch.setattr(cli, "OrpheusTTS", Down)
    with pytest.raises(SystemExit, match="LM Studio is down"):
        cli.main([str(script), "--prepare"])


def test_config_error_exits_cleanly(script):
    p = config.config_path()
    p.parent.mkdir(parents=True)
    p.write_text("bogus = 1\n")
    with pytest.raises(SystemExit, match="Config error"):
        cli.main([str(script), "--prepare"])


def test_base_vocab_merges_config_and_files(tmp_path):
    f = tmp_path / "v.txt"
    f.write_text("Widgetron\nRedis\n")
    args = cli.build_parser(Settings()).parse_args(["s.md", "--vocab", str(f)])
    vocab = cli.base_vocab(args, Settings(vocab=["Acme"]))
    assert vocab[: len(DEFAULT_VOCAB)] == DEFAULT_VOCAB
    assert vocab[len(DEFAULT_VOCAB):] == ["Acme", "Widgetron"]  # Redis already present


def test_missing_vocab_file(tmp_path):
    args = cli.build_parser(Settings()).parse_args(["s.md", "--vocab", str(tmp_path / "nope.txt")])
    with pytest.raises(SystemExit, match="Vocabulary file not found"):
        cli.base_vocab(args, Settings())


def install_whisper(models_dir: Path) -> Path:
    path = models_dir / "mlx-community" / "whisper-large-v3-turbo"
    path.mkdir(parents=True)
    (path / "weights.safetensors").write_bytes(b"")
    return path


def test_transcribe_mode(tmp_path, monkeypatch, capsys):
    seen = []

    class FakeTranscriber:
        def __init__(self, model, vocab):
            seen.append((model, len(vocab)))

        def transcribe(self, wav):
            return f"heard poster SQL in {Path(wav).name}"

    monkeypatch.setattr(cli, "Transcriber", FakeTranscriber)
    whisper = install_whisper(Path.home() / ".lmstudio" / "models")
    cli.main(["--transcribe", "a.wav", "b.wav"])
    out = capsys.readouterr().out
    assert "heard PostgreSQL in a.wav" in out and "heard PostgreSQL in b.wav" in out
    assert seen == [(whisper, len(DEFAULT_VOCAB))]


def test_missing_whisper_stops_with_download_command(script, fake_tts):
    with pytest.raises(SystemExit, match="lms get https://huggingface.co/mlx-community/whisper-large-v3-turbo"):
        cli.main(["--transcribe", "a.wav"])
    with pytest.raises(SystemExit, match="Whisper isn't in LM Studio's models folder"):
        cli.main([str(script)])


def test_prepare_does_not_need_whisper(script, fake_tts):
    cli.main([str(script), "--prepare"])
    assert len(fake_tts.made) == 3
