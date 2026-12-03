"""Run a spoken mock interview from a question script.

Questions are read aloud with Orpheus TTS running in LM Studio. Answers are
transcribed on-device with Whisper (MLX). The whole conversation is written to
a Markdown file as you go. See README.md for setup and all options.

    mock-interview examples/sample_interview.md
    mock-interview script.md --only 5,9-11 --voice dan
    mock-interview script.md --prepare      # generate all audio up front

Script formats:
  * Markdown: every heading like "### 12. How do you ...?" is a question. Quoted
    lines ("> ...") under it are kept as the prepared answer for comparison.
  * Plain text: one question per line; lines starting with # are ignored.

While answering: press Enter when you're done. Press r to hear the question
again, s to skip it, q to stop and save (single keys, no Enter needed).
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import ConfigError, Settings, cache_dir, config_path, load_settings, read_token, read_vocab_file, token_paths
from .script import Question, parse_script, select_questions, vocab_from
from .stt import DEFAULT_VOCAB, Transcriber, default_whisper_model, fix_terms
from .transcript import Entry, Transcript
from .tts import ORPHEUS_VOICES, OrpheusTTS, SayTTS, Speaker, TTSUnavailable
from .ui import C_BOLD, C_CYAN, C_DIM, C_OFF, C_RED, C_YEL, fmt_duration

DEFAULT_ORPHEUS_VOICE = "leo"


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mock-interview", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=f"Config file: {config_path()}")
    ap.add_argument("script", type=Path, help="question script (.md or .txt)")
    ap.add_argument("--only", help="question numbers, e.g. 1,5,9-11")
    ap.add_argument("--shuffle", action="store_true", help="ask in random order")
    ap.add_argument("--limit", type=int, help="ask at most N questions")
    ap.add_argument("--voice", default=settings.voice,
                    help=f"Orpheus voice: {', '.join(ORPHEUS_VOICES)} (default {settings.voice}). "
                         "With --tts say, a macOS voice name")
    ap.add_argument("--tts", choices=["orpheus", "say"], default=settings.tts,
                    help=f"voice engine (default {settings.tts})")
    ap.add_argument("--model", default=settings.model, help=f"LM Studio model id (default {settings.model})")
    ap.add_argument("--url", default=settings.url, help=f"LM Studio server (default {settings.url})")
    whisper = settings.whisper or default_whisper_model()
    ap.add_argument("--whisper", default=whisper, help=f"Whisper model, local path or HF repo (default {whisper})")
    ap.add_argument("--vocab", type=Path, action="append", default=[], metavar="FILE",
                    help="extra terms for Whisper, one per line (repeatable)")
    ap.add_argument("--name", default=settings.name, help="your name, used in the --intro greeting")
    ap.add_argument("--out", type=Path, help="transcript file (default: mock_sessions/ next to the script)")
    ap.add_argument("--no-reference", action="store_true", help="don't copy prepared answers into the transcript")
    ap.add_argument("--intro", action="store_true", help="add a spoken greeting and closing")
    ap.add_argument("--prepare", action="store_true", help="generate all audio, then exit")
    ap.add_argument("--transcribe", action="store_true",
                    help="treat the arguments as WAV files: transcribe them and print the text")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("files", nargs="*", type=Path, help=argparse.SUPPRESS)
    return ap


def greeting(name: str | None) -> tuple[str, str]:
    """The spoken intro and outro used with --intro."""
    hi = f"Hi {name}, thanks" if name else "Hi, thanks"
    bye = f"Thanks for your time, {name}." if name else "Thanks for your time."
    return (f"{hi} for joining us today. We have a few questions for you, so let's get started.",
            f"That's all our questions. {bye}")


def default_out(script: Path, now: datetime | None = None) -> Path:
    now = now or datetime.now()
    return script.parent / "mock_sessions" / f"{script.stem}_{now:%Y-%m-%d_%H%M}.md"


def make_tts(args) -> tuple[object, str, str]:
    """Return (engine, cache tag, voice label for the transcript)."""
    if args.tts == "orpheus":
        if args.voice not in ORPHEUS_VOICES:
            sys.exit(f"Unknown Orpheus voice '{args.voice}'. Choose one of: {', '.join(ORPHEUS_VOICES)}")
        hint = " or ".join(str(p) for p in token_paths())
        tts = OrpheusTTS(args.url, args.model, args.voice, read_token(), token_hint=hint)
        return tts, f"orpheus|{args.model}|{args.voice}", args.voice
    # The Orpheus default voice isn't a macOS voice; let `say` use the system voice.
    voice = None if args.voice == DEFAULT_ORPHEUS_VOICE else args.voice
    return SayTTS(voice), f"say|{args.voice}", "macOS say"


def load_questions(args) -> list[Question]:
    if not args.script.is_file():
        sys.exit(f"Script not found: {args.script}")
    try:
        questions = select_questions(parse_script(args.script), args.only)
    except ValueError as e:
        sys.exit(f"Bad --only value {args.only!r}: {e}")
    if args.shuffle:
        random.shuffle(questions)
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        sys.exit("No questions found in the script.")
    return questions


def base_vocab(args, settings: Settings) -> list[str]:
    terms = DEFAULT_VOCAB + list(settings.vocab)
    for f in args.vocab:
        if not f.is_file():
            sys.exit(f"Vocabulary file not found: {f}")
        terms += read_vocab_file(f)
    return list(dict.fromkeys(terms))  # drop duplicates, keep order


def run_transcribe(args, vocab: list[str]) -> None:
    tr = Transcriber(args.whisper, vocab)
    for wav in [args.script, *args.files]:
        t0 = time.time()
        text = fix_terms(tr.transcribe(wav))
        print(f"{C_BOLD}{wav}{C_OFF} {C_DIM}({time.time() - t0:.1f}s){C_OFF}\n{text}\n")


def main(argv: list[str] | None = None) -> None:
    try:
        settings = load_settings()
    except ConfigError as e:
        sys.exit(f"{C_RED}Config error:{C_OFF} {e}")
    args = build_parser(settings).parse_args(argv)
    vocab = base_vocab(args, settings)

    if args.transcribe:
        run_transcribe(args, vocab)
        return

    questions = load_questions(args)
    tts, tag, voice_label = make_tts(args)
    try:
        tts.check()
    except TTSUnavailable as e:
        sys.exit(f"{C_RED}{e}{C_OFF}")
    speaker = Speaker(tts, tag, cache_dir())

    intro, outro = greeting(args.name)
    lines = ([intro] if args.intro else []) + [q.text for q in questions] + ([outro] if args.intro else [])

    if args.prepare:
        for i, text in enumerate(lines, 1):
            print(f"  [{i}/{len(lines)}] {text[:70]}")
            speaker.prefetch(text).result()
        speaker.shutdown()
        print("Audio ready.")
        return

    for text in lines:  # generate in order, in the background, while the interview runs
        speaker.prefetch(text)

    transcriber = Transcriber(args.whisper, vocab_from(questions, vocab))
    print(f"{C_DIM}Loading Whisper (the first run downloads about 1.6 GB)…{C_OFF}")
    transcriber.warm_up()

    out = args.out or default_out(args.script)
    audio_dir = out.with_suffix("")
    transcript = Transcript(out, args.script, voice_label, not args.no_reference)

    print(f"\n{C_BOLD}Mock interview: {len(questions)} questions{C_OFF}")
    print(f"{C_DIM}After each question, answer out loud. Press Enter when you're done.")
    print("Press r to repeat the question, s to skip, q to stop (no Enter needed).")
    print("Your words appear below (and in the transcript file) a few seconds after you say them.")
    print(f"Transcript: {out}{C_OFF}\n")

    try:
        run_interview(questions, speaker, transcriber, transcript, audio_dir,
                      intro if args.intro else None, outro if args.intro else None)
    except KeyboardInterrupt:
        print(f"\n{C_DIM}Stopped.{C_OFF}")
    finally:
        speaker.shutdown()
        for e in transcript.entries:
            e.live = False
        transcript.save()
        print(f"Transcript saved: {out}\nAudio: {audio_dir}/")
        # Exit now: don't wait for voice generation of questions that were never asked.
        sys.stdout.flush()
        os._exit(0)


def run_interview(questions: list[Question], speaker: Speaker, transcriber: Transcriber,
                  transcript: Transcript, audio_dir: Path, intro: str | None, outro: str | None) -> None:
    from .recorder import record_answer

    if intro:
        print(f"{C_CYAN}Interviewer:{C_OFF} {intro}")
        speaker.say(intro)
        transcript.add_line("Interviewer", intro)

    i = 0
    while i < len(questions):
        q = questions[i]
        if q.section:
            print(f"{C_DIM}[{i + 1}/{len(questions)}] {q.section}{C_OFF}")
        print(f"{C_CYAN}{C_BOLD}{q.num}.{C_OFF} {C_CYAN}{q.text}{C_OFF}")
        speaker.say(q.text)
        print(f"{C_YEL}● Recording{C_OFF} {C_DIM}(Enter = done · r = repeat · s = skip · q = quit){C_OFF}")
        wav = audio_dir / f"q{q.num.zfill(2)}.wav"
        entry = Entry(q=q, audio=wav, answer="", live=True)
        transcript.add(entry)
        t_start = time.time()

        def on_text(text: str, e: Entry = entry, t0: float = t_start) -> None:
            e.answer = text
            e.seconds = time.time() - t0
            transcript.save()

        seconds, peak, cmd, text = record_answer(wav, transcriber, on_text)

        if cmd in ("r", "s"):
            transcript.remove(entry)
            wav.unlink(missing_ok=True)
        if cmd == "r":
            print(f"{C_DIM}  Repeating.{C_OFF}\n")
            continue
        if cmd == "s":
            transcript.add(Entry(q=q, skipped=True))
            print(f"{C_DIM}  Skipped.{C_OFF}\n")
            i += 1
            continue
        if peak < 0.002 and seconds > 3:
            print(f"{C_RED}  The microphone recorded silence.{C_OFF} Check that your terminal app is allowed in "
                  "System Settings > Privacy & Security > Microphone, and the right input is selected.")
        entry.answer, entry.seconds, entry.live = text, seconds, False
        transcript.save()
        print(f"{C_DIM}  {fmt_duration(seconds)} · {len(text.split())} words{C_OFF}\n")
        if cmd == "q":
            return
        i += 1

    if outro:
        print(f"{C_CYAN}Interviewer:{C_OFF} {outro}")
        speaker.say(outro)
        transcript.add_line("Interviewer", outro)
