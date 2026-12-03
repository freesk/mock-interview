# mock-interview

A spoken mock interview in the terminal. The tool reads each question aloud, records your spoken answer, turns it into text, and writes everything to a Markdown transcript as you go.

Everything runs locally on a Mac with Apple Silicon:

- **Voice:** Orpheus 3B running in LM Studio.
- **Speech to text:** Whisper large-v3-turbo through MLX.

Both models are downloaded with LM Studio. LM Studio serves Orpheus; Whisper is loaded straight from LM Studio's models folder, since LM Studio can't run it.

## Setup

1. Install [uv](https://docs.astral.sh/uv/).
2. In this folder, run `uv sync`. It installs the Python packages into `.venv/`.
3. In LM Studio, download `orpheus-3b-0.1-ft`, load it (`lms load orpheus-3b-0.1-ft`), and start the local server. The default address is `http://localhost:1234`.
4. Download Whisper (about 1.6 GB) into LM Studio's models folder:

   ```sh
   lms get https://huggingface.co/mlx-community/whisper-large-v3-turbo
   ```

   The tool finds the models folder from LM Studio's own settings, so it works if you moved it.
5. If the LM Studio server requires an API token, set `LM_API_TOKEN`, or put the token in `~/.config/mock-interview/lmstudio_token`. A `.lmstudio_token` file in the current folder also works.
6. Give your terminal app microphone access in System Settings > Privacy & Security > Microphone.

To have a `mock-interview` command available from any folder, install it as a tool:

```sh
uv tool install --editable .
```

Because the install is editable, changes to the code take effect on the next run. After changing `pyproject.toml` (dependencies, the command name), reinstall it. Running the install command again without a flag does nothing, because the tool is already installed:

```sh
uv tool install --editable . --reinstall-package mock-interview
```

Otherwise, run it from this folder with `uv run mock-interview …`.

## Running it

```sh
mock-interview examples/sample_interview.md
mock-interview script.md --only 5,9-11 --voice dan
mock-interview script.md --shuffle --limit 8 --intro
mock-interview script.md --prepare      # generate all the audio up front, then exit
```

`python -m mock_interview` works as well.

### While answering

Answer out loud after each question. Your words show up in the terminal, and in the transcript file, a few seconds after you say them.

| Key   | What it does                                  |
|-------|-----------------------------------------------|
| Enter | Finish the answer and move to the next question |
| `r`   | Hear the question again, and start the answer over |
| `s`   | Skip the question                             |
| `q`   | Stop the interview and save                   |

`r`, `s` and `q` work as single keys, without Enter. Ctrl+C also stops the interview and saves what you have.

## Question scripts

**Markdown (`.md`):** every heading at levels 2 to 4 that starts with a number is a question:

```markdown
## Technical round

### 12. How do you handle retries for a webhook?

> Prepared answer: store the event id, make the handler idempotent...
```

- A `##` heading without a number starts a new section. The section name is shown above its questions.
- Lines starting with `>` under a question are your prepared answer. They are copied into the transcript next to what you actually said, so you can compare. Use `--no-reference` to leave them out.
- `--only` uses the numbers from the headings.

**Plain text (any other extension):** one question per line. Blank lines and lines starting with `#` are ignored. The questions are numbered in order.

`examples/sample_interview.md` is a short script to try things out.

## Options

| Option | Default | What it does |
|--------|---------|--------------|
| `--only 1,5,9-11` | all | Ask only these question numbers |
| `--shuffle` | off | Ask the questions in random order |
| `--limit N` | all | Ask at most N questions (applied after `--shuffle`) |
| `--voice NAME` | `leo` | Orpheus voice: tara, leah, jess, leo, dan, mia, zac, zoe |
| `--intro` | off | Add a spoken greeting at the start and a closing at the end |
| `--name NAME` | none | Your name, used in the `--intro` greeting |
| `--prepare` | off | Generate the audio for every question, then exit |
| `--out FILE` | see below | Where to write the transcript |
| `--no-reference` | off | Don't copy prepared answers into the transcript |
| `--vocab FILE` | | Extra terms for Whisper, one per line. Can be given more than once |
| `--model ID` | `orpheus-3b-0.1-ft` | LM Studio model id |
| `--url URL` | `$LMSTUDIO_URL` or `http://localhost:1234` | LM Studio server |
| `--transcribe A.wav B.wav` | | Don't run an interview: transcribe these WAV files and print the text |

## Configuration

Defaults for most options can be set in `~/.config/mock-interview/config.toml`. See `examples/config.example.toml` for every setting:

```toml
name = "Alex"
voice = "dan"
vocab = ["Acme Corp", "Widgetron"]
```

Command-line options take priority over environment variables, which take priority over the config file.

| Variable | What it sets |
|----------|--------------|
| `LM_API_TOKEN` | LM Studio API token (`LMSTUDIO_API_TOKEN` also works) |
| `LMSTUDIO_URL` | LM Studio server address |
| `MOCK_INTERVIEW_NAME` | Your name for the greeting |
| `MOCK_INTERVIEW_CONFIG` | A different config file |
| `MOCK_INTERVIEW_CACHE` | A different audio cache folder |

`XDG_CONFIG_HOME` and `XDG_CACHE_HOME` are respected.

## Output

By default the transcript goes to `mock_sessions/<script name>_<YYYY-MM-DD_HHMM>.md`, inside a `mock_sessions` folder next to the script. The recording of each answer is saved beside it as `<same name>/q01.wav`, `q02.wav`, and so on.

The transcript is rewritten while you talk, so you can keep it open in an editor. Each answer is listed with its length, word count, speaking pace in words per minute, and a link to its recording. The top of the file shows totals for the session. Skipped questions are marked as skipped.

To go back over a session, give the transcript to an LLM and ask it to review your answers against the prepared ones.

## Caching

Generated question audio is cached in `~/.cache/mock-interview/`, keyed by the question text, voice and model. Repeat runs of the same script start right away. Delete that folder to regenerate everything.

## Troubleshooting

- **"The microphone recorded silence":** the terminal app doesn't have microphone access, or the wrong input device is selected in System Settings > Sound.
- **"LM Studio rejected the request: an API token is required":** set `LM_API_TOKEN` or create the token file (see Setup).
- **Can't reach LM Studio, or the model isn't loaded:** start the server and run `lms load orpheus-3b-0.1-ft`.
- **"Whisper isn't in LM Studio's models folder":** download it with `lms get https://huggingface.co/mlx-community/whisper-large-v3-turbo`. The error shows the exact folder the tool looked in. `--prepare` doesn't need Whisper.
- **Names or tech terms are spelled wrong:** Whisper is given a list of terms to expect: a built-in list of common tech terms, plus `vocab` from the config file, plus any `--vocab` files, plus CamelCase words found in the questions. Add the missing terms to `vocab`. Common misspellings that still get through are corrected by `FIXUPS` in `src/mock_interview/stt.py`.

## Development

```sh
uv sync
uv run pytest
```

The tests cover script parsing, Whisper output cleanup, the pause detection that splits a recording, Orpheus token decoding, the transcript format, configuration and the command-line wiring. They don't need LM Studio, a microphone or the Whisper model.

### Layout

| File | What's in it |
|------|--------------|
| `src/mock_interview/cli.py` | Command-line options and the interview loop |
| `src/mock_interview/script.py` | Parsing question scripts, `--only`, Whisper vocabulary |
| `src/mock_interview/tts.py` | Orpheus voice (LM Studio + SNAC), audio cache |
| `src/mock_interview/stt.py` | Whisper transcription and cleanup of its output |
| `src/mock_interview/recorder.py` | Microphone recording with live transcription, key handling |
| `src/mock_interview/audio.py` | WAV writing, noise floor, pause detection |
| `src/mock_interview/transcript.py` | The Markdown transcript |
| `src/mock_interview/config.py` | Config file, environment variables, token, cache location |
