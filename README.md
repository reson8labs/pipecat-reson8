# pipecat-reson8

[Reson8](https://www.reson8.dev) speech-to-text for [Pipecat](https://github.com/pipecat-ai/pipecat): server-side turn detection for voice agents, realtime transcription with speaker labels, per-utterance transcription, and the REST API for recordings and custom vocabulary.

```bash
pip install pipecat-reson8
export RESON8_API_KEY=...   # from console.reson8.dev
```

Requires Python 3.11 or later and Pipecat 1.17 through 1.x. Tested with Pipecat v1.19.0 on Python 3.11 to 3.14.

## Quick start

```python
from pipecat.pipeline.pipeline import Pipeline
from pipecat_reson8 import Reson8STTService

stt = Reson8STTService(enable_eager_end_of_turn=True)

pipeline = Pipeline(
    [transport.input(), stt, user_aggregator, llm, tts, transport.output(), assistant_aggregator]
)
```

Reson8 decides when the user starts and stops talking, and the service tells the user aggregator to follow it, so the pipeline needs no VAD or turn analyzer.

## Try it locally (API key only)

Run the examples from a checkout of this repository.

```bash
git clone https://github.com/reson8labs/pipecat-reson8.git
cd pipecat-reson8
```

No LLM, TTS or other accounts: talk into your mic and watch Reson8 transcribe you, detect your turns and time them.

```bash
# macOS: brew install portaudio   (Ubuntu: sudo apt install portaudio19-dev)
uv run --extra try examples/try_reson8.py   # asks for your key the first time
```

| Command | What it does |
|---|---|
| `try_reson8.py` | Live mic over the turns endpoint, with interim text, final turns and the early-guess head start |
| `try_reson8.py mic --realtime --diarize` | Live mic over the realtime endpoint with speaker labels |
| `try_reson8.py stream call.wav` | Plays a WAV through the live pipeline in real time (no mic needed) |
| `try_reson8.py file call.wav --compare` | Transcribes a recording with `rumble-2` and `rumble-2-flash` side by side |
| `try_reson8.py check` / `devices` | Checks the key / lists microphones |

Options: `--language en` (or `nl,en`), `--phrases "Reson8,Pipecat"`, `--final 0.4`, `--fillers clean`, `--device N`.

## Pick a service

| You're building | Use | Endpoint |
|---|---|---|
| A voice agent (web, app or phone) | `Reson8STTService` | Turns |
| A voice agent whose turns your pipeline decides (VAD, Smart Turn) | `Reson8TurnsSTTService(vad_force_turn_endpoint=True)` | Turns |
| Live captions, dictation, meeting notes with speaker labels | `Reson8RealtimeSTTService` | Realtime |
| Voice commands or IVR menus, billed on speech only, or using `rumble-2-flash` | `Reson8PrerecordedSTTService` | Prerecorded, once per VAD segment |
| Post-call transcripts, archives, batch jobs | `Reson8Client.transcribe()` | Prerecorded |
| Large or changing vocabularies (menus, product catalogs, names) | `Reson8Client.sync_custom_model()` | Custom models |
| Browser or mobile clients that must not hold the API key | `Reson8Client.create_access_token()` and `token_provider=` | Auth |

### Run a voice agent

Set `RESON8_API_KEY`, `OPENAI_API_KEY` and `CARTESIA_API_KEY` in your environment or a local `.env` file. Start the agent and open [the local client](http://localhost:7860/client).

```bash
uv run --extra examples examples/01_voice_agent.py
```

The [web agent](examples/01_voice_agent.py), [phone agent](examples/02_phone_agent.py) and [VAD-driven agent](examples/07_vad_driven_turns.py) share the same pipeline. The [live captions](examples/03_live_captions.py), [custom vocabulary](examples/04_custom_vocabulary.py) and [post-call transcript](examples/05_post_call_transcript.py) examples only need a Reson8 key. The vocabulary example updates a model in your account.

## Models

| Model | Turns | Realtime | Prerecorded | Languages | Notes |
|---|---|---|---|---|---|
| `rumble-2` (default) | ✓ | ✓ | ✓ | 56 | Most accurate. Number formatting. |
| `rumble-2-flash` | | | ✓ | 45 | Fastest. Plain text only: no diarization, timestamps, words, phrases, custom models, filler or number options. |

The package defaults to `rumble-2`, which Reson8 recommends.

Settings are checked against the model when a service is created and when settings change mid-call. A setting the model doesn't support raises `Reson8ConfigError` with what to use instead, rather than failing at connection time. A rejected mid-call update leaves the live connection unchanged. A model released after this package version is passed through with a warning.

```python
from pipecat_reson8 import MODELS, models_for

models_for("prerecorded")  # ['rumble-2', 'rumble-2-flash']
"ta" in MODELS["rumble-2"].languages  # True
```

## Settings

Every service takes `settings=<Service>.Settings(...)`, and every field can be changed mid-call with `STTUpdateSettingsFrame`. Streaming services reconnect to apply a change, waiting until the user stops speaking.

| Field | Services | Description |
|---|---|---|
| `model` | all | See the table above |
| `language` | all | One language. Pinning one gives the best quality |
| `languages` | all | Candidates for multilingual callers, e.g. `[Language.NL, Language.EN]`. Reson8 picks one per utterance |
| `phrases` | all | Up to 250 terms to bias toward |
| `custom_model_id` | all | A managed vocabulary of up to 50,000 phrases |
| `bias_strength` | all | Default 0.45. Raise only if terms are still missed |
| `filler_mode` | all | `clean`, `natural` (default) or `verbatim` |
| `number_format` | all, `rumble-2` | `digits` (default) or `words` |
| `include_words`, `include_confidence` | all | Word timings and confidence in each frame's `result` |
| `eager_turn_probability` | turns | When early candidates arrive. `rumble-2` default 0.3 |
| `final_turn_probability` | turns | When a turn is committed. `rumble-2` default 0.5 |
| `interim_results` | realtime | Interim transcripts. Default on |
| `diarize`, `max_speakers` | realtime, prerecorded | Speaker labels, up to 8 speakers |
| `extra` | all | Additional query parameters. Keys handled by the integration, including model and audio format, are reserved |

Turn thresholds are on a per-model scale. Switching model keeps your thresholds but logs a warning if they were set for the previous one.

Languages accept Pipecat `Language` values or raw codes. Regional variants map to the base code (`EN_GB` to `en`, `PT_BR` to `pt`), `ZH_HK` maps to Cantonese (`yue`), and codes without a Pipecat value, such as Frisian (`fy`), pass through.

## Reson8TurnsSTTService

| Reson8 event | Pipecat |
|---|---|
| `turn_start` | `ProposedUserStartedSpeakingFrame`, which interrupts the bot when `should_interrupt=True`. Coughs and noise don't trigger it |
| `turn_end_candidate` | `InterimTranscriptionFrame`. With `enable_eager_end_of_turn`, also an `EagerTranscriptionFrame` so the LLM starts early. A later candidate with new text cancels that reply and starts another; unchanged text keeps it |
| `turn_end` | Finalized `TranscriptionFrame` with the detected language, and `ProposedUserStoppedSpeakingFrame` |

| Option | Default | Description |
|---|---|---|
| `enable_eager_end_of_turn` | `False` | Reply on early candidates. Lower latency, more LLM calls |
| `should_interrupt` | `True` | Whether the user starting to talk interrupts the bot |
| `vad_force_turn_endpoint` | `False` | The pipeline's VAD ends turns. Each VAD stop closes the Reson8 turn at once |
| `sample_rate` | pipeline rate | Use 8000 for telephony |
| `watchdog_min_timeout` | `0.5` | Seconds without audio mid-turn before silence is sent, so a muted mic can't hold a turn open |

Events: `on_turn_start`, `on_turn_end_candidate(transcript)`, `on_turn_end(transcript)`. `force_end_turn()` closes the turn on demand, for push-to-talk.

The turns endpoint has no diarization; use the realtime service for speaker labels.

## Reson8RealtimeSTTService

Streams continuously, with interim and final transcripts. With `diarize`, each final `TranscriptionFrame` carries the `speaker` who dominated it. On each `VADUserStoppedSpeakingFrame` it flushes, and the transcript that completes the flush is marked finalized so the user aggregator doesn't wait. Set `flush_on_vad_stop=False` for captioning without a VAD. `flush()` is available directly. Events: `on_transcript(frame)`, `on_flush_complete`.

## Reson8PrerecordedSTTService

Needs a VAD in the pipeline. Each utterance goes to Reson8 as a WAV file and comes back finalized; a diarized utterance becomes one frame per speaker. No connection stays open, so silence isn't billed. It's the only way to use `rumble-2-flash` live.

## Reson8Client

```python
from pipecat_reson8 import Reson8Client

async with Reson8Client() as reson8:
    # Recordings: a path (streamed from disk, up to 1 GB) or bytes
    t = await reson8.transcribe("call.wav", diarize=True, max_speakers=2, include_timestamps=True)
    for s in t.segments:
        print(s.speaker_id, s.start_ms, s.text)

    # Raw telephony audio
    t = await reson8.transcribe(
        mulaw_bytes, encoding="mulaw", sample_rate=8000, model="rumble-2-flash"
    )

    # Custom vocabulary: create or update to match a list
    model = await reson8.sync_custom_model("Product catalog", product_names)

    # Short-lived token for a browser or app (10 minutes)
    token = await reson8.create_access_token()
```

Pass a list of strings to `sync_custom_model`, even for one phrase. Sync replaces the whole vocabulary. At the 50,000-phrase limit, it removes just enough obsolete phrases to make room before adding replacements. These requests are separate, so avoid concurrent writers. If an addition fails, the client tries to restore the removed phrases.

Also: `create_custom_model`, `list_custom_models`, `get_custom_model`, `delete_custom_model`, `list_phrases`, `add_phrases`, `delete_phrases`. Errors raise `Reson8Error` with `status_code`, Reson8's `code` (such as `audio_too_long`) and `retry_after`.

## Credentials and deployment

| Option | Use |
|---|---|
| `api_key` or `RESON8_API_KEY` | Server-side |
| `token_provider=async_fn` | Where the API key must not be present. Called on every connection, so reconnects get a fresh token |
| `access_token` | A fixed token. It expires after 10 minutes, so prefer `token_provider` |
| `base_url` or `RESON8_BASE_URL` | Regional endpoints (enterprise) or self-hosted. Default is `api.reson8.dev`, processed in the EU |
| `self_hosted=True` | Ignores `RESON8_API_KEY`. Explicit credentials still work for authenticated gateways. Phrases and custom models are unsupported. |

Use HTTPS or WSS when sending credentials. Plain HTTP and WS with credentials work only on localhost and loopback IPs. Unauthenticated self-hosted endpoints can use HTTP on a trusted network.

The [local token server](examples/06_browser_token_server.py) exchanges a separate `RESON8_DEMO_TOKEN` for a short-lived access token at `POST /reson8-token`. Keep both secrets out of client code. Before deploying, replace the demo credential with your application's session authentication and enforce per-user limits across workers.

The integration omits transcript text from turn and malformed-message logs. To record transcripts explicitly, register an `on_turn_end` or `on_transcript` handler. Review Pipecat tracing and application logs separately. The captions and microphone examples intentionally display text.

## Behavior

- **Audio.** Sent as raw 16-bit mono PCM at the service's sample rate, batched to at least 20 ms per message and under Reson8's 64 KiB cap.
- **Errors.** Refused connections report Reson8's reason and HTTP status. Pipecat classifies 401 as authentication and 402 as quota, and stops the service instead of retrying.
- **Reconnects.** Server closes (`internal_error`, `internal_timeout`, `try_again_later`, `message_backlog`) and network drops reconnect with backoff. A turn cut short by a drop is closed with its partial transcript, unfinalized.
- **Shutdown.** On `EndFrame`, streaming services flush remaining audio and wait up to two seconds for confirmation. If the wait times out, any held realtime transcripts or the last turn candidate are delivered unfinalized.
- **Metrics.** Audio seconds sent are reported as STT usage on each final transcript; processing and TTFB metrics are reported too.

## Development

```bash
uv sync
uv run pytest
```

The tests run each service in a real Pipecat pipeline against a local fake Reson8 that speaks the documented websocket and REST protocols. They need no API key.

The end-to-end tests run a Pipecat voice bot against the live Reson8 API and need `RESON8_API_KEY`: `uv run pytest -m e2e -rP`.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full set of checks and the release process. To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

BSD 2-Clause, matching Pipecat.
