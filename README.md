# hermes-verba
CPU-first speech recognition chains for Hermes Agent

**Status:** routing, model catalog, three local CPU backends (`faster-whisper`, `parakeet`,
`cohere-transcribe`), a backend for your own CrispASR server and four cloud
backends (`groq`, `mistral`, `openrouter`, `fish-audio`). Automated tests use simulated providers and malformed
audio fixtures. Separate integration checks exercised CrispASR with Cohere Transcribe 2 Nano Q8
on German and English speech, including automatic language selection. Mistral and Fish Audio
still need live verification. Save your current `stt.provider` before switching.
Requirements: [SPEC.md](SPEC.md).

## Quickstart

Needs [Hermes Agent](https://github.com/NousResearch/hermes-agent) and `ffmpeg` for voice messages. The example
uses Cohere Transcribe on the CPU (Windows x86-64, Linux x86-64/arm64 with glibc, macOS). `$HERMES_HOME` is the
home of the profile; each profile has its own copy and settings.

Compatibility checks used Hermes Agent revision `941d3d1c88`. This plugin uses internal
Hermes APIs. Test new Hermes versions in a separate profile before upgrading.
Set `HERMES_HOME` to the existing profile directory first. Run the following in a
POSIX shell script. Review the model license before running the acceptance step.

```sh
# Run from a clean source checkout. Use the existing profile directory.
set -eu
: "${HERMES_HOME:?Set HERMES_HOME to the absolute path of your Hermes profile}"
case "$HERMES_HOME" in /*) ;; *) echo "Use an absolute profile path" >&2; exit 1 ;; esac
test -f "$HERMES_HOME/config.yaml"
export HERMES_HOME
dest="$HERMES_HOME/plugins/verba"
mkdir -p "$HERMES_HOME/plugins"
mkdir "$dest"  # refuse to overwrite an existing plugin
cp ./*.py catalog.json plugin.yaml LICENSE NOTICE.md "$dest/"
cp -R dashboard desktop "$dest/"
hermes plugins enable verba
hermes verba download cohere-transcribe/2.0-nano-q8                    # shows the license
```

After reviewing the license, run these commands only if you accept it. Use the same exported `HERMES_HOME`.

```sh
hermes verba download cohere-transcribe/2.0-nano-q8 --accept-license
hermes verba activate cohere-transcribe/2.0-nano-q8                    # offline test, then switch
```

Then in the profile's `config.yaml` (merge with what is there), and restart a running gateway:

```yaml
stt:
  provider: verba
  verba:
    language: en           # or de
plugins:
  entries:
    verba:
      settings:
        local_only: true
        chain:
          - {stage: cohere-transcribe, enabled: true, timeout: 40}
```

To go back, restore the previous `stt.provider`.

## Files

The repository root is the plugin directory:

```
$HERMES_HOME/plugins/verba/
  plugin.yaml  __init__.py  provider.py  routing.py  stages.py  engines.py  silence.py  decode.py
  models.py  worker.py  cli.py  catalog.json  cloud.py  catalogs.py  cloud_stt.py
  selfhosted.py  crispasr.py
  dashboard_spec.py  dashboard/  desktop/
```

`enable` installs the engines (`faster-whisper`, `sherpa-onnx`, `transcribe-cpp`, `numpy`) into the environment
Hermes manages; a `pip install` of your own is not seen there. After updating an installed copy, `disable` and
`enable` it again, then restart a running gateway.

## Settings page

A German page **Verba** for Hermes Desktop and the Webapp (opt-in: **Capabilities → Plugins**), and the same page as
a tab of the legacy `hermes dashboard`: stage order, local-only and cloud opt-in, parameters, write-only keys, the
CPU model catalog and synthetic tests. It was checked in the real Webapp and Desktop; the automated tests use a
stand-in SDK. See [docs/dashboard.md](docs/dashboard.md) for setup, compatibility limits and test steps.

## Configuration

In the profile's `config.yaml`. `groq` shows a cloud stage that is switched off.

```yaml
stt:
  provider: verba          # after a model is active
  verba:
    language: auto         # or de / en; unset means stt.language, which Hermes sets to en
plugins:
  entries:
    verba:
      settings:
        local_only: true
        chain_timeout: 60
        chain:
          - {stage: cohere-transcribe, enabled: true, timeout: 40}
          - {stage: parakeet, enabled: true, timeout: 40}
          - {stage: faster-whisper, enabled: true, beam_size: 5, cpu_threads: 4}
          - {stage: crispasr, enabled: false, cloud_opt_in: false, base_url: "https://crispasr.example.org"}
          - {stage: groq, enabled: false, cloud_opt_in: false}
```

The generic `model` argument is ignored because model IDs differ per vendor. Language hints are
reduced to `de`, `en` or automatic; other languages are refused. Hermes' own default is `stt.language: en`,
with which Whisper returns German speech translated into English: set `stt.verba.language: auto`.

Local stage options:

| Option | Stage | Meaning |
|---|---|---|
| `model` | faster-whisper | another tested variant instead of the active one, or `auto` |
| `beam_size` (1–10, default 5), `vad_filter`, `hotwords`, `prompt` | faster-whisper | passed to the engine |
| `cpu_threads` (default: up to 4) | all local | inference threads |

`model: auto` picks the tested variant with the largest *measured* peak memory that fits 80 % of the free
memory (needs `psutil`). Without a measurement it fails the stage.

Automatic language detection stays within German and English for faster-whisper (another detection is
repeated with the likelier of the two). Parakeet detects the language itself and takes no language hint,
prompt or vocabulary; it reads 16-bit PCM WAV, Ogg/Opus, MP3 and FLAC (compressed formats need ffmpeg),
in windows of at most 30 s.

Cohere Transcribe reads the same formats in the same windows and resamples them to 16 kHz itself. It takes
`de` or `en` as a hint but no prompt or vocabulary. With automatic language it detects one of the model's
14 languages and does not report which, so **automatic mode cannot be limited to German and English**; set
`stt.verba.language` if you only speak one of them (the model authors also advise this for clips under 4 s).

## Models

The engines come with `plugins enable`: `faster-whisper` for the Whisper family, `sherpa-onnx`,
`sherpa-onnx-core` and `numpy` for Parakeet, `transcribe-cpp` 0.6.0 (which brings
`transcribe-cpp-native`) and `numpy` for Cohere Transcribe. `transcribe-cpp` is installed only on Windows
x86-64, Linux x86-64/arm64 (glibc 2.27 or newer; on musl such as Alpine it would have to be compiled,
untested) and macOS; elsewhere (e.g. Windows on ARM) the stage reports a missing package. `list` names what is missing.

```sh
hermes -p "${PROFILE:?Set PROFILE to the profile name}" verba list
hermes -p "${PROFILE:?Set PROFILE to the profile name}" verba download faster-whisper/small                    # shows the license
hermes -p "${PROFILE:?Set PROFILE to the profile name}" verba download faster-whisper/small --accept-license
hermes -p "${PROFILE:?Set PROFILE to the profile name}" verba activate faster-whisper/small                    # offline test, then switch
hermes -p "${PROFILE:?Set PROFILE to the profile name}" verba rollback faster-whisper                          # previous model, tested again
hermes -p "${PROFILE:?Set PROFILE to the profile name}" verba verify faster-whisper/small
hermes -p "${PROFILE:?Set PROFILE to the profile name}" verba bench faster-whisper/small --language de --input a.wav --reference "..."
```

| Model | Download | License |
|---|---|---|
| `faster-whisper/tiny`, `base`, `small` (run as int8) | 75, 141, 464 MiB | MIT |
| `parakeet/tdt-0.6b-v3-int8` | 640 MiB | CC-BY-4.0 (NVIDIA, attribution required) |
| `cohere-transcribe/2.0-nano-q8` | 503 MiB | Apache-2.0 (Cohere; GGUF by handy-computer) |

- Models live in `$HERMES_HOME/verba-models`, per profile. Nothing is downloaded on its own and no model
  is deleted.
- Every file is pinned to a source revision, size and checksum (`catalog.json`). Ctrl+C cancels; a repeated
  download keeps the files already verified (a partial file starts over). Network errors are retried.
- `activate` loads and runs the model in a separate process with network access refused. Only on success
  does the model become active; on failure, crash, timeout or cancellation the previous one stays. The test
  input is a synthetic tone: it proves the model loads and decodes, **not** that it transcribes well.
- The RAM and time shown by `list` are what that test measured on this machine. `bench` prints load time,
  inference time, peak memory and, with `--reference`, the word error rate; it changes nothing.
- A damaged model fails its stage and the chain moves on; download it again to repair it.
- Under `plugins.isolation: host` Hermes does not register plugin commands, so `hermes verba` is missing.

## Own server (CrispASR)

Stage `crispasr` transcribes on your own [CrispASR](https://github.com/CrispStrobe/CrispASR) server that
runs Cohere Transcribe 2 Nano Q8: OpenAI multipart `POST /v1/audio/transcriptions` and `GET /v1/models`.
Checked against the server source of v0.8.61 and fixtures. To use it with local fallback:

```yaml
          - {stage: crispasr, enabled: true, cloud_opt_in: true, base_url: "http://10.0.0.5:8080", timeout: 30}
          - {stage: cohere-transcribe, enabled: true}
```

`CRISPASR_API_KEY` goes into the profile's `.env`; start the server with the same value in
`CRISPASR_API_KEYS`. It is a remote stage like a cloud stage: it runs only with `local_only: false`, `enabled: true` **and**
`cloud_opt_in: true` (the page calls this the network opt-in). Saving a new address for an enabled stage
asks for consent again.

- **Address** `base_url`: `https://host[:port][/prefix]`, or `http://` if **every** address of the host is
  loopback or private (`10/8`, `172.16/12`, `192.168/16`, `100.64/10`, `fc00::/7`); otherwise the stage fails
  as `insecure_url` without sending anything. No user name, password, query or fragment; a trailing `/v1` is
  dropped. Plain HTTP shows key and content to anyone on that network.
- **Key:** a bearer token from the profile's secret storage, required. `key_env` names another secret
  starting with `CRISPASR_`; other names are refused, so another service's key is never sent there.
- Environment proxies are **ignored** (a server reachable only through a proxy does not work), redirects are
  not followed, there are no retries and errors are status words only. HTTPS certificates are verified; a
  private CA has to be trusted by the system (or `SSL_CERT_FILE`).

- The language is always sent: `de`, `en` or `auto`. `auto` is the model's own detection among its 14
  languages; a server running a model **without** its own detection would guess differently.
- CrispASR runs the model it was started with; `model` is sent for compatibility (default
  `cohere-transcribe-2-nano-q8`) and does not switch anything. The model list shows the loaded file's name.
- No prompt or vocabulary: the model takes none.
- The server only gets WAV: Ogg is decoded locally first. The rules under [Silence](#silence) and the 25 MB
  limit apply as for cloud stages.

## Cloud stages

Keys are read per call from the profile's secret storage (`agent.secret_scope.get_secret`, normally
that profile's `.env`), never from `config.yaml`. Keys added only through `hermes auth add` are not seen.

A cloud stage runs only with `local_only: false`, `enabled: true` **and** `cloud_opt_in: true`. Otherwise
it is neither probed nor is its key read. Vendor endpoints are fixed in code, redirects are not followed, there
are no retries (the next stage is the retry) and replies are capped at 32 MiB. A failed stage reports one
word: `auth`, `quota`, `rate_limited`, `rejected`, `server_error`, `network`, `timeout`, `bad_response`,
`unsupported_model` or `invalid_config`, never a response body, URL or key. `unavailable` means a
prerequisite is missing. Accepted model IDs are the curated ones below and those of the cached catalog.

| Stage | Secret | Endpoint | Models (first is the default) |
|---|---|---|---|
| `groq` | `GROQ_API_KEY` | `api.groq.com/openai/v1/audio/transcriptions` | `whisper-large-v3-turbo`, `whisper-large-v3` |
| `mistral` | `MISTRAL_API_KEY` | `api.mistral.ai/v1/audio/transcriptions` | `voxtral-mini-transcribe-3-1`, `voxtral-small-transcribe-3-1`, `voxtral-mini-transcribe-3-0`, `voxtral-small-transcribe-3-0` |
| `openrouter` | `OPENROUTER_API_KEY` | `openrouter.ai/api/v1/audio/transcriptions` | `mistralai/voxtral-mini-transcribe-3-1`, `mistralai/voxtral-small-transcribe-3-1`, `openai/whisper-large-v3-turbo`, `openai/whisper-large-v3`, `openai/gpt-4o-mini-transcribe`, `openai/gpt-4o-transcribe` |
| `fish-audio` | `FISH_API_KEY` | `api.fish.audio/v1/asr` | `transcribe-2-pro`, `transcribe-1-pro` |

Endpoints and model IDs checked against vendor documentation on 2026-12-29. Mistral lists the Voxtral 3
models as Public Preview. Fish's `transcribe-1` retires on 2026-12-31 and is not offered.

Options per chain entry: `model`, `vocabulary` (list of terms) and, for `groq` and OpenRouter's Whisper
models, `prompt`.

| Stage | Vocabulary is sent as |
|---|---|
| `groq` | prompt, if no prompt is given (at most 224 tokens) |
| `mistral` | `context_bias`; no free prompt |
| `openrouter` | `keyterms` for Voxtral and GPT-4o; otherwise a prompt, which only some providers honour |
| `fish-audio` | `keyterms` with `transcribe-2-pro`; ignored by `transcribe-1-pro`; no free prompt |

Only WAV and Ogg up to 25 MB are uploaded, because only those pass the silence check. With automatic
language the vendor may detect a language other than German or English.

## Model and voice catalogs

Every cloud stage has a short curated list that works offline. Where the vendor can be asked, the settings
page adds what it reports, so a new compatible model is selectable without a plugin update.

- **Only after opt-in.** A vendor is asked only for a stage saved with `cloud_opt_in: true` while
  `local_only` is `false`: by **Katalog aktualisieren**, or when its settings are opened and the list is missing
  or older than 24 hours. Speaking, transcribing and listing never fetch.
- **Cache per profile and key** in `$HERMES_HOME/verba-catalog/<stage>.json`, without the key itself. After a
  key (or Edge proxy) change the old file is ignored: refresh again, or a model known only from it is refused
  as `unsupported_model`. An expired list stays valid for running; a failed refresh keeps it.
- **Bounds:** fixed HTTPS endpoints, no redirects, GET only, 25 s per refresh, 8 MiB per reply, at most
  20 pages and 2000 entries.
- Models that speak neither German nor English are hidden, and a run in a language a model does not list fails
  as `unsupported_language`. No language information means "not ruled out".
- Deprecated entries are marked (**veraltet**) and stay selectable. Curated IDs the vendor no longer lists are
  marked **nicht im Anbieterkatalog**.

| Stage | Models | Deprecation |
|---|---|---|
| `groq` | `GET api.groq.com/openai/v1/models`; the list has no capability field, so IDs containing `whisper` | `active: false` |
| `mistral` | `GET api.mistral.ai/v1/models` with `audio_transcription`, realtime models left out | `deprecation` from the model list |
| `openrouter` | public `openrouter.ai/api/v1/models` and `/api/v1/audio/transcriptions/models`, no key sent; `:batch` left out | `expiration_date` |
| `fish-audio` | **no endpoint**: curated only, because Fish bills an unknown ID as its old default | none |
| `faster-whisper`, `parakeet`, `cohere-transcribe` | offline `catalog.json` | none |

## Routing

- Only entries with `enabled: true` run, in list order. An update never adds or enables one.
- `local_only` is `true` unless set to `false`. It blocks remote stages before they are probed.
- A remote stage additionally needs `cloud_opt_in: true`.
- `timeout` (default 30 s) bounds one stage, `chain_timeout` (default 60 s) the whole chain; both max 600 s.
- Success, cancellation (`/stop`) and silence end the chain.
- Errors name stage and status only, never content, exception text or keys.

Python cannot kill a thread. A timed-out or cancelled stage gets its cancel event set, its result is
discarded and it is skipped (`busy`) until it returns. Real stages must honour `timeout` and `cancel`;
a request already sent to a cloud vendor cannot be recalled.

`/stop` is read from `tools.context.is_interrupted`, a Hermes internal (`hermes plugins validate` warns).
Under `plugins.isolation: host` (not the default) it is untested and `/stop` may not reach the chain.

## Silence

Silent audio reaches no stage, and an empty transcript never falls back to another one. The pre-check is
an amplitude gate (`silence_threshold`, int16 RMS, default 100), not voice activity detection: steady
noise counts as signal. It reads 16-bit PCM WAV and Ogg/Opus (voice messages). Ogg is decoded offline by
a local ffmpeg (`FFMPEG_PATH`, else the one Hermes finds, else `PATH`), Opus only, through a pipe. The
decode runs before routing, outside `chain_timeout`, and is limited to 20 s, 30 minutes of audio and
32 MiB. If it cannot tell (other format, damaged or truncated file, timeout, over a limit, no ffmpeg),
local stages run but **remote stages are skipped** (`silence_unverified`).

## Tests

Offline, no model weights (one opt-in test below). Standard library only; tests needing ffmpeg (with libopus), `numpy`,
`faster-whisper`, `sherpa-onnx` or `transcribe-cpp` are skipped without them:

```sh
python -m unittest discover -s tests
```

With `VERBA_COHERE_GGUF` set to a local copy of the pinned GGUF (and `transcribe-cpp`, `numpy` installed), one
more test installs it through the catalog's checksum, activates it offline and transcribes a generated tone.

Without Hermes the base class is stubbed and the `/stop` test is skipped. To test against an installed
Hermes, use its venv Python with `PYTHONPATH` set to the `hermes-agent` directory.

## License and authors

The code of this project is released under the [MIT License](LICENSE), Copyright (c) 2026 Pressimize.
Third-party software, models and voices are not covered and keep their own terms: see [NOTICE.md](NOTICE.md).

Authors: Pressimize, with Claude (Anthropic) as co-author.
