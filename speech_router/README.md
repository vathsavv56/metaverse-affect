# Speech Router (`speech_router/`)

A small, self-contained FastAPI service that routes speech-to-text between two models
served by the **local Hex app** (Hex 3.9.x, local API v2):

| Route     | Model                              | Hex model id                                        | Chosen when                                                        |
| --------- | ---------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------ |
| `indic`   | SraVaani 1.0 Q8_0 (imported GGUF)  | `custom-4d5a80ac254fcd52`                           | `mode=indic`, or `mode=auto` with an Indic language hint           |
| `foreign` | Cohere Transcribe (built into Hex) | `cohere_transcribe` (fallback `cohere_transcribe_2_nano`) | `mode=foreign`, or `mode=auto` with anything else (incl. `en`) |

It serves **no frontend**; the main app calls these JSON endpoints. CORS is open for
local development.

## How it works

1. `POST /api/transcribe` receives a multipart audio upload plus optional form fields.
2. The service validates `mode` / `provider`, normalises the `language` hint
   (`hi-IN`, `hi_IN`, `Hindi` → `hi`) and applies the routing policy.
3. Audio is inspected in memory. A **16 kHz mono 16-bit PCM WAV** is forwarded
   byte-for-byte. Anything else is converted with `ffmpeg` through stdin/stdout pipes
   (`-ac 1 -ar 16000 -c:a pcm_s16le -f wav`). Failures return a clear 4xx/5xx error.
4. For the Hex provider, the service reads Hex's `local-api.json` discovery file,
   lists installed models via `GET /models` (Hex's list also contains *uninstalled*
   catalog entries, so only `installed` models are considered), and picks the first
   available candidate: primary, then fallbacks.
5. It calls `POST /transcriptions?model=<id>&language=<code>` with
   `Authorization: Bearer <token>`, `Content-Type: audio/wav` and the raw WAV body.
   If a model turns out to be unusable at call time (and another candidate remains),
   the next candidate is tried.
6. The transcript is wrapped in a uniform JSON envelope (see the API contract below).

### Routing table

| `mode`    | `language` hint                                        | `route`   | Primary model → fallback                                     |
| --------- | ------------------------------------------------------ | --------- | ------------------------------------------------------------ |
| `auto`    | Indic code (`hi`, `te`, `bn`, `ta`, …)                 | `indic`   | SraVaani `custom-4d5a80ac254fcd52`                           |
| `auto`    | `en`, any other non-Indic code, full names, or none    | `foreign` | `cohere_transcribe` → `cohere_transcribe_2_nano`             |
| `indic`   | anything                                               | `indic`   | SraVaani                                                     |
| `foreign` | anything                                               | `foreign` | Cohere                                                       |

Default Indic set (the 22 Scheduled languages of India): `as bn brx doi gu hi kn kok ks
mai ml mni mr ne or pa sa sat sd ta te ur`. Override with `HEX_INDIC_LANGUAGES`.
English is deliberately **not** in the set: `auto` + `en` goes to Cohere, while
`mode=indic` + `en` forces SraVaani. A missing hint in `auto` defaults to the foreign route.

An explicit `model` form field skips route model selection and uses that Hex model id
(the `route` field still reports the routing decision). `model` is ignored by the mock provider.

### Plugging into the main app

- `API_BASE` → `http://127.0.0.1:8790`
- `GET /api/models` → build the language/model selector (`indic_languages`, `controllers`)
- `POST /api/transcribe` (multipart) → `transcript`
- `GET /api/mode` / `POST /api/mode {"mode": "auto"|"indic"|"foreign"}` → optional global toggle

## Files

```
speech_router/
├── __init__.py          package version
├── app.py               FastAPI app factory + routes (create_app, app)
├── server.py            CLI entry point: python -m speech_router.server
├── config.py            Settings dataclass, env parsing, default discovery path
├── routing.py           language normalisation, route + model-candidate selection
├── audio.py             WAV inspection and ffmpeg conversion
├── hex_client.py        discovery reader, Hex HTTP client, /models parsing
├── mock.py              deterministic offline provider
├── schemas.py           pydantic response models
├── service.py           orchestration: mode, provider choice, Hex fallback, health
├── errors.py            SpeechRouterError → {"detail": {...}} mapping
├── requirements.txt     fastapi, uvicorn, requests, python-multipart, pytest, httpx
├── scripts/
│   ├── setup_hex_sravaani.sh    Linux/macOS: download GGUF + `hex model import`
│   └── setup_hex_sravaani.ps1   Windows PowerShell equivalent
└── tests/               offline pytest suite (mock provider + fakes, no network)
```

## Requirements

- Python 3.10+
- Hex 3.9.x installed and running, with Cohere Transcribe installed and SraVaani imported
  for Indic routing
- `ffmpeg` on `PATH` (or `AFFECTAR_SPEECH_FFMPEG`) — only needed when the upload is not
  already 16 kHz mono 16-bit PCM WAV; WAV uploads work without it
- Internet access only for `pip install` and the one-time GGUF download

## Setup — Windows (PowerShell)

```powershell
cd C:\Users\inavo\OneDrive\Desktop\4-2

# 1. Python dependencies (inside a venv kept in speech_router\.venv)
py -m venv speech_router\.venv
speech_router\.venv\Scripts\python.exe -m pip install -r speech_router\requirements.txt

# 2. Optional: ffmpeg for WebM/MP3/8 kHz/stereo uploads
winget install --id Gyan.FFmpeg -e

# 3. Import SraVaani into Hex (idempotent; prints the model id)
powershell -ExecutionPolicy Bypass -File speech_router\scripts\setup_hex_sravaani.ps1

# 4. Run the service (http://127.0.0.1:8790)
speech_router\.venv\Scripts\python.exe -m speech_router.server

# Offline / UI work without Hex:
$env:AFFECTAR_SPEECH_MOCK = "1"; speech_router\.venv\Scripts\python.exe -m speech_router.server
```

The PowerShell script looks for Hex at `%APPDATA%\hex\bin\hex.com`, then on `PATH`
(override with `-HexBin` or `HEX_BIN`). The service itself finds Hex automatically via
`%APPDATA%\hex\local-api.json`.

## Setup — Linux / macOS

```bash
cd /path/to/4-2
python3 -m venv speech_router/.venv
speech_router/.venv/bin/pip install -r speech_router/requirements.txt
# Debian/Ubuntu: sudo apt-get install -y ffmpeg    macOS: brew install ffmpeg
bash speech_router/scripts/setup_hex_sravaani.sh
speech_router/.venv/bin/python -m speech_router.server
```

### What the setup scripts do

1. Skip everything if `hex model list --json` already contains `custom-4d5a80ac254fcd52`.
2. Download
   `https://huggingface.co/V3SPER/sravaani-1.0-gguf/resolve/main/sravaani-1.0-Q8_0.gguf`
   to `~/.cache/affectar/sravaani-1.0-Q8_0.gguf` (`AFFECTAR_CACHE_DIR` overrides), unless
   a cached file with a valid `GGUF` magic header already exists. Downloads go to a
   `.part` file first and are only moved into place once complete.
3. Run `hex model import <gguf> --name SraVaani-Q8`, read the printed model id and print
   `SraVaani model ready. Model id: <id>`. The job is idempotent: re-running succeeds and
   reprints the id. `SRAVAANI_MODEL_NAME` and `SRAVAANI_MODEL_URL` override the name/URL;
   the PowerShell script also accepts `-Force` to re-download.

The import does **not** switch Hex's selected dictation model.

## Configuration (environment variables)

| Variable                               | Default                                        | Purpose                                                                 |
| -------------------------------------- | ---------------------------------------------- | ----------------------------------------------------------------------- |
| `HOST`                                 | `127.0.0.1`                                    | Bind address for `python -m speech_router.server`                       |
| `PORT`                                 | `8790`                                         | Bind port                                                               |
| `LOG_LEVEL`                            | `info`                                         | uvicorn log level                                                       |
| `AFFECTAR_SPEECH_MOCK`                 | `0`                                            | `1`/`true`/`yes`/`on` → offline mock provider is the default            |
| `AFFECTAR_SPEECH_DEFAULT_MODE`         | `auto`                                         | Initial mode: `auto`, `indic` or `foreign`                              |
| `HEX_API_DISCOVERY`                    | OS path (below)                                | Override the path of Hex's `local-api.json`                             |
| `HEX_BASE_URL`                         | unset                                          | Override Hex base URL (e.g. forwarded Codespace port); must be http(s)  |
| `HEX_TOKEN`                            | unset                                          | Override Hex bearer token                                               |
| `HEX_INDIC_MODEL`                      | `custom-4d5a80ac254fcd52`                      | Primary SraVaani model id                                               |
| `HEX_INDIC_FALLBACK_MODELS`            | empty                                          | Comma-separated fallback model ids for the Indic route                  |
| `HEX_FOREIGN_MODEL`                    | `cohere_transcribe`                            | Primary foreign model id                                                |
| `HEX_FOREIGN_FALLBACK_MODELS`          | `cohere_transcribe_2_nano`                     | Comma-separated fallbacks; set to empty string to disable               |
| `HEX_INDIC_LANGUAGES`                  | 22 Indic codes                                 | Comma-separated codes treated as Indic in `auto` mode                   |
| `HEX_TIMEOUT_SECONDS`                  | `120`                                          | Read timeout for `POST /transcriptions`                                 |
| `HEX_CONNECT_TIMEOUT_SECONDS`          | `3`                                            | Connect timeout for Hex calls                                           |
| `HEX_PROBE_TIMEOUT_SECONDS`            | `2.5`                                          | Timeout for `/health` and `/models` probes                              |
| `AFFECTAR_SPEECH_FFMPEG`               | `ffmpeg`                                       | ffmpeg executable name or path                                          |
| `AFFECTAR_SPEECH_FFMPEG_TIMEOUT_SECONDS` | `60`                                         | ffmpeg conversion timeout                                               |
| `AFFECTAR_SPEECH_MAX_UPLOAD_MB`        | `50`                                           | Upload size limit (HTTP 413 above it)                                   |

Discovery file locations (read on **every** request, so a Hex restart on a new port or
token is picked up automatically):

- Windows: `%APPDATA%\hex\local-api.json`
- Linux: `$XDG_DATA_HOME/hex/local-api.json` or `~/.local/share/hex/local-api.json`
- macOS: `~/Library/Application Support/hex/local-api.json`

Both `HEX_BASE_URL` and `HEX_TOKEN` together bypass discovery (useful for a forwarded
Codespace port). Each one alone overrides only that half of the discovered connection.

## API contract

Base URL `http://127.0.0.1:8790`. All responses are JSON.

### `GET /api/health`

Always HTTP 200. `status` is `"ok"` when the mock is enabled or Hex is reachable,
otherwise `"degraded"`. The Hex token is never included.

```json
{
  "status": "ok",
  "service": "speech-router",
  "version": "1.0.0",
  "mode": "auto",
  "mock_enabled": false,
  "default_provider": "hex",
  "ffmpeg_available": true,
  "hex": {
    "reachable": true,
    "base_url": "http://127.0.0.1:58808",
    "api_version": "2",
    "hex_version": "3.9.1",
    "models": ["parakeet_unified_en", "cohere_transcribe"],
    "models_error": null,
    "error": null,
    "hint": null
  }
}
```

- `hex.models` lists **installed** Hex model ids (`null` if Hex is unreachable or
  `/models` could not be read; `models_error` then explains why).
- When discovery fails, `hex.error` carries the message and `hex.hint` the setup hint.
- `api_version` comes from `/health` (`apiVersion`) with the discovery file as fallback.

### `GET /api/models`

```json
{
  "mode": "auto",
  "mock_enabled": false,
  "default_provider": "hex",
  "indic_languages": ["as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur"],
  "controllers": {
    "indic": {
      "model": "SraVaani-Q8",
      "model_id": "custom-4d5a80ac254fcd52",
      "configured_model_ids": ["custom-4d5a80ac254fcd52"],
      "available": true
    },
    "foreign": {
      "model": "Cohere Transcribe",
      "model_id": "cohere_transcribe",
      "configured_model_ids": ["cohere_transcribe", "cohere_transcribe_2_nano"],
      "available": true
    }
  },
  "hex": {
    "reachable": true,
    "models": ["parakeet_unified_en", "cohere_transcribe", "custom-4d5a80ac254fcd52"],
    "error": null
  }
}
```

`controllers.<route>.model_id` is the candidate that would be used right now (the
fallback when the primary is not installed). `available` is `true`/`false` when Hex's
installed list is known, `null` when it is not.

### `GET /api/mode` and `POST /api/mode`

```bash
curl http://127.0.0.1:8790/api/mode
# {"mode":"auto"}

curl -X POST http://127.0.0.1:8790/api/mode -H "Content-Type: application/json" -d '{"mode":"indic"}'
# {"mode":"indic"}
```

The mode is stored in memory only (resets on restart). A per-request `mode` form field
overrides it for that request without changing the stored value.

### `POST /api/transcribe`

`multipart/form-data` fields:

| Field      | Required | Description                                                                 |
| ---------- | -------- | --------------------------------------------------------------------------- |
| `file`     | yes      | Audio file. 16 kHz mono 16-bit PCM WAV is used as-is; other audio needs ffmpeg. |
| `mode`     | no       | `auto`, `indic` or `foreign` for this request (default: stored mode)        |
| `language` | no       | Language hint: ISO code or name, e.g. `hi`, `te`, `hi-IN`, `Hindi`, `en`. Drives `auto`. |
| `model`    | no       | Explicit Hex model id; skips route model selection. Must match `[A-Za-z0-9][A-Za-z0-9._:-]{0,127}`. |
| `provider` | no       | `auto` (default), `hex` or `mock`. `hex`/`mock` force that provider regardless of `AFFECTAR_SPEECH_MOCK`. |

Success response (`200`):

| Field         | Type             | Meaning                                                                 |
| ------------- | ---------------- | ----------------------------------------------------------------------- |
| `transcript`  | string           | Transcribed text (may be empty for silence)                             |
| `provider`    | `"hex"` / `"mock"` | Provider that produced the transcript                                 |
| `model`       | string           | Friendly label: `SraVaani-Q8`, `Cohere Transcribe`, `Cohere Transcribe 2 Nano`, `Mock SraVaani`, `Mock Cohere` |
| `model_id`    | string           | Model id actually used (e.g. `custom-4d5a80ac254fcd52`, `cohere_transcribe_2_nano`, `mock-indic`) |
| `mode`        | `auto`/`indic`/`foreign` | Mode applied to this request                                   |
| `language`    | string or `null` | Normalised language hint sent upstream (`hi-IN` → `hi`)                 |
| `route`       | `"indic"` / `"foreign"` | Routing decision (independent of `model` override)               |
| `latency_ms`  | number           | Server-side processing time in milliseconds                             |
| `duration_ms` | integer          | Clip duration in milliseconds (from Hex, or from the WAV when Hex omits it) |

Example:

```bash
curl -X POST http://127.0.0.1:8790/api/transcribe \
  -F "file=@sample.wav;type=audio/wav" \
  -F "mode=auto" \
  -F "language=hi"
```

```json
{
  "transcript": "नमस्ते, यह एक उदाहरण है।",
  "provider": "hex",
  "model": "SraVaani-Q8",
  "model_id": "custom-4d5a80ac254fcd52",
  "mode": "auto",
  "language": "hi",
  "route": "indic",
  "latency_ms": 812.4,
  "duration_ms": 2310
}
```

PowerShell upload (using real `curl.exe`, not the `curl` alias):

```powershell
curl.exe -X POST http://127.0.0.1:8790/api/transcribe -F "file=@sample.wav;type=audio/wav" -F "language=en"
```

Python client:

```python
import requests

with open("sample.wav", "rb") as fh:
    r = requests.post(
        "http://127.0.0.1:8790/api/transcribe",
        files={"file": ("sample.wav", fh, "audio/wav")},
        data={"mode": "auto", "language": "en"},
        timeout=180,
    )
r.raise_for_status()
print(r.json()["transcript"])
```

#### Error responses

Errors raised by the service use one shape (FastAPI's own request-validation errors,
e.g. a missing `file`, stay in FastAPI's standard `422` format):

```json
{
  "detail": {
    "code": "model_unavailable",
    "message": "No configured model for the Indic (SraVaani) route is installed in Hex (looked for: custom-4d5a80ac254fcd52).",
    "hint": "Run speech_router/scripts/setup_hex_sravaani.sh (Linux/macOS) or ...",
    "route": "indic",
    "configured_models": ["custom-4d5a80ac254fcd52"],
    "available_models": ["parakeet_unified_en", "cohere_transcribe"]
  }
}
```

| HTTP | `code`                                                                  | When                                                                 |
| ---- | ----------------------------------------------------------------------- | -------------------------------------------------------------------- |
| 400  | `invalid_mode`, `invalid_provider`, `invalid_language`, `invalid_model` | Bad form field                                                       |
| 400  | `empty_audio`, `audio_conversion_failed`                                | Empty upload, or ffmpeg could not decode/convert the audio           |
| 413  | `file_too_large`                                                        | Upload exceeds `AFFECTAR_SPEECH_MAX_UPLOAD_MB`                       |
| 502  | `hex_error`                                                             | Hex answered with an error (`upstream_status`, `upstream_code` added) |
| 502  | `hex_bad_response`                                                      | Hex returned non-JSON or a payload without a transcript              |
| 503  | `hex_unavailable`                                                       | Discovery missing/invalid or Hex not reachable (has `hint`)          |
| 503  | `model_unavailable`                                                     | No configured/requested model is installed in Hex (has `hint`, lists) |
| 503  | `ffmpeg_unavailable`                                                    | Non-WAV input needs conversion but ffmpeg is missing                 |
| 504  | `hex_timeout`, `audio_conversion_timeout`                               | Hex or ffmpeg exceeded its timeout                                   |

## Mock provider (`AFFECTAR_SPEECH_MOCK=1` or `provider=mock`)

Provider precedence: explicit `provider=hex`/`mock` always wins; otherwise `mock` if
`AFFECTAR_SPEECH_MOCK` is truthy, else `hex`. Mock needs no Hex, no ffmpeg (for WAV
input) and makes no network calls. It routes exactly like the real provider and returns:

| Route     | `language` | `transcript`                                                       | `model` / `model_id`            |
| --------- | ---------- | ------------------------------------------------------------------ | ------------------------------- |
| `indic`   | `te`       | `నమస్తే, ఇది స్పీచ్ రౌటర్ పరీక్ష.`                                  | `Mock SraVaani` / `mock-indic`  |
| `indic`   | `hi`, other or none | `नमस्ते, यह स्पीच राउटर का परीक्षण है।`                     | `Mock SraVaani` / `mock-indic`  |
| `foreign` | any / none | `Hello, this is a mock transcription from the speech router.`      | `Mock Cohere` / `mock-foreign`  |

`duration_ms` is derived from the WAV's own header, so tests can see that audio really
flowed through. A `model` override is ignored by the mock. With `mode=indic` and no
language hint the mock returns the Hindi sample.

## Tests

```bash
speech_router/.venv/bin/python -m pytest speech_router/tests -q     # Linux/macOS
speech_router\.venv\Scripts\python.exe -m pytest speech_router\tests -q   # Windows
```

The suite is fully offline: it uses mock mode, a generated 16 kHz mono sine/silence WAV,
fake `requests` sessions and a fake Hex backend. It covers the routing matrix (auto
Indic → SraVaani, auto `en` → Cohere, explicit `indic` + `en` → SraVaani, explicit
`foreign` + `hi` → Cohere), the response shape, mode toggle, validation errors,
discovery parsing per OS, installed-model filtering, primary→fallback selection
(including the `cohere_transcribe` → `cohere_transcribe_2_nano` case), 503/502/504
error mapping, and audio conversion through a fake ffmpeg runner. Real-ffmpeg tests
skip automatically when `ffmpeg` is not on `PATH`. No test opens a socket.

## Honest note on Hex + SraVaani

- **What was verified live while building this folder:** Hex 3.9.1's discovery file,
  `GET /health` (`{"version":"3.9.1","apiVersion":"2"}`), `GET /models` (a catalog where
  uninstalled entries have `installed: false`), and `POST /transcriptions` with
  `model=cohere_transcribe&language=en` on a 16 kHz mono PCM WAV (200,
  `{"transcript": "", "durationMs": 500}`). A request naming a missing custom model id
  did not return a JSON error — Hex dropped the connection — which is why the service
  filters against installed models from `/models` first, treats connection drops as
  possibly model-related when another candidate remains, and returns a structured
  503 `model_unavailable` instead of forwarding known-missing ids.
- **SraVaani import:** `sravaani-1.0-Q8_0.gguf` comes from the third-party Hugging Face
  repo `V3SPER/sravaani-1.0-gguf`; per the project's verified notes, Hex 3.9.1 imports
  it as the deterministic id `custom-4d5a80ac254fcd52`. The import commands were **not
  executed while building this folder** (they download a large file and write into
  Hex's model store). The scripts are syntax-checked (`bash -n` on Git Bash,
  PowerShell 5.1 parser) and were exercised offline against a stub `hex` CLI on Git
  Bash and Windows PowerShell 5.1 (already-registered, import-success, already-exists,
  import-failure and download-failure paths), with the commands matching Hex 3.9.1's
  CLI help (`hex model list --json`, `hex model import <path> --name <name>`); the real
  import itself was not re-run here. On the build machine SraVaani was not
  installed in Hex, so `auto` + Indic language returned the documented 503 with the
  setup hint; the SraVaani request path was exercised only through fakes in tests.
- **Model quality is not evaluated here.** No accuracy, latency or per-language
  benchmarks are claimed for SraVaani or Cohere. Review the GGUF's licence and quality
  yourself before relying on it.
- **Cohere Transcribe** is tested end-to-end for English only. Hex's catalog lists 14
  languages for `cohere_transcribe` (`en, fr, de, es, it, pt, nl, pl, el, ar, ja, zh,
  vi, ko`); accuracy in the other 13 was not tested. `auto` mode sends every non-Indic
  hint to Cohere, including languages outside those 14 — Hex may reject them or return
  poor text.
- **Codespaces / other Hex builds:** if the built-in model is `cohere_transcribe_2_nano`
  instead of `cohere_transcribe`, the `/models`-driven selection picks it automatically
  as a fallback. Indic routing still requires SraVaani to be importable in that Hex
  instance; otherwise Indic requests return 503 `model_unavailable` unless you set
  `HEX_INDIC_MODEL` / `HEX_INDIC_FALLBACK_MODELS` to something installed there.
  `HEX_BASE_URL` + `HEX_TOKEN` exist for pointing the service at a forwarded port.
- **Stability and scope:** Hex's local API (`apiVersion` 2) is an internal interface of
  Hex 3.9.1, not a public contract. The router has no authentication of its own, binds
  to `127.0.0.1` by default and allows all origins — keep it on localhost. The mode
  toggle is in memory only. The mock provider is a deterministic placeholder, not
  speech recognition.
