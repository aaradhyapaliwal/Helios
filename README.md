# H.E.L.I.O.S.

A private research assistant you can talk to. You give it PDFs; it retrieves from them,
answers through a language model, and can speak the answer out loud.

It runs on your own machine. The papers, the index, the questions and the answers stay
there, and the only thing that leaves your laptop is the optional text-to-speech request.

## What it does

* **You drop PDFs in `papers/`.** Text is extracted, cleaned, split into ~180-word chunks
  with 30 words of overlap, embedded with `all-MiniLM-L6-v2`, and stored in a ChromaDB
  collection on disk.
* **You ask a question** — typed in the browser, spoken into the browser mic, or spoken to
  the desktop overlay after saying "helios". The four closest chunks are retrieved by
  cosine similarity and handed to the model as context, so the answer cites your papers.
* **Every answer says whether it was grounded.** `grounded: false` means nothing cleared
  the similarity threshold and the answer came from the model alone. That distinction is
  on screen, in the API response, and in the history log.
* **It can talk back.** `edge-tts` renders an answer to mp3; the overlay plays it, the
  browser page can play it.
* **Two clients, one brain.** The browser page and the desktop overlay both talk to the
  same service and both subscribe to the same event stream.

It is not a hosted product, has no accounts, no authentication, and no second user. It is
one CPU box holding one library.

```
        ┌───────────────────────────────┐
        │  the service   web/app.py     │   owns the corpus, the model call, the history
        │  FastAPI, one process, :5178  │
        └───────▲───────────────▲───────┘
                │ HTTP          │ websocket /events
     ┌──────────┴──────┐   ┌────┴──────────────┐
     │ the overlay     │   │ the browser page  │
     │ main.py + PySide6│  │ web/static/       │
     │ mic, wake word,  │   │ uploads, panels, │
     │ the HUD          │   │ browser mic      │
     └─────────────────┘   └──────────────────┘
```

The pipeline inside the service:

```
paper.pdf -> extract text -> chunk (180 words, 30 overlap) -> embed (all-MiniLM-L6-v2)
                                                                        |
question  -> top 4 chunks by cosine similarity -> llama3.2 via Ollama -> answer
                                                                  \-> mp3, if you want it spoken
```

The split is the point. The corpus, the model call and the "did they actually say
helios" decision live in **one** process, so the overlay and the browser cannot disagree
about what was asked or answer from different copies of the library. Both clients are thin.

---

## Contents

* [Structure](#structure)
* [Clone it and make it work](#clone-it-and-make-it-work)
* [The two things that must be true for answers](#the-two-things-that-must-be-true-for-answers)
* [Every variable you can set](#every-variable-you-can-set)
* [The API](#the-api)
* [The event stream](#the-event-stream)
* [How it works, module by module](#how-it-works-module-by-module)
* [Things you can run to check it](#things-you-can-run-to-check-it)
* [The deployed prototype](#the-deployed-prototype)
* [Serving it to another person](#serving-it-to-another-person)
* [What is not in the repo, and why](#what-is-not-in-the-repo-and-why)
* [Known limits, stated plainly](#known-limits-stated-plainly)

---

## Structure

```
main.py                  the overlay: mic + window, a client of the service
serve.py                 container entry point: PORT -> HELIOS_PORT, one worker
src/
  core.py                one core: rag + tts + stt, answer(), the progress events
  router.py              intent routing: quit / chat / ingest / research
  rag_engine.py          PDF extract, chunk, embed, ChromaDB
  brain.py               the model call, probe(), ModelUnavailable
  config.py              every tunable, env-overridable
  stt_engine.py          faster-whisper base.en, int8, CPU, hotwords
  wake_gate.py           did the user actually say "helios"
  tts_engine.py          edge-tts -> mp3 bytes
  hud.py                 the PySide6 window: pill, 16-bar meter
  audio_listener.py      sounddevice capture + VAD
  speaker.py             pygame playback
  state_bridge.py        bus frames -> HUD state
web/
  app.py                 the service: 12 API routes + GET / + /events websocket
  client.py              what the overlay uses to talk to the service
  bus.py                 event fan-out, bounded per-client queues
  store.py               history.sqlite3
  static/                the browser client: index.html, app.js, helios.css
papers/                  where you drop PDFs        (gitignored contents, kept directory)
data/                    ChromaDB + history         (gitignored, never committed, made for you)
requirements.txt         the service
requirements-desktop.txt the overlay (PySide6, sounddevice, pygame, httpx, websockets)
Dockerfile  render.yaml  .dockerignore  .env.example
ollama/                  a separate, optional Ollama container (Dockerfile + fly.toml)
```

`src/` is the assistant. `web/` is the service that lets two things use it at once.
`main.py` and `web/static/` are the two clients. Nothing in `src/` knows about HTTP.

---

## Clone it and make it work

Nine commands, plus one PDF. Tested from a clean checkout, so the order below is the
order that works — and the failures are written down rather than assumed away.

```bash
git clone https://github.com/aaradhyapaliwal/Helios.git
cd Helios

py -3.11 -m venv .venv                  # Windows; see the version warning below
.venv\Scripts\activate                  # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

ollama pull llama3.2:3b                 # the model is not in this repo
# put at least one PDF in papers/

python -m web.app                       # http://127.0.0.1:5178
```

Then open <http://127.0.0.1:5178> in the browser. The rest of this section is what each
step is doing, what it downloads, and what goes wrong when you skip it.

### 1. Python 3.11, not the newest one you have

**This is the step that breaks a clone on a new machine.** Every pin in
`requirements.txt` was chosen and installed against CPython 3.11. `numpy==2.4.6` has no
wheel for Python 3.15, so pip falls back to compiling numpy from source — which needs a
recent compiler and fails with something like `NumPy requires GCC >= 9.3` before it ever
reaches chromadb. Check before you install:

```bash
python --version        # want 3.11.x
py -0                   # Windows: lists the Pythons installed on this machine
```

If 3.11 is not the default, make the virtualenv with it explicitly: `py -3.11 -m venv
.venv` on Windows, or `python3.11 -m venv .venv` on Linux/macOS. 3.10 and 3.12 work as
well in practice; 3.15 does not.

### 2. Install the service

```bash
pip install -r requirements.txt
```

That installs the whole service — FastAPI, ChromaDB, `sentence-transformers`, PDF
extraction, `faster-whisper`, `edge-tts`. Two things about it worth knowing in advance:

* **`torch` is not in the file, and that is deliberate.** `sentence-transformers` requires
  it and pip installs it for you — the CPU wheel on Windows and Linux, ~2 GB on disk. It
  is left unpinned here because pinning one torch version would decide your CUDA or CPU
  build for you. The container does pin it (see the `Dockerfile`, which installs the
  CPU-only wheel from PyTorch's index; the default PyPI torch drags in several hundred MB
  of CUDA a CPU box can neither use nor afford).
* **`faster-whisper` is installed even if you never speak.** `src/stt_engine.py` imports
  it at module load, so the package is required to start the service at all.
  `HELIOS_VOICE=0` only skips *loading the Whisper weights*, not the dependency.

If you also want the desktop overlay:

```bash
pip install -r requirements-desktop.txt   # httpx, websockets, sounddevice, pygame, PySide6
```

### 3. The model is not in this repo

`llama3.2:3b` is 2.0 GB of weights, and HELIOS does not bundle them. Install
[Ollama](https://ollama.com), then:

```bash
ollama pull llama3.2:3b
ollama serve                              # often already running as a background app
```

No Ollama means no answers, and the service says so at boot rather than failing quietly —
see [The two things that must be true for answers](#the-two-things-that-must-be-true-for-answers).
A CPU-only laptop runs this model comfortably enough: expect a few seconds per answer.

### 4. Put a PDF in `papers/`, or nothing is retrieved

`.gitignore` keeps `papers/*.pdf` and all of `data/` out of the repo, so **a fresh clone
starts with an empty library on purpose.** Your papers are the private part of this
project. The service creates `data/` (and `papers/`, if you redirected it) on first start,
and on an empty library it works fine — `GET /corpus` reports `{"documents": 0, "chunks":
0}`, the page says *no papers yet*, and a question gets an answer with `grounded: false`.

So add something before you ask anything:

```bash
cp /path/to/somepaper.pdf papers/       # then start the service
```

or start the service first and drag the PDF onto the browser page, or:

```bash
curl -F "file=@somepaper.pdf" http://127.0.0.1:5178/upload
```

Only `.pdf`, max 25 MB, and it needs a text layer — a scan answers `422` with "If it is a
scan it needs OCR first" instead of indexing an empty document.

### 5. Start the service, and read its startup lines

```bash
python -m web.app
```

A healthy boot prints:

```
HELIOS web service boot ...
core ready in 6.3s -- 1 documents / 20 chunks
model slots: 2 (wait up to 30s before a 503)
listening on http://0.0.0.0:5178
```

The first start also downloads model weights, which is why it is slower than the ones
after it: `all-MiniLM-L6-v2` (~90 MB) for retrieval, and `faster-whisper base.en` for
`/voice`. Both land in `~/.cache/huggingface/hub`, outside the repo, and never get
committed. Set `HF_HOME` if you want them somewhere else — but set it *outside* the
project, because pointing it inside the repo puts several hundred MB of weights inside a
directory git is watching.

If the corpus is empty, `core ready in … 0 documents / 0 chunks` is correct, not a bug.

### 6. Check it with three requests

Before blaming the code, run these against the running service (they are the same checks
from the shell; PowerShell's `Invoke-RestMethod` works too):

```bash
curl http://127.0.0.1:5178/healthz
curl http://127.0.0.1:5178/stats
curl -X POST http://127.0.0.1:5178/ask -H "Content-Type: application/json" \
     -d '{"q":"what is in my papers?","channel":"web"}'
```

`/healthz` answers `{"ok":true,"service":"helios","port":5178}` once the core is built.
`/stats` is the one call that tells you which part is broken:

```json
{"documents":1,"chunks":20,"model":"llama3.2:3b","model_url":"http://localhost:11434/api/chat",
 "model_reachable":true,"model_provider":"ollama","voice_enabled":true,
 "model_slots_free":2,"history_items":3,"clients":1,"uptime_seconds":41.2}
```

`documents: 0` → your corpus is empty; retrieval cannot help, so answers will be
uncited. `model_reachable: false` → Ollama is not running, or `HELIOS_OLLAMA_URL` names
the wrong place. Both true → ask a real question about a real paper.

### 7. The browser page

Open <http://127.0.0.1:5178> (`GET /` redirects to the page). Type a question, drag PDFs
onto it, watch the corpus panels, click **Ask by voice** to speak a question through the
browser mic, toggle **Speak answers**. Answers stream: you see the retrieval steps, then
the answer, then a chip per cited passage that opens the passage itself.

The browser mic needs a secure context. `http://127.0.0.1` counts as secure; a LAN IP like
`http://192.168.1.20:5178` does not, and the mic will not open. That is a browser rule,
not a HELIOS rule — see [Serving it to another person](#serving-it-to-another-person).

### 8. The overlay

```bash
python main.py
```

Hands-free: say "helios", then the question.

| Flag | What it does |
|---|---|
| *(none)* | hands-free; the mic stays open and the wake gate decides what to answer |
| `--ptt` | push-to-talk: press Enter, then speak. The escape hatch for a noisy room |
| `--text` | typed mode; the mic never opens |
| `--no-hud` | no window. Combine with `--text` for a plain terminal |

The overlay reads `HELIOS_BASE_URL` (default `http://127.0.0.1:5178`) to find the service.
If it prints "Looking for HELIOS at …" and nothing else, the service is not up. It needs
`requirements-desktop.txt`, and it needs the service to have Whisper loaded
(`HELIOS_VOICE=1`, the default) for anything but `--text`.

### Running it from PyCharm

1. **File → Open** the cloned folder.
2. **Settings → Project → Python Interpreter → Add Interpreter → Add Local Interpreter →
   Select existing**, and point it at `.venv\Scripts\python.exe` — the one you made with
   3.11. If instead you let PyCharm create the venv, create it with **Python 3.11**
   selected in that same dialog; the interpreter PyCharm picks by default is whatever is
   newest on your machine, which is the trap in step 1.
3. Run **Run → Run …** on `web/app.py`, or on `main.py` for the overlay. Both have
   `if __name__ == "__main__"` blocks that start them.
4. **Run → Edit Configurations → Environment variables** is where `HELIOS_PORT`,
   `HELIOS_VOICE` and friends go. There is no `.env` loader — see [Every variable you can
   set](#every-variable-you-can-set).

### One process may open the corpus

`chromadb.PersistentClient` locks `data/chroma.sqlite3` for its process. Run **one**
service: not two at once, not `uvicorn --workers 2`. A second process either fails to
start or answers from a copy of the library it is not watching. This is also why the
overlay builds no engine of its own — it stopped having one when the service got one.

---

## The two things that must be true for answers

`src/config.py` reads the variables that decide whether HELIOS can answer at all:

| Variable | Default | What it is |
|---|---|---|
| `HELIOS_MODEL_PROVIDER` | `ollama` | which dialect the endpoint speaks: `ollama` or `openai` |
| `HELIOS_OLLAMA_URL` | `http://localhost:11434/api/chat` | where the language model lives, **path included** |
| `HELIOS_OLLAMA_MODEL` | `llama3.2:3b` | which model at that URL |
| `HELIOS_OLLAMA_TIMEOUT` | `120` | seconds before HELIOS gives up on it |
| `HELIOS_MODEL_API_KEY` | empty | the Bearer credential, only for `openai` |

The model is **not inside** this repo and not inside the container. On your laptop
`localhost:11434` is Ollama and it just works. Anywhere else it is a lie — so the service
checks at boot and says so out loud:

```
WARNING: no model at http://localhost:11434/api/chat -- [WinError 10061] ...
         retrieval still works; answers need HELIOS_OLLAMA_URL pointing at a live model endpoint.
```

A HELIOS with no model is a **degraded service, not a dead one**. Uploads, corpus,
retrieval, `/corpus`, `/stats`, `/history` and `/reindex` all work. `/ask` and
`/ask/stream` answer `503` with a message naming the URL it tried, plus `Retry-After: 10`.
`GET /stats` reports `model_url` and `model_reachable`, so "HELIOS is not thinking" and
"HELIOS cannot reach its model" are two different sentences you can act on.

The other dependency worth knowing about: `edge-tts` (the *Speak answers* switch) reaches
Microsoft's servers. It is the only thing in the project that leaves your machine, and
`/tts` answers `502` when it fails. Everything else runs locally.

---

## Every variable you can set

`.env.example` lists these with the same defaults. Nothing reads `.env` automatically —
`export $(grep -v '^#' .env | xargs)`, `docker run --env-file .env`, or paste them into
PyCharm's Run Configuration or Render's Env panel.

### Model

| Variable | Default | Effect |
|---|---|---|
| `HELIOS_MODEL_PROVIDER` | `ollama` | `ollama` posts `/api/chat` and reads the answer from `message.content`; `openai` posts `/v1/chat/completions`, sends `Authorization: Bearer`, reads `choices[0].message.content` |
| `HELIOS_OLLAMA_URL` | `http://localhost:11434/api/chat` | the model endpoint, full path. For `openai` it ends in `/v1/chat/completions` |
| `HELIOS_OLLAMA_MODEL` | `llama3.2:3b` | model name sent to it |
| `HELIOS_OLLAMA_TIMEOUT` | `120` | seconds before the call gives up |
| `HELIOS_MODEL_API_KEY` | empty | Bearer key for an `openai`-dialect endpoint. Set it in the environment, never in a committed file |

The provider switch is the way to point HELIOS at a hosted model instead of a local one.
`openai` is not a vendor — it is the dialect NVIDIA NIM, Groq, Cerebras, vLLM and LiteLLM
all speak. It exists because a container cannot hold `llama3.2:3b`; on your own machine
the default is the right answer. The names `HELIOS_OLLAMA_*` keep the Ollama spelling so
existing setups do not change.

### Service

| Variable | Default | Effect |
|---|---|---|
| `HELIOS_HOST` | `0.0.0.0` | `127.0.0.1` if only this machine should reach it. `0.0.0.0` is what lets a phone on Tailscale connect — and it also means your LAN can |
| `HELIOS_PORT` | `5178` | `serve.py` falls back to the platform's `PORT` |
| `HELIOS_VOICE` | `1` | `0` skips Whisper (~150 MB of RAM and a few seconds of startup). Nothing transcribes after that — the overlay has no engine of its own, so `--ptt` and hands-free mode stop working, and `--text` becomes the only voice-free path |
| `HELIOS_MODEL_SLOTS` | `2` | answers in flight at once. llama3.2 on CPU is one model — two slots is already generous |
| `HELIOS_MODEL_WAIT` | `30` | seconds a question may queue for a slot before it gets `503` + `Retry-After: 5` |
| `HELIOS_FOLLOWUP` | `15` | seconds after an answer during which you may skip saying "helios" |
| `HELIOS_HEARTBEAT` | `5` | seconds between `/events` keep-alive frames |

### Paths and client

| Variable | Default | Effect |
|---|---|---|
| `HELIOS_DATA_DIR` | `data/` | ChromaDB + `history.sqlite3`. Absolute, or relative to the project root |
| `HELIOS_PAPERS_DIR` | `papers/` | the one corpus the service scans |
| `HELIOS_BASE_URL` | `http://127.0.0.1:5178` | the **overlay** uses this to find the service |

Hard limits are in `web/app.py` and `web/store.py`, not env: 25 MB per upload, 2 MB per
WAV clip, 500 characters per question, 2000 characters per `/tts` request, 500 rows of
history.

Tuning the retrieval quality lives in `src/config.py` as constants: `TOP_K = 4` chunks,
`SCORE_THRESHOLD = 0.28` (cosine similarity floor), `CHUNK_MAX_WORDS = 180` with
`CHUNK_OVERLAP_WORDS = 30`, and the wake gate (`WAKE_WORDS`, `WAKE_MAX_EDIT_DISTANCE = 1`,
`WAKE_WINDOW_WORDS = 5`). The embedding model itself is `all-MiniLM-L6-v2` on CPU.

---

## The API

FastAPI generates interactive docs at **`/docs`** (`/redoc` too). Everything below is
JSON unless stated. There is **no authentication** — see [Serving it to another
person](#serving-it-to-another-person).

### Questions

| Route | Input | Returns |
|---|---|---|
| `POST /ask` | `{"q": "...", "channel": "web"\|"voice"}` | the answer dict, below. Holds a model slot; `422` if `q` is empty or over 500 chars; `503` + `Retry-After` if no slot frees up in `HELIOS_MODEL_WAIT` or no model is reachable |
| `POST /ask/stream` | same body | **Server-Sent Events.** Frames as they happen (`state`, `activity`, `transcript`, `hits`, `source`, `stats`), then one final `done` frame carrying the answer dict. `: thinking` comment lines every 0.25 s of idle so no proxy decides the connection is dead |

The answer dict (`src/core.py::Answer.to_dict`):

```json
{
  "text": "...",
  "intent": "research",
  "query": "...",
  "hits": [{"text": "...", "source": "paper.pdf", "page": 3, "score": 0.61}],
  "sources": ["paper.pdf"],
  "grounded": true,
  "channel": "web"
}
```

`intent` is one of `research`, `chat`, `ingest`, `quit`. `grounded` is false when no chunk
cleared `SCORE_THRESHOLD` — the answer came from the model alone, with nothing cited.
`hits` carries the retrieved passages themselves (score is `1.0 - cosine distance`), which
is why they are on screen in the browser's *Sources* panel — and why history is private:
`history.sqlite3` stores those passages alongside the answer.
Every answered question is written to history, whichever route asked it.

`/ask/stream` is not an `EventSource` endpoint (that only speaks GET); the browser page
consumes it with `fetch()` and a stream reader.

### Voice and speech

| Route | Input | Returns |
|---|---|---|
| `POST /voice` | multipart: `file` = 16 kHz mono 16-bit PCM WAV, plus query params `channel` and `require_wake` (default `true`) | `{"woke", "reason", "transcript", "query", "followup_open", "answer"}` |
| `POST /tts` | `{"text": "..."}` (1–2000 chars) | `audio/mpeg` bytes, with `Content-Length` |

`/voice` is where the wake decision lives for every client. The order matters and is
deliberate: transcribe (under a lock — one Whisper model) → reject non-speech → check the
follow-up window → look for "helios" → **only then** take a model slot. Utterances that
were never addressed to HELIOS cost a Whisper pass and nothing else. `413` over 2 MB
(~60 s of speech), `400` for empty audio, a WAV with no frames, or audio that is not
16-bit PCM. The browser mic posts here with `require_wake=false`, because the user already
clicked a button.

If the service was started with `HELIOS_VOICE=0` there is no Whisper to ask: the route
raises inside the transcribe step, so `/voice` returns `500` rather than a helpful `503`.
Set `HELIOS_VOICE=1` (the default) if any client will speak.

### Corpus

| Route | Input | Returns |
|---|---|---|
| `POST /upload` | multipart `file`, query param `reindex` (default `true`) | `{"source", "chunks", "replaced", "stats"}` |
| `GET /corpus` | — | `{"files": [{"source","chunks","pages","indexed"}], "stats": {"documents","chunks"}, "papers_dir"}` |
| `DELETE /corpus/{filename}` | query param **`confirm=true` required** | `{"removed", "removed_file", "stats"}` |
| `POST /reindex` | — | `{"indexed": {name: chunks}, "stats"}` |

Uploads: `.pdf` only (`400`), max 25 MB (`413`), and `422` if the PDF has no extractable
text — "If it is a scan it needs OCR first." A failed index deletes the file it wrote, so
the library never holds a PDF that isn't in the index. Re-uploading a name replaces it:
`index_file()` drops that source's old chunks before re-adding.

`GET /corpus` reports the **union** of what ChromaDB knows and what is on disk, so a PDF
whose text came out empty is still visible instead of silently missing.

`DELETE /corpus/{name}` is the one destructive route. Without `confirm=true` it answers
`400` before taking any lock. With it, the chunks **and the file** go — deleting only the
chunks would leave the PDF in `papers/` for the next reindex to resurrect.

`/reindex` deliberately holds no model slot: it is embedding work, not Ollama work, and a
large folder would sit on an answer slot long enough to look like the assistant stopped.

### Everything else

| Route | Returns |
|---|---|
| `GET /history?limit=50` | `{"items": [...], "total", "limit"}` — newest first; `limit` is clamped to 1..500; `total` is the whole table |
| `DELETE /history?confirm=true` | `{"removed": n}` — `400` without `confirm` |
| `GET /stats` | `documents`, `chunks`, `model`, `uptime_seconds`, `clients`, `model_slots_total`, `model_slots_free`, `events_dropped`, `history_items`, `followup_open`, `voice_enabled`, `model_url`, `model_reachable` |
| `GET /healthz` | `{"ok": true, "service": "helios", "port": 5178}` — the deploy health check |
| `GET /` | redirects to `/static/index.html` |

---

## The event stream

`WS /events` carries everything the core is doing, to every connected client at once. Both
clients subscribe: the overlay's pill and hit counter, and the browser's *Service
activity* panel, are the same frames.

Every frame has the same shape:

```json
{"seq": 41, "event": "hits", "data": {"count": 4}, "at": 1734422100.12}
```

`seq` is a global counter, so a client can tell a dropped frame from a quiet service. A
client sends the text `ping` and gets a `pong` frame back.

| `event` | `data` |
|---|---|
| `state` | `{"state": "THINKING" \| "STANDBY" \| "OFFLINE"}` — drives the overlay pill |
| `activity` | `{"message": "searching knowledge base"}` — human-readable log lines |
| `transcript` | `{"query", "intent", "woke"}` — what was heard, before any answering |
| `hits` | `{"count": 4}` — how many chunks cleared the threshold |
| `source` | `{"source": "paper.pdf"}` — one frame per cited paper |
| `stats` | `{"documents", "chunks"}` — corpus changed |
| `answer` | the answer dict |
| `heartbeat` | `{"dropped", "clients"}` — every `HELIOS_HEARTBEAT` seconds |
| `done` | the answer dict, on the `/ask/stream` SSE channel only |
| `pong` | reply to a client's `ping` |

Each subscriber has a bounded queue of 64 frames. When it overflows the **oldest** frame
is dropped and `events_dropped` goes up — a slow client sees recent activity rather than a
backlog of old activity. Publishing from a worker thread hops onto the event loop via
`loop.call_soon_threadsafe`, which is what lets a blocking `core.answer()` emit frames at
all.

The overlay follows `state` frames only while it is idle. When it is speaking or waiting
on its own answer, its own `own_state` claims the pill — otherwise it would repaint from
the browser's questions.

---

## How it works, module by module

### The service

| File | What it owns |
|---|---|
| `web/app.py` | 12 API routes, plus `GET /` (the browser page), the `/events` websocket and the `/static` mount. Every route is `async def`, and every call into the core goes through `asyncio.to_thread` — because `answer()` blocks, and a blocking call on the event loop stalls every websocket at once. `lifespan()` builds the core, the bus, the history store, the model semaphore and two locks |
| `web/bus.py` | event fan-out. One `EventBus`, per-client bounded queues, global `seq`, thread-safe `publish()` |
| `web/store.py` | `history.sqlite3`, from the standard library. WAL mode, `check_same_thread=False` plus a write lock, because FastAPI runs blocking routes on a threadpool. Capped at 500 rows |
| `serve.py` | the container entry point. Maps the platform's `PORT` to `HELIOS_PORT` **before** importing `web.app` (which reads env once, at import), then runs **one** uvicorn worker |

Three admission controls, because there is one of everything:

* **`model_slot`** — `anyio.Semaphore(HELIOS_MODEL_SLOTS)`. The slot covers the whole
  answer including retrieval, because an answer is one unit of CPU work.
* **`transcription_lock`** — one Whisper model, so one clip at a time.
* **`mutation_lock`** — corpus writes (upload, delete, reindex) don't race each other.

### The core (`src/`)

| File | What it owns |
|---|---|
| `core.py` | `HeliosCore` = rag + tts + stt, and `answer()`. `load_stt=False` skips Whisper entirely (~150 MB). Emits the progress events the bus forwards |
| `router.py` | `classify()` — keyword intent routing to `quit` / `chat` / `ingest` / `research`, with word-count guards so "what is a collision alert" is a question and not an indexing command. `strip_wake_word()` handles "hey helios,", "ok helios:" |
| `rag_engine.py` | PDF text extraction (pypdf, falling back to pdfplumber), `clean_text()` for the usual extraction damage, sentence-level chunking with 30-word overlap, ChromaDB `PersistentClient` with cosine distance, `SentenceTransformer` on CPU. `score = 1.0 - distance`, filtered by `SCORE_THRESHOLD` |
| `brain.py` | the model call. `probe()` hits `<api_root>/api/tags` at boot, typed `ModelUnavailable`, translates `URLError`/`TimeoutError` into sentences. An `openai`-dialect reply with empty `message.content` is read out of `message.reasoning` if it is there, and named as an empty answer if it is not — a reasoning model that spends the whole token ceiling thinking returns HTTP 200 and no text, which is otherwise invisible |
| `stt_engine.py` | faster-whisper `base.en`, int8, CPU, with a domain hotword list — Whisper mis-decodes acronyms ("GRU" → "group"), so GRU/TCPA/Kalman/ChromaDB/… are seeded. Each utterance is transcribed once and that transcript serves both the wake decision and the query |
| `wake_gate.py` | did they actually say "helios". No pretrained "hey helios" model exists, so it is keyword matching with an edit distance of 1 ("helius", "helyos" still count), restricted to the first 5 words, plus `looks_like_speech()` and a minimum utterance length |
| `tts_engine.py` | edge-tts → mp3 bytes. The caller decides where they go |
| `config.py` | every tunable, env-overridable. `_path_from_env()` resolves a relative path against the project root so `HELIOS_DATA_DIR=data` and `/opt/helios/chroma` are both valid spellings |

### The desktop half

| File | What it owns |
|---|---|
| `main.py` | the overlay. Owns the microphone (capture only) and the window. Builds no engine, holds no wake gate, opens no ChromaDB client. HTTP responses drive what the loop does; websocket frames drive what you see — it never speaks because of a frame, or it would read the browser's questions aloud |
| `web/client.py` | what the overlay uses to talk to the service: `healthz`, `stats`, `ask`, `voice`, `tts`, `stream_events`. Translates refusals into `RequestRefused(status, detail, retry_after)` and an unreachable service into `ServerUnavailable` |
| `hud.py` | the PySide6 window: the state pill, the 16-bar level meter, the hit and stats readouts |
| `audio_listener.py` | sounddevice capture + VAD, 16 kHz mono. Its self-test writes `recorded.wav` |
| `speaker.py` | pygame playback of the mp3 the service returned (lazy import, so a service-only install never needs it) |
| `state_bridge.py` | the small bridge between bus frames and the HUD's state |

---

## Things you can run to check it

Every module has a `__main__` self-test. No test framework, no fixtures, nothing to
install:

```bash
python -m src.router           # 23 intent-routing cases, prints "23/23 routing cases correct"
python -m src.wake_gate        # wake matching against sample transcripts
python -m src.brain            # probe() against whatever HELIOS_OLLAMA_URL points at
python -m src.rag_engine       # chunk + index against papers/, prints chunk sizes
python -m src.core             # the no-Qt smoke test: builds the core without Whisper,
                               # prints documents/chunks, answers your argv questions
python -m src.audio_listener   # mic test; writes recorded.wav
python -m src.stt_engine       # transcribe a WAV
python -m src.tts_engine       # synthesize a line
python -m src.speaker          # play a line
python -m web.client           # hit a running service and print the frames it receives
python -m compileall -q src web main.py serve.py
```

`python -m src.core` is the fastest way to see whether the problem is your corpus or the
model: it answers without HTTP, without Qt and without a websocket in the way.

If a `python -m src.…` command fails at import with something about `numpy` or a compiler,
that is the Python-version problem from [Clone it and make it work](#clone-it-and-make-it-work),
not a bug in the module.

---

## The deployed prototype

There is a deployed instance of this repo at
**<https://helios-dnph.onrender.com>**. Treat it as a **non-working prototype** of this
project's deployed form — a record of what the free tier does to this design, not a way to
use HELIOS. The image builds, the service boots, `GET /healthz` passes and the web page
loads. It does not answer.

Why it does not answer, in the order the problems show up:

1. **The free tier is 512 MB.** A HELIOS service with Whisper loaded sits near 1.7 GB of
   private memory on this laptop. `HELIOS_VOICE=0` (the Blueprint default) drops Whisper,
   but ChromaDB + the embedding model + Python is still not a 512 MB thing on a good day.
   Deploys died here more than once.
2. **A Render container cannot reach your laptop.** `localhost:11434` inside the container
   is the container. Render also cannot receive traffic from a private network, so "just
   use my Ollama" does not cross the boundary. Deployed answers need
   `HELIOS_OLLAMA_URL` pointing at a model endpoint the container can genuinely reach.
3. **The filesystem is thrown away, and the corpus starts empty.** Every restart wipes
   `data/` and any PDF uploaded. And because `.gitignore` keeps `papers/*.pdf` out of the
   repo, a hosted build has no PDFs to bake in — `GET /corpus` reports zero documents
   until someone uploads one. Render's Persistent Disk fixes this, and it is not on the
   free plan.
4. **It sleeps.** The first hit after ~15 idle minutes takes 30–60 s while ChromaDB and
   the embedding model load again.

`Dockerfile` builds the **service only**: it installs the CPU torch wheel from PyTorch's
index, pre-downloads `all-MiniLM-L6-v2` so a cold start is not also a download, copies
`src/ web/ papers/ serve.py`, makes `/app/data` world-writable, and runs `python
serve.py`. It contains no overlay, no PySide6, no microphone, and **no model**.
`render.yaml` is the matching Render Blueprint. `ollama/` holds a separate Ollama image
(`fly.toml` + `Dockerfile`) that was meant to be the model the container could reach; it
needs a paid VM, because 2.0 GB of weights do not fit in a free one.

If you want to try the deploy yourself: push the repo, Render → New → Blueprint, watch the
build log, and expect the retrieval-only shape described above. `render.yaml` carries a
commented `disk:` block — Render attaches Persistent Disks to **paid** services only
($0.25/GB/month) and refuses the key on `plan: free`. If you use one, mount a
*subdirectory* (Render forbids mounting exactly at `/`, `/opt`, `/home`, `/etc` and a few
others) and point both stores inside it:

```yaml
disk:
  name: helios-data
  mountPath: /opt/helios
  sizeGB: 10
envVars:
  - {key: HELIOS_DATA_DIR,  value: /opt/helios/chroma}
  - {key: HELIOS_PAPERS_DIR, value: /opt/helios/papers}
```

Two cautions before you pay: upload something disposable first and check it survives a
redeploy (if the mount did not bind, the service wrote to the ephemeral layer). And a disk
belongs to the whole service, not to one instance — it carries a single `chroma.sqlite3`,
so it does not unlock a second replica. Do not point a second web service at the same disk.

**The working deployment is your laptop.** That is what the steps above are for.

---

## Serving it to another person

The intended path is Tailscale: `tailscale funnel 5178` gives you an
`https://<your-machine>.ts.net` URL. HTTPS is what makes the browser mic work, your phone
works, and the model stays on the laptop where it already is. This is also why the default
bind is `0.0.0.0` — a phone on Tailscale cannot reach a server bound to `127.0.0.1`.

**Know exactly what a link means.** This API has **no authentication** — by design,
because it was built to stand behind a private network. A link is the only thing between a
stranger and:

* every question you have asked (`GET /history`, 500 of them),
* your whole corpus — they can read it by asking, and upload into it (`POST /upload`),
* and the one route that cannot be undone: `DELETE /corpus/{name}?confirm=true`.

There is no "their copy". One service, one library, one history. Anyone with the link is
using **your** assistant. Do not hand that link out casually. If a deploy is ever made
public, put a password in front of it (Render does not provide one) or keep it on
Tailscale and share access to the tailnet instead of a URL.

`web/app.py` carries no CORS middleware, deliberately. The page is served by this same
app, so a browser talking to it is same-origin and needs none. An allow-everything CORS
header on an endpoint that can read and delete your papers is how a private tool quietly
becomes a public one. If a front end is ever served from somewhere else, name that origin
explicitly — never `*`.

---

## What is not in the repo, and why

`.gitignore` is not just housekeeping here. Two of the ignored things are the private part
of this project:

| Ignored | Why |
|---|---|
| `data/` (`chroma.sqlite3`, `history.sqlite3`) | `chroma.sqlite3` holds the full text of your papers — that is the whole point of it. `history.sqlite3` holds every question you asked and what HELIOS said back. The `-wal`/`-shm` siblings are ignored too: sqlite leaves them next to the database while it runs, and a `-wal` can hold rows the main file has not absorbed yet |
| `papers/*.pdf` | your corpus. `papers/.gitkeep` keeps the directory in git so a fresh clone has somewhere to put PDFs and `COPY papers/ ./papers/` still finds a directory |
| `.env` | a real `HELIOS_OLLAMA_URL` is credential-shaped: it names a server only you should reach. `.env.example` is the one meant to be read by other people |
| `.venv/`, `__pycache__/`, `.idea/`, `.scratch/` | machine-specific. `requirements*.txt` is the reproducible version of the first two |
| `*.wav`, `*.mp3` | mic-test and `/voice` debugging output. Regenerates on demand |
| Hugging Face caches | `all-MiniLM-L6-v2` and `base.en` download weights on first use. They land in your user directory by default — but the moment anyone sets `HF_HOME` or `HOME` inside the project, several hundred MB of weights appear inside the repo |

`.dockerignore` keeps the same things out of the build context, so a deploy never uploads
your corpus or your history inside an image.

The consequence for a clone is stated once and applies everywhere in this file: **a new
checkout has no papers, no index and no history, and that is what protects yours.**

---

## Known limits, stated plainly

* **Retrieval quality is chunk- and threshold-bound.** `TOP_K = 4` chunks of 180 words is
  a small window; a question needing a whole paper's argument gets a good answer about
  four passages. `grounded: false` is the honest signal for "nothing relevant was found".
* **Scanned PDFs are not read.** Extraction needs a text layer; `/upload` says so with a
  422 rather than indexing an empty document.
* **It is one CPU box.** llama3.2:3b, an embedding model and Whisper on the same machine,
  so the model slots exist to keep answers from degrading each other rather than to
  increase throughput.
* **No auth, no multi-user, no per-user corpus.** By design, for a private network.
* **`papers/` is not seeded in the repo.** A fresh clone starts with an empty library on
  purpose — see [What is not in the repo](#what-is-not-in-the-repo-and-why).
* **Pinned against Python 3.11.** The pins resolve and run there. 3.10 and 3.12 work in
  practice; 3.15 does not install `numpy==2.4.6` at all.
* **Not tested on Linux or macOS.** Everything here was built and measured on Windows;
  `serve.py` and the Dockerfile target Linux, but only the container's first build will
  tell you what that really means.
