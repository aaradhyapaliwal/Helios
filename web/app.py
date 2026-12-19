"""HELIOS as a service: one core, ten doors, no Qt.

Step 1 made the brain callable. This makes it reachable. What changes for you: the
corpus, the model call and the wake gate stop belonging to whichever window you happen
to be looking at, and start belonging to one process you can point a browser at.

THE CONSTRAINT THAT SHAPES EVERYTHING HERE
------------------------------------------
HeliosCore.answer() is a blocking call. urllib waits on Ollama, ChromaDB queries a
sqlite file, the embedding model encodes a query. That is hundreds of milliseconds to
seconds of not holding the CPU, and it is the opposite of what an asyncio event loop is
for. So:

  * Every route is `async def`, and every call into the core goes through
    `asyncio.to_thread`. A blocking call placed directly on the event loop would stall
    every websocket and every other request at once -- which is the failure mode where
    HELIOS answers one question correctly while every other client hangs until it
    finishes.
  * Admission to the model semaphore `await`s on the loop instead of parking a thread:
    waiting for a slot costs nothing, and a parked thread per waiting request is a
    resource you do not need to spend.

Getting this backwards is the easy way to make a HELIOS server that answers one question
correctly while every other client hangs until it finishes.

ONE PROCESS OWNS THE CORPUS
---------------------------
chromadb.PersistentClient is opened once, at startup, by one core. Two processes cannot
open data/chroma.sqlite3. That is not an inconvenience to work around, it is the reason
the overlay stops building its own engine in Step 3: a second engine would answer from a
copy of the corpus it is not watching.

THE SEMAPHORE
-------------
llama3.2:3b on CPU is one model. Fire three questions at it and you do not get three
answers, you get three answers each taking three times as long, which in a voice product
feels like a hang rather than a slowdown. A counting semaphore admits HELIOS_MODEL_SLOTS
answers at a time; the rest wait, and if they wait longer than HELIOS_MODEL_WAIT_SECONDS
they get a 503 with a Retry-After header rather than joining a queue with no visible end.

The slot covers the whole answer, not just the HTTP call to Ollama. Retrieval is inside
it because an answer is one unit of work: if only the model call were gated, two callers
would still be competing for the same CPU cores with their embedding encodes.

WHY THERE IS NO CORS MIDDLEWARE
-------------------------------
The page is served by this same app, so a browser talking to it is same-origin and needs
no CORS at all. Not adding it is deliberate: an allow-everything CORS header on an
endpoint that can read and delete your papers is how a private tool quietly becomes a
public one. If a front end is ever served from somewhere else, name that origin here
explicitly.

PRIVACY NOTE ON THE BIND ADDRESS
---------------------------------
Default host is 0.0.0.0, because a phone on Tailscale cannot reach a server bound to
127.0.0.1. On Windows that also means anyone else on your LAN can reach it. Tailscale is
what makes that acceptable for your setup; HELIOS_HOST=127.0.0.1 is the alternative if
you only ever want this machine to reach itself.

    ./.venv/Scripts/python.exe -m web.app        # http://127.0.0.1:5178
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.brain import ModelUnavailable, probe
from src.config import MODEL_PROVIDER, OLLAMA_MODEL, OLLAMA_URL, PAPERS_DIR
from src.core import Answer, HeliosCore, wav_to_samples
from src.wake_gate import find_wake, looks_like_speech
from web.bus import EventBus
from web.store import HistoryStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "web" / "static"

HOST = os.environ.get("HELIOS_HOST", "0.0.0.0")
PORT = int(os.environ.get("HELIOS_PORT", "5178"))
MODEL_SLOTS = int(os.environ.get("HELIOS_MODEL_SLOTS", "2"))
MODEL_WAIT_SECONDS = float(os.environ.get("HELIOS_MODEL_WAIT", "30"))

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # a 4-page paper is ~200 KB; this is headroom, not a limit you should hit
MAX_WAV_BYTES = 2 * 1024 * 1024      # 16 kHz mono int16 is 32 KB/s, so ~60s of speech
MAX_QUERY_CHARS = 500

# HTTP callers are browsers, and a browser wants the cited, structured prompt. The voice
# overlay is the caller that has to say so explicitly; Step 3 passes channel="voice".
DEFAULT_CHANNEL = "web"
CHANNELS = ("voice", "web")

# The follow-up window is server state now, not loop state. The point is that the browser
# and the overlay share one answer about whether you still need to say "helios".
FOLLOWUP_SECONDS = float(os.environ.get("HELIOS_FOLLOWUP", "15"))

# A client that hears nothing cannot tell that apart from a dead connection, so the socket
# gets a frame every few seconds even when HELIOS has nothing to say.
HEARTBEAT_SECONDS = float(os.environ.get("HELIOS_HEARTBEAT", "5"))

# This process prints, and a web server prints into a pipe or a log file rather than a
# console. Windows hands a piped stdout the cp1252 codec, which cannot encode the arrow in
# an activity line -- so print() would raise inside a progress callback and turn a healthy
# answer into a 500. The overlay hit the same wall with its speaker glyph.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):  # a stream that is not a TextIOWrapper
        pass


class AskRequest(BaseModel):
    q: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    channel: str = DEFAULT_CHANNEL


class TtsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Corpus:
    """Everything a client needs, assembled once, shared by injection.

    The core, the history and the bus are module-level because they must outlive a
    request. A new ChromaDB client per request would reopen the same sqlite file, and a
    new Whisper model per request would cost 150 MB and several seconds each time -- which
    is the exact pain the web split exists to remove.
    """

    core: HeliosCore | None = None
    history: HistoryStore | None = None
    bus: EventBus | None = None
    model_slots: anyio.Semaphore | None = None
    mutation_lock: anyio.Lock | None = None
    transcription_lock: anyio.Lock | None = None
    started_at: float = 0.0
    followup_until: float = 0.0
    # What src/brain.probe() said about HELIOS_OLLAMA_URL at boot. Surfaced by /stats
    # so "HELIOS is not answering" and "HELIOS cannot reach its model" are different
    # sentences a reader can act on, instead of one symptom.
    model_probe: dict = {}

    def slot(self) -> anyio.Semaphore:
        assert self.model_slots is not None
        return self.model_slots

    def transcribing(self) -> anyio.Lock:
        """One Whisper model, so one clip at a time. Not the same lock as the model slots.

        /voice used to hold a llama3.2 slot for its whole Whisper run. That is wrong twice
        over: a clip that never says "helios" occupied an answer slot it never used, and a
        typed question from the browser queued behind somebody else's transcription, which
        has nothing to do with Ollama. Whisper also gets a lock rather than a semaphore
        because it is one CT2Model being called from one thread at a time -- a deliberate
        choice, not a bet on ctranslate2's thread safety.
        """
        assert self.transcription_lock is not None
        return self.transcription_lock

    def require_core(self) -> HeliosCore:
        if self.core is None:  # pragma: no cover - startup would have failed first
            raise HTTPException(503, "HELIOS core is not ready")
        return self.core


state = Corpus()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the expensive things once, here, before the first request lands."""
    loop = asyncio.get_running_loop()

    print("HELIOS web service boot ...")
    boot_started = time.perf_counter()

    state.bus = EventBus()
    state.bus.attach_loop(loop)
    state.history = HistoryStore()
    state.model_slots = anyio.Semaphore(MODEL_SLOTS)
    state.mutation_lock = anyio.Lock()
    state.transcription_lock = anyio.Lock()
    state.started_at = time.time()

    # papers/ is tracked as a directory and gitignored to its contents, so a clone has the
    # folder but nothing in it. Usually. If HELIOS_PAPERS_DIR points somewhere new, or the
    # repo arrived as a tarball, the folder does not exist either -- and then the first
    # upload fails inside a file write instead of landing. Make the one corpus exist before
    # anything can be asked to write into it. RagEngine does the same for data/.
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)

    # Whisper is loaded because /voice needs it. A deployment that is text-only can skip
    # ~150 MB and a few seconds of startup with HELIOS_VOICE=0.
    load_stt = os.environ.get("HELIOS_VOICE", "1") != "0"
    state.core = HeliosCore(load_stt=load_stt)

    # The model lives outside this process. A laptop always had one at localhost; a
    # container has one wherever HELIOS_OLLAMA_URL says, and if that is unset it says
    # localhost and there is nothing there. Finding that out at boot beats finding it
    # out on the first question, so this asks once and prints the answer.
    state.model_probe = probe()
    if not state.model_probe["reachable"]:
        print(f"WARNING: no model at {OLLAMA_URL} -- {state.model_probe['error']}")
        print("         retrieval still works; answers need HELIOS_OLLAMA_URL pointing at a live model endpoint.")
    elif not state.model_probe.get("model_present"):
        print(f"WARNING: {OLLAMA_MODEL} is not in {OLLAMA_URL} (has: {', '.join(state.model_probe['models'])})")
    elif state.model_probe.get("note"):
        # Reachable, key accepted, but this provider has no model listing -- so the name
        # is unverified rather than wrong. Worth one line, because a typo in
        # HELIOS_OLLAMA_MODEL is invisible here and shows up later as a 401 on /ask.
        print(f"NOTE: {state.model_probe['note']}")

    stats = state.core.stats()
    took = time.perf_counter() - boot_started
    print(f"core ready in {took:.1f}s -- {stats['documents']} documents / {stats['chunks']} chunks")
    print(f"model slots: {MODEL_SLOTS} (wait up to {MODEL_WAIT_SECONDS:.0f}s before a 503)")
    print(f"listening on http://{HOST}:{PORT}")

    state.bus.publish("state", {"state": "STANDBY"})
    state.bus.publish("stats", {"documents": stats["documents"], "chunks": stats["chunks"]})

    yield

    state.bus.publish("state", {"state": "OFFLINE"})
    if state.history is not None:
        state.history.close()
    print("HELIOS web service stopped.")


app = FastAPI(
    title="HELIOS",
    version="step2",
    description="Local research assistant service. Stands behind Tailscale; no authentication.",
    lifespan=lifespan,
)


# ------------------------------------------------------------------ dependencies
async def model_slot() -> AsyncIterator[None]:
    """Admission control: take a slot, run the route, give the slot back.

    The `yield` is the whole point. A dependency that only acquires is a dependency that
    leaks: FastAPI would hand the same two slots out until the pool read zero and every
    later request got a 503 forever -- not under load, just after N requests. Anything
    that acquires inside a dependency must be an async generator with the release in
    `finally`, so the release happens on the normal path, on an HTTPException raised by
    the route, and on a client that disconnects mid-request.
    """
    await acquire_slot()
    try:
        yield
    finally:
        state.slot().release()


async def acquire_slot() -> None:
    """Take a model slot on the event loop, or 503 with a Retry-After."""
    try:
        with anyio.fail_after(MODEL_WAIT_SECONDS):
            await state.slot().acquire()
    except TimeoutError:
        raise HTTPException(
            status_code=503,
            detail=f"HELIOS is busy: {MODEL_SLOTS} answers already in flight",
            headers={"Retry-After": "5"},
        ) from None


def _busy_state_reset() -> None:
    """Put the pill back after an answer failed, so a watcher is not stuck violet.

    The core publishes THINKING and stops; only _run_answer publishes STANDBY. A failure
    that unwinds past that line would leave every other client showing "thinking" on a
    question that is already over.
    """
    if state.bus is not None:
        state.bus.publish("state", {"state": "STANDBY"})


def _model_guard() -> None:
    """Refuse an answer before doing the work an answer needs, when there is no model.

    HELIOS without Ollama is not a broken HELIOS: retrieval, uploads and the corpus
    panels all still work. What cannot work is the last step. Saying 503 "no model at
    <url>" at the door is worth more than doing the retrieval, then the model call, then
    timing out, then returning a 500 nobody can act on.

    The probe is re-run here rather than trusting boot, because a model that was down at
    startup is the common case for a service that starts before Ollama does.
    """
    if state.model_probe.get("reachable") and state.model_probe.get("model_present", True):
        return
    state.model_probe = probe()
    if state.model_probe.get("reachable"):
        # Even if model_present is False, we proceed. The model name might be slightly
        # different in the listing, or the provider might not list all available models.
        # If the name is truly wrong, the ask() call will fail with a descriptive 401/404.
        return

    detail = f"no model reachable at {OLLAMA_URL} ({state.model_probe.get('error', 'unknown error')})."
    raise HTTPException(
        status_code=503,
        detail=f"{detail} Retrieval and uploads still work; only answers need the model.",
        headers={"Retry-After": "10"},
    )


# ------------------------------------------------------------------ answer plumbing
def _run_answer(spoken: str, channel: str, progress) -> Answer:
    """Blocking. Runs on the threadpool, holding one model slot that was already acquired.

    The final answer is published to the bus from here rather than from the route, so a
    client that disconnected halfway still leaves a record and the other clients still
    learn what was answered.
    """
    core = state.require_core()
    try:
        result = core.answer(spoken, channel=channel, progress=progress)
    except ModelUnavailable as exc:
        # The model died mid-answer (it was reachable at the door and stopped being so).
        # Same sentence as _model_guard, so a client sees one failure, not two.
        _busy_state_reset()
        raise HTTPException(503, str(exc), headers={"Retry-After": "10"}) from exc

    # quit is a value, not a shutdown -- but it is also not a question worth keeping.
    if result.intent != "quit" and state.history is not None:
        state.history.record(result)

    if state.bus is not None:
        state.bus.publish("answer", result.to_dict())
        # The core says THINKING and stops there: it has no idea when a client has finished
        # with anything. The only other STANDBY frames this service publishes are boot,
        # shutdown and the three /voice rejections -- so without this line a watcher (an
        # overlay that did not ask the question) goes violet on every browser question and
        # never comes back. The bus is a shared picture, so it has to be left consistent.
        state.bus.publish("state", {"state": "STANDBY"})
    return result


def _touch_followup(result: Answer) -> None:
    if result.intent != "quit":
        state.followup_until = time.monotonic() + FOLLOWUP_SECONDS


def _progress_bridge(loop: asyncio.AbstractEventLoop, queue: asyncio.Queue):
    """Turn core progress events into loop-local frames for one stream.

    Private to this request on purpose. If a stream subscribed to the bus instead, two
    answers in flight would mix their THINKING and hit counts into each other's stream.
    """

    def progress(event: str, data: dict) -> None:
        frame = {
            "seq": state.bus.next_seq() if state.bus else 0,
            "event": event,
            "data": data,
            "at": time.time(),
        }
        # The core calls this from a worker thread. call_soon_threadsafe is the hop.
        loop.call_soon_threadsafe(_offer, queue, frame)

    return progress


def _offer(queue: asyncio.Queue, frame: dict) -> None:
    try:
        queue.put_nowait(frame)
    except asyncio.QueueFull:  # pragma: no cover - 64 frames of backlog
        pass


def _sse(frame: dict) -> str:
    return f"event: {frame['event']}\ndata: {json.dumps(frame, ensure_ascii=False)}\n\n"


# -------------------------------------------------------------------- POST /ask
@app.post("/ask", dependencies=[Depends(model_slot)])
async def ask(body: AskRequest) -> dict:
    """One question, one answer, as data. The route a curl test talks to."""
    _model_guard()
    channel = body.channel if body.channel in CHANNELS else DEFAULT_CHANNEL
    bus = state.bus

    def progress(event: str, data: dict) -> None:
        if bus is not None:
            # Fires on the core's worker thread. publish() makes the hop onto the loop.
            bus.publish(event, data)

    # to_thread, not a direct call: core.answer blocks, and blocking on the event loop
    # stops every websocket and every other request from making progress.
    result = await asyncio.to_thread(_run_answer, body.q.strip(), channel, progress)
    _touch_followup(result)
    return result.to_dict()


# ------------------------------------------------------------- POST /ask/stream
@app.post("/ask/stream")
async def ask_stream(body: AskRequest) -> StreamingResponse:
    """Server-Sent Events: state and hit counts as they happen, then the answer.

    Deliberately not a bus subscription -- see _progress_bridge. The trade is that a
    stream is one-directional and needs no client-side protocol, which is what lets a
    plain fetch() in Step 4 consume it without a websocket.

    The slot cannot come from Depends() here. A dependency releases when the route
    returns, and this route returns a generator that has not done any of its work yet --
    the answer would start with its slot already given back to the pool. So the stream
    holds its own slot, acquired here and released in the generator's `finally`.
    """
    # Before the slot, so a service with no model says so at once instead of queuing
    # behind a stream that was never going to produce an answer.
    _model_guard()
    channel = body.channel if body.channel in CHANNELS else DEFAULT_CHANNEL
    await acquire_slot()

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue(maxsize=128)

    # The slot is taken here, before the generator exists. An unstarted async generator
    # never runs its `finally`, so the release cannot live only inside it -- one flag, one
    # owner, whichever path gets there first.
    released = False

    def release() -> None:
        nonlocal released
        if not released:
            released = True
            state.slot().release()

    async def events():
        worker = asyncio.create_task(
            asyncio.to_thread(_run_answer, body.q.strip(), channel, _progress_bridge(loop, queue))
        )
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(queue.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    if worker.done():
                        while not queue.empty():
                            yield _sse(queue.get_nowait())
                        break
                    # A comment frame. Keeps a proxy or a browser from deciding this
                    # connection is idle and closing it while the model is still thinking.
                    yield ": thinking\n\n"
                    continue
                yield _sse(frame)

            result = await worker
            yield _sse({"seq": state.bus.next_seq(), "event": "done", "data": result.to_dict()})
        except Exception as exc:
            # We catch everything so the stream carries the error instead of just dying.
            error_data = {
                "seq": state.bus.next_seq() if state.bus else 0,
                "event": "error",
                "data": {"message": str(exc)},
            }
            yield _sse(error_data)
        finally:
            # Runs on the normal end, on an exception mid-stream, and on the client
            # hanging up (Starlette closes the generator, which throws here).
            release()
            if not worker.done():
                # The client went away. The answer finishes anyway -- it is already paid
                # for, and dropping it would throw away a retrieval and a model call.
                worker.cancel()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------- POST /voice
@app.post("/voice")
async def voice(
    file: UploadFile = File(...),
    channel: str = DEFAULT_CHANNEL,
    require_wake: bool = True,
) -> dict:
    """A clip in, a wake decision and an answer out.

    Same order as the overlay's hands-free loop, on purpose: transcribe, then
    looks_like_speech, then the follow-up window, then find_wake. If the browser applied
    those in a different order the two doors would disagree about whether you addressed
    Helios, and "it worked in the overlay" would be the whole bug report.

    The gate runs server-side so there is one truth about it -- including the follow-up
    window, which is now server state rather than one loop's local variable.

    No model slot is held during transcription. The slot is taken after the wake gate
    passes, because transcribing a clip is not answering a question, and a clip that gets
    ignored should not have cost anyone a place in the answer queue.
    """
    core = state.require_core()
    audio = await file.read(MAX_WAV_BYTES + 1)
    if not audio:
        raise HTTPException(400, "empty upload")
    if len(audio) > MAX_WAV_BYTES:
        raise HTTPException(413, f"clip too large: {MAX_WAV_BYTES} bytes is the cap (~60s of speech)")

    try:
        samples = wav_to_samples(audio)
    except Exception as exc:  # noqa: BLE001 -- wave.error is not worth enumerating here
        raise HTTPException(
            400,
            f"not readable as WAV: {exc}. Need 16 kHz mono, 16-bit PCM.",
        ) from None
    if samples.size == 0:
        raise HTTPException(400, "WAV contained no frames")

    bus = state.bus
    channel = channel if channel in CHANNELS else DEFAULT_CHANNEL

    def publish(event: str, data: dict) -> None:
        if bus is not None:
            bus.publish(event, data)

    publish("state", {"state": "THINKING"})
    publish("activity", {"message": "transcribing uploaded clip"})

    # Whisper is blocking, and it is the biggest single cost in this route. One model, so
    # one clip at a time -- the lock is what makes that true rather than a hope.
    async with state.transcribing():
        transcript = await asyncio.to_thread(core.transcribe, audio)

    if not transcript:
        publish("state", {"state": "STANDBY"})
        return {"woke": False, "reason": "no transcript", "transcript": "", "answer": None}

    woke, reason = True, ""
    query = transcript

    if not looks_like_speech(transcript):
        publish("state", {"state": "STANDBY"})
        publish("activity", {"message": "unreadable audio -- ignored"})
        return {"woke": False, "reason": "unreadable audio", "transcript": transcript, "answer": None}

    in_followup = time.monotonic() < state.followup_until
    if not require_wake:
        query = transcript
    elif in_followup:
        woke, query = True, transcript
        reason = "follow-up window"
    else:
        woke, query = find_wake(transcript)
        if not woke:
            reason = "not addressed to helios"

    publish("transcript", {"query": transcript, "intent": "voice", "woke": woke})

    if not woke:
        publish("state", {"state": "STANDBY"})
        publish("activity", {"message": "not addressed to helios -- ignored"})
        return {
            "woke": False,
            "reason": reason,
            "transcript": transcript,
            "answer": None,
        }

    def progress(event: str, data: dict) -> None:
        publish(event, data)

    # The slot is taken here and nowhere earlier.
    await acquire_slot()
    try:
        result = await asyncio.to_thread(_run_answer, query, channel, progress)
    finally:
        state.slot().release()
    _touch_followup(result)

    return {
        "woke": True,
        "reason": reason or "wake word",
        "transcript": transcript,
        "query": query,
        "followup_open": FOLLOWUP_SECONDS,
        "answer": result.to_dict(),
    }


# -------------------------------------------------------------------- POST /tts
@app.post("/tts")
async def tts(body: TtsRequest) -> StreamingResponse:
    """mp3 bytes for an answer, so the browser can play it instead of the server speaking."""
    core = state.require_core()
    try:
        audio = await asyncio.to_thread(core.synthesize, body.text)
    except Exception as exc:  # noqa: BLE001 -- edge-tts reaches Microsoft's servers
        raise HTTPException(502, f"synthesis failed: {exc}") from None
    if not audio:
        raise HTTPException(400, "nothing to synthesize")

    return StreamingResponse(
        iter([audio]),
        media_type="audio/mpeg",
        headers={"Content-Length": str(len(audio))},
    )


# ---------------------------------------------------------------------- corpus
def _safe_papers_path(name: str) -> Path:
    """Resolve a name into papers/ and refuse anything that tries to climb out of it."""
    clean = Path(name).name  # drops any directories in the supplied name
    if not clean or clean in {".", ".."}:
        raise HTTPException(400, "bad file name")
    target = (PAPERS_DIR / clean).resolve()
    if target.parent != PAPERS_DIR.resolve():
        raise HTTPException(400, "path escapes the papers directory")
    return target


@app.post("/upload")
async def upload(file: UploadFile = File(...), reindex: bool = True) -> dict:
    """Drop a PDF into papers/ and index it.

    Uploads land in papers/ rather than a separate uploads directory because there is
    then exactly one corpus, and `index` (spoken or via the API) still means "rescan the
    one folder you can see on disk". Two corpora is two things to keep straight.
    """
    core = state.require_core()
    target = _safe_papers_path(file.filename or "upload.pdf")
    if target.suffix.lower() != ".pdf":
        raise HTTPException(400, "only PDF files are accepted")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"file too large: {MAX_UPLOAD_BYTES} bytes is the cap")

    replaced = target.exists()
    await anyio.Path(target).write_bytes(data)  # a 25 MB write is not something to do on the loop

    async with state.mutation_lock:
        try:
            chunks = await asyncio.to_thread(core.index_file, target)
        except Exception as exc:  # noqa: BLE001 -- a bad PDF should not take the process with it
            await anyio.Path(target).unlink(missing_ok=True)
            raise HTTPException(422, f"could not index {target.name}: {exc}") from None

        if chunks == 0:
            # No extractable text: almost always a scanned PDF with no text layer.
            # Rejected uploads are deleted rather than left in papers/, or the next
            # /reindex would offer to index a file the UI never showed you.
            await anyio.Path(target).unlink(missing_ok=True)
            raise HTTPException(
                422,
                f"{target.name}: no extractable text. If it is a scan it needs OCR first.",
            )

        stats = await asyncio.to_thread(core.stats)

    if state.bus is not None:
        state.bus.publish("stats", {"documents": stats["documents"], "chunks": stats["chunks"]})
        state.bus.publish("activity", {"message": f"indexed {target.name} ({chunks} chunks)"})

    return {"source": target.name, "chunks": chunks, "replaced": replaced, "stats": stats}


@app.get("/corpus")
async def corpus() -> dict:
    """What is in the library, including a PDF whose text came out empty.

    The union matters: ChromaDB knows the sources that have chunks, papers/ knows the files
    that are on disk. Reporting only the first hides a file you just dropped; reporting
    only the second hides a file you indexed and then moved by hand.
    """
    core = state.require_core()
    files, corpus_stats = await asyncio.to_thread(lambda: (core.corpus(), core.stats()))
    return {"files": files, "stats": corpus_stats, "papers_dir": str(PAPERS_DIR)}


@app.delete("/corpus/{filename}")
async def delete_source(filename: str, confirm: bool = False) -> dict:
    """Delete a paper's chunks, and the file, so a later re-index cannot resurrect it.

    Deleting only from ChromaDB would leave the PDF in papers/, and the next `index`
    would put every chunk straight back. The file goes too, which is why this is gated on
    confirm: it is the one route in this API that removes something you cannot undo.
    """
    # The refusal comes before any lock or queue: a request that is not going to happen
    # should not have to wait behind an answer to be told no.
    if not confirm:
        raise HTTPException(400, "deleting a paper is destructive -- resend with confirm=true")

    core = state.require_core()
    name = Path(filename).name
    target = _safe_papers_path(name)

    def _remove() -> bool:
        known = {entry["source"] for entry in core.corpus()}
        if name not in known:
            raise HTTPException(404, f"{name} is not indexed")
        core.remove_source(name)
        if target.exists():
            target.unlink()
            return True
        return False

    async with state.mutation_lock:
        removed_file = await asyncio.to_thread(_remove)
        stats = await asyncio.to_thread(core.stats)

    if state.bus is not None:
        state.bus.publish("stats", {"documents": stats["documents"], "chunks": stats["chunks"]})
        state.bus.publish("activity", {"message": f"removed {name}"})

    return {"removed": name, "removed_file": removed_file, "stats": stats}


@app.post("/reindex")
async def reindex() -> dict:
    """Rescan papers/. Safe to re-run: index_file drops a source's chunks before re-adding them.

    No model slot, for the same reason /voice does not hold one during Whisper. Re-indexing
    is SentenceTransformer work, not Ollama work, and a rescan of a large folder would sit
    on an answer slot long enough to look like the assistant stopped answering. It competes
    for CPU anyway, so mutation_lock keeps reindexes from racing each other; a search that
    lands mid-rescan reads a consistent snapshot from sqlite rather than a half-written one.
    """
    core = state.require_core()
    async with state.mutation_lock:
        results = await asyncio.to_thread(core.index_papers_dir)
        stats = await asyncio.to_thread(core.stats)
    if state.bus is not None:
        state.bus.publish("stats", {"documents": stats["documents"], "chunks": stats["chunks"]})
        state.bus.publish("activity", {"message": f"reindexed {len(results)} file(s)"})
    return {"indexed": results, "stats": stats}


# ------------------------------------------------------------- history and stats
MAX_HISTORY_ITEMS = 500  # HistoryStore.MAX_ROWS: the whole table a client can ask for


@app.get("/history")
async def history(limit: int = 50) -> dict:
    """Newest answers first. `total` is the whole table, not the page."""
    if state.history is None:
        raise HTTPException(503, "history store is not ready")
    # Clamped rather than trusted: limit is a number a URL can carry, and a store that is
    # asked for 10_000_000 rows should not be asked for 10_000_000 rows.
    limit = max(1, min(limit, MAX_HISTORY_ITEMS))
    items, total = await asyncio.to_thread(
        lambda: (state.history.recent(limit), state.history.count())
    )
    return {"items": items, "total": total, "limit": limit}


@app.delete("/history")
async def clear_history(confirm: bool = False) -> dict:
    # No model slot here, deliberately, and the confirm check comes before any admission
    # control: a request that is going to be refused anyway should not have to queue for
    # one, and this route touches sqlite, not the model.
    if not confirm:
        raise HTTPException(400, "clearing history is destructive -- resend with confirm=true")
    if state.history is None:
        raise HTTPException(503, "history store is not ready")
    return {"removed": await asyncio.to_thread(state.history.clear)}


@app.get("/stats")
async def stats() -> dict:
    core = state.require_core()
    corpus_stats = await asyncio.to_thread(core.stats)
    return {
        **corpus_stats,
        # config.py is the one place a model name is written. Reading it from an env var
        # here would put a second name in play, which is what Step 1 existed to remove.
        "model": OLLAMA_MODEL,
        "uptime_seconds": round(time.time() - state.started_at, 1),
        "clients": state.bus.client_count if state.bus else 0,
        "model_slots_total": MODEL_SLOTS,
        # anyio.Semaphore.value is slots *remaining*. A reader should not have to know
        # that, so the key says "free" and the value means free.
        "model_slots_free": state.slot().value,
        "events_dropped": state.bus.dropped if state.bus else 0,
        "history_items": state.history.count() if state.history else 0,
        "followup_open": max(0.0, round(state.followup_until - time.monotonic(), 1)),
        "voice_enabled": core.stt is not None,
        # Where the model is and whether it answered the door. A page that cannot ask a
        # question should be able to say why, in the same call that gave it the other tiles.
        "model_url": OLLAMA_URL,
        "model_reachable": state.model_probe.get("reachable", False),
        # Which dialect that URL speaks. A reader debugging a 503 needs to know whether
        # the URL is missing a Bearer key or the endpoint is missing the path.
        "model_provider": MODEL_PROVIDER,
    }


@app.get("/healthz")
async def healthz() -> dict:
    """Reachability check for Step 6: from the phone, this is the first thing you hit."""
    return {"ok": state.core is not None, "service": "helios", "port": PORT}


# ---------------------------------------------------------------- WS /events
@app.websocket("/events")
async def events(websocket: WebSocket) -> None:
    """Every core progress event, live, to every client.

    The overlay in Step 3 subscribes here and stops owning an engine. A browser subscribes
    here to see what the other one asked. Frames are the same dicts the progress callback
    received, wrapped with a sequence number so a client can tell that it missed some.
    """
    bus = state.bus
    assert bus is not None  # the lifespan handler built it before the first request
    await websocket.accept()
    queue = bus.subscribe()

    async def pump() -> None:
        while True:
            frame = await queue.get()
            try:
                await websocket.send_text(json.dumps(frame, ensure_ascii=False))
            except (RuntimeError, WebSocketDisconnect):
                # The socket is gone mid-send. The receive loop below notices the same
                # disconnect a moment later and unwinds both tasks; swallowing here keeps
                # an unread task exception out of the log.
                return

    async def heartbeat() -> None:
        # Silence is indistinguishable from a dead connection at the proxy layer, so
        # clients get something every few seconds even when HELIOS has nothing to say.
        #
        # This is a loop-task sleeping with asyncio.sleep, not a thread sleeping with
        # time.sleep. A task parked in time.sleep cannot be cancelled -- the sleep is not
        # an await point -- so ticker.cancel() below would return while the thread carried
        # on publishing to a bus that had already forgotten this client.
        while True:
            await asyncio.sleep(HEARTBEAT_SECONDS)
            bus.publish("heartbeat", {"dropped": bus.dropped, "clients": bus.client_count})

    sender = asyncio.create_task(pump())
    ticker = asyncio.create_task(heartbeat())
    try:
        while True:
            # Nothing is expected from clients yet; receiving keeps the connection live
            # and lets a client close it cleanly instead of being dropped.
            message = await websocket.receive_text()
            if message == "ping":
                await websocket.send_text(json.dumps({"event": "pong", "seq": bus.next_seq()}))
    except WebSocketDisconnect:
        pass
    finally:
        # Unsubscribe first: a queue nobody owns should not collect frames while the
        # tasks are being unwound.
        bus.unsubscribe(queue)
        sender.cancel()
        ticker.cancel()


# Static page lands in Step 4. Mounted last so every API route above keeps priority.
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/static/index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
