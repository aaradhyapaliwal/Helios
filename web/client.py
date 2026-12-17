"""Step 3: the client side of the HELIOS web service.

Qt-free on purpose. Everything here is plain HTTP plus a websocket, so the overlay, a
test script and (later) any other Python front end all talk to the server through the
same door. `main.py` is the only consumer today.

Why a sync websocket rather than asyncio: the overlay's GUI thread owns the Qt event
loop and cannot host a second one. `websockets.sync.client` is a real blocking client
that runs on an ordinary thread, and its frames are handed straight to a callback --
which is the same shape the old `core.answer(progress=...)` callback had, so the overlay
code that consumed those events barely changes.

Why the client does not decide anything: the wake gate, the follow-up window, retrieval
and the model all live on the server. This file moves bytes and reports what came back.
It has no opinion about whether "helios" was said.
"""
from __future__ import annotations

import json
import os
import threading
import time

import httpx

# Loopback by default. Set HELIOS_BASE_URL to point the overlay at another machine,
# which is what Step 6 (Tailscale) will need. The app itself still has no authentication
# because it is meant to sit behind Tailscale, so this URL is a reachability setting,
# not a credential.
BASE_URL = os.environ.get("HELIOS_BASE_URL", "http://127.0.0.1:5178")

# An answer is Ollama on CPU: brain.py itself allows 120s. Matching it here means the
# client never gives up before the server has, which is the only ordering that makes a
# timeout message mean something. Connect is short, because "not running" should be
# reported in a second, not after a TCP retry cycle.
REQUEST_TIMEOUT = httpx.Timeout(120.0, connect=5.0)

# The server publishes `heartbeat` every HELIOS_HEARTBEAT seconds (default 5). Three
# missed heartbeats is a dead link, not a quiet one -- a server with nothing to say still
# has a heartbeat to send.
SILENCE_LIMIT = 15.0

RECONNECT_DELAYS = (1.0, 2.0, 4.0, 8.0, 10.0)


class ServerUnavailable(RuntimeError):
    """The service is not reachable, or refused, in a way the caller can print."""


class RequestRefused(RuntimeError):
    """The server answered with an error status. `.status_code` carries which one."""

    def __init__(self, status_code: int, detail: str, retry_after: float | None = None) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.retry_after = retry_after


def _ws_url(base_url: str) -> str:
    """http://host:port -> ws://host:port/ws endpoint appended by the caller."""
    if base_url.startswith("https://"):
        return "wss://" + base_url[len("https://") :]
    if base_url.startswith("http://"):
        return "ws://" + base_url[len("http://") :]
    raise ValueError(f"HELIOS_BASE_URL must start with http:// or https://, got {base_url!r}")


class HeliosClient:
    """One HTTP session and one websocket subscription, both pointed at the same service."""

    def __init__(self, base_url: str = BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(base_url=self.base_url, timeout=REQUEST_TIMEOUT)
        self.last_error = ""

    # ------------------------------------------------------------------ small GETs
    def healthz(self) -> dict:
        return self._get("/healthz")

    def stats(self) -> dict:
        """Corpus and service counts.

        Needed on every connect, not just the first one: the server publishes its boot
        `stats` frame once, at lifespan startup, and a client that connects afterwards
        never sees that frame. Without this pull the HUD boots with an empty corpus line
        until someone asks a question.
        """
        return self._get("/stats")

    # ---------------------------------------------------------------- answers
    def ask(self, q: str, channel: str = "voice") -> dict:
        """One question. Returns the Answer dict: text, intent, query, hits, sources, grounded."""
        return self._post_json("/ask", {"q": q, "channel": channel})

    def voice(self, wav: bytes, channel: str = "voice", require_wake: bool = True) -> dict:
        """Upload one captured clip. Returns woke / reason / transcript / answer.

        `channel` and `require_wake` are query parameters on the server, not form fields,
        so they go in `params` and not in the multipart body.
        """
        if not wav:
            raise ValueError("voice() needs WAV bytes; got none")
        try:
            response = self.http.post(
                "/voice",
                files={"file": ("utterance.wav", wav, "audio/wav")},
                params={"channel": channel, "require_wake": str(require_wake).lower()},
            )
        except httpx.HTTPError as exc:
            raise ServerUnavailable(f"cannot reach {self.base_url}: {exc}") from exc
        return self._unwrap(response)

    def tts(self, text: str) -> bytes:
        """The spoken form of an answer, as mp3 bytes. Nothing is played here."""
        if not text.strip():
            return b""
        try:
            response = self.http.post("/tts", json={"text": text})
        except httpx.HTTPError as exc:
            raise ServerUnavailable(f"cannot reach {self.base_url}: {exc}") from exc
        if response.is_error:
            detail = _detail_of(response)
            raise RequestRefused(response.status_code, f"tts failed: {detail}")
        return response.content

    # ------------------------------------------------------------- event stream
    def stream_events(
        self,
        on_frame,
        stop: threading.Event,
        on_connection=None,
    ) -> None:
        """Subscribe to /events and call on_frame(dict) per frame, until `stop`.

        Meant to run on its own thread. Reconnects forever on its own, because the whole
        point of Step 3 is that the overlay and the server are separate processes that
        start and stop independently -- a dropped connection is a normal Tuesday, not a
        crash.

        on_frame receives the server frame as-is: {"seq", "event", "data", "at"}. `data`
        is always present in the dict handed over, even for the `pong` reply, which the
        server sends without one.

        on_connection(bool) reports up/down so the caller can set OFFLINE and re-pull stats.
        """
        attempt = 0

        while not stop.is_set():
            try:
                self._read_events(on_frame, stop, on_connection)
                attempt = 0  # a clean end counts as a success, so backoff restarts
            except Exception as exc:  # noqa: BLE001 -- one except for every way a socket dies
                if stop.is_set():
                    return
                attempt += 1
                self.last_error = str(exc)
                delay = RECONNECT_DELAYS[min(attempt - 1, len(RECONNECT_DELAYS) - 1)]
                print(f"  [events] lost: {type(exc).__name__}: {exc}; retry in {delay:.0f}s")
                if on_connection is not None:
                    on_connection(False)
                # interruptible sleep: a quit should not wait out the backoff
                stop.wait(delay)

    def _read_events(self, on_frame, stop: threading.Event, on_connection) -> None:
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect

        url = _ws_url(self.base_url) + "/events"
        # open_timeout keeps a server that is down from stalling this thread; the
        # keepalive ping is the server's own health signal as well as ours.
        with connect(
            url,
            open_timeout=5,
            ping_interval=20,
            ping_timeout=10,
            max_size=1_000_000,
        ) as ws:
            self.last_error = ""
            print(f"  [events] subscribed to {url}")
            if on_connection is not None:
                on_connection(True)

            last_frame_at = time.monotonic()

            while not stop.is_set():
                try:
                    # timeout=1.0 so `stop` is checked every second: a websocket with
                    # nothing arriving must not sit in recv() through a quit.
                    raw = ws.recv(timeout=1.0)
                except TimeoutError:
                    if time.monotonic() - last_frame_at > SILENCE_LIMIT:
                        raise WebSocketException(
                            f"no frames for {SILENCE_LIMIT:.0f}s -- treating the link as dead"
                        ) from None
                    continue

                last_frame_at = time.monotonic()
                frame = _parse_frame(raw)
                if frame is None:
                    continue
                on_frame(frame)

    # ------------------------------------------------------------------ internals
    def _get(self, path: str) -> dict:
        try:
            response = self.http.get(path)
        except httpx.HTTPError as exc:
            raise ServerUnavailable(f"cannot reach {self.base_url}: {exc}") from exc
        return self._unwrap(response)

    def _post_json(self, path: str, payload: dict) -> dict:
        try:
            response = self.http.post(path, json=payload)
        except httpx.HTTPError as exc:
            raise ServerUnavailable(f"cannot reach {self.base_url}: {exc}") from exc
        return self._unwrap(response)

    def _unwrap(self, response: httpx.Response) -> dict:
        """Turn a status code into an exception a caller can print, once.

        The 503 case matters most: the server holds MODEL_SLOTS answers and says so, with
        a Retry-After header. Passing that through keeps the overlay honest about *why* it
        did not get an answer, instead of reporting a generic failure.
        """
        if response.is_error:
            detail = _detail_of(response)
            retry_after = None
            header = response.headers.get("retry-after")
            if header:
                try:
                    retry_after = float(header)
                except ValueError:
                    retry_after = None
            raise RequestRefused(response.status_code, detail, retry_after)
        try:
            return response.json()
        except ValueError as exc:
            raise ServerUnavailable(f"{self.base_url}{response.url.path} returned no JSON") from exc


def _detail_of(response: httpx.Response) -> str:
    """FastAPI's `detail`, or the body, or the status -- in that order."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:200] or f"HTTP {response.status_code}"
    if isinstance(body, dict):
        detail = body.get("detail")
        if isinstance(detail, str) and detail:
            return detail
        # pydantic validation errors arrive as a list of {loc, msg}
        if isinstance(detail, list) and detail:
            first = detail[0]
            where = ".".join(str(part) for part in first.get("loc", ()))
            return f"{where}: {first.get('msg', 'invalid request')}"
    return str(body)[:200]


def _parse_frame(raw) -> dict | None:
    """Decode one frame, tolerating anything that is not a HELIOS frame.

    `pong` has no `data` key, so `data` is defaulted here rather than at every reader.
    """
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
    try:
        frame = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(frame, dict):
        return None
    frame.setdefault("data", {})
    frame.setdefault("event", "")
    return frame


if __name__ == "__main__":
    # Smoke test: hit the service, print what it says, then watch events for 10 seconds.
    # Run with the server already up: python -m web.client
    client = HeliosClient()
    print("health:", client.healthz())
    stats = client.stats()
    print(
        f"corpus: {stats['documents']} documents / {stats['chunks']} chunks -- "
        f"{stats['model']} -- slots {stats['model_slots_free']}/{stats['model_slots_total']}"
    )

    stop = threading.Event()

    def show(frame: dict) -> None:
        print(f"  frame seq={frame['seq']} {frame['event']}: {frame['data']}")

    thread = threading.Thread(target=client.stream_events, args=(show, stop), daemon=True)
    thread.start()
    try:
        result = client.ask("What does Helios do?", channel="voice")
        print("answer:", result["text"][:120])
        time.sleep(6)
    except (ServerUnavailable, RequestRefused) as exc:
        print(f"  [client] {exc}")
    finally:
        stop.set()
        time.sleep(0.2)
