"""H.E.L.I.O.S. -- the overlay. A client of the web service, not an engine.

    python -m web.app             the service (do this first, in another window)
    python main.py                hands-free: say "helios", then the question
    python main.py --ptt          push-to-talk: press Enter, then speak
    python main.py --text         typed mode, mic never opens
    python main.py --text --no-hud  typed mode without the overlay

From Step 3 this file owns two things: the microphone (capture only) and the
overlay. It builds no engine, holds no wake gate, and opens no ChromaDB client --
because the service already holds all three, and chromadb.PersistentClient cannot
be opened by two processes at once. What used to be "core.answer()" is now
POST /ask; what used to be "core.transcribe() + find_wake()" is POST /voice, which
makes that decision in exactly one place so the overlay and the browser cannot
disagree about whether "helios" was said.

Two rules keep this honest:

  * HTTP responses drive what the loop does. A question goes out, an answer comes
    back, that answer is what gets spoken.
  * Websocket frames drive what you see. /events carries every client's work, so
    the pill, the hit count and the log follow the frames, but the overlay never
    speaks because of one -- otherwise it would read the browser's questions aloud.

The overlay still sets its own trailing STANDBY: the core emits THINKING and has
no idea when the client has finished playing the speech.
"""
from __future__ import annotations

import sys
import threading

from src.audio_listener import AudioListener
from src.config import FOLLOWUP_WINDOW_SECONDS
from web.client import HeliosClient, RequestRefused, ServerUnavailable

# Windows hands stdout the console codepage (cp1252), which has no 🔊 and none of the
# math a paper might quote. On the interactive console that is fine, because Windows
# Terminal runs UTF-8 anyway; the moment stdout is a pipe or a file -- a log, a redirect,
# a web server -- print() raises on the first unencodable character. speak() prints a
# 🔊 before it synthesizes, so the exception landed in say()'s except clause and the
# answer was reported as a TTS failure while no TTS was ever attempted. Replacing on
# encode keeps the text instead of the crash.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):  # a stream that is not a TextIOWrapper
        pass


def _msvcrt_or_none():
    """msvcrt on Windows, None elsewhere. Windows-only, so guard it.

    msvcrt.kbhit() also does not see stdin that was piped in, which is why the
    hands-free quit keys are a Windows convenience, not the contract. Closing the
    HUD is the way that works everywhere.
    """
    try:
        import msvcrt
    except ImportError:
        return None
    return msvcrt


class Helios:
    def __init__(self, hud=None, bridge=None, mic: bool = True) -> None:
        print("HELIOS boot ...")
        self.hud = hud
        self.bridge = bridge

        self.client = HeliosClient()
        self._stop = threading.Event()

        # Which state, if any, the pill currently describes because of *this* client's own
        # work. Frames carry one `state` shared by every client, so while this overlay is
        # capturing or talking the pill belongs to it, not to a stranger's question.
        # Read on the event thread, written on the loop thread -- hence a lock.
        self._own_state: str | None = None
        self._own_lock = threading.Lock()

        # The mic exists only for the modes that capture it. Building an AudioListener
        # opens no device (that happens on calibrate/listen), but typed mode has no use
        # for one, and a listener nobody captures with is a thing that can be left open.
        self.listener = AudioListener(level_callback=self.hud_level) if mic else None

        self.set_state("OFFLINE")
        self.hud_log("connecting to the service")
        # hud_say, not say(): nothing has been synthesized and the service may not be
        # up yet, so the greeting is text on the card rather than speech.
        self.hud_say("", f"Looking for HELIOS at {self.client.base_url} ...")

        # The event thread never touches a Qt object -- it only emits bridge signals,
        # which is why this is safe to start from the GUI thread's worker.
        threading.Thread(
            target=self.client.stream_events,
            args=(self.on_frame, self._stop, self._on_connection),
            name="helios-events",
            daemon=True,
        ).start()

    def close(self) -> None:
        """Stop the event thread and release the mic, in that order."""
        self._stop.set()
        if self.listener is not None:
            self.listener.stop()

    def recalibrate(self) -> None:
        """Re-read the room's ambient noise. Do this while nobody is speaking."""
        if self.listener is None:
            print("  [no mic in this mode -- nothing to calibrate]")
            return
        self.listener.calibrate()
        print(f"  [mic] {self.listener.report()}")
        print("  [mic recalibrated -- speak normally now]")

    # ------------------------------------------------------------- HUD helpers
    def _paint(self, state: str) -> None:
        if self.bridge is not None:
            self.bridge.stateChanged.emit(state)

    def set_state(self, state: str) -> None:
        """Paint the pill, and release any claim this client held on it.

        Called by the loop, which is the only place that knows what this card is doing.
        Frame-driven painting goes through _apply_frame_state instead.
        """
        with self._own_lock:
            self._own_state = None
        self._paint(state)

    def own_state(self, state: str) -> None:
        """Paint a state that describes *this* client, and hold the pill for it.

        LISTENING, THINKING and SPEAKING here mean this overlay is capturing, asking or
        talking. While the claim stands, `state` frames about anybody else's question are
        ignored -- see _apply_frame_state. A later set_state() from the loop releases it.
        """
        with self._own_lock:
            self._own_state = state
        self._paint(state)

    def _apply_frame_state(self, state: str) -> None:
        """Paint a state that came off the bus, unless this client is busy.

        Every client shares one `state` value on the bus, and frames arrive on the event
        thread -- after, during, or before the HTTP call that started the work they
        describe. So a frame must never overrule what this card knows about itself: a
        foreign THINKING mid-sentence would turn a gold SPEAKING pill violet, and a
        foreign STANDBY would turn it blue while the mic is still open. While idle, obey.
        """
        with self._own_lock:
            if self._own_state is not None:
                return
        self._paint(state)

    def set_stats(self, documents: int, chunks: int) -> None:
        if self.bridge is not None:
            self.bridge.statsChanged.emit(documents, chunks)

    def set_hits(self, count: int) -> None:
        if self.bridge is not None:
            self.bridge.hitsChanged.emit(count)

    def set_source(self, source: str) -> None:
        if self.bridge is not None:
            self.bridge.sourceChanged.emit(source)

    def hud_say(self, you: str, helios: str) -> None:
        if self.bridge is not None:
            self.bridge.transcriptChanged.emit(you, helios)

    def hud_log(self, message: str) -> None:
        if self.bridge is not None:
            self.bridge.activityLogged.emit(message)

    def hud_level(self, level: float) -> None:
        if self.bridge is not None:
            self.bridge.levelReported.emit(level)

    # ------------------------------------------------------------- the frames
    def on_frame(self, frame: dict) -> None:
        """One bus frame. Runs on the event thread -- emits signals, touches no Qt object.

        Only the visual half lives here. The answer frame also paints the reply, because
        the same frame reaches every client and each of them should show what was asked;
        it does not speak, because the question may have been typed into the browser.

        `state` is the one frame this client does not simply obey. Every client shares one
        `state` value on the bus, and this overlay is also a participant: while it is
        capturing audio or playing speech, its own pill knows better than a frame about
        another client's question. Frames arrive on a different thread from the HTTP call
        that started this ask, so obeying them is a coin toss about ordering -- and a lost
        toss is a pill stuck violet mid-sentence. See _apply_frame_state.
        """
        event = frame.get("event", "")
        data = frame.get("data", {})

        if event == "state":
            self._apply_frame_state(data.get("state", "STANDBY"))
        elif event == "stats":
            self.set_stats(data.get("documents", 0), data.get("chunks", 0))
        elif event == "hits":
            self.set_hits(data.get("count", 0))
        elif event == "source":
            self.set_source(data.get("source", ""))
        elif event == "activity":
            self.hud_log(data.get("message", ""))
        elif event == "transcript":
            self.hud_say(data.get("query", ""), "...")
        elif event == "answer":
            # Grounded answers get a source line even when retrieval found nothing.
            sources = data.get("sources") or []
            self.set_source(sources[0] if sources else "no indexed context")
            self.hud_say(data.get("query", ""), data.get("text", ""))
            # The loop sets STANDBY once it has played the speech; doing it here would
            # flip the pill off mid-sentence for this client's own answer.

    def _on_connection(self, connected: bool) -> None:
        """Called by the event thread on connect and on loss.

        The bus is a firehose, not a snapshot: the boot `stats` frame is published once
        at lifespan startup and never replayed, so a client that connects afterwards --
        or reconnects after a restart -- would otherwise show whatever the card last
        held. This is the pull.
        """
        if not connected:
            self.hud_log("service unreachable -- retrying")
            self.set_state("OFFLINE")
            return

        self.hud_log("connected")
        try:
            stats = self.client.stats()
        except Exception as exc:  # noqa: BLE001 -- a failed pull is not a failed link
            self.hud_log(f"stats pull failed: {exc}")
        else:
            self.set_stats(stats.get("documents", 0), stats.get("chunks", 0))
            # Printed as well as painted: the terminal modes have no card, and the old
            # boot line told you the corpus was there. It still matters -- the service
            # may be up with an empty corpus.
            print(f"  [service] {stats.get('documents', 0)} documents / "
                  f"{stats.get('chunks', 0)} chunks -- {stats.get('model', '?')}")
        self.set_state("STANDBY")

    def handle(self, spoken: str) -> str:
        """Ask the service. Returns the intent so the caller can act on it.

        The progress frames that paint the HUD arrive on the event thread while this
        blocks; all this function gets back is the finished answer.
        """
        self.own_state("THINKING")
        try:
            result = self.client.ask(spoken, channel="voice")
        except RequestRefused as exc:
            print(f"  [refused: {exc}]")
            self.hud_log(f"refused: {exc}")
            self.set_state("STANDBY")
            return "error"
        except ServerUnavailable as exc:
            print(f"  [service unreachable: {exc}]")
            self.hud_log("service unreachable")
            self.set_state("OFFLINE")
            return "error"

        intent = result.get("intent", "")

        if intent == "quit":
            # quit is a value, not a shutdown: the overlay is one of several clients,
            # and closing it because somebody typed "quit" into the browser would be
            # the overlay deciding for the service.
            return intent

        if intent == "research":
            for hit in result.get("hits", []):
                print(f"    [{hit['source']} p{hit['page']} relevance {hit['score']:.2f}]")

        self.say(result.get("query", spoken), result.get("text", ""))
        return intent

    def say(self, you: str, text: str) -> None:
        """Synthesize on the service, play locally, then release the pill.

        No hud_say here: the answer frame paints the reply for every client, this one
        included. Speaking, though, is this client's decision -- a frame would make the
        overlay read out questions typed into the browser.
        """
        from src.speaker import PlaybackUnavailable, play

        print(f"\nhelios > {text}\n")
        if not text.strip():
            self.set_state("STANDBY")
            return

        self.own_state("SPEAKING")
        self.hud_log("speaking")
        try:
            play(self.client.tts(text))
        except PlaybackUnavailable as exc:
            print(f"  [no audio for playback: {exc}]")
            self.hud_log("tts failed")
        except Exception as exc:  # noqa: BLE001 -- a lost download must not kill the loop
            print(f"  [tts unavailable: {exc}]")
            self.hud_log("tts failed")
        self.set_state("STANDBY")

    # ------------------------------------------------------------- Stage 1 + 2
    def listen_once(self) -> dict | None:
        """Capture one utterance; the service transcribes, wake-gates and answers it.

        Returns the service's reply so the caller can act on its intent, or None when
        there was nothing to ask.
        """
        if self.listener is None:
            return None
        print("  [LISTENING] speak now, then pause ...")
        self.own_state("LISTENING")
        self.hud_log("listening")
        wav_bytes = self.listener.listen(timeout=8.0)
        if not wav_bytes:
            print("  [no speech detected]")
            self.hud_log("no speech -- try 'c' to recalibrate")
            self.set_state("STANDBY")
            return None

        print(f"  [captured {len(wav_bytes) / 32000:.1f}s -- sending to the service]")
        self.own_state("THINKING")
        self.hud_log("transcribing")
        try:
            # require_wake=False: push-to-talk is an explicit act, the same way Enter
            # is. The wake word only guards the always-listening mode.
            result = self.client.voice(wav_bytes, channel="voice", require_wake=False)
        except RequestRefused as exc:
            print(f"  [refused: {exc}]")
            self.hud_log(f"refused: {exc}")
            self.set_state("STANDBY")
            return None
        except ServerUnavailable as exc:
            print(f"  [service unreachable: {exc}]")
            self.hud_log("service unreachable")
            self.set_state("OFFLINE")
            return None

        text = result.get("transcript") or ""
        if not text:
            print("  [whisper returned nothing]")
            self.hud_log("transcription empty")
            self.set_state("STANDBY")
            return None

        print(f"  [you said] {text}")
        answer = (result.get("answer") or {}).get("text", "")
        self.say(result.get("query", text), answer)
        return result

    # ------------------------------------------------------------ hands-free loop
    def run_handsfree(self) -> None:
        """Continuous mic: capture utterances, post each one, honour the service's verdict.

        The wake word and the follow-up window are decided by the service, not here.
        That is the point of Step 3: src/wake_gate.py runs in web/app.py only, so this
        loop and the browser cannot disagree about whether "helios" was said. What this
        loop still decides is when it is listening, and it holds capture off while it
        speaks so it never hears its own voice.

        Type 'q' to quit or 'c' to recalibrate between utterances.
        """
        if self.listener is None:
            print("  [hands-free needs the mic, which this mode did not open]")
            return

        msvcrt = _msvcrt_or_none()

        print(
            "  [HANDS-FREE] Say 'helios ...' to ask. "
            f"Follow-ups within {FOLLOWUP_WINDOW_SECONDS:.0f}s need no wake word. "
            + ("Type 'q' to quit, 'c' to recalibrate." if msvcrt else "Close the HUD to quit.")
        )
        self.hud_log("hands-free active")

        try:
            for wav_bytes in self.listener.stream_utterances():
                if self._stop.is_set():
                    return
                if msvcrt is not None:
                    while msvcrt.kbhit():
                        key = msvcrt.getwch()
                        if key in {"q", "Q"}:
                            print("\n  [quit requested]")
                            return
                        if key in {"c", "C"}:
                            print("\n  [recalibrate]")
                            self.recalibrate()
                            self.set_state("STANDBY")
                            self.hud_log("recalibrated")

                self.own_state("THINKING")
                self.hud_log("transcribing")
                try:
                    result = self.client.voice(wav_bytes, channel="voice", require_wake=True)
                except RequestRefused as exc:
                    print(f"  [refused: {exc}]")
                    self.hud_log(f"refused: {exc}")
                    self.set_state("STANDBY")
                    continue
                except ServerUnavailable as exc:
                    print(f"  [service unreachable: {exc}]")
                    self.hud_log("service unreachable")
                    self.set_state("OFFLINE")
                    continue

                transcript = result.get("transcript") or ""
                if transcript:
                    print(f"  [you said] {transcript}")

                if not result.get("woke"):
                    # "not addressed", "unreadable audio" and "no transcript" all land
                    # here; the service names which, so the log says the same thing the
                    # browser would.
                    self.set_state("STANDBY")
                    self.hud_log(result.get("reason") or "not addressed to helios -- ignored")
                    continue

                answer = result.get("answer") or {}
                if answer.get("intent") == "quit":
                    return
                self.say(result.get("query", transcript), answer.get("text", ""))
                if result.get("followup_open"):
                    self.hud_log(f"follow-up window open ({FOLLOWUP_WINDOW_SECONDS:.0f}s)")
        finally:
            # Release the mic on the way out, however the loop ended.
            self.listener.stop()

    # ------------------------------------------------------------- loops
    def run_voice(self) -> None:
        """Push-to-talk: press Enter, speak, pause. Kept for noisy rooms."""
        while not self._stop.is_set():
            try:
                answer = input(
                    "  [STANDBY] Enter to speak · c to recalibrate mic · q to quit > "
                )
            except (EOFError, KeyboardInterrupt):
                print("\n  [standby]")
                return

            command = answer.strip().lower()
            if command in {"q", "quit"}:
                return
            if command in {"c", "calibrate", "recalibrate"}:
                self.recalibrate()
                continue

            result = self.listen_once()
            if result is None:
                continue
            if (result.get("answer") or {}).get("intent") == "quit":
                return

    def run_text(self) -> None:
        while not self._stop.is_set():
            try:
                spoken = input("  [STANDBY] you > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  [standby]")
                return
            if not spoken:
                continue
            if self.handle(spoken) == "quit":
                return


def run_with_hud(text_mode: bool, handsfree: bool) -> int:
    """Start the HUD on the GUI thread and the voice loop on a worker thread."""
    from PySide6 import QtCore, QtWidgets

    from src.hud import HeliosHUD
    from src.state_bridge import HeliosSignals

    app = QtWidgets.QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    hud = HeliosHUD()
    hud.show()

    bridge = HeliosSignals()
    bridge.stateChanged.connect(hud.set_state)
    bridge.statsChanged.connect(hud.set_stats)
    bridge.hitsChanged.connect(hud.set_hits)
    bridge.sourceChanged.connect(hud.set_source)
    bridge.transcriptChanged.connect(hud.say)
    bridge.activityLogged.connect(hud.log)
    bridge.levelReported.connect(hud.set_level)

    # The × on the card is the quit path that works regardless of where the
    # keyboard focus happens to be.
    helios_holder: dict[str, Helios] = {}

    def on_quit_requested() -> None:
        helios = helios_holder.get("helios")
        if helios is not None:
            # Both, and in this order: stop() ends the capture loop, close() ends the
            # event thread. Leaving the event thread running would keep this process
            # alive after the card is gone.
            helios._stop.set()
            helios.close()
        bridge.shutdown.emit()

    hud.quitRequested.connect(on_quit_requested)

    # The voice loop blocks on input(), so it must not run on the GUI thread.
    worker = QtCore.QThread()

    def run_loop() -> None:
        # The mic is built only for the modes that capture. --text never opens one.
        helios = Helios(hud=hud, bridge=bridge, mic=not text_mode)
        helios_holder["helios"] = helios
        try:
            if text_mode:
                helios.run_text()
            elif handsfree:
                helios.run_handsfree()
            else:
                helios.run_voice()
        finally:
            helios.close()
            bridge.shutdown.emit()

    worker.started.connect(run_loop)
    worker.start()

    def on_shutdown() -> None:
        QtCore.QTimer.singleShot(200, app.quit)

    bridge.shutdown.connect(on_shutdown)

    code = app.exec()
    worker.quit()
    worker.wait(2000)
    return code


if __name__ == "__main__":
    text_mode = "--text" in sys.argv
    # Hands-free is the product; --ptt is the escape hatch for a noisy room.
    handsfree = not text_mode and "--ptt" not in sys.argv
    use_hud = "--no-hud" not in sys.argv

    try:
        if use_hud:
            raise SystemExit(run_with_hud(text_mode, handsfree))
        helios = Helios(mic=not text_mode)
        try:
            if text_mode:
                helios.run_text()
            elif handsfree:
                helios.run_handsfree()
            else:
                helios.run_voice()
        finally:
            helios.close()
    except SystemExit:
        print("\nHELIOS shutting down.")
    except KeyboardInterrupt:
        print("\n  [interrupted]")
