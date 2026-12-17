"""Playback: take mp3 bytes and make sound, and nothing else.

Split out in Step 3 because the two halves of "Helios speaks" now have different owners.
Synthesis belongs to the server (POST /tts returns the bytes); playback belongs to
whichever client is sitting in front of the speakers. The overlay plays. A browser plays
its own copy in an <audio> tag. The server never plays anything, because the machine
running the service is not necessarily the machine you are listening to.

pygame rather than Qt multimedia: checked against this venv, PySide6 6.12's QAudioOutput
has no setSource() and QMediaPlayer wants a device path or URL rather than a byte
string, so feeding it bytes means writing a temp file anyway. pygame.mixer.music is
already the path this project has used since Stage 6, and it is already proven here.

pygame is imported inside play(), not at module import. A machine with no audio device
should fail when it is asked to make sound, not when something imports it.
"""
from __future__ import annotations

import os
import tempfile

# Generous ceiling, not a guess about answer length: MAX_TOKENS is 420 for the web
# channel, and edge-tts renders at roughly 3-4 tokens per second of audio. A 200-token
# spoken answer is about a minute. The loop is bounded so a mixer that never reports
# idle cannot hang the caller forever -- the old speak() could, and the caller had no way
# out except killing the process.
MAX_PLAY_SECONDS = 180.0


class PlaybackUnavailable(RuntimeError):
    """No audio device, or the mixer would not start. Carries the reason."""


def play(mp3_bytes: bytes, wait: bool = True) -> None:
    """Play mp3 bytes on this machine's speakers. Blocks until finished when wait=True.

    Raises PlaybackUnavailable if this machine cannot play. The caller decides whether
    that is a log line or a fatal error -- main.py treats it as a log line, because a
    lost voice should not stop a research assistant from answering.
    """
    if not mp3_bytes:
        return

    try:
        import pygame
    except ImportError as exc:
        raise PlaybackUnavailable(f"pygame is not installed: {exc}") from exc

    try:
        pygame.mixer.init()
    except Exception as exc:  # noqa: BLE001 -- pygame.error covers a dozen device failures
        raise PlaybackUnavailable(f"audio device unavailable: {exc}") from exc

    # music.load() takes a path, not bytes. The bytes get a temporary home for the
    # length of the playback, local to this call, so two answers never fight over one
    # filename.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
        fp.write(mp3_bytes)
        path = fp.name

    try:
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()

        if not wait:
            return

        deadline = pygame.time.get_ticks() + MAX_PLAY_SECONDS * 1000
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
            if pygame.time.get_ticks() > deadline:
                pygame.mixer.music.stop()
                break
        pygame.mixer.music.unload()
    except PlaybackUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 -- a corrupt or undecodable clip
        raise PlaybackUnavailable(f"could not play the answer: {exc}") from exc
    finally:
        if os.path.exists(path):
            os.remove(path)


if __name__ == "__main__":
    from src.tts_engine import TTSEngine

    try:
        play(TTSEngine().synthesize("Helios playback path online."))
        print("played OK")
    except PlaybackUnavailable as exc:
        print(f"playback failed: {exc}")
