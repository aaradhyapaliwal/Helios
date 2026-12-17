"""Stage 6: Text-to-Speech synthesis using edge-tts.

Synthesis and playback used to be one method, which meant the only way to get an
mp3 out of Helios was to play it on this machine's speakers. A browser needs the
bytes, not the sound, so the two are separate now: synthesize() returns bytes,
speak() plays them. speak() is unchanged from the outside.

From Step 3 the playback half lives in src/speaker.py, because the server synthesizes
(POST /tts) and the client plays. Keeping it in one place is the whole reason the split
exists -- so synthesize() is the only method this file owns, and the mixer dance happens
exactly once in the process, whoever is asking.

Synthesis is pure edge-tts, so a web server that only ever calls synthesize() never loads
SDL at all -- and a machine with no audio device fails at the point where that matters
(speak() reports it) instead of at import time, where it would take the whole process
down for a reason the request had nothing to do with.
"""
from __future__ import annotations

import asyncio
import os
import tempfile

import edge_tts

DEFAULT_VOICE = "en-US-ChristopherNeural"  # Deep, clean male voice
# Alternatives: "en-US-EricNeural", "en-GB-RyanNeural" (British), "en-US-JennyNeural" (female)


class TTSEngine:
    def __init__(self, voice: str = DEFAULT_VOICE) -> None:
        self.voice = voice

    async def _generate_audio_file(self, text: str, output_path: str) -> None:
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(output_path)

    def synthesize(self, text: str) -> bytes:
        """Render the answer to mp3 and return the bytes. No speakers involved."""
        if not text.strip():
            return b""

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            temp_filename = fp.name

        try:
            asyncio.run(self._generate_audio_file(text, temp_filename))
            with open(temp_filename, "rb") as handle:
                return handle.read()
        finally:
            if os.path.exists(temp_filename):
                os.remove(temp_filename)

    def speak(self, text: str) -> None:
        """Synthesize and play locally. Convenience for the demos at the bottom of this file.

        The overlay does not use this any more -- it calls POST /tts and src.speaker.play(),
        so the bytes come from the same door a browser uses. This is the path for a process
        that owns its own engine, which after Step 3 means only the __main__ demos here and
        in src/core.py.
        """
        from src.speaker import PlaybackUnavailable, play

        if not text.strip():
            return

        print(f"🔊 Helios speaking: {text[:60]}...")

        try:
            play(self.synthesize(text))
        except PlaybackUnavailable as exc:
            print(f"  [no audio for playback: {exc}]")


if __name__ == "__main__":
    tts = TTSEngine()
    tts.speak("Helios system online. All research sub-systems operational.")
