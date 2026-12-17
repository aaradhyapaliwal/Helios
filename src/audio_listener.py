"""Stage 1 - Audio capture with an adaptive energy VAD (no C compiler needed).

A fixed energy threshold is the usual reason speech gets chopped: a quiet room
passes it, a fan or a soft voice does not. So the threshold here is derived from
a running noise floor measured during the silent frames themselves, and it keeps
re-learning while you are not speaking.
"""
from __future__ import annotations

import io
import queue
import threading
import time
import wave

import numpy as np
import sounddevice as sd

from src.config import MIN_UTTERANCE_SECONDS

SAMPLE_RATE = 16000
FRAME_SIZE = 512  # ~32 ms
FRAMES_PER_SECOND = SAMPLE_RATE / FRAME_SIZE


class _UtteranceAccumulator:
    """Carves one utterance out of a live frame stream.

    Shared by the single-shot and the continuous path so both apply the same
    hysteresis. feed() returns True when the utterance is complete.
    """

    def __init__(self, listener: "AudioListener") -> None:
        self.listener = listener
        self.captured: list[np.ndarray] = []
        self.pre_roll: list[np.ndarray] = []
        self.silent_frames = 0
        self.started_speaking = False
        self.threshold = listener._threshold()

    def feed(self, frame: np.ndarray) -> bool:
        listener = self.listener
        level = listener._rms(frame)
        if listener.level_callback is not None:
            try:
                listener.level_callback(level)
            except Exception:  # noqa: BLE001 -- a stalled GUI must not kill capture
                listener.level_callback = None

        # Hysteresis: harder to leave speech than to enter it. Mid-sentence dips
        # (a consonant, a breath) otherwise end the utterance early.
        speaking = level > (
            self.threshold if not self.started_speaking else self.threshold * 0.55
        )

        if speaking:
            if not self.started_speaking:
                # Keep the frames just before the first voiced frame so the first
                # syllable is not clipped off.
                self.captured.extend(self.pre_roll)
                self.pre_roll = []
                self.started_speaking = True
                # From here the threshold stops tracking, so a long loud sentence
                # cannot drag it up and mute the next question.
                self.threshold = listener._threshold()
            self.captured.append(frame)
            self.silent_frames = 0
        else:
            if self.started_speaking:
                # Silence inside an utterance is kept. Dropping pauses chops words
                # apart and wrecks transcription.
                self.captured.append(frame)
                self.silent_frames += 1
                if self.silent_frames >= listener.max_trailing_silence:
                    return True
            else:
                listener._learn_noise_floor(level)
                self.threshold = listener._threshold()
                self.pre_roll.append(frame)
                if len(self.pre_roll) > listener.pre_roll_frames:
                    self.pre_roll.pop(0)

        return len(self.captured) >= int(listener.max_speech_seconds * FRAMES_PER_SECOND)

    def pcm(self) -> np.ndarray:
        return np.concatenate(self.captured)


class AudioListener:
    def __init__(
        self,
        silence_seconds: float = 1.2,
        pre_roll_seconds: float = 0.35,
        max_speech_seconds: float = 20.0,
        threshold_multiplier: float = 3.0,
        min_threshold: float = 0.004,
        max_threshold: float = 0.05,
        level_callback=None,
    ) -> None:
        self.silence_seconds = silence_seconds
        self.max_speech_seconds = max_speech_seconds

        self.pre_roll_frames = max(1, int(pre_roll_seconds * FRAMES_PER_SECOND))
        self.max_trailing_silence = int(silence_seconds * FRAMES_PER_SECOND)

        # Tuning knobs for the adaptive threshold.
        self.threshold_multiplier = threshold_multiplier
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold

        # Optional: called with each frame's RMS so the HUD can animate to your voice.
        self.level_callback = level_callback

        # Starts pessimistic; calibrate() replaces it with this room's real value.
        self.energy_threshold = 0.015
        self.noise_floor = 0.005
        self.last_calibration: dict[str, float] = {}

        # Set from another thread to abandon an in-flight capture (typed 'q').
        self.stop_event = threading.Event()

        # When True the callback drops frames instead of queueing them. The
        # hands-free loop sets it for the length of an answer, so Helios cannot
        # hear itself. Cost: you cannot interrupt an answer mid-way.
        self.capture_paused = False

        self.audio_queue: queue.Queue = queue.Queue()

    # --------------------------------------------------------------- internals
    def _callback(self, indata, frames: int, time_, status) -> None:
        if status:
            print(f"[mic status]: {status}")
        if self.capture_paused:
            # Asked to hold off, usually because Helios is speaking. A read here
            # would queue the answer as if it were a question.
            return
        # RawInputStream hands us a cffi buffer, not a numpy array.
        self.audio_queue.put(np.frombuffer(bytes(indata), dtype=np.int16))

    @staticmethod
    def _rms(frame: np.ndarray) -> float:
        return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)) / 32768.0)

    def _threshold(self) -> float:
        value = self.noise_floor * self.threshold_multiplier
        return max(self.min_threshold, min(value, self.max_threshold))

    def _learn_noise_floor(self, level: float) -> None:
        """Slow exponential average -- a cough should not spike the floor."""
        self.noise_floor += 0.05 * (level - self.noise_floor)

    def clear_queue(self) -> int:
        """Throw away everything buffered while the caller was busy.

        The capture generator suspends while the caller transcribes, retrieves and
        speaks. The callback thread keeps queueing frames through all of that, and
        the loudest thing in the room by then is Helios's own voice from the
        speakers. Feeding that back in lets it answer itself.
        """
        dropped = 0
        while True:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                return dropped

    def _drain(self, frames: int) -> list[np.ndarray]:
        """Pull up to `frames` frames off the queue without blocking past them."""
        grabbed: list[np.ndarray] = []
        deadline = time.monotonic() + frames / FRAMES_PER_SECOND
        while len(grabbed) < frames:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                grabbed.append(self.audio_queue.get(timeout=remaining))
            except queue.Empty:
                break
        return grabbed

    # ---------------------------------------------------------------- calibrate
    def calibrate(self, seconds: float = 0.6) -> dict[str, float]:
        """Measure the room's ambient noise and set the trigger threshold from it.

        Speak nothing during this. Call it at boot, and again whenever the room
        changes (fan on, window open, different mic).
        """
        self.audio_queue = queue.Queue()
        levels: list[float] = []

        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=FRAME_SIZE,
            dtype="int16",
            callback=self._callback,
        ):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                for frame in self._drain(FRAMES_PER_SECOND // 2):
                    levels.append(self._rms(frame))

        if not levels:
            return {"noise_floor": self.noise_floor, "threshold": self.energy_threshold}

        # Median, not mean: a single knock in the sample should not set the floor.
        self.noise_floor = float(np.median(levels))
        self.energy_threshold = self._threshold()
        self.last_calibration = {
            "noise_floor": self.noise_floor,
            "threshold": self.energy_threshold,
            "peak": float(max(levels)),
        }
        return self.last_calibration

    # ------------------------------------------------------------------ listen
    def listen(self, timeout: float = 8.0) -> bytes | None:
        """Capture one utterance (kept for PTT mode). Returns WAV bytes or None."""
        acc = _UtteranceAccumulator(self)
        self.audio_queue = queue.Queue()
        started = time.monotonic()

        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=FRAME_SIZE,
            dtype="int16",
            callback=self._callback,
        ):
            while True:
                try:
                    frame = self.audio_queue.get(timeout=0.2)
                except queue.Empty:
                    if not acc.started_speaking and time.monotonic() - started > timeout:
                        break
                    continue

                if acc.feed(frame):
                    break

        if not acc.started_speaking:
            return None

        audio = acc.pcm()
        if len(audio) < int(MIN_UTTERANCE_SECONDS * SAMPLE_RATE):
            return None

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio.tobytes())
        return buffer.getvalue()

    # ----------------------------------------------------------------- continuous
    def stop(self) -> None:
        """Ask stream_utterances() to finish and release the mic."""
        self.stop_event.set()

    def stream_utterances(self):
        """Generator: yield one WAV byte string per utterance, forever.

        The mic stream stays open -- one RawInputStream for the whole session
        instead of one per utterance. Each yielded utterance has already passed
        the VAD and is at least MIN_UTTERANCE_SECONDS long. The caller transcribes,
        runs the wake gate and decides what to do.

        End it with stop(); the generator checks the flag between frames, so the
        mic is released within one frame of the request.
        """
        acc = _UtteranceAccumulator(self)
        self.audio_queue = queue.Queue()
        self.stop_event.clear()

        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=FRAME_SIZE,
            dtype="int16",
            callback=self._callback,
        ):
            while not self.stop_event.is_set():
                try:
                    frame = self.audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                if acc.feed(frame):
                    audio = acc.pcm()
                    if len(audio) < int(MIN_UTTERANCE_SECONDS * SAMPLE_RATE):
                        acc = _UtteranceAccumulator(self)
                        continue

                    buffer = io.BytesIO()
                    with wave.open(buffer, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(SAMPLE_RATE)
                        wf.writeframes(audio.tobytes())

                    # Freeze capture while the caller works on this utterance. By
                    # the time the generator resumes, the loudest thing that has
                    # been through the mic is Helios's own answer from its
                    # speakers; handed back as the next utterance, it answers itself.
                    self.capture_paused = True
                    try:
                        yield buffer.getvalue()
                    finally:
                        self.capture_paused = False
                        self.clear_queue()
                    acc = _UtteranceAccumulator(self)

    def report(self) -> str:
        floor = self.last_calibration.get("noise_floor", self.noise_floor)
        threshold = self.last_calibration.get("threshold", self.energy_threshold)
        return f"noise floor {floor:.4f} -> trigger threshold {threshold:.4f}"


if __name__ == "__main__":
    listener = AudioListener()

    print("Stay silent -- calibrating room noise for 0.6s ...")
    listener.calibrate()
    print(f"  {listener.report()}")

    print("Now speak your question (8s window)...")
    wav_bytes = listener.listen(timeout=8.0)
    print(f"  {listener.report()}")
    if wav_bytes:
        with open("recorded.wav", "wb") as f:
            f.write(wav_bytes)
        print(f"Saved recorded.wav ({len(wav_bytes)} bytes, {len(wav_bytes) / 32000:.1f}s)")
    else:
        print("No speech detected -- lower min_threshold or speak closer to the mic.")
