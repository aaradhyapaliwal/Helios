"""Stage 2: Speech-to-Text using faster-whisper (local, CPU, INT8)."""
from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel

from src.config import STT_HOTWORDS, STT_MODEL_SIZE

DEVICE = "cpu"
COMPUTE_TYPE = "int8"  # Quantized: faster and roughly half the RAM


class STTEngine:
    def __init__(self, model_size: str = STT_MODEL_SIZE) -> None:
        print(f"Loading faster-whisper model: {model_size} ({COMPUTE_TYPE}) ...")
        self.model = WhisperModel(model_size, device=DEVICE, compute_type=COMPUTE_TYPE)
        print("STT engine ready.")

    def transcribe_samples(self, samples: np.ndarray) -> str:
        """Transcribe mono 16 kHz audio held in memory.

        Accepts either dtype the project produces, but they are not equivalent and
        the difference is not cosmetic. The mic captures int16, so its samples run
        to about +-32768; Whisper expects a normalised signal in [-1, 1]. Cast
        int16 straight to float32 without dividing and the array it gets is ten
        thousand times too loud, and instead of your question it decodes hums --
        "Mm hmm. Mm hmm." -- which then fails the wake gate and looks like the mic
        never heard anything. Integer input is therefore scaled here, at the one
        place that has to know about it.
        """
        audio = np.asarray(samples).reshape(-1)
        if audio.dtype.kind in "iu":
            audio = audio.astype(np.float32) / 32768.0
        else:
            audio = audio.astype(np.float32)

        segments, _ = self.model.transcribe(
            audio,
            beam_size=5,
            language="en",
            initial_prompt=STT_HOTWORDS,
        )
        return " ".join(segment.text for segment in segments).strip()

    def transcribe_file(self, audio_path: str) -> str:
        """Transcribe a WAV file from disk."""
        segments, _ = self.model.transcribe(
            audio_path,
            beam_size=5,
            language="en",
            initial_prompt=STT_HOTWORDS,
        )
        return " ".join(segment.text for segment in segments).strip()


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.stt_engine <path_to_wav>")
    else:
        stt = STTEngine()
        print(stt.transcribe_file(sys.argv[1]))
