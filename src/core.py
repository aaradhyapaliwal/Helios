"""The service layer: retrieval + model + speech in and out, with no Qt anywhere.

Everything in src/ except hud.py and state_bridge.py was already Qt-free, but none
of it was *callable as a service*. Helios.handle() in main.py did the retrieval, the
model call, the TTS playback and the HUD updates in one method and returned None --
the answer only ever existed as stdout and speaker sound. Nothing else could use it.

This file is the extracted version of that method. It answers, and returns the
answer as data: the text, the intent that produced it, the passages retrieval found,
and the papers those passages came from. That return value is the whole point -- a
terminal loop, a HUD and a FastAPI route can all call the same object and each get
something it can actually use.

Two things deliberately live *outside* this class:

  The mic. It stays with whoever runs the loop, because the pause-and-clear that
  stops Helios hearing its own answer is coupled to that loop's timing, not to
  retrieval.

  Playback. answer() returns text; the caller plays it. core offers synthesize() to
  get the mp3 bytes, and it is the caller that decides whether those bytes go to the
  machine's speakers, to an <audio> tag in a browser, or nowhere at all.

`progress` is the other half of the interface. handle() used to update the HUD from
inside itself -- THINKING before the model call, hit counts as they arrived -- and
a plain return value cannot carry those, because by the time you have the return
value the moment has passed. So the caller hands in a callback and receives events
while the work is happening. The event names are the ones a websocket will forward
in Step 2, unchanged.
"""
from __future__ import annotations

import io
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from src.brain import MAX_TOKENS, PROMPTS, ask
from src.config import OLLAMA_MODEL
from src.rag_engine import RagEngine
from src.router import classify
from src.stt_engine import STTEngine
from src.tts_engine import TTSEngine

# Answer policy, not presentation. These used to sit in main.py, which meant the
# web app would have needed its own copy of them.
GREETINGS = {
    "hello", "hi", "hey", "good morning", "good evening", "how are you",
    "thanks", "thank you", "thank",
}

CANNED = {
    "help": (
        "Say a question about your indexed papers, say index to rescan the papers folder, "
        "or say quit to shut me down."
    ),
    "what can you do": (
        "Say a question about your indexed papers, say index to rescan the papers folder, "
        "or say quit to shut me down."
    ),
}


def wav_to_samples(wav_bytes: bytes) -> np.ndarray:
    """Decode in-memory WAV back into samples. STTEngine does the int16 scaling."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)


@dataclass
class Answer:
    """What one question produced. JSON-shaped on purpose: this is what a route
    returns and what the HUD renders, so it must not contain anything exotic."""

    text: str
    intent: str
    query: str
    hits: list[dict] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    grounded: bool = False
    channel: str = "voice"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "intent": self.intent,
            "query": self.query,
            "hits": self.hits,
            "sources": self.sources,
            "grounded": self.grounded,
            "channel": self.channel,
        }


Progress = Callable[[str, dict], None]


class HeliosCore:
    def __init__(self, load_stt: bool = True) -> None:
        """load_stt=False skips Whisper entirely, which is ~150 MB you do not need
        for a text-only caller. Voice callers need it."""
        self.rag = RagEngine()
        self.tts = TTSEngine()
        self.stt = STTEngine() if load_stt else None

    # ------------------------------------------------------------------ corpus
    def stats(self) -> dict:
        return self.rag.stats()

    def index_papers_dir(self) -> dict[str, int]:
        return self.rag.index_papers_dir()

    def index_file(self, path: Path) -> int:
        """Index one PDF from anywhere. Uploads go here in Step 2."""
        return self.rag.index_file(path)

    def remove_source(self, source_name: str) -> None:
        self.rag.collection.delete(where={"source": source_name})

    def corpus(self) -> list[dict]:
        """Per-paper view for a library panel: name, chunk count, pages, indexed or not."""
        return self.rag.sources()

    # -------------------------------------------------------------------- voice
    def transcribe(self, wav_bytes: bytes) -> str:
        if self.stt is None:
            raise RuntimeError("core was built without an STT engine")
        return self.stt.transcribe_samples(wav_to_samples(wav_bytes))

    def synthesize(self, text: str) -> bytes:
        """mp3 bytes for an answer. The caller decides where they go."""
        return self.tts.synthesize(text)

    # ------------------------------------------------------------------ answer
    def answer(self, spoken: str, channel: str = "voice", progress: Progress | None = None) -> Answer:
        intent, query = classify(spoken)

        # quit used to be `raise SystemExit` from inside handle(). In a terminal
        # loop that works; as the body of an HTTP request it is a 500 and a dead
        # worker. Now it is a value the caller checks, which is the only form that
        # serves both a loop and a route.
        if intent == "quit":
            return Answer(text="", intent="quit", query=query, channel=channel)

        _emit(progress, "transcript", {"query": query, "intent": intent})
        _emit(progress, "activity", {"message": f"intent: {intent}"})

        if intent == "ingest":
            return self._answer_ingest(query, channel, progress)

        if intent == "chat":
            return self._answer_chat(query, channel, progress)

        return self._answer_research(query, channel, progress)

    # ------------------------------------------------------------- intent bodies
    def _answer_ingest(self, query: str, channel: str, progress: Progress | None) -> Answer:
        _emit(progress, "state", {"state": "THINKING"})
        _emit(progress, "activity", {"message": "scanning papers/"})

        results = self.rag.index_papers_dir()
        stats = self.rag.stats()
        _emit(progress, "stats", {"documents": stats["documents"], "chunks": stats["chunks"]})

        if not results:
            return Answer(
                text="The papers folder is empty.",
                intent="ingest",
                query=query,
                channel=channel,
            )

        summary = ", ".join(f"{name} with {count} chunks" for name, count in results.items())
        text = f"Indexed {summary}. Total {stats['documents']} documents and {stats['chunks']} chunks."
        return Answer(text=text, intent="ingest", query=query, channel=channel)

    def _answer_chat(self, query: str, channel: str, progress: Progress | None) -> Answer:
        lowered = query.lower()

        if lowered == "status":
            stats = self.rag.stats()
            text = f"{stats['documents']} documents and {stats['chunks']} chunks are indexed."
            return Answer(text=text, intent="chat", query=query, channel=channel)

        if lowered in GREETINGS or not query:
            return Answer(
                text="Helios online. Ask me about your indexed papers.",
                intent="chat",
                query=query,
                channel=channel,
            )

        _emit(progress, "state", {"state": "THINKING"})
        _emit(progress, "activity", {"message": "no retrieval needed -- answering directly"})

        canned = CANNED.get(lowered)
        text = canned or self._ask_model(query, None, channel)
        return Answer(text=text, intent="chat", query=query, channel=channel)

    def _answer_research(self, query: str, channel: str, progress: Progress | None) -> Answer:
        _emit(progress, "state", {"state": "THINKING"})
        _emit(progress, "activity", {"message": "searching knowledge base"})

        hits = self.rag.search(query)
        _emit(progress, "hits", {"count": len(hits)})

        if hits:
            source = hits[0]["source"]
            _emit(progress, "source", {"source": source})
            _emit(
                progress,
                "activity",
                {"message": f"retrieved {len(hits)} passages from {source}"},
            )
        else:
            _emit(progress, "source", {"source": "no indexed context"})
            _emit(progress, "activity", {"message": "no passages above threshold"})

        context = self.rag.context_block(hits) if hits else None
        _emit(progress, "activity", {"message": "asking the model"})

        text = self._ask_model(query, context, channel)
        return Answer(
            text=text,
            intent="research",
            query=query,
            hits=hits,
            sources=_unique_sources(hits),
            grounded=bool(hits),
            channel=channel,
        )

    def _ask_model(self, query: str, context: str | None, channel: str) -> str:
        # One prompt for a voice that must sound spoken, one for a page that must
        # show where each claim came from -- and a token ceiling per channel, because
        # a ceiling sized for three sentences truncates a cited answer. See src/brain.py.
        channel = channel if channel in PROMPTS else "voice"
        return ask(
            query,
            context=context,
            system_prompt=PROMPTS[channel],
            num_predict=MAX_TOKENS[channel],
        )


def _unique_sources(hits: list[dict]) -> list[str]:
    """Papers the answer drew on, in the order retrieval found them."""
    seen: list[str] = []
    for hit in hits:
        if hit["source"] not in seen:
            seen.append(hit["source"])
    return seen


def _emit(progress: Progress | None, event: str, data: dict) -> None:
    if progress is not None:
        progress(event, data)


if __name__ == "__main__":
    import sys

    core = HeliosCore(load_stt=False)
    stats = core.stats()
    print(f"HELIOS core -- {stats['documents']} documents / {stats['chunks']} chunks, no Qt")

    for spoken in sys.argv[1:] or ["how does multi-head attention work"]:
        result = core.answer(spoken, channel="web", progress=lambda event, data: print(f"  [{event}] {data}"))
        print(f"\nyou   > {result.query}   ({result.intent})")
        print(f"helios> {result.text}")
        for hit in result.hits:
            print(f"    [{hit['source']} p{hit['page']} relevance {hit['score']:.2f}]")
        print()
