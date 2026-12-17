"""Stage 3: intent routing. Cheap keyword rules first, so voice commands stay fast.

Substring matching is a trap in a research corpus. "stop", "exit" and "index" are
all ordinary words in trajectory papers, so matching them anywhere means a normal
question can shut Helios down or trigger a re-index mid-answer.

The rule that fixes it: destructive or expensive intents require a *short*
utterance, quit stricter than ingest. Anything long is a question.
"""
from __future__ import annotations

import re

GREETING_WORDS = {
    "hello", "hi", "hey", "thanks", "thank", "thank you", "thx",
    "how are you", "good morning", "good evening", "good night",
}

HELP_WORDS = {"help", "what can you do", "commands", "what do you do"}

STATUS_WORDS = {"status", "system status", "how many papers", "kb status"}

QUIT_WORDS = {"quit", "exit", "bye", "goodbye", "shutdown", "stop", "end", "terminate"}
QUIT_PHRASES = {"quit helios", "stop helios", "shut down", "shut helios down", "goodbye helios"}

INGEST_WORDS = {"ingest", "index", "reindex", "rescan", "upload", "reupload"}
INGEST_HINTS = {"paper", "papers", "folder", "pdf", "pdfs", "directory", "library", "knowledge base"}

# An utterance that opens with these is a question, so a command verb appearing
# somewhere inside it ("what index does retrieval use") must not fire that command.
QUESTION_STARTS = {
    "what", "whats", "which", "why", "how", "when", "where", "who", "whom",
    "whose", "is", "are", "was", "were", "do", "does", "did", "can", "could",
    "would", "should", "will", "explain", "describe", "compare", "tell",
    "difference", "define", "summarize", "summarise",
}

# ...unless it is a polite request: modal + "you" + a command verb.
POLITE_MODALS = {"can", "could", "will", "would", "please", "kindly"}
COMMAND_VERBS = INGEST_WORDS | {"add", "read", "scan", "load", "update", "rescan"}


# Whisper hears the wake word even before we train one, so strip any prefix.
_WAKE_PREFIX = re.compile(r"^(?:hey |ok |okay |oi |yo )?helios[,.]?[\s:]*", re.IGNORECASE)
_PUNCT = re.compile(r"[.,!?;:\"'()]+")


def strip_wake_word(text: str) -> str:
    return _WAKE_PREFIX.sub("", text).strip()


def _normalize(text: str) -> str:
    cleaned = strip_wake_word(text)
    cleaned = _PUNCT.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def classify(text: str) -> tuple[str, str]:
    """Return (intent, cleaned_query). Intent is one of quit/ingest/chat/research."""
    cleaned = _normalize(text)
    if not cleaned:
        return "chat", cleaned

    lowered = cleaned.lower()
    words = lowered.split()
    # Whisper pads with filler, which inflates the word count for no reason.
    words = [w for w in words if w not in {"um", "uh", "ah", "so", "like", "the"}] or words
    count = len(words)

    # --- quit: only a short, deliberate command. A long sentence is never a quit.
    if lowered in QUIT_PHRASES or lowered in QUIT_WORDS:
        return "quit", cleaned
    if count <= 3 and any(w in QUIT_WORDS for w in words):
        return "quit", cleaned

    # --- ingest: a command verb, on its own or pointed at the papers folder.
    # Suppressed when the utterance reads as a question, unless it is a
    # polite request ("can you index the papers").
    is_polite_request = (
        count <= 8
        and (words[0] in POLITE_MODALS or "you" in words)
        and any(w in COMMAND_VERBS for w in words)
    )
    is_question = words[0] in QUESTION_STARTS and not is_polite_request

    if lowered in INGEST_WORDS:
        return "ingest", cleaned
    if is_polite_request:
        return "ingest", cleaned
    if not is_question:
        if count <= 8 and any(w in INGEST_WORDS for w in words):
            return "ingest", cleaned
        if count <= 12 and words[0] in INGEST_WORDS:
            return "ingest", cleaned
        if count <= 6 and any(w in INGEST_HINTS for w in words) and any(
            w in COMMAND_VERBS for w in words
        ):
            return "ingest", cleaned

    # --- chat: greetings and self-referential questions, matched exactly.
    if lowered in GREETING_WORDS or lowered in HELP_WORDS or lowered in STATUS_WORDS:
        return "chat", cleaned
    if count <= 2 and lowered in {"who are you", "what are you"}:
        return "chat", cleaned

    return "research", cleaned


if __name__ == "__main__":
    cases = [
        ("hey helios", "chat"),
        ("quit", "quit"),
        ("stop helios", "quit"),
        ("goodbye", "quit"),
        ("index", "ingest"),
        ("reindex the papers folder", "ingest"),
        ("read the new paper", "ingest"),
        ("hello", "chat"),
        ("status", "chat"),
        ("what can you do", "chat"),
        # The ones substring routing used to get wrong:
        ("what are the exit conditions in the Kalman filter", "research"),
        ("what index does the retrieval system use", "research"),
        ("how does the aircraft handle a stop command during taxi", "research"),
        ("how is the GRU predictor evaluated", "research"),
        ("compare ADE and FDE for the transformer baseline", "research"),
        ("um so how does multi-head attention work", "research"),
        ("explain why the Kalman filter diverges", "research"),
        # Polite command forms must still work:
        ("can you index the papers", "ingest"),
        ("please reindex", "ingest"),
        ("add the new pdf", "ingest"),
        ("index the papers folder", "ingest"),
        # And a question about a paper must stay a question:
        ("what does this paper say about separation", "research"),
        ("why did the CPA model outperform the Kalman one", "research"),
    ]

    failures = 0
    for spoken, expected in cases:
        intent, query = classify(spoken)
        mark = "ok " if intent == expected else "FAIL"
        if intent != expected:
            failures += 1
        print(f"  {mark}  {intent:<9} (want {expected:<9})  {spoken!r}")

    print(f"\n{len(cases) - failures}/{len(cases)} routing cases correct.")
