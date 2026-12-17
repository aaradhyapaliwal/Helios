"""Stage 1B: the wake gate.

openWakeWord needs a pretrained model, and none exists for "hey helios" -- you
would have to record and train one. This gate uses code already in the project:

    mic opens on speech -> VAD captures the utterance -> transcribe it once ->
    was it addressed to Helios? -> only then pay for retrieval and the 3B model.

What this design is NOT: a cheap preview pass. Measured on this machine with
base.en int8, a 2.5s clip, a 5s clip and a 10s clip all take ~0.95s, because
faster-whisper pads every request to its 30s window. Reading less audio is not
cheaper, it is only less accurate. So each utterance gets one transcription and
that transcript serves both the wake decision and the query. Attention is still
gated -- unaddressed speech never reaches ChromaDB or Ollama -- but the saving
is downstream, not in Whisper.

Matching rules, in the order they are tried:
  1. exact wake token
  2. a small table of substitutions actually seen from Whisper
  3. edit distance <= WAKE_MAX_EDIT_DISTANCE, guarded by token length
  4. suffix fragments -- Whisper splits "helios" into "he lios", and "the lius"
     is that split with the first half swallowed by a common word. Comparing
     against the *tail* of the name catches it without widening the edit
     distance for whole words, which would also accept "hello".

Rule 4 needs a guard: the tail "lios" is one edit from "lion", so ordinary
English words are excluded from fragment matching.
"""
from __future__ import annotations

import re

from src.config import (
    WAKE_FRAGMENT_MIN,
    WAKE_MAX_EDIT_DISTANCE,
    WAKE_WORDS,
    WAKE_WINDOW_WORDS,
)

_TOKEN_RE = re.compile(r"[a-z']+")

# Substitutions measured or strongly expected from Whisper on this model. Kept
# deliberately short: every entry is a claim about the decoder, and a wrong entry
# is a false wake.
KNOWN_MISHEARINGS = {
    "helius", "helyos", "heelios", "heleos", "helos", "hilios",
    "helio", "heli", "heliot", "heliots", "helloios", "heilius",
}

# Words that sit one edit from the tail of a wake word but are plainly ordinary
# English. Fragment matching skips these, otherwise "the lion" wakes Helios.
FRAGMENT_STOPWORDS = {
    "lion", "lies", "lion's", "lets", "less", "lens", "line", "live", "list",
    "lose", "loss", "laws", "leo", "lewis", "lias", "liar", "link", "lift",
    "hello", "help", "hero", "here", "he's", "his", "this", "his", "us",
}

# Not English at all: tokens faster-whisper emits when it has nothing to say. It
# spells its special tokens out as words, so "EOS" appears in the transcript of a
# clip it could not decode. "eos" is one edit from the tail "ios", so without this
# the gate wakes on the artifact and then sends "eos eos eos" to retrieval and to
# the model. Seen directly on a 3.8s clip of "Helios, what is the Kalman filter".
DECODE_ARTIFACTS = {
    "eos", "bos", "sos", "unk", "pad", "mask",
    "mm", "mmm", "hm", "hmm", "hmmm", "uh", "um", "eh", "ah", "huh",
}

# Prefixes people naturally say before the name. A filler directly before the
# wake token is evidence of an address rather than a passing mention. Articles
# ("the", "a") count here because Whisper glues them onto a mis-split wake token
# ("the lius"), but see _TRAILING_FILLERS: they must not be eaten out of the
# question itself.
_LEADING_FILLERS = {"hey", "ok", "okay", "oi", "yo", "hi", "eh", "ah", "um", "the", "a", "and"}

# Only these are stripped from the front of the query after the wake token. An
# article is part of the sentence -- eating "the" out of "how does the CPA model
# behave" costs the query nothing and risks matching a worse passage.
_TRAILING_FILLERS = {"and", "um", "uh", "ah", "so", "then", "now"}

# A wake token that lands later in the utterance is only an address if the
# sentence is structured as a direct question. "helios, why does training diverge"
# is an address. "a paper mentions helios in section three" is not.
_QUESTION_INTRO = {"what", "which", "why", "how", "when", "where", "who", "whom", "whose"}


def _normalize(token: str) -> str:
    return token.strip("'.,:;").lower()


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance, iterative, two rows."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def _whole_token_match(token: str, wake: str) -> bool:
    if token == wake:
        return True
    # Length guard: a distant word cannot be a near-miss of a short name.
    if abs(len(token) - len(wake)) > WAKE_MAX_EDIT_DISTANCE:
        return False
    return edit_distance(token, wake) <= WAKE_MAX_EDIT_DISTANCE


def _fragment_match(token: str, wake: str) -> bool:
    """True when `token` is a mis-split tail of `wake`.

    "helios" -> Whisper "he lios" -> further mangled to "the lius". Comparing the
    token against every tail of the name of length >= WAKE_FRAGMENT_MIN catches
    that at edit distance 1, without relaxing the guard for whole words.
    """
    if token in FRAGMENT_STOPWORDS:
        return False
    if len(token) < WAKE_FRAGMENT_MIN:
        return False
    for start in range(0, len(wake) - WAKE_FRAGMENT_MIN + 1):
        tail = wake[start:]
        if len(tail) < WAKE_FRAGMENT_MIN:
            continue
        if abs(len(token) - len(tail)) > WAKE_MAX_EDIT_DISTANCE:
            continue
        if edit_distance(token, tail) <= WAKE_MAX_EDIT_DISTANCE:
            return True
    return False


def token_matches_wake(token: str) -> bool:
    token = _normalize(token)
    if not token:
        return False
    if token in DECODE_ARTIFACTS:
        # Not a misheard name -- the decoder had nothing to say.
        return False
    if token in KNOWN_MISHEARINGS:
        return True
    for wake in WAKE_WORDS:
        if _whole_token_match(token, wake):
            return True
        if _fragment_match(token, wake):
            return True
    return False


def find_wake(text: str) -> tuple[bool, str]:
    """Return (woke, stripped_query).

    The wake token must land within the first WAKE_WINDOW_WORDS tokens, and it
    must read as an address:

      * position 0 or 1                        -> address
      * preceded by a filler ("hey helios")    -> address
      * position 2+, sentence opens with a WH-word -> address
      * anything else                          -> a passing mention, not an address
    """
    if not text or not text.strip():
        return False, ""

    raw_tokens = _TOKEN_RE.findall(text.lower())
    if not raw_tokens:
        return False, ""

    window = raw_tokens[:WAKE_WINDOW_WORDS]
    wake_index = -1
    filler_before = False

    for i, token in enumerate(window):
        if token_matches_wake(token):
            wake_index = i
            if i > 0 and window[i - 1] in _LEADING_FILLERS:
                filler_before = True
            break

    if wake_index < 0:
        return False, text.strip()

    is_address = (
        wake_index <= 1
        or filler_before
        or (window[0] in _QUESTION_INTRO)
    )

    if not is_address:
        return False, text.strip()

    # Drop the wake token and any interjection glued to it; the question is what
    # remains. Articles stay -- they belong to the sentence.
    rest = raw_tokens[wake_index + 1 :]
    while rest and rest[0] in _TRAILING_FILLERS:
        rest = rest[1:]

    return True, " ".join(rest).strip()


def looks_like_speech(text: str) -> bool:
    """Is this transcript worth acting on at all?

    Whisper hallucinates on clips it cannot decode: a repeated hum, a spelled-out
    special token, three words of filler. Measured here, a 3.8s clip of "Helios,
    what is the Kalman filter" produced "EOS, EOS, EOS, EOS, EOS, EOS".

    This matters most inside the follow-up window, where the wake word is skipped
    by design -- without a content check, every hallucination in the room becomes
    a retrieval call and a 3B model call. Repeating the same token more than twice
    is the signature: real speech does not do that.
    """
    tokens = [_normalize(t) for t in _TOKEN_RE.findall(text.lower())]
    tokens = [t for t in tokens if t]
    if not tokens:
        return False

    real = [t for t in tokens if t not in DECODE_ARTIFACTS and t not in _LEADING_FILLERS]
    if not real:
        return False

    # A transcript that is one word repeated is a decode failure, not a sentence.
    if len(set(real)) == 1 and len(real) > 2:
        return False

    return True


if __name__ == "__main__":
    cases = [
        # (spoken, should wake)
        ("hey helios how is the GRU evaluated", True),
        ("helios", True),
        ("hey helius what does the paper say", True),
        ("yo helyos compare ADE and FDE", True),
        ("helio stop", True),
        ("ok helios status", True),
        # The mis-split class: "helios" -> "he lios" -> swallowed first half.
        ("the lius", True),
        ("lios how is the GRU evaluated", True),
        ("he lios what does the paper say", True),
        ("helios, why does training diverge", True),
        ("helio how should I evaluate it", True),
        # Near-miss lookalikes that must stay asleep.
        ("hello", False),
        ("the lion sleeps", False),
        ("how are you", False),
        ("what does this paper say about separation", False),
        ("the GRU predictor outperforms the Kalman baseline", False),
        ("a paper mentions helios somewhere in section three", False),
        ("and then he explained helios like this", False),
        ("the paper by helios analysis shows", False),
        # Whisper's own artifacts must never wake it. "eos" is one edit from the
        # tail "ios", so this class failed before DECODE_ARTIFACTS existed.
        ("EOS, EOS, EOS, EOS, EOS, EOS", False),
        ("Mm hmm. Mm hmm. Mm hmm.", False),
        ("", False),
    ]

    failures = 0
    for spoken, expected in cases:
        woke, query = find_wake(spoken)
        mark = "ok " if woke == expected else "FAIL"
        if woke != expected:
            failures += 1
        print(f"  {mark}  wake={woke!s:<5} query={query!r:<45} {spoken!r}")

    print(f"\n{len(cases) - failures}/{len(cases)} wake-gate cases correct.")

    # The follow-up path skips find_wake, so hallucination filtering is a
    # separate decision with its own cases.
    speech_cases = [
        ("how is the gru evaluated", True),
        ("what about the kalman baseline", True),
        ("EOS, EOS, EOS, EOS", False),
        ("Mm. Mm. Mm. Mm. Mm.", False),
        ("", False),
        ("   ", False),
        ("status", True),
    ]

    print()
    speech_failures = 0
    for transcript, expected in speech_cases:
        actual = looks_like_speech(transcript)
        mark = "ok " if actual == expected else "FAIL"
        if actual != expected:
            speech_failures += 1
        print(f"  {mark}  speech={actual!s:<5} {transcript!r}")

    total = len(cases) + len(speech_cases)
    done = (len(cases) - failures) + (len(speech_cases) - speech_failures)
    print(f"\n{done}/{total} gate cases correct.")
