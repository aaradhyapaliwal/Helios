import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _path_from_env(name: str, default: Path) -> Path:
    """Paths are env-overridable so a container can put them on a mounted volume.

    Relative values resolve against the project root, so HELIOS_DATA_DIR=data in a
    .env and an absolute /var/data/helios in a container are both valid spellings.
    """
    raw = os.environ.get(name)
    if not raw:
        return default
    candidate = Path(raw).expanduser()
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


PAPERS_DIR = _path_from_env("HELIOS_PAPERS_DIR", PROJECT_ROOT / "papers")
DB_DIR = _path_from_env("HELIOS_DATA_DIR", PROJECT_ROOT / "data")

# The model endpoint is env-overridable because localhost is a lie everywhere
# except this laptop. Set HELIOS_OLLAMA_URL in a container; left unset it is
# exactly the machine-local Ollama it always was.
OLLAMA_URL = os.environ.get("HELIOS_OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.environ.get("HELIOS_OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_TIMEOUT_SECONDS = float(os.environ.get("HELIOS_OLLAMA_TIMEOUT", "120"))

# Which dialect the endpoint speaks. "ollama" is /api/chat with the reply at
# message.content. "openai" is /v1/chat/completions with the reply at
# choices[0].message.content and a Bearer key -- the shape Groq, NVIDIA NIM and
# Cerebras all use. Free hosted inference is the practical way to get a model on a
# Render container, because the free tiers of Fly and Render cannot hold a 3B model:
# a Render free instance is 512 MB and a Fly free VM is 256 MB, and llama3.2:3b is
# 2.0 GB. The default stays "ollama" so a laptop with a local Ollama needs nothing
# new set, and nothing about the retrieval path changes under either provider.
MODEL_PROVIDER = str(os.environ.get("HELIOS_MODEL_PROVIDER", "ollama")).strip().lower()
# Read from the environment, never from a committed file: this is the credential.
MODEL_API_KEY = str(os.environ.get("HELIOS_MODEL_API_KEY", ""))

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "helios_papers"

CHUNK_MAX_WORDS = 180
CHUNK_OVERLAP_WORDS = 30
CHUNK_MIN_WORDS = 25

TOP_K = 4
SCORE_THRESHOLD = 0.28

# Whisper mis-decodes acronyms into common words ("GRU" -> "group"). Seeding the
# decoder with domain vocabulary makes it prefer the technical spelling.
STT_MODEL_SIZE = "base.en"
# "Helios" belongs in the hotword list: measured on this machine, adding it took
# "Hey Helios" from a decode of "A M M M M M M M M" to "Hey Helios!". Naming the
# wake word is worth more to wake reliability than any fuzzy-match table.
STT_HOTWORDS = (
    "GRU CPA TCPA Kalman ADE FDE SORT Hungarian "
    "transformer multi-head attention embedding ChromaDB RAG Ollama Llama "
    "trajectory aircraft runway collision separation airport Helios"
)

# ---------------------------------------------------------------- Stage 1B: wake gate
# No pretrained "hey helios" model exists, so the gate is keyword-based: the mic
# stays open, VAD picks up an utterance, the transcription decides whether it was
# addressed to Helios.
#
# There is deliberately no "cheap preview pass". Measured here with base.en int8
# on CPU, a 2.5s / 5s / 10s clip all take ~0.95s -- faster-whisper pads every
# request to a 30s window, so reading less audio is not cheaper, only less
# accurate. Each utterance is transcribed once and that transcript serves both
# the wake decision and the query. What gets saved is the *downstream* work:
# utterances that are not addressed never reach retrieval or the 3B model.
WAKE_WORDS = ("helios",)
WAKE_MAX_EDIT_DISTANCE = 1     # "helius", "helyos", "helio" all still count
WAKE_WINDOW_WORDS = 5          # wake token must land in the first N words
WAKE_FRAGMENT_MIN = 3          # "lius"/"helio" are halves of the name, not typos
FOLLOWUP_WINDOW_SECONDS = 15.0 # after an answer, you may ask again without the wake word
MIN_UTTERANCE_SECONDS = 0.45   # a shorter blip is never a question: skip Whisper
