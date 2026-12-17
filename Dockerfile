# The container image for HELIOS -- the web service only.
#
# What this image deliberately does NOT contain:
#   * the overlay (main.py, src/hud.py, PySide6, sounddevice) -- a container has no
#     microphone and no window. That half lives in requirements-desktop.txt.
#   * a model. llama3.2 lives in Ollama, outside this container, wherever
#     HELIOS_OLLAMA_URL points. If that is unset the code says localhost, and inside a
#     container localhost is this container, which has no Ollama. The service boots
#     anyway: retrieval, uploads and the corpus panels all work, and /ask answers 503
#     with a sentence that names the URL to fix. See src/brain.py::probe.
#
# Build:  docker build -t helios .
# Run:    docker run -p 5178:5178 -e HELIOS_OLLAMA_URL=http://host.docker.internal:11434/api/chat helios

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HOME=/app

WORKDIR /app

# torch first, from PyTorch's CPU wheel index. Left to its own devices pip takes the
# default PyPI torch, which drags in several hundred MB of CUDA libraries a CPU-only
# container can neither use nor afford. Installing it here means the requirements
# install below finds torch already satisfied and does not fetch the CUDA build.
COPY requirements.txt ./
RUN python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install -r requirements.txt

# The embedding model is fetched from Hugging Face on first use. Baking it into the image
# costs a few seconds at build time and buys a fast boot every time after -- including
# after a free-tier instance spins down and a cold one has to start again.
#
# The `|| echo` is not sloppiness: if Hugging Face is unreachable during the build, a
# failed RUN here would fail the whole deploy for something that only needs to exist at
# runtime. Better a slow first boot than an image that will not build.
# Whisper is not baked: the deployment default is HELIOS_VOICE=0, which never loads it.
ARG HELIOS_EMBEDDING_MODEL=all-MiniLM-L6-v2
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${HELIOS_EMBEDDING_MODEL}')" \
 || echo "WARNING: could not pre-download ${HELIOS_EMBEDDING_MODEL}; it will be downloaded on first boot"

# Code last, so editing a .py does not redo the 3-minute install above.
COPY src/ ./src/
COPY web/ ./web/

# The corpus directory. papers/ is the one corpus the service scans, so this line is what
# "seeded" means: the image carries whatever PDFs are in the directory at build time.
#
# Two things follow from that, and they pull in opposite directions:
#   * Building locally from your own working copy, your real papers go into the image.
#     Fine for your machine. Not fine for an image you push somewhere public.
#   * Building on Render, the build context is the GitHub repo, and .gitignore keeps
#     papers/*.pdf out of it. So a hosted build starts with an EMPTY corpus -- just the
#     .gitkeep that keeps the directory in git -- and the service is seedless until you
#     POST /upload. That is the honest state of a free deploy, not a misconfiguration.
# data/ is NOT copied and NOT persisted: container filesystems here are ephemeral, so an
# upload lives until the instance restarts. Point HELIOS_DATA_DIR at a mounted volume to
# keep uploads, and point HELIOS_PAPERS_DIR into the same mount so they are reindexed too.
COPY papers/ ./papers/

# Render injects PORT. The service reads HELIOS_PORT; serve.py maps one to the other
# so `render` and `python -m web.app` both do the right thing with no extra flags.
COPY serve.py ./serve.py

# The corpus directory is made here, wide open, rather than left to the app.
# RagEngine does `DB_DIR.mkdir(parents=True, exist_ok=True)`, and that only works if
# whoever the container runs as may write to /app. Render does not document which user
# that is, and a directory root created by root at 755 turns the first boot into
# "permission denied" that reads like a broken app instead of a broken image. Creating it
# at build time and opening it up makes the question stop mattering. (If HELIOS_DATA_DIR
# is later repointed at a mounted disk, the mount owns its own permissions -- see
# render.yaml.)
ENV HELIOS_DATA_DIR=/app/data
RUN mkdir -p /app/data && chmod 777 /app/data

EXPOSE 5178
CMD ["python", "serve.py"]
