"""Stage 5: the model call, and the two ways Helios is allowed to phrase an answer.

The settings used to live here as their own copies of OLLAMA_URL and the model name,
while config.py held the authoritative ones. When those two drift you get a model
that answers from a different Ollama instance than the one you are watching, and no
error to tell you so. Both values now come from config.py; the names are re-exported
only so `from src.brain import MODEL` keeps working.

Two prompts because the same answer reaches Helios through two doors that want
opposite things. A voice answer has to read as speech -- no bullets, no headings,
three sentences -- and the old prompt enforced exactly that. A web answer that
follows the same rules is worse than useless: it drops the citations the reader
came for and flattens a four-source comparison into a run-on sentence. The core
picks one per request; see src/core.py.

A typed error for "the model is not there". Ollama used to fail as a raw
urllib.error.URLError, which reaches an HTTP route as a 500 with no explanation: the
reader sees "Internal Server Error" and the log says "Connection refused". A deployed
instance hits this constantly -- the model is not inside the container -- so the
failure gets a name, carries the URL it tried, and the service turns it into a 503
that says what to set.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from src.config import (
    MODEL_API_KEY,
    MODEL_PROVIDER,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
    OLLAMA_URL,
)

MODEL = OLLAMA_MODEL  # re-export: config.py owns the value

# Spoken. Written to be read aloud, which is why markdown is banned outright:
# an asterisk is a sound Helios would have to make.
SYSTEM_PROMPT = (
    "You are HELIOS, an expert research intelligence system. "
    "Answer directly, conversationally, and concisely so your response "
    "sounds natural when read aloud. Never use bullet points, headings, "
    "code fences, or markdown. Three sentences maximum."
)

# Written. Structured, and told to name the paper each claim came from, because the
# retrieval results are in the context block with their source labels and the reader
# can see whether the answer is grounded or invented.
WEB_SYSTEM_PROMPT = (
    "You are HELIOS, an expert research intelligence system. "
    "Answer the question directly, then support it. Use short paragraphs or a brief "
    "list where structure genuinely helps. Cite the source paper for each claim in "
    "square brackets using the labels given in the context, for example "
    "[airport_collision_model.pdf, page 3]. If the context does not answer the "
    "question, say so plainly and answer from general knowledge instead, clearly "
    "marked as such. Keep the answer under 200 words."
)

PROMPTS = {
    "voice": SYSTEM_PROMPT,
    "web": WEB_SYSTEM_PROMPT,
}

# num_predict is a token ceiling, and the two channels need different ones. 200 tokens
# is roomy for "three sentences maximum" and clips a structured, cited answer around
# 150 words -- which truncates mid-sentence, the worst possible failure for a page
# whose whole point is readable citations. The voice number is also the cheaper one,
# and on a 3B model on CPU the difference is real time you hear as latency.
MAX_TOKENS = {"voice": 200, "web": 420}


class ModelUnavailable(RuntimeError):
    """Ollama answered nothing useable: refused, timed out, or returned junk.

    Distinct from a bad answer. A bad answer is the model being wrong, which is not
    this code's problem to report; this is the model being unreachable, which is a
    configuration problem and should read like one.
    """


def _chat_prefix() -> str:
    """The endpoint without the chat method -- which is where the listing hangs instead.

    Ollama's chat is /api/chat and its listing is /api/tags; the OpenAI dialect's chat is
    /v1/chat/completions and its listing is /v1/models. Both listings sit one method away
    from the chat call on the same prefix, so dropping the method and re-hanging the
    listing keeps whatever came before it, including a proxy mounted under its own subpath.
    Cut the wrong segment and the probe reports a 404 against a provider that answers
    questions perfectly well.
    """
    if MODEL_PROVIDER == "openai":
        if "/chat/completions" in OLLAMA_URL:
            return OLLAMA_URL.rsplit("/chat/completions", 1)[0]
        return OLLAMA_URL.rstrip("/")
    return OLLAMA_URL.rsplit("/chat", 1)[0]


def _listing_url() -> str:
    """The provider's "which models do you have" endpoint, derived from the chat one."""
    prefix = _chat_prefix()
    if MODEL_PROVIDER == "openai":
        # Some providers want /v1/models, some want /models. We try to be helpful.
        if prefix.endswith("/v1"):
            return f"{prefix}/models"
        return f"{prefix.rstrip('/')}/v1/models" if "api.groq.com" in prefix else f"{prefix.rstrip('/')}/models"
    return f"{prefix}/tags"


def probe(timeout: float = 3.0) -> dict:
    """Is there a model, and which one. Cheap enough to call at boot.

    Hits the provider's model listing on the same host the chat endpoint is on --
    /api/tags for Ollama, /v1/models for the OpenAI dialect. The answer goes into
    GET /stats so a reader can see the configured endpoint rather than guessing whether
    HELIOS is down or just cut off from its model.

    A hosted provider with no model listing is not the same as a model that is missing.
    A 404 there means "I cannot list", so model_present reports True and the real test
    becomes the question itself; reporting False would 503 every ask on a provider that
    answers questions perfectly well.
    """
    url = _listing_url()
    headers = {
        "User-Agent": "HELIOS/1.0",
        "Authorization": f"Bearer {MODEL_API_KEY}"
    } if MODEL_API_KEY else {"User-Agent": "HELIOS/1.0"}
    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if MODEL_PROVIDER == "openai" and exc.code in (404, 405):
            return {
                "reachable": True,
                "url": OLLAMA_URL,
                "models": [],
                "model_present": True,
                "note": f"{url} returned {exc.code}: this provider does not list models, so the model name was not verified.",
            }
        return {
            "reachable": False,
            "url": OLLAMA_URL,
            "error": f"HTTP {exc.code} at {url} (check your API key and URL)",
            "models": []
        }
    except Exception as exc:  # noqa: BLE001 -- the whole point is to not raise
        return {"reachable": False, "url": OLLAMA_URL, "error": f"{type(exc).__name__}: {exc}", "models": []}

    names = [m.get("name", "") or m.get("id", "") for m in data.get("models", data.get("data", []))]
    return {
        "reachable": True,
        "url": OLLAMA_URL,
        "models": names,
        "model_present": OLLAMA_MODEL in names,
    }


def ask(
    query: str,
    context: str | None = None,
    model: str = MODEL,
    system_prompt: str = SYSTEM_PROMPT,
    num_predict: int = 200,
) -> str:
    """One question in, one answer out, in whichever dialect the endpoint speaks.

    The two providers agree on almost everything -- a model name, a messages list, a
    token ceiling -- and disagree on three things: where the messages go, what the token
    ceiling is called, and where the answer sits in the reply. Both are built here so
    callers (src/core.py) never learn which provider is configured.
    """
    user_prompt = query
    if context:
        user_prompt = f"Context from indexed documents:\n{context}\n\nQuestion: {query}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    if MODEL_PROVIDER == "openai":
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.3,
            "max_tokens": num_predict,
        }
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "HELIOS/1.0",
            "Authorization": f"Bearer {MODEL_API_KEY}",
        }
        url = OLLAMA_URL
        if "/chat/completions" not in url:
            url = f"{url.rstrip('/')}/chat/completions"
    else:
        payload = {
            "model": model,
            "stream": False,
            "messages": messages,
            "options": {"temperature": 0.3, "num_predict": num_predict},
        }
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "HELIOS/1.0",
        }
        url = OLLAMA_URL
        if MODEL_API_KEY:
            headers["Authorization"] = f"Bearer {MODEL_API_KEY}"

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )

    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # A 401 with the key set correctly usually means the model name is not one this
        # account may call, which reads nothing like an auth failure unless it is named.
        body = exc.read().decode("utf-8", "replace")[:300]
        raise ModelUnavailable(
            f"the model endpoint at {OLLAMA_URL} refused with HTTP {exc.code}: {body}. "
            f"Check HELIOS_MODEL_API_KEY and that {OLLAMA_MODEL} is a model this account can call."
        ) from exc
    except urllib.error.URLError as exc:
        raise ModelUnavailable(
            f"cannot reach the model at {OLLAMA_URL}: {exc.reason}. "
            f"Set HELIOS_OLLAMA_URL to an endpoint this process can actually connect to."
        ) from exc
    except TimeoutError as exc:  # urllib raises socket.timeout, an alias of TimeoutError
        raise ModelUnavailable(
            f"the model at {OLLAMA_URL} gave up after {OLLAMA_TIMEOUT_SECONDS:.0f}s "
            f"(HELIOS_OLLAMA_TIMEOUT to change it)."
        ) from exc

    if MODEL_PROVIDER == "openai":
        try:
            choice = data["choices"][0]
            message = choice["message"] or {}
            content = message.get("content") or ""
            finish = choice.get("finish_reason")
            if not content.strip():
                # A reasoning model spends the whole max_tokens ceiling on
                # message.reasoning and returns message.content empty: HTTP 200, a
                # well-shaped reply, no answer. The text is in the other field, and
                # finish_reason says which one -- "length" means the budget ran out
                # mid-thought, "stop" means the model simply had nothing to say.
                content = message.get("reasoning") or ""
            if not content.strip():
                raise ModelUnavailable(
                    f"{OLLAMA_MODEL} answered with an empty message at {OLLAMA_URL}"
                    f"{f' (finish_reason: {finish})' if finish else ''}. "
                    f"Either the token ceiling ran out before the answer started, or the "
                    f"model name is not one this account can call."
                )
        except (KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ModelUnavailable(f"unexpected reply from {OLLAMA_URL}: {data!r:.200}") from exc
    else:
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ModelUnavailable(f"unexpected reply from {OLLAMA_URL}: {data!r:.200}") from exc

    return content.strip()


if __name__ == "__main__":
    print(ask("Summarise what multi-head attention does in the transformer architecture."))
