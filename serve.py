"""Container entry point: start the web service on the port the platform chose.

    python serve.py         the same thing `python -m web.app` does, locally
    (Dockerfile CMD)        what the image runs

The only job here is the port. web/app.py reads HELIOS_PORT and defaults to 5178, but a
platform picks the port for you and hands it in as PORT -- Render does exactly this, and a
service listening on the wrong port is a service that fails its health check and never
starts. So: HELIOS_PORT wins if you set it, PORT is used if the platform set it, 5178
otherwise. Set before importing web.app, because that module reads the environment once,
at import.

One worker, and only one. chromadb.PersistentClient owns a sqlite file, and two uvicorn
workers are two processes opening it -- the second one gets "database is locked" or a
corrupt view of the corpus. Scaling HELIOS means scaling the model, not the process.
"""
from __future__ import annotations

import os
import sys


def resolve_port() -> str:
    explicit = os.environ.get("HELIOS_PORT")
    if explicit:
        return explicit
    platform = os.environ.get("PORT")
    return platform or "5178"


def main() -> None:
    port = resolve_port()
    os.environ["HELIOS_PORT"] = port

    import uvicorn

    from web.app import app

    # app (the object) rather than "web.app:app" (the string): the string form makes
    # uvicorn import the module in a fresh subprocess-less reload, and reload off by
    # default here anyway -- a container that reloads on a file that never changes is
    # just a slower container.
    uvicorn.run(app, host="0.0.0.0", port=int(port), log_level="info")


if __name__ == "__main__":
    sys.exit(main())
