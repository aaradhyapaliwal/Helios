"""Fan-out of core progress events to every live client.

Why this file exists as a separate thing: HeliosCore.answer() is blocking. It calls
Ollama with urllib, queries ChromaDB, and encodes an embedding, all synchronously. So
FastAPI runs it on its threadpool -- a plain `def` route -- and the `progress` callback
that core invokes therefore fires on a *worker thread*.

Websockets do not belong to that thread. Starlette's asyncio machinery will not tolerate
being poked from outside the event loop, and the failure is not a clean exception -- it is
a half-delivered frame or a swallowed one. So a worker thread never touches a websocket.
It calls publish(), which hops onto the loop with call_soon_threadsafe and enqueues there.

That hop is the whole reason a bus sits between the core and the sockets rather than each
route holding a list of connections.

Each subscriber gets its own bounded queue. A slow client cannot stall the answer: when
its queue is full the *oldest* event is dropped for that client, because for a state pill
and a waveform, the current event is worth more than the one from two seconds ago. Drops
are counted, not silent -- a client that lost frames should know it lost frames.

Every event carries a monotonically increasing sequence number. A client that sees 41
then 44 knows it missed two, instead of silently rendering a world that skipped them.
"""
from __future__ import annotations

import asyncio
import itertools
import time
from typing import Any

# Per-client depth. An answer emits roughly eight events; a backlog longer than this is
# a client that is not reading, and the useful events are the recent ones.
SUBSCRIBER_QUEUE_SIZE = 64


class EventBus:
    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sequence = itertools.count(1)
        self.dropped = 0  # events lost because a client stopped reading

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Called once, from the lifespan handler, where the loop is known."""
        self._loop = loop

    # ------------------------------------------------------------- subscribing
    def subscribe(self) -> asyncio.Queue:
        """Hand a client a queue. Must be called from the event loop."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_SIZE)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._subscribers.discard(queue)

    # ------------------------------------------------------------- publishing
    def publish(self, event: str, data: dict[str, Any] | None = None) -> None:
        """Thread-safe. Safe to call from a threadpool worker or from the loop itself."""
        frame = {
            "seq": next(self._sequence),
            "event": event,
            "data": data or {},
            "at": time.time(),
        }

        if not self._subscribers:
            return

        loop = self._loop
        if loop is None or loop.is_closed():
            # No loop means no web clients. The terminal/HUD entry points publish
            # through the same object, so this is a normal state, not a bug.
            return

        # Are we already on the loop? get_running_loop() raises RuntimeError when the
        # calling thread has no loop at all -- which is the normal case here, because a
        # threadpool worker is one of those threads. So the question is asked with a
        # net under it rather than assumed.
        try:
            current: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            current = None

        if current is loop:
            # Already on the loop: enqueue directly. Wrapping this in call_soon_threadsafe
            # would work, but it defers delivery one turn for no reason, and the ordering
            # of a state change against the log line that explains it is the point.
            for queue in list(self._subscribers):
                self._offer(queue, frame)
            return

        for queue in list(self._subscribers):
            loop.call_soon_threadsafe(self._offer, queue, frame)

    def next_seq(self) -> int:
        """Sequence numbers stay global even for private streams, so a client that
        watched both a stream and /events sees one consistent numbering."""
        return next(self._sequence)

    def _offer(self, queue: asyncio.Queue, frame: dict) -> None:
        try:
            queue.put_nowait(frame)
        except asyncio.QueueFull:
            try:
                queue.get_nowait()  # drop the stalest event, keep the freshest
            except asyncio.QueueEmpty:
                pass
            self.dropped += 1
            try:
                queue.put_nowait(frame)
            except asyncio.QueueFull:
                pass

    @property
    def client_count(self) -> int:
        return len(self._subscribers)
