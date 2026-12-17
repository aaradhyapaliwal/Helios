"""Bridge between the voice thread and the HUD.

The HUD must live on Qt's GUI thread (only there can it paint). The voice loop
runs on a background thread. This object is created on the GUI thread and its
slot-connected signals are queued there, so worker threads can call it freely.

Typical use in main.py:

    bridge = HeliosSignals()          # created with the HUD
    bridge.stateChanged.connect(hud.set_state)
    bridge.statsChanged.connect(hud.set_stats)
    bridge.hitsChanged.connect(hud.set_hits)
    bridge.sourceChanged.connect(hud.set_source)
    bridge.transcriptChanged.connect(hud.say)

    # worker thread:
    bridge.stateChanged.emit("THINKING")
"""
from __future__ import annotations

from PySide6 import QtCore


class HeliosSignals(QtCore.QObject):
    """Thread-safe signals a worker thread can emit to update the HUD."""

    stateChanged = QtCore.Signal(str)
    statsChanged = QtCore.Signal(int, int)
    hitsChanged = QtCore.Signal(int)
    sourceChanged = QtCore.Signal(str)
    transcriptChanged = QtCore.Signal(str, str)
    activityLogged = QtCore.Signal(str)
    levelReported = QtCore.Signal(float)
    shutdown = QtCore.Signal()
