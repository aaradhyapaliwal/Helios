"""Stage 7: H.E.L.I.O.S. HUD -- PySide6 Jarvis-style overlay.

Drawn with native QPainter in paintEvent so Windows 11 gives us a clean rounded
glass card with no DWM border artifacts.

Three things make it feel live rather than a status card:
  * waveform bars driven by your actual mic level, not a synthetic loop
  * a typewriter reveal on Helios's reply, timed to the speech
  * an activity strip logging what each stage is doing
"""
from __future__ import annotations

import math
import random
import sys

from PySide6 import QtCore, QtGui, QtWidgets

# Palette
CARD_BG = QtGui.QColor(11, 18, 32, 240)      # #0b1220 with alpha
CYAN = "#3dd6f5"
GOLD = "#ffd166"
VIOLET = "#c58af9"
DIM = "#7c8ea3"

STATE_COLOR = {
    "STANDBY": "#2f81b4",
    "LISTENING": CYAN,
    "THINKING": VIOLET,
    "SPEAKING": GOLD,
    # Step 3: the overlay is a client now, so "cannot reach the service" is a state the
    # card has to show. set_state() ignores anything not in this table, so without this
    # entry both the server's shutdown frame and a dropped connection are silently
    # swallowed and the pill keeps claiming STANDBY.
    "OFFLINE": DIM,
}

# How fast the border pulse breathes, per state.
PULSE_RATE = {
    "STANDBY": 0.07,
    "LISTENING": 0.22,
    "THINKING": 0.14,
    "SPEAKING": 0.18,
    "OFFLINE": 0.03,
}


class WaveBars(QtWidgets.QWidget):
    """Level-reactive bars. Rise fast, fall slow, like a real VU meter."""

    BAR_COUNT = 16

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.active = False
        self.state = "STANDBY"
        self._phase = 0.0
        self._levels = [0.08] * self.BAR_COUNT
        self._input_level = 0.0
        self.setFixedHeight(28)
        self.setMinimumWidth(160)

        # A bell-shaped envelope so the bars read as a voice spectrum, not noise.
        self._envelope = [
            0.30 + 0.70 * math.sin(math.pi * (i + 0.5) / self.BAR_COUNT)
            for i in range(self.BAR_COUNT)
        ]

        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(40)

    def set_active(self, active: bool) -> None:
        self.active = active

    def set_level(self, level: float) -> None:
        """Push one RMS sample from the mic. Cheap enough to call per audio frame."""
        self._input_level = max(0.0, min(1.0, level * 12.0))  # RMS ~0.05 fills the meter

    def _tick(self) -> None:
        self._phase += 0.32
        # Decay the sample between reports so the meter settles instead of freezing.
        self._input_level *= 0.82

        for i in range(self.BAR_COUNT):
            if self.active:
                if self._input_level > 0.02:
                    target = self._input_level * self._envelope[i] * random.uniform(0.72, 1.15)
                else:
                    # Active but nothing said yet: a slow idle sweep.
                    target = 0.16 + 0.14 * abs(math.sin(self._phase * 0.5 + i * 0.45))
            else:
                target = 0.08

            current = self._levels[i]
            gain = 0.62 if target > current else 0.20
            self._levels[i] = current + (target - current) * gain

        self.update()

    def paintEvent(self, event) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        width = self.width()
        height = self.height()
        slot = width / self.BAR_COUNT
        bar_w = max(3.0, slot * 0.42)
        colour = QtGui.QColor(STATE_COLOR.get(self.state, CYAN))

        for i, level in enumerate(self._levels):
            h = max(3.0, min(level, 1.0) * (height - 6))
            x = i * slot + (slot - bar_w) / 2
            y = (height - h) / 2

            c = QtGui.QColor(colour)
            c.setAlpha(70 if not self.active else 235)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(c)
            painter.drawRoundedRect(x, y, bar_w, h, 2, 2)

            # Hot tip on the loudest bars.
            if self.active and level > 0.72:
                hot = QtGui.QColor(colour)
                hot.setAlpha(255)
                painter.setBrush(hot)
                painter.drawRoundedRect(x, y, bar_w, min(h, 5.0), 2, 2)


class HeliosHUD(QtWidgets.QWidget):
    WIDTH = 500
    HEIGHT = 212

    TYPE_INTERVAL_MS = 16
    TYPE_CHARS_PER_TICK = 2

    quitRequested = QtCore.Signal()

    def __init__(self, title: str = "HELIOS") -> None:
        super().__init__()
        self.setWindowTitle(title)
        self.setFixedSize(self.WIDTH, self.HEIGHT)

        # Windows 11 frameless overlay flags
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self.state = "STANDBY"
        self._pulse = 0.0
        self._border_color = QtGui.QColor(STATE_COLOR["STANDBY"])
        self._drag_offset: QtCore.QPoint | None = None

        # Typewriter state
        self._full_text = ""
        self._revealed = 0
        self._log: list[str] = []

        self._build_ui()
        self._apply_style()
        self._centre_top()

        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._animate)
        self._timer.start(50)

        self._type_timer = QtCore.QTimer(self)
        self._type_timer.setInterval(self.TYPE_INTERVAL_MS)
        self._type_timer.timeout.connect(self._type_tick)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Native QPainter drawing avoids Win11 borders and sizing bugs."""
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        rect = self.rect().adjusted(2, 2, -2, -2)
        radius = 16.0

        path = QtGui.QPainterPath()
        path.addRoundedRect(rect, radius, radius)

        painter.fillPath(path, CARD_BG)

        # Soft inner glow along the top edge.
        gradient = QtGui.QLinearGradient(rect.topLeft(), rect.bottomLeft())
        glow = QtGui.QColor(STATE_COLOR[self.state])
        glow.setAlpha(34)
        gradient.setColorAt(0.0, glow)
        glow.setAlpha(0)
        gradient.setColorAt(0.45, glow)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(gradient)
        painter.drawPath(path)

        # Pulsing border.
        pen = QtGui.QPen(self._border_color, 2.0)
        painter.setPen(pen)
        painter.drawPath(path)

    # -------------------------------------------------------------------- layout
    def _build_ui(self) -> None:
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(18, 14, 18, 12)
        main_layout.setSpacing(7)

        # Header: state pill + waveform
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(12)

        self.state_lbl = QtWidgets.QLabel("STANDBY")
        self.state_lbl.setObjectName("state")
        self.state_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        self.wave = WaveBars()

        # Hands-free mode has no keyboard path worth relying on: msvcrt.kbhit()
        # only sees keystrokes typed into the console, which is easy to miss when
        # the overlay, not the terminal, is what you are looking at. So the card
        # carries its own off switch.
        self.quit_btn = QtWidgets.QToolButton()
        self.quit_btn.setObjectName("quit")
        self.quit_btn.setText("×")
        self.quit_btn.setToolTip("Shut down HELIOS")
        self.quit_btn.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor))
        self.quit_btn.clicked.connect(self.quitRequested.emit)

        header.addWidget(self.state_lbl)
        header.addWidget(self.wave, 1)
        header.addWidget(self.quit_btn)
        main_layout.addLayout(header)

        # Counter strip
        counters = QtWidgets.QHBoxLayout()
        counters.setSpacing(8)

        self.papers_lbl = QtWidgets.QLabel("papers: 0")
        self.chunks_lbl = QtWidgets.QLabel("chunks: 0")
        self.hits_lbl = QtWidgets.QLabel("hits: 0")

        for i, lbl in enumerate((self.papers_lbl, self.chunks_lbl, self.hits_lbl)):
            lbl.setObjectName("counter")
            counters.addWidget(lbl)
            if i < 2:
                dot = QtWidgets.QLabel("·")
                dot.setObjectName("dot")
                counters.addWidget(dot)

        counters.addStretch(1)

        self.source_lbl = QtWidgets.QLabel("")
        self.source_lbl.setObjectName("source")
        counters.addWidget(self.source_lbl)

        main_layout.addLayout(counters)

        rule = QtWidgets.QFrame()
        rule.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        rule.setObjectName("rule")
        main_layout.addWidget(rule)

        # Transcript
        self.you_lbl = QtWidgets.QLabel("")
        self.you_lbl.setObjectName("you")
        self.you_lbl.setWordWrap(True)

        self.helios_lbl = QtWidgets.QLabel("")
        self.helios_lbl.setObjectName("helios")
        self.helios_lbl.setWordWrap(True)

        main_layout.addWidget(self.you_lbl)
        main_layout.addWidget(self.helios_lbl)

        # Activity strip: the most recent stage event
        self.log_lbl = QtWidgets.QLabel("boot")
        self.log_lbl.setObjectName("log")
        main_layout.addWidget(self.log_lbl)
        main_layout.addStretch(1)

    def _apply_style(self) -> None:
        accent = STATE_COLOR[self.state]
        self.setStyleSheet(
            f"""
            QLabel {{ font-family: "Segoe UI", Arial, sans-serif; color: {DIM}; }}
            QLabel#state {{
                color: #ffffff;
                background-color: {accent};
                padding: 4px 14px;
                border-radius: 8px;
                font-size: 11px;
                font-weight: bold;
                letter-spacing: 1px;
            }}
            QLabel#counter {{ font-size: 11px; color: {DIM}; }}
            QLabel#dot {{ font-size: 12px; color: #334155; }}
            QLabel#source {{ font-size: 10px; color: {DIM}; }}
            QFrame#rule {{ background-color: #1e293b; border: none; max-height: 1px; }}
            QLabel#you {{ color: {CYAN}; font-size: 11px; font-weight: 500; }}
            QLabel#helios {{ color: {GOLD}; font-size: 12px; font-weight: bold; }}
            QLabel#log {{ color: #55677d; font-size: 10px; letter-spacing: 0.5px; }}
            QToolButton#quit {{
                color: #55677d;
                background: transparent;
                border: none;
                font-size: 11px;
                font-weight: bold;
                padding: 0 4px;
            }}
            QToolButton#quit:hover {{ color: #ff6b6b; }}
            """
        )

    # --------------------------------------------------------------- public slots
    def set_state(self, state: str) -> None:
        state = state.upper()
        if state not in STATE_COLOR:
            return
        self.state = state
        self.state_lbl.setText(state)
        self.wave.state = state
        self.wave.set_active(state in {"LISTENING", "SPEAKING"})
        self._apply_style()
        self.log(state.lower())

    def set_stats(self, documents: int, chunks: int) -> None:
        self.papers_lbl.setText(f"papers: {documents}")
        self.chunks_lbl.setText(f"chunks: {chunks}")

    def set_hits(self, count: int) -> None:
        self.hits_lbl.setText(f"hits: {count}")

    def set_source(self, source: str) -> None:
        self.source_lbl.setText(source)

    def set_level(self, level: float) -> None:
        """Feed one mic RMS sample into the bars."""
        self.wave.set_level(level)

    def log(self, message: str) -> None:
        self._log.append(message)
        self._log = self._log[-20:]
        self.log_lbl.setText(f"· {message}")

    def say(self, you: str, helios: str) -> None:
        self.you_lbl.setText(f"> {you}" if you else "")
        self._start_typing(helios)

    # ------------------------------------------------------------- typewriter
    def _start_typing(self, text: str) -> None:
        self._full_text = text
        self._revealed = 0
        self.helios_lbl.setText("")
        if not text:
            self._type_timer.stop()
            return
        self._type_timer.start()

    def _type_tick(self) -> None:
        self._revealed = min(self._revealed + self.TYPE_CHARS_PER_TICK, len(self._full_text))
        shown = self._full_text[: self._revealed]
        if self._revealed < len(self._full_text):
            shown += " ▌"
        self.helios_lbl.setText(shown)
        if self._revealed >= len(self._full_text):
            self._type_timer.stop()

    # ---------------------------------------------------------------- animation
    def _animate(self) -> None:
        self._pulse = (self._pulse + PULSE_RATE.get(self.state, 0.1)) % (2 * math.pi)
        accent = QtGui.QColor(STATE_COLOR[self.state])
        accent.setAlpha(int(130 + 100 * math.sin(self._pulse)))
        self._border_color = accent
        self.update()

    def _centre_top(self) -> None:
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.move(screen.center().x() - self.WIDTH // 2, screen.top() + 30)

    # ------------------------------------------------------------------- dragging
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & QtCore.Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        self._drag_offset = None


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    hud = HeliosHUD()
    hud.set_stats(1, 20)
    hud.log("calibrated mic")
    hud.say("How is the GRU predictor evaluated?",
            "The GRU is evaluated on ADE and FDE metrics, and it beats the Kalman baseline on both.")
    hud.show()

    # Demo the mic-reactive bars without a mic.
    driver = QtCore.QTimer(hud)

    def fake_level() -> None:
        t = driver.elapsed() / 1000.0
        hud.set_level(0.05 * abs(math.sin(t * 2.2)))

    driver.timeout.connect(fake_level)
    driver.start(60)

    sys.exit(app.exec())
