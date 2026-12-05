"""Lightweight progress reporter for NEXML.

Works in terminals, Jupyter, and CI without extra dependencies.
Set NEXML_PROGRESS=off to silence, or pass progress=False to analyze().
"""

from __future__ import annotations

import os
import sys
import time
from typing import TextIO


_BAR_WIDTH = 40
_FILL = "█"
_EMPTY = "░"


def _is_notebook() -> bool:
    try:
        from IPython import get_ipython  # type: ignore

        return get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except Exception:
        return False


def _progress_enabled() -> bool:
    env = os.environ.get("NEXML_PROGRESS", "").lower()
    if env in ("0", "false", "off", "no"):
        return False
    if env in ("1", "true", "on", "yes"):
        return True
    return True  # default on


class ProgressReporter:
    """Draw a live progress bar with stage labels.

    Parameters
    ----------
    enabled : bool
        If False, all methods are no-ops.
    stream : TextIO
        Where to write. Defaults to sys.stderr (so stdout stays clean for JSON).
    """

    def __init__(self, enabled: bool | None = None, stream: TextIO | None = None):
        if enabled is None:
            enabled = _progress_enabled()
        self.enabled = enabled
        self.stream = stream or sys.stderr
        self._start_time: float | None = None
        self._last_len = 0
        self._notebook = _is_notebook()

    # ── Public API ──────────────────────────────────────────────────────
    def start(self, message: str = "NEXML analysis started") -> None:
        if not self.enabled:
            return
        self._start_time = time.time()
        self._write(f"🧠 {message}")

    def stage(self, label: str, detail: str, percent: int) -> None:
        """Draw a single progress frame.

        Parameters
        ----------
        label : str
            Stage name, e.g. "Detection".
        detail : str
            Short description, e.g. "drift, quality, spectral".
        percent : int
            Integer 0..100.
        """
        if not self.enabled:
            return
        percent = max(0, min(100, int(percent)))
        filled = int(_BAR_WIDTH * percent / 100)
        bar = _FILL * filled + _EMPTY * (_BAR_WIDTH - filled)
        elapsed = time.time() - (self._start_time or time.time())
        line = (
            f"  [{bar}] {percent:3d}%  · {label:<16} · {detail}  ({elapsed:.2f}s)"
        )
        self._write(line)

    def action(self, action: str, index: int, total: int, label: str = "Validation") -> None:
        """Per-action sub-progress inside the validation stage."""
        if not self.enabled:
            return
        # Use finer percent within 75–90% range
        base = 75
        span = 15
        pct = base + int(span * index / max(total, 1))
        self.stage(label, f"action {index}/{total}: {action}", pct)

    def done(self) -> None:
        if not self.enabled:
            return
        elapsed = time.time() - (self._start_time or time.time())
        if self._notebook:
            self._write(f"✅ NEXML analysis complete in {elapsed:.2f}s")
        else:
            # Newline so the next print starts cleanly
            self.stream.write("\n")
            self.stream.flush()
            self._write(f"✅ NEXML analysis complete in {elapsed:.2f}s")

    def warn(self, message: str) -> None:
        if not self.enabled:
            return
        self.stream.write("\n")
        self.stream.flush()
        self._write(f"⚠️  {message}")

    # ── Internals ───────────────────────────────────────────────────────
    def _write(self, text: str) -> None:
        if self._notebook:
            # Jupyter: no carriage-return trick, just print a line
            print(text, file=self.stream)
            return
        # Terminal: pad with spaces so shorter lines overwrite longer ones
        pad = max(0, self._last_len - len(text))
        self.stream.write("\r" + text + " " * pad)
        self.stream.flush()
        self._last_len = len(text)
