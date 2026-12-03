"""Terminal colors and small formatting helpers shared by the other modules."""

from __future__ import annotations

import threading

C_DIM, C_BOLD, C_CYAN, C_YEL, C_RED, C_OFF = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[31m", "\033[0m"

# The level meter and the live transcription both write to the same terminal line.
print_lock = threading.Lock()


def fmt_duration(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"
