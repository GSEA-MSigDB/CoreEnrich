"""Pytest defaults for the CoreEnrich suite."""

from __future__ import annotations

import os

# Headless Qt for GUI tests. A caller who already chose a platform keeps it.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
