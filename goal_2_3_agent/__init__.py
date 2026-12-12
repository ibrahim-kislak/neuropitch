"""2-3 Gol Analiz Sub-Agent paketi (adk web keşfi için `agent` modülünü dışa aktarır)."""

from __future__ import annotations

try:
    from . import agent
except ImportError:
    # google-adk henüz kurulu olmayan saf test ortamlarında alt modül importlarını engelleme
    agent = None  # type: ignore[assignment]

__all__ = ["agent"]
