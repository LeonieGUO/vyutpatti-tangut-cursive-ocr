"""Vyutpatti-Tangut-OCR v3.0: Clean-Room Multi-Script & Historical Tangut OCR Suite."""
from __future__ import annotations

__version__ = "3.0.0"

__all__ = [
    "__version__",
    "default_ocr_home",
    "VyutpattiBiLMV3",
    "VyutpattiGlyphV3",
    "VyutpattiLineV3",
    "VyutpattiOCREngine",
]


def __getattr__(name: str):
    if name == "VyutpattiBiLMV3":
        from .bilm_v3 import VyutpattiBiLMV3

        return VyutpattiBiLMV3
    if name == "VyutpattiGlyphV3":
        from .glyph_v3 import VyutpattiGlyphV3

        return VyutpattiGlyphV3
    if name == "VyutpattiLineV3":
        from .line_v3 import VyutpattiLineV3

        return VyutpattiLineV3
    if name in ("VyutpattiOCREngine", "default_ocr_home"):
        from . import engine_v3

        return getattr(engine_v3, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
