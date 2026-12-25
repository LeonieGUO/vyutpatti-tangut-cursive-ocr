#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v3.0 — Unified Clean-Room OCR Engine (`engine_v3.py`).

100% independent Tangut OCR suite (zero third-party Tangut OCR dependencies):
  - `Vyutpatti-Glyph-v3`  : Radical-Aware Dual-Head ConvNeXt + ArcFace (6,176 Unicode Tangut)
  - `Vyutpatti-Line-v3`   : Unified Multi-Script SVTR-CTC (Tangut + Han + IPA + Rhyme + IAST + Leipzig)
  - `Vyutpatti-BiLM-v3`   : Joint Bidirectional Tangut Masked Transformer + Kneser-Ney 5-gram
  - `layout_v3`           : Clean-room vertical (R->L) & horizontal (T->B) page segmenter
  - `vlm_tier2` (optional): GPU `Vyutpatti-Tangut-VLM-OCR-3B` proofreading for severe manuscripts
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .bilm_v3 import VyutpattiBiLMV3
from .glyph_v3 import VyutpattiGlyphV3
from .layout_v3 import segment_page_lines
from .line_v3 import VyutpattiLineV3


def default_ocr_home() -> Path:
    return Path(os.environ.get("VYUTPATTI_OCR_HOME") or (Path.home() / ".vyutpatti-ocr"))


def imread_gray(path: Path) -> np.ndarray:
    g = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        sys.exit(f"Cannot read image: {path}")
    return g


class VyutpattiOCREngine:
    """Unified clean-room v3.0 Tangut OCR engine (pure CPU ONNX + optional GPU VLM Tier-2)."""

    def __init__(
        self,
        ocr_home: Optional[Path] = None,
        *,
        threads: int = 4,
        load_glyph: bool = True,
        load_line: bool = True,
        load_bilm: bool = True,
        vlm_model: Optional[str] = None,
    ) -> None:
        self.home = ocr_home or default_ocr_home()
        self.glyph: Optional[VyutpattiGlyphV3] = None
        self.line: Optional[VyutpattiLineV3] = None
        self.bilm: Optional[VyutpattiBiLMV3] = None
        self.vlm = None

        if load_glyph and (self.home / "glyph_v3" / "vyutpatti_glyph_v3.json").exists():
            self.glyph = VyutpattiGlyphV3(self.home / "glyph_v3", threads=threads)
        if load_line and (self.home / "line_v3" / "vyutpatti_line_v3.json").exists():
            self.line = VyutpattiLineV3(self.home / "line_v3", threads=threads)
        if load_bilm and (self.home / "bilm_v3" / "vyutpatti_bilm_v3.json").exists():
            self.bilm = VyutpattiBiLMV3(self.home / "bilm_v3", threads=threads)
        if vlm_model:
            from .vlm_tier2 import VyutpattiVLMTier2

            self.vlm = VyutpattiVLMTier2(vlm_model)

    def read_glyph(self, gray: np.ndarray, *, top_k: int = 24, cursive_boost: float = 0.0) -> Dict:
        if self.glyph is None:
            raise RuntimeError(f"Glyph-v3 weights not found under {self.home / 'glyph_v3'}")
        res = self.glyph.recognize(gray, top_k=top_k, three_view=True, cursive_boost=cursive_boost)
        res.pop("embedding", None)
        return res

    def read_glyph_sequence(
        self,
        crops: List[np.ndarray],
        *,
        top_k: int = 24,
        cursive_boost: float = 0.0,
        use_bilm: bool = True,
    ) -> Dict:
        if self.glyph is None:
            raise RuntimeError(f"Glyph-v3 weights not found under {self.home / 'glyph_v3'}")
        seq_cands = []
        per_glyph = []
        for g in crops:
            r = self.glyph.recognize(g, top_k=top_k, three_view=True, cursive_boost=cursive_boost)
            seq_cands.append(r["candidates"])
            per_glyph.append({"raw_top1": r["char"], "radicals": r["radicals"], "top5": r["candidates"][:5]})

        if use_bilm and self.bilm is not None:
            rescored = self.bilm.rescore(seq_cands)
        else:
            raw = "".join(p["raw_top1"] for p in per_glyph)
            rescored = {"text": raw, "raw_top1_text": raw, "changed_positions": []}

        return {**rescored, "glyphs": per_glyph}

    def read_line(
        self,
        gray: np.ndarray,
        *,
        script: str = "auto",
        vertical: bool = False,
        use_vlm: bool = False,
    ) -> Dict:
        draft = ""
        if self.line is not None:
            draft = self.line.recognize_line(gray, script=script, vertical=vertical)
        final = draft
        if use_vlm and self.vlm is not None:
            final = self.vlm.recognize_line(gray, draft_text=draft)
        return {"text": final, "draft": draft, "vlm_used": bool(use_vlm and self.vlm is not None)}

    def read_page(
        self,
        gray: np.ndarray,
        *,
        vertical: Optional[bool] = None,
        script: str = "auto",
        use_vlm: bool = False,
    ) -> Dict:
        t0 = time.perf_counter()
        seg = segment_page_lines(gray, vertical=vertical)
        is_vert = seg["vertical"]
        lines_out = []
        for box in seg["boxes"]:
            x0, y0, x1, y1 = box
            crop = gray[y0:y1, x0:x1]
            r = self.read_line(crop, script=script, vertical=is_vert, use_vlm=use_vlm)
            lines_out.append({"bbox": list(box), **r})
        return {
            "vertical": is_vert,
            "width": int(gray.shape[1]),
            "height": int(gray.shape[0]),
            "lines": lines_out,
            "seconds": round(time.perf_counter() - t0, 2),
        }

    def restore_lacunae(self, text: str, top_k: int = 5) -> List[Dict]:
        if self.bilm is None:
            raise RuntimeError(f"BiLM-v3 weights not found under {self.home / 'bilm_v3'}")
        return self.bilm.restore_lacunae(text, top_k=top_k)


def main() -> None:
    ap = argparse.ArgumentParser(description="Vyutpatti-Tangut-OCR v3.0 Clean-Room CLI")
    ap.add_argument("images", nargs="*", type=Path, help="Input line, page, or glyph image(s)")
    ap.add_argument("--mode", choices=("page", "line", "glyph", "glyph-seq", "restore"), default="page")
    ap.add_argument("--script", choices=("auto", "tangut", "ipa", "rhyme", "iast", "leipzig"), default="auto")
    ap.add_argument("--direction", choices=("auto", "h", "v"), default="auto")
    ap.add_argument("--cursive-boost", type=float, default=0.0, help="ArcFace cursive prototype fusion boost")
    ap.add_argument("--restore-text", default="", help="Tangut string with lacuna `□` for `--mode restore`")
    ap.add_argument("--vlm-model", default=None, help="Optional GPU Tier-2 VLM model ID (e.g. XiajieGuo/vyutpatti-tangut-vlm-ocr-3b)")
    ap.add_argument("--ocr-home", type=Path, default=None, help="Model directory (default: ~/.vyutpatti-ocr)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    eng = VyutpattiOCREngine(ocr_home=args.ocr_home, threads=args.threads, vlm_model=args.vlm_model)
    vert = {"auto": None, "v": True, "h": False}[args.direction]

    if args.mode == "restore":
        res = eng.restore_lacunae(args.restore_text)
        out_obj = {"input": args.restore_text, "restorations": res}
        print(json.dumps(out_obj, ensure_ascii=False, indent=2))
    elif args.mode == "glyph-seq":
        crops = [imread_gray(p) for p in args.images]
        out_obj = eng.read_glyph_sequence(crops, cursive_boost=args.cursive_boost)
        print(out_obj["text"])
    else:
        results = []
        for p in args.images:
            g = imread_gray(p)
            if args.mode == "glyph":
                r = eng.read_glyph(g, cursive_boost=args.cursive_boost)
                print(" ".join(c for c, _ in r["candidates"][:10]))
            elif args.mode == "line":
                r = eng.read_line(g, script=args.script, vertical=bool(vert), use_vlm=bool(args.vlm_model))
                print(r["text"])
            else:
                r = eng.read_page(g, vertical=vert, script=args.script, use_vlm=bool(args.vlm_model))
                print("\n".join(ln["text"] for ln in r["lines"]))
            results.append({"image": str(p), **r})
        out_obj = results

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
