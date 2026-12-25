#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v3.0 — Clean-Room Unified Multi-Script Line Recognizer (`line_v3.py`).

Wraps `vyutpatti_line_v3_int8.onnx` (all 6,176 Unicode Tangut + 5,500 Han +
Gong/Sofronov IPA + Rhyme codes + Sanskrit IAST + Leipzig tags) with:
  - Unified horizontal & vertical (90 deg CCW auto-rotation) preprocessing
  - Native script-constrained CTC prefix beam decoding (`auto`, `tangut`, `han`,
    `ipa`, `rhyme`, `iast`, `leipzig`) eliminating cross-script hallucinations.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from .sequence_ocr import (
    GLOSS_TAG_ALPHABET,
    IAST_ALPHABET,
    IPA_ALPHABET,
    RHYME_ALPHABET,
    clean_iast_seq,
    clean_ipa_seq,
    clean_rhyme_seq,
    constrained_ctc_beam,
)


def prepare_line_64(gray_or_ink: np.ndarray, *, vertical: bool = False, img_h: int = 64, max_w: int = 1024) -> Optional[np.ndarray]:
    """Normalize a line or column crop into height=64 float32 ink [0, 1] (rotating vertical 90 deg CCW)."""
    if gray_or_ink.dtype == np.uint8:
        bg = float(np.percentile(gray_or_ink, 90))
        if bg < 60.0:
            bg = 255.0
        ink = np.clip((bg - gray_or_ink.astype(np.float32)) / max(bg, 1.0), 0.0, 1.0)
        ink[ink < 0.14] = 0.0
    else:
        ink = np.clip(gray_or_ink.astype(np.float32), 0.0, 1.0)

    if vertical:
        ink = np.rot90(ink, k=1)

    ys, xs = np.nonzero(ink > 0.14)
    if len(ys) < 6:
        return None
    crop = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    ch, cw = crop.shape
    pad_y = max(4, int(round(ch * 0.24)))
    pad_x = max(6, int(round(ch * 0.30)))
    crop = np.pad(crop, ((pad_y, pad_y), (pad_x, pad_x)), constant_values=0.0)

    nw = max(16, min(max_w, int(round(crop.shape[1] * (img_h / float(crop.shape[0]))))))
    # Round width to multiple of 16 for clean stride-4 CNN alignment
    nw = ((nw + 15) // 16) * 16
    out = cv2.resize(crop, (nw, img_h), interpolation=cv2.INTER_AREA if crop.shape[0] > img_h else cv2.INTER_CUBIC)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


class VyutpattiLineV3:
    """Clean-room unified multi-script CTC line recognizer (CPU ONNX)."""

    def __init__(self, model_dir: Path, threads: int = 4) -> None:
        meta_path = model_dir / "vyutpatti_line_v3.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing Line-v3 metadata: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.charset: List[str] = self.meta["charset"]
        self.c2i: Dict[str, int] = {c: i for i, c in enumerate(self.charset)}
        self.img_h: int = int(self.meta.get("imgHeight", 64))

        onnx_name = self.meta.get("onnxFile", "vyutpatti_line_v3_int8.onnx")
        onnx_path = model_dir / onnx_name
        if not onnx_path.exists():
            onnx_path = model_dir / "vyutpatti_line_v3.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"Missing Line-v3 ONNX weights under {model_dir}")

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

        # Precompute script-constrained CTC allowed token sets
        self.all_ids: Set[int] = set(range(len(self.charset)))
        self.tangut_ids: Set[int] = {0} | {
            i for i, c in enumerate(self.charset)
            if c and (0x17000 <= ord(c) <= 0x187FF or 0x18D00 <= ord(c) <= 0x18D7F or c in "□…，。、；：")
        }
        self.ipa_ids = self._allow(IPA_ALPHABET)
        self.rhyme_ids = self._allow(RHYME_ALPHABET)
        self.iast_ids = self._allow(IAST_ALPHABET)
        self.tag_ids = self._allow(GLOSS_TAG_ALPHABET)

    def _allow(self, chars) -> Set[int]:
        return {0} | {self.c2i[c] for c in chars if c in self.c2i}

    def recognize_topk(
        self,
        gray_or_ink: np.ndarray,
        *,
        script: str = "auto",
        vertical: bool = False,
        top_k: int = 8,
        beam_size: int = 12,
    ) -> List[Tuple[str, float]]:
        x = prepare_line_64(gray_or_ink, vertical=vertical, img_h=self.img_h)
        if x is None:
            return []
        idx, prob = self.sess.run(None, {"image": x[None, None]})

        allowed = {
            "auto": self.all_ids,
            "tangut": self.tangut_ids,
            "ipa": self.ipa_ids,
            "rhyme": self.rhyme_ids,
            "iast": self.iast_ids,
            "leipzig": self.tag_ids,
        }.get(script, self.all_ids)

        raw = constrained_ctc_beam(idx, prob, self.charset, allowed, beam_size=beam_size, top_k=top_k * 2)
        if script == "ipa":
            return [(clean_ipa_seq(s), p) for s, p in raw[:top_k] if clean_ipa_seq(s)]
        if script == "rhyme":
            cleaned = [(clean_rhyme_seq(s), p) for s, p in raw if clean_rhyme_seq(s) == "?" or re.fullmatch(r"[12]\.\d{2}", clean_rhyme_seq(s))]
            return cleaned[:top_k] if cleaned else [(clean_rhyme_seq(s), p) for s, p in raw[:top_k]]
        if script == "iast":
            return [(clean_iast_seq(s), p) for s, p in raw[:top_k] if clean_iast_seq(s)]
        return raw[:top_k]

    def recognize_line(self, gray_or_ink: np.ndarray, *, script: str = "auto", vertical: bool = False) -> str:
        cands = self.recognize_topk(gray_or_ink, script=script, vertical=vertical, top_k=1)
        return cands[0][0] if cands else ""
