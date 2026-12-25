#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v3.0 — Clean-Room Document Layout & Column/Line Segmenter (`layout_v3.py`).

100% pure OpenCV/NumPy layout segmentation supporting:
  - Vertical historical woodblock & Khara-Khoto manuscript pages (right-to-left columns)
  - Horizontal modern scholarly pages (top-to-bottom reading order)
  - Automatic orientation detection (vertical vs. horizontal)
  - Column-to-glyph segmentation for radical-aware Glyph-v3 + BiLM-v3 joint decoding
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def to_clean_ink(gray: np.ndarray) -> np.ndarray:
    """Adaptive local paper normalization returning float32 ink in [0, 1] (0=paper, 1=ink)."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    # Estimate smooth paper background (kernel large enough not to collapse inside thick strokes)
    k = max(41, (min(gray.shape[:2]) // 8) | 1)
    bg = cv2.morphologyEx(blur, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    p85 = float(np.percentile(gray, 85))
    bg = np.maximum(bg, max(p85 * 0.85, 60.0))
    diff = np.clip(bg - gray.astype(np.float32), 0.0, 255.0)
    ink = diff / np.maximum(bg, 60.0)
    ink[ink < 0.12] = 0.0
    if np.any(ink > 0.12):
        p98 = float(np.percentile(ink[ink > 0.12], 98))
        ink = np.clip(ink / max(p98, 0.30), 0.0, 1.0)
    return ink.astype(np.float32)


def detect_orientation(ink: np.ndarray) -> bool:
    """Return True if page appears predominantly vertical (woodblock/manuscript columns)."""
    bw = (ink > 0.22).astype(np.uint8)
    # Compare variance of vertical vs horizontal ink projection profiles
    h_prof = bw.mean(axis=1)
    v_prof = bw.mean(axis=0)
    h_valleys = float((h_prof < 0.015).mean())
    v_valleys = float((v_prof < 0.015).mean())
    # Vertical woodblocks have crisp regular vertical column gutters (higher v_valleys & sharp v_var)
    h_var = float(np.var(h_prof))
    v_var = float(np.var(v_prof))
    return (v_var * (1.0 + v_valleys)) > (h_var * (1.0 + h_valleys) * 1.15)


def segment_page_lines(
    gray: np.ndarray,
    *,
    vertical: Optional[bool] = None,
    min_band: int = 12,
) -> Dict:
    """
    Segment a page into ordered text lines (top-to-bottom) or vertical columns
    (right-to-left) using clean-room projection & connected-component grouping.

    Returns dict: {"vertical": bool, "boxes": List[Tuple[x0, y0, x1, y1]]}
    """
    H, W = gray.shape
    ink = to_clean_ink(gray)
    is_vert = detect_orientation(ink) if vertical is None else bool(vertical)
    bw = (ink > 0.22).astype(np.uint8)

    # Suppress ONLY thin page border / ruling lines (width <= 6px for vertical rules, height <= 6px for horizontal)
    bw_clean = bw.copy()
    if is_vert:
        v_cand = cv2.morphologyEx(bw * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(80, H // 3))))
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(v_cand, connectivity=8)
        for cid in range(1, n_cc):
            if st[cid, cv2.CC_STAT_WIDTH] <= 6:
                bw_clean[lbl == cid] = 0

        v_proj = bw_clean.mean(axis=0)
        cols: List[Tuple[int, int]] = []
        in_c = False
        st_x = 0
        for x in range(W):
            if v_proj[x] >= 0.008 and not in_c:
                in_c = True
                st_x = x
            elif v_proj[x] < 0.008 and in_c:
                in_c = False
                if x - st_x >= min_band:
                    cols.append((max(0, st_x - 2), min(W, x + 2)))
        if in_c and W - st_x >= min_band:
            cols.append((max(0, st_x - 2), W))

        boxes = []
        for x0, x1 in cols:
            ys = np.where(bw_clean[:, x0:x1].sum(axis=1) > 0)[0]
            if len(ys) < min_band:
                continue
            y0, y1 = max(0, int(ys[0]) - 4), min(H, int(ys[-1]) + 5)
            if y1 - y0 >= min_band:
                boxes.append((x0, y0, x1, y1))
        # Classical Tangut vertical reading order: RIGHT-TO-LEFT!
        boxes.sort(key=lambda b: -b[0])
        return {"vertical": True, "boxes": boxes}
    else:
        h_cand = cv2.morphologyEx(bw * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(80, W // 3), 1)))
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(h_cand, connectivity=8)
        for cid in range(1, n_cc):
            if st[cid, cv2.CC_STAT_HEIGHT] <= 6:
                bw_clean[lbl == cid] = 0

        h_proj = bw_clean.mean(axis=1)
        rows: List[Tuple[int, int]] = []
        in_r = False
        st_y = 0
        for y in range(H):
            if h_proj[y] >= 0.004 and not in_r:
                in_r = True
                st_y = y
            elif h_proj[y] < 0.004 and in_r:
                in_r = False
                if y - st_y >= min_band:
                    rows.append((max(0, st_y - 2), min(H, y + 2)))
        if in_r and H - st_y >= min_band:
            rows.append((max(0, st_y - 2), H))

        boxes = []
        for y0, y1 in rows:
            xs = np.where(bw_clean[y0:y1, :].sum(axis=0) > 0)[0]
            if len(xs) < min_band:
                continue
            x0, x1 = max(0, int(xs[0]) - 4), min(W, int(xs[-1]) + 5)
            if x1 - x0 >= min_band:
                boxes.append((x0, y0, x1, y1))
        boxes.sort(key=lambda b: b[1])
        return {"vertical": False, "boxes": boxes}
