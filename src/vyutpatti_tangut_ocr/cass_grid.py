#!/usr/bin/env python3
"""
Geometry-first morphological grid detector, cell cleaner, Tangut glyph
pre-segmenter (punctuation/footnote/lacuna stripping + multi-glyph splitting),
and visual descriptor extractors for CASS four-line / three-line interlinear
Tangut academic tables (社科院四行對譯法 / 陀羅尼三行對譯表).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def deskew_gray(gray: np.ndarray, max_angle: float = 3.0) -> np.ndarray:
    """Sub-degree deskew based on long horizontal table rule orientation."""
    H, W = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    lines = cv2.HoughLinesP(bw, 1, np.pi / 720.0, threshold=max(80, W // 8), minLineLength=max(80, W // 6), maxLineGap=10)
    if lines is None or len(lines) < 2:
        return gray
    angles = []
    for ln in lines.reshape(-1, 4):
        x1, y1, x2, y2 = int(ln[0]), int(ln[1]), int(ln[2]), int(ln[3])
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 50:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        if abs(ang) <= max_angle:
            angles.append(ang)
    if not angles:
        return gray
    med = float(np.median(angles))
    if abs(med) < 0.08:
        return gray
    M = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), med, 1.0)
    return cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _infer_columns_from_ink_valleys(
    gray: np.ndarray,
    tx: int,
    ty: int,
    tw: int,
    row_ys: List[Tuple[int, int]],
    min_cols: int = 3,
) -> List[int]:
    """
    Infer shared vertical column split positions across a group of aligned rows
    that lack vertical border rules (e.g., three-line academic tables / 三線表
    or whitespace-aligned interlinear layouts).

    Returns sorted relative X-coordinates in [0, tw - 1] including 0 and tw - 1.
    """
    if not row_ys or tw < 60:
        return [0, tw - 1]

    # Build normalized ink presence projection summed across candidate multi-token rows
    # Exclude very tall merged prose rows from voting
    heights = [y1 - y0 for y0, y1 in row_ys]
    med_h = float(np.median(heights)) if heights else 30.0
    col_votes = np.zeros(tw, dtype=np.float32)
    n_voters = 0

    for y0, y1 in row_ys:
        rh = y1 - y0
        if rh > med_h * 2.2 or rh < 10:
            continue
        strip = gray[ty + y0:ty + y1, tx:tx + tw]
        if strip.size == 0:
            continue
        bg = float(np.percentile(strip, 90))
        if bg < 60:
            bg = 255.0
        ink = np.clip((bg - strip.astype(np.float32)) / max(bg, 1.0), 0.0, 1.0)
        # Trim top/bottom 2px to avoid horizontal rule remnants
        if rh > 8:
            ink = ink[2:-2, :]
        # Column ink density per X
        x_prof = (ink > 0.22).mean(axis=0)
        # Skip sparse or single-block prose rows (density > 0.85 across whole width)
        active_frac = float((x_prof > 0.02).mean())
        if active_frac < 0.06 or active_frac > 0.88:
            continue
        col_votes += (x_prof > 0.02).astype(np.float32)
        n_voters += 1

    if n_voters < 2:
        return [0, tw - 1]

    # A valley is an X-run where zero (or almost zero) voting rows have ink
    is_gap = col_votes <= max(0.0, n_voters * 0.10)
    min_gap_w = max(5, int(round(med_h * 0.22)))
    splits: List[int] = [0]
    x = 0
    while x < tw:
        if is_gap[x]:
            end = x
            while end < tw and is_gap[end]:
                end += 1
            gap_w = end - x
            # Ignore outer margins
            if x > 12 and end < tw - 12 and gap_w >= min_gap_w:
                mid = (x + end) // 2
                if mid - splits[-1] >= max(16, int(med_h * 0.55)):
                    splits.append(mid)
            x = end
        else:
            x += 1
    if tw - 1 - splits[-1] >= 12:
        splits.append(tw - 1)
    else:
        splits[-1] = tw - 1

    if len(splits) - 1 < min_cols:
        return [0, tw - 1]
    return splits


def detect_borderless_interlinear_tables(gray: np.ndarray) -> List[Dict]:
    """
    Stanza-window fallback parser for borderless or three-line (三線表) interlinear
    Tangut tables (such as journal papers using Word tabs, Leipzig glossing, or
    LaTeX expex/gb4e without vertical rules) when no full Word-bordered grid is
    detected on the page.

    Because column widths vary from stanza to stanza in borderless interlinear
    layouts (e.g., 1-char vs 2-to-4-char compound words), column valleys are
    inferred *per 3-line / 4-line stanza window* rather than across the entire page.
    """
    H, W = gray.shape
    bg = float(np.percentile(gray, 90))
    if bg < 60:
        bg = 255.0
    ink = np.clip((bg - gray.astype(np.float32)) / max(bg, 1.0), 0.0, 1.0)
    bw = (ink > 0.22).astype(np.uint8)

    # Suppress very long horizontal rules (headers/footnote dividers/three-line rules)
    h_rules = cv2.morphologyEx(bw * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(50, W // 8), 1)))
    bw_text = bw.copy()
    bw_text[cv2.dilate(h_rules, np.ones((3, 3), np.uint8)) > 0] = 0

    h_proj = bw_text.mean(axis=1)
    lines: List[Tuple[int, int]] = []
    in_line = False
    start = 0
    for y in range(H):
        if h_proj[y] >= 0.004 and not in_line:
            in_line = True
            start = y
        elif h_proj[y] < 0.004 and in_line:
            in_line = False
            if y - start >= 10:
                lines.append((max(0, start - 2), min(H, y + 2)))
    if in_line and H - start >= 10:
        lines.append((max(0, start - 2), H))

    if len(lines) < 3:
        return []

    line_hs = [y1 - y0 for y0, y1 in lines]
    med_h = float(np.median(line_hs))
    intra_max_gap = max(14.0, med_h * 0.90)

    def _try_stanza_window(win: List[Tuple[int, int]]) -> Optional[Dict]:
        # Require tight, consistent intra-stanza vertical spacing (rejects inter-stanza gaps
        # and tall embedded figures)
        gaps = []
        for j in range(len(win)):
            rh = win[j][1] - win[j][0]
            if rh > med_h * 2.2 or rh < 10:
                return None
            if j > 0:
                g = win[j][0] - win[j - 1][1]
                if g > intra_max_gap:
                    return None
                gaps.append(g)
        if gaps and max(gaps) > max(min(gaps) * 1.65 + 4, 18):
            return None

        ty, ty1 = win[0][0], win[-1][1]
        sub_bw = bw_text[ty:ty1, :]
        xs_active = np.where(sub_bw.sum(axis=0) > 0)[0]
        if len(xs_active) < 40:
            return None
        tx = max(0, int(xs_active[0]) - 6)
        tx1 = min(W, int(xs_active[-1]) + 7)
        tw = tx1 - tx
        if tw < W * 0.18:
            return None

        # Compute strict zero-ink vertical valleys across ALL rows in this stanza window
        col_busy = np.zeros(tw, dtype=np.int32)
        for y0, y1 in win:
            strip = bw_text[y0:y1, tx:tx1]
            col_busy += (strip.mean(axis=0) > 0.015).astype(np.int32)

        is_gap = col_busy == 0
        min_gap_w = max(4, int(round(med_h * 0.15)))
        splits: List[int] = [0]
        x = 0
        while x < tw:
            if is_gap[x]:
                end = x
                while end < tw and is_gap[end]:
                    end += 1
                if x > 6 and end < tw - 6 and (end - x) >= min_gap_w:
                    mid = (x + end) // 2
                    if mid - splits[-1] >= max(16, int(med_h * 0.50)):
                        splits.append(mid)
                x = end
            else:
                x += 1
        if tw - 1 - splits[-1] >= 12:
            splits.append(tw - 1)
        else:
            splits[-1] = tw - 1

        n_cols = len(splits) - 1
        if n_cols < 3:
            return None

        # Verify genuine interlinear alignment: every row in the window must populate
        # at least 65% of the inferred columns (rejects ordinary body prose or footnotes!)
        rows = []
        for y0, y1 in win:
            cells = []
            non_empty_c = 0
            for ci in range(n_cols):
                x0, x1 = tx + splits[ci], tx + splits[ci + 1]
                cells.append((x0, y0, x1, y1))
                if bw_text[y0:y1, x0:x1].sum() >= 6:
                    non_empty_c += 1
            if non_empty_c < max(3, int(round(n_cols * 0.65))):
                return None
            rows.append({"y0": y0, "y1": y1, "cells": cells})

        # Reject dense CJK body prose where whitespace between columns is tiny
        total_gap_px = int(is_gap.sum())
        gap_ratio = total_gap_px / float(max(tw, 1))
        if gap_ratio < 0.14:
            return None

        return {
            "bbox": (tx, ty, tx1, ty1),
            "rows": rows,
            "borderless": True,
            "_n_cols": n_cols,
            "_gap_ratio": gap_ratio,
        }

    # Greedily match non-overlapping 4-line or 3-line borderless stanzas top-to-bottom.
    # Includes 1-line lookahead so a trailing prose intro line above a stanza never hijacks
    # its top row (which would reduce column count by merging adjacent columns).
    tables: List[Dict] = []
    i = 0
    n_lines = len(lines)
    while i <= n_lines - 3:
        cand3 = _try_stanza_window(lines[i : i + 3])
        cand4 = _try_stanza_window(lines[i : i + 4]) if i + 4 <= n_lines else None
        next3 = _try_stanza_window(lines[i + 1 : i + 4]) if i + 4 <= n_lines else None

        # Choose best candidate starting at i: only prefer 4-line over 3-line if adding the 4th
        # line preserves column structure (doesn't collapse columns by >1).
        best_i = None
        if cand4 is not None and (cand3 is None or cand4["_n_cols"] >= cand3["_n_cols"] - 1):
            best_i = (4, cand4)
        elif cand3 is not None:
            best_i = (3, cand3)

        if best_i is not None:
            step, tab = best_i
            # Lookahead guard: if starting 1 line later yields a much cleaner stanza (>= +2 cols),
            # line i is almost certainly a prose intro line preceding the stanza — skip line i!
            if next3 is not None and next3["_n_cols"] >= tab["_n_cols"] + 2:
                i += 1
                continue
            tab.pop("_n_cols", None)
            tab.pop("_gap_ratio", None)
            tables.append(tab)
            i += step
        else:
            i += 1

    tables.sort(key=lambda t: t["bbox"][1])
    return tables


def detect_tables_and_cells(
    gray: np.ndarray,
    *,
    allow_borderless: bool = True,
) -> Tuple[List[Dict], np.ndarray, np.ndarray]:
    """
    Detect all Word-style bordered tables and exact cell coordinates (including
    arbitrary merged cells such as colspan=2 glosses or full-width free translations).
    Also supports three-line tables (horizontal rules without vertical gridlines)
    and borderless whitespace-aligned interlinear tables when `allow_borderless=True`.

    Returns:
      tables: list of dicts {"bbox": (x0, y0, x1, y1), "rows": [{"y0", "y1", "cells": [(x0,y0,x1,y1), ...]}]}
      h_mask: binary horizontal rule mask
      v_mask: binary vertical rule mask
    """
    H, W = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)

    hk = max(45, W // 16)
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1)))
    vk_short = max(18, int(min(H, W) * 0.022))
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_short)))

    h_dil = cv2.dilate(h_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)))
    v_dil = cv2.dilate(v_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
    grid = cv2.bitwise_or(h_dil, v_dil)

    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
    tables: List[Dict] = []

    for tid in range(1, num_lbl):
        tx, ty, tw, th, _ = stats[tid]
        if tw < W * 0.25 or th < 24:
            continue
        sub_h = h_dil[ty:ty + th, tx:tx + tw]
        sub_bw = bw[ty:ty + th, tx:tx + tw]

        h_proj = (sub_h > 0).sum(axis=1)
        ys_raw = np.where(h_proj >= tw * 0.35)[0]
        if len(ys_raw) == 0:
            continue
        ys: List[int] = []
        grp = [int(ys_raw[0])]
        for y in ys_raw[1:]:
            if int(y) - grp[-1] <= 5:
                grp.append(int(y))
            else:
                ys.append(int(round(np.mean(grp))))
                grp = [int(y)]
        ys.append(int(round(np.mean(grp))))
        if len(ys) < 2:
            continue

        row_xs_raw: List[Optional[List[int]]] = []
        for ri in range(len(ys) - 1):
            y0, y1 = ys[ri], ys[ri + 1]
            rh = y1 - y0
            if rh < 14:
                row_xs_raw.append(None)
                continue
            strip = sub_bw[y0:y1 + 1, :]
            col_fill_strict = (strip > 0).mean(axis=0)
            strip_d = cv2.dilate(strip, np.ones((1, 3), np.uint8))
            col_fill_d = (strip_d > 0).mean(axis=0)
            top_touch = (strip_d[:max(3, rh // 8), :] > 0).mean(axis=0)
            bot_touch = (strip_d[-max(3, rh // 8):, :] > 0).mean(axis=0)
            is_border = ((col_fill_strict >= 0.88) | (col_fill_d >= 0.96)) & (top_touch >= 0.80) & (bot_touch >= 0.80)
            xs_raw = np.where(is_border)[0]
            xs: List[int] = []
            if len(xs_raw) > 0:
                grp = [int(xs_raw[0])]
                for x in xs_raw[1:]:
                    if int(x) - grp[-1] <= 5:
                        grp.append(int(x))
                    else:
                        xs.append(int(round(np.mean(grp))))
                        grp = [int(x)]
                xs.append(int(round(np.mean(grp))))
            row_xs_raw.append(xs)

        # Cross-row table column consensus: eliminates rare tall Tangut strokes
        # that happen to touch top & bottom borders within a single row.
        multi_col_rows = [xs for xs in row_xs_raw if xs is not None and len(xs) >= 3]
        if len(multi_col_rows) >= 2:
            votes = np.zeros(tw, dtype=np.int32)
            for xs in multi_col_rows:
                for x in xs:
                    votes[max(0, x - 3):min(tw, x + 4)] += 1
            min_votes = max(2, int(round(len(multi_col_rows) * 0.25)))
        else:
            votes = np.full(tw, 2, dtype=np.int32)
            min_votes = 1

        rows = []
        for ri, xs in enumerate(row_xs_raw):
            if xs is None:
                continue
            y0, y1 = ys[ri], ys[ri + 1]
            xs_clean = [x for x in xs if votes[x] >= min_votes or x <= 12 or x >= tw - 13]
            if not xs_clean or xs_clean[0] > 15:
                xs_clean.insert(0, 0)
            if tw - 1 - xs_clean[-1] > 15:
                xs_clean.append(tw - 1)
            cells = []
            for ci in range(len(xs_clean) - 1):
                x0, x1 = xs_clean[ci], xs_clean[ci + 1]
                if x1 - x0 < 12:
                    continue
                cells.append((tx + x0, ty + y0, tx + x1, ty + y1))
            if cells:
                rows.append({"y0": ty + y0, "y1": ty + y1, "cells": cells})
        if rows:
            # Three-line table upgrade: if a horizontal-rule table has NO internal vertical lines
            # (every row has only 1 cell), attempt valley-based column inference when allowed.
            if allow_borderless and all(len(r["cells"]) == 1 for r in rows) and len(rows) >= 3:
                rel_ys = [(r["y0"] - ty, r["y1"] - ty) for r in rows]
                inferred = _infer_columns_from_ink_valleys(gray, tx, ty, tw, rel_ys, min_cols=3)
                if len(inferred) - 1 >= 3:
                    upgraded_rows = []
                    for r in rows:
                        ry0, ry1 = r["y0"], r["y1"]
                        strip = gray[ry0:ry1, tx:tx + tw]
                        bg = float(np.percentile(strip, 90)) if strip.size else 255.0
                        ink_r = np.clip((max(bg, 60.0) - strip.astype(np.float32)) / max(bg, 60.0), 0.0, 1.0)
                        cuts_ink = sum(
                            1 for sx in inferred[1:-1]
                            if (ink_r[:, max(0, sx - 2):min(tw, sx + 3)] > 0.22).mean() > 0.08
                        )
                        if cuts_ink >= max(2, int((len(inferred) - 2) * 0.45)):
                            upgraded_rows.append(r)
                        else:
                            cells = [
                                (tx + inferred[ci], ry0, tx + inferred[ci + 1], ry1)
                                for ci in range(len(inferred) - 1)
                                if inferred[ci + 1] - inferred[ci] >= 12
                            ]
                            upgraded_rows.append({"y0": ry0, "y1": ry1, "cells": cells or r["cells"]})
                    rows = upgraded_rows
            tables.append({"bbox": (tx, ty, tx + tw, ty + th), "rows": rows})

    tables.sort(key=lambda t: t["bbox"][1])
    if not tables and allow_borderless:
        tables = detect_borderless_interlinear_tables(gray)
    return tables, h_dil, v_dil


def crop_cell_ink(
    gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
    h_mask: Optional[np.ndarray] = None,
    v_mask: Optional[np.ndarray] = None,
    margin: int = 3,
) -> np.ndarray:
    """
    Crop a table cell cleanly with border removal and return normalized ink float32 [0, 1]
    (0 = white paper, 1 = dark ink).
    """
    x0, y0, x1, y1 = bbox
    H, W = gray.shape
    ix0 = min(W - 1, max(0, x0 + margin))
    iy0 = min(H - 1, max(0, y0 + margin))
    ix1 = max(ix0 + 1, min(W, x1 - margin))
    iy1 = max(iy0 + 1, min(H, y1 - margin))

    crop = gray[iy0:iy1, ix0:ix1].copy()
    if h_mask is not None and v_mask is not None:
        bm = cv2.bitwise_or(h_mask[iy0:iy1, ix0:ix1], v_mask[iy0:iy1, ix0:ix1])
        # Only erase border mask pixels near outer edges (within 3px) so internal horizontal strokes are never harmed
        edge_zone = np.zeros_like(bm)
        ew = min(3, bm.shape[1] // 4)
        eh = min(3, bm.shape[0] // 4)
        if eh > 0:
            edge_zone[:eh, :] = 255
            edge_zone[-eh:, :] = 255
        if ew > 0:
            edge_zone[:, :ew] = 255
            edge_zone[:, -ew:] = 255
        erase = cv2.bitwise_and(bm, edge_zone)
        crop[erase > 0] = 255

    # Local paper background normalization (suppresses faint paper bleed-through)
    bg = float(np.percentile(crop, 90))
    if bg < 60:
        bg = 255.0
    ink = np.clip((bg - crop.astype(np.float32)) / max(bg, 1.0), 0.0, 1.0)
    # Suppress light bleed-through noise (< 0.14 relative darkness)
    ink[ink < 0.14] = 0.0
    if ink.max() > 0.25:
        p98 = float(np.percentile(ink[ink > 0.14], 98)) if np.any(ink > 0.14) else 1.0
        ink = np.clip(ink / max(p98, 0.35), 0.0, 1.0)
    return ink


def is_empty_ink(ink: np.ndarray, min_pixels: int = 8, min_density: float = 0.004) -> bool:
    if ink.size == 0:
        return True
    active = int((ink > 0.25).sum())
    return active < min_pixels or (active / float(ink.size)) < min_density


def detect_lacuna_or_ellipsis(ink: np.ndarray) -> Optional[str]:
    """
    Detect hollow lacuna box `□` or horizontal ellipsis `……` inside a Tangut cell
    before invoking glyph OCR.
    """
    if is_empty_ink(ink):
        return ""
    bw = (ink > 0.28).astype(np.uint8) * 255
    ys, xs = np.nonzero(bw)
    if len(ys) < 8:
        return ""
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h, w = y1 - y0 + 1, x1 - x0 + 1
    if h < 2 or w < 6:
        return None

    # Ellipsis `……`: very short height (can be 3-8px tall at 200 DPI), wide horizontal span, >= 3 small dots
    if h <= max(8, ink.shape[0] * 0.24) and w >= max(12, h * 2.2):
        n_cc, _, st, _ = cv2.connectedComponentsWithStats(bw[y0:y1 + 1, x0:x1 + 1], connectivity=8)
        if n_cc - 1 >= 3:
            return "……"

    if h < 6:
        return None

    # Hollow square `□`: inspect the primary ink region (ignore trailing punctuation like `□，`)
    n_cc, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    for cid in range(1, n_cc):
        cx, cy, cw, ch, area = st[cid]
        if cw < 10 or ch < 10:
            continue
        aspect = cw / float(ch)
        if not (0.72 <= aspect <= 1.32):
            continue
        # Must be a dominant component in the cell
        if ch < ink.shape[0] * 0.32:
            continue
        box = bw[cy:cy + ch, cx:cx + cw] > 0
        # Hollow square check: interior (middle 50% x 50%) is nearly empty,
        # while all 4 outer edges (thickness 2-3px) have very high ink coverage (>75%)
        iy0, iy1 = max(2, int(ch * 0.25)), min(ch - 2, int(ch * 0.75))
        ix0, ix1 = max(2, int(cw * 0.25)), min(cw - 2, int(cw * 0.75))
        if iy1 <= iy0 or ix1 <= ix0:
            continue
        interior_fill = float(box[iy0:iy1, ix0:ix1].mean())
        if interior_fill > 0.04:
            continue
        t = max(2, min(4, ch // 6))
        top_fill = float(box[:t, :].any(axis=0).mean())
        bot_fill = float(box[-t:, :].any(axis=0).mean())
        left_fill = float(box[:, :t].any(axis=1).mean())
        right_fill = float(box[:, -t:].any(axis=1).mean())
        if min(top_fill, bot_fill, left_fill, right_fill) >= 0.80:
            return "□"
    return None


def segment_tangut_cell(
    ink: np.ndarray,
    expected_glyphs: Optional[int] = None,
) -> Dict:
    """
    Pre-segment a Tangut table cell:
      1. Check empty / lacuna `□` / ellipsis `……`.
      2. Group connected components into X-intervals and filter out trailing/leading
         punctuation (`，。：？“”`) and upper-right footnote circles (`①②③`).
      3. Support multi-glyph cells (e.g. 2 Tangut characters in one dhāraṇī cell
         like `kjwi¹njɨ²`) via aspect-ratio valley splitting or forced N-way split.

    Returns dict:
      special: None | "" | "□" | "……"
      glyph_inks: List[np.ndarray]   # cropped clean ink patches for each Tangut glyph
      has_punct_left: bool
      has_punct_right: bool
      has_footnote: bool
    """
    special = detect_lacuna_or_ellipsis(ink)
    if special is not None:
        return {
            "special": special,
            "glyph_inks": [],
            "has_punct_left": False,
            "has_punct_right": False,
            "has_footnote": False,
        }

    H, W = ink.shape
    bw = (ink > 0.25).astype(np.uint8) * 255
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    comps = []
    for cid in range(1, n_cc):
        x, y, w, h, area = stats[cid]
        if area < 3:
            continue
        comps.append([int(x), int(y), int(x + w), int(y + h), int(area)])
    if not comps:
        return {"special": "", "glyph_inks": [], "has_punct_left": False, "has_punct_right": False, "has_footnote": False}

    # Merge components that overlap horizontally or lie within small intra-glyph horizontal gap.
    # For Tangut glyphs, radicals inside a single char have gap <= ~0.18 * max_glyph_height.
    max_y_span = max(c[3] for c in comps) - min(c[1] for c in comps)
    est_gh = max(14, min(H, max_y_span))

    # First identify and separate obvious small punctuation / footnote components
    # before X-merging so trailing `，。：` or `①` never glue onto the Tangut glyph.
    comps.sort(key=lambda c: c[0])
    # Group overlapping or close components into clusters
    gap_tol = max(2, int(est_gh * 0.14))
    clusters = []
    for c in comps:
        if not clusters:
            clusters.append([c])
            continue
        prev_x1 = max(z[2] for z in clusters[-1])
        if c[0] <= prev_x1 + gap_tol:
            clusters[-1].append(c)
        else:
            clusters.append([c])

    # Compute cluster bounding boxes
    cboxes = []
    for cl in clusters:
        cx0 = min(z[0] for z in cl)
        cy0 = min(z[1] for z in cl)
        cx1 = max(z[2] for z in cl)
        cy1 = max(z[3] for z in cl)
        carea = sum(z[4] for z in cl)
        cboxes.append((cx0, cy0, cx1, cy1, carea, cl))

    # Sometimes a Tangut glyph has two side-by-side radicals with a small gap > gap_tol.
    # Merge adjacent clusters if BOTH are tall (>= 0.45 * est_gh) AND their combined width <= 1.25 * est_gh!
    merged = []
    for cb in cboxes:
        if not merged:
            merged.append(cb)
            continue
        px0, py0, px1, py1, pa, pcl = merged[-1]
        cx0, cy0, cx1, cy1, ca, ccl = cb
        ph, ch = py1 - py0, cy1 - cy0
        comb_w = cx1 - px0
        comb_h = max(py1, cy1) - min(py0, cy0)
        # Merge two halves of one Tangut glyph if narrow combined width and both have substantial height
        if comb_w <= comb_h * 1.18 and ph >= est_gh * 0.42 and ch >= est_gh * 0.42 and (cx0 - px1) <= est_gh * 0.30:
            merged[-1] = (px0, min(py0, cy0), cx1, max(py1, cy1), pa + ca, pcl + ccl)
        else:
            merged.append(cb)

    # Filter out punctuation / footnotes from main Tangut glyph clusters
    max_area = max(m[4] for m in merged)
    max_h = max(m[3] - m[1] for m in merged)
    glyph_boxes = []
    has_punct_left = False
    has_punct_right = False
    has_footnote = False

    # Find center of heaviest cluster to tell left vs right punctuation
    main_idx = int(np.argmax([m[4] for m in merged]))
    main_cx = 0.5 * (merged[main_idx][0] + merged[main_idx][2])

    for idx, (cx0, cy0, cx1, cy1, ca, cl) in enumerate(merged):
        cw, ch = cx1 - cx0, cy1 - cy0
        # Footnote marker `①` sits small in upper-right quadrant
        if idx > main_idx and ch < max_h * 0.58 and cy1 < H * 0.65 and ca < max_area * 0.42:
            has_footnote = True
            continue
        # Punctuation: small height or very narrow width or low area relative to main Tangut glyph
        is_small_punct = (ch < max_h * 0.52) or (cw < max_h * 0.36 and ca < max_area * 0.45) or (ca < max_area * 0.22)
        if is_small_punct and idx != main_idx:
            if 0.5 * (cx0 + cx1) < main_cx:
                has_punct_left = True
            else:
                has_punct_right = True
            continue
        glyph_boxes.append((cx0, cy0, cx1, cy1))

    if not glyph_boxes:
        m = merged[main_idx]
        glyph_boxes = [(m[0], m[1], m[2], m[3])]

    # Trim any tiny trailing punctuation that happened to stay attached to the right edge of a glyph box
    # (e.g. a comma/period touching the bottom-right corner within gap_tol)
    final_inks: List[np.ndarray] = []
    for (gx0, gy0, gx1, gy1) in glyph_boxes:
        sub = ink[gy0:gy1, gx0:gx1]
        sh, sw = sub.shape
        # Check if this wide box actually contains 2+ Tangut glyphs (e.g. dhāraṇī double-glyph cell)
        n_split = expected_glyphs if (expected_glyphs and len(glyph_boxes) == 1 and expected_glyphs >= 2) else 1
        if n_split == 1 and sw > sh * 1.48:
            n_split = max(2, int(round(sw / float(max(sh, 1)))))

        if n_split >= 2:
            vproj = sub.sum(axis=0)
            cuts = [0]
            for k in range(1, n_split):
                center = int(round(sw * k / float(n_split)))
                lo = max(cuts[-1] + 4, int(center - sw * 0.14))
                hi = min(sw - 4, int(center + sw * 0.14))
                if hi <= lo:
                    cut = center
                else:
                    # Slight quadratic penalty away from ideal equal split
                    xs = np.arange(lo, hi)
                    pen = vproj[lo:hi] + 0.08 * np.abs(xs - center)
                    cut = int(lo + np.argmin(pen))
                cuts.append(cut)
            cuts.append(sw)
            split_pieces = []
            for k in range(n_split):
                piece = sub[:, cuts[k]:cuts[k + 1]]
                if not is_empty_ink(piece, min_pixels=6, min_density=0.003):
                    pys, pxs = np.nonzero(piece > 0.25)
                    ph_k = int(pys.max() - pys.min() + 1) if len(pys) else 0
                    pw_k = int(pxs.max() - pxs.min() + 1) if len(pxs) else 0
                    split_pieces.append((piece, ph_k, pw_k, int(len(pys))))
            if split_pieces:
                max_ph = max(p[1] for p in split_pieces)
                max_area_sp = max(p[3] for p in split_pieces)
                # Drop trailing footnote circle + period (`①。`) that fails Tangut glyph height/density check
                kept = [
                    p[0] for idx_sp, p in enumerate(split_pieces)
                    if idx_sp == 0 or (p[1] >= max_ph * 0.72 and p[3] >= max_area_sp * 0.35)
                ]
                final_inks.extend(kept)
        else:
            # If slightly wide (1.15 < sw/sh <= 1.48), check if rightmost 22% only has bottom-half ink (comma/period)
            if sw > sh * 1.15:
                split_x = int(sw * 0.78)
                right_strip = sub[:, split_x:]
                top_right = right_strip[:int(sh * 0.52), :].sum()
                bot_right = right_strip[int(sh * 0.52):, :].sum()
                if bot_right > 1.5 and top_right < bot_right * 0.12:
                    sub = sub[:, :split_x]
                    has_punct_right = True
                elif top_right > 1.5 and bot_right < top_right * 0.12:
                    # Upper-right footnote circle `①` or closing quote `”`
                    sub = sub[:, :split_x]
                    has_footnote = True
            final_inks.append(sub)

    return {
        "special": None,
        "glyph_inks": final_inks,
        "has_punct_left": has_punct_left,
        "has_punct_right": has_punct_right,
        "has_footnote": has_footnote,
    }


def despeckle_ink(ink: np.ndarray, thresh: float = 0.22) -> np.ndarray:
    """
    Remove isolated 1-3px paper speckle noise while preserving real diacritics
    (underdots, decimal dots, tone marks, tildes) that lie near larger strokes.
    """
    bw = (ink > thresh).astype(np.uint8) * 255
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n_cc <= 1:
        return ink
    # Find bounding envelope of all substantial strokes (area >= 6)
    major_ids = [cid for cid in range(1, n_cc) if st[cid, cv2.CC_STAT_AREA] >= 6]
    if not major_ids:
        return ink
    my0 = min(int(st[c, cv2.CC_STAT_TOP]) for c in major_ids)
    mx0 = min(int(st[c, cv2.CC_STAT_LEFT]) for c in major_ids)
    my1 = max(int(st[c, cv2.CC_STAT_TOP] + st[c, cv2.CC_STAT_HEIGHT]) for c in major_ids)
    mx1 = max(int(st[c, cv2.CC_STAT_LEFT] + st[c, cv2.CC_STAT_WIDTH]) for c in major_ids)

    pad_y = max(6, int((my1 - my0) * 0.45))
    pad_x = max(8, int((mx1 - mx0) * 0.25))
    keep = np.zeros_like(bw)
    for cid in range(1, n_cc):
        area = int(st[cid, cv2.CC_STAT_AREA])
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        w = int(st[cid, cv2.CC_STAT_WIDTH])
        h = int(st[cid, cv2.CC_STAT_HEIGHT])
        if area >= 6:
            keep[lbl == cid] = 255
        elif area >= 2 and (mx0 - pad_x <= x <= mx1 + pad_x) and (my0 - pad_y <= y <= my1 + pad_y):
            # Keep small diacritics / decimal dots near the text envelope
            keep[lbl == cid] = 255
    out = ink.copy()
    out[keep == 0] = 0.0
    return out


# ---------------------------------------------------------------------------
# Visual Feature Extractors for Row-Role Classification & Local Aux OCR
# ---------------------------------------------------------------------------
def extract_cell_visual_descriptor(
    ink: np.ndarray,
    out_h: int = 24,
    out_w: int = 56,
) -> np.ndarray:
    """
    Compact, scale-normalized multi-channel visual descriptor for IPA syllables,
    rhyme group numbers (`1.11`–`2.86`), and grammatical gloss tags (`AGR`, `P1`, `LOC`).

    Uses despeckled tight-bbox normalization + sharp grayscale + X/Y Sobel edges
    + explicit aspect-ratio and vertical-baseline geometry (preserving underdots
    `ị/ạ/ọ/ụ`, superscripts `¹/²`, and decimal dots `1.36` vs `2.36`).
    """
    ink = despeckle_ink(ink, thresh=0.22)
    H, W = ink.shape
    ys, xs = np.nonzero(ink > 0.22)
    if len(ys) < 4:
        return np.zeros(out_h * out_w * 3 + 12, dtype=np.float32)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = ink[y0:y1, x0:x1]
    ch, cw = crop.shape

    scale = min((out_h - 4) / float(max(ch, 1)), (out_w - 4) / float(max(cw, 1)))
    nh = max(2, int(round(ch * scale)))
    nw = max(2, int(round(cw * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    canvas = np.zeros((out_h, out_w), dtype=np.float32)
    oy = (out_h - nh) // 2
    ox = (out_w - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized

    # Keep sharp unblurred ink channel (preserves underdots & decimal dots) + Sobel edges
    gx = cv2.Sobel(canvas, cv2.CV_32F, 1, 0, ksize=3) * 0.45
    gy = cv2.Sobel(canvas, cv2.CV_32F, 0, 1, ksize=3) * 0.45

    # Explicit geometry metadata (12 dims)
    n_cc, _, st, _ = cv2.connectedComponentsWithStats((crop > 0.25).astype(np.uint8) * 255, connectivity=8)
    n_dots = sum(1 for cid in range(1, n_cc) if st[cid, cv2.CC_STAT_AREA] <= max(8, ch * ch * 0.04))
    geom = np.array([
        np.clip(cw / float(max(ch, 1)) / 4.0, 0.0, 2.0),
        np.clip(ch / float(max(H, 1)), 0.0, 1.0),
        np.clip(cw / float(max(W, 1)), 0.0, 1.0),
        float(y0) / float(max(H, 1)),
        float(y1) / float(max(H, 1)),
        float(crop.mean()),
        float((crop > 0.35).mean()),
        min(1.0, (n_cc - 1) / 10.0),
        min(1.0, n_dots / 4.0),
        float(crop[:max(1, ch // 3), :].mean()),
        float(crop[max(1, ch // 3):max(2, 2 * ch // 3), :].mean()),
        float(crop[max(1, 2 * ch // 3):, :].mean()),
    ], dtype=np.float32)

    vis = np.concatenate([canvas.ravel(), gx.ravel(), gy.ravel()])
    vis /= float(np.linalg.norm(vis)) + 1e-8
    geom /= float(np.linalg.norm(geom)) + 1e-8
    feat = np.concatenate([vis * 0.90, geom * 0.44])
    feat /= float(np.linalg.norm(feat)) + 1e-8
    return feat.astype(np.float32)


def extract_row_features(
    cell_inks: List[np.ndarray],
    row_h: int,
    table_w: int,
    glyph_conf_stats: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """
    Extract a 32-dim scale-invariant feature vector characterizing a table row's
    script and typographic role (`TANGUT`, `RECON_IPA`, `RHYME_NUM`, `GLOSS_ZH`,
    `SANSKRIT_IAST`, `FREE_TRANS`, `PROSE_BLOCK`).
    """
    n_cols = len(cell_inks)
    non_empty = [ink for ink in cell_inks if not is_empty_ink(ink)]
    n_non_empty = len(non_empty)

    if n_non_empty == 0:
        return np.zeros(32, dtype=np.float32)

    aspects = []
    h_fills = []
    w_fills = []
    ink_densities = []
    ink_tight_densities = []
    cc_counts = []
    dot_counts = []
    top_mass = []
    mid_mass = []
    bot_mass = []
    stroke_ratios = []
    wide_text_flags = []
    multi_line_flags = []

    for ink in non_empty[:15]:
        ink = despeckle_ink(ink, thresh=0.25)
        H, W = ink.shape
        ys, xs = np.nonzero(ink > 0.25)
        if len(ys) < 4:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        ch, cw = y1 - y0, x1 - x0
        crop = ink[y0:y1, x0:x1]
        aspects.append(cw / float(max(ch, 1)))
        h_fills.append(ch / float(max(H, 1)))
        w_fills.append(cw / float(max(W, 1)))
        ink_densities.append(float((ink > 0.25).mean()))
        ink_tight_densities.append(float((crop > 0.25).mean()))

        bw = (crop > 0.25).astype(np.uint8) * 255
        n_cc, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        cc_counts.append(float(n_cc - 1))
        dots = sum(1 for cid in range(1, n_cc) if st[cid, cv2.CC_STAT_AREA] <= max(8, ch * ch * 0.05))
        dot_counts.append(float(dots))

        t1, t2 = max(1, ch // 3), max(2, 2 * ch // 3)
        tot = float(crop.sum()) + 1e-6
        top_mass.append(float(crop[:t1, :].sum()) / tot)
        mid_mass.append(float(crop[t1:t2, :].sum()) / tot)
        bot_mass.append(float(crop[t2:, :].sum()) / tot)

        # High-frequency edge energy (Tangut characters have very dense internal strokes!)
        lap = cv2.Laplacian(crop, cv2.CV_32F)
        stroke_ratios.append(float(np.abs(lap).mean()))
        wide_text_flags.append(1.0 if cw > ch * 1.65 else 0.0)

        # Horizontal projection valleys -> detects multi-line prose inside merged cell
        hproj = (crop > 0.25).mean(axis=1)
        zero_runs = int(((hproj < 0.01)[:-1] & (hproj >= 0.01)[1:]).sum())
        multi_line_flags.append(1.0 if zero_runs >= 1 and ch > 35 else 0.0)

    def _m(arr): return float(np.mean(arr)) if arr else 0.0
    def _s(arr): return float(np.std(arr)) if arr else 0.0
    def _p75(arr): return float(np.percentile(arr, 75)) if arr else 0.0

    g_conf, g_han_conf = glyph_conf_stats if glyph_conf_stats is not None else (0.0, 0.0)
    is_merged_full = 1.0 if n_cols == 1 else 0.0
    is_tall_block = 1.0 if (n_cols == 1 and row_h > table_w * 0.08) else 0.0

    feat = np.array([
        is_merged_full,
        is_tall_block,
        min(1.0, n_cols / 16.0),
        float(n_non_empty) / float(max(n_cols, 1)),
        min(2.0, row_h / float(max(table_w * 0.04, 1.0))),
        min(3.0, _m(aspects)),
        min(3.0, _s(aspects)),
        min(3.0, _p75(aspects)),
        _m(h_fills),
        _s(h_fills),
        _m(w_fills),
        _s(w_fills),
        _m(ink_densities),
        _s(ink_densities),
        _m(ink_tight_densities),
        _s(ink_tight_densities),
        min(2.0, _m(cc_counts) / 6.0),
        min(2.0, _s(cc_counts) / 6.0),
        min(2.0, _m(dot_counts) / 3.0),
        float(np.mean([1.0 if d >= 1 else 0.0 for d in dot_counts])) if dot_counts else 0.0,
        _m(top_mass),
        _m(mid_mass),
        _m(bot_mass),
        _m(stroke_ratios),
        _s(stroke_ratios),
        _m(wide_text_flags),
        _m(multi_line_flags),
        g_conf,
        g_han_conf,
        g_conf - g_han_conf,
        float(np.mean([1.0 if 0.65 <= a <= 1.35 else 0.0 for a in aspects])) if aspects else 0.0,
        float(np.mean([1.0 if 1.6 <= a <= 3.2 else 0.0 for a in aspects])) if aspects else 0.0,
    ], dtype=np.float32)
    return feat
