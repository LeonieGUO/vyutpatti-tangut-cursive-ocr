#!/usr/bin/env python3
"""Unit tests for Vyutpatti-Tangut-OCR v3.0 clean-room modules (zero third-party OCR dependency)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vyutpatti_tangut_ocr.glyph_v3 import normalize_ink_96
from vyutpatti_tangut_ocr.layout_v3 import detect_orientation, segment_page_lines, to_clean_ink
from vyutpatti_tangut_ocr.line_v3 import prepare_line_64
from vyutpatti_tangut_ocr.vlm_tier2 import VyutpattiVLMTier2


class TestV3CleanRoom(unittest.TestCase):
    def test_normalize_ink_96_centers_glyph(self):
        img = np.full((80, 100), 245, dtype=np.uint8)
        cv2.rectangle(img, (20, 15), (70, 65), 10, -1)
        sq = normalize_ink_96(img)
        self.assertIsNotNone(sq)
        self.assertEqual(sq.shape, (96, 96))
        self.assertGreater(float(sq[48, 48]), 0.7)
        self.assertLess(float(sq[0, 0]), 0.05)

    def test_prepare_line_64_rotates_vertical_column(self):
        # Tall vertical column (200x40) with 3 stacked blocks -> rotates to horizontal (64 x W)
        col = np.full((200, 48), 250, dtype=np.uint8)
        for y in (20, 80, 140):
            cv2.rectangle(col, (10, y), (38, y + 32), 15, -1)
        h_img = prepare_line_64(col, vertical=True)
        self.assertIsNotNone(h_img)
        self.assertEqual(h_img.shape[0], 64)
        self.assertGreater(h_img.shape[1], 128)
        self.assertEqual(h_img.shape[1] % 16, 0)

    def test_layout_v3_vertical_right_to_left_and_horizontal_top_to_bottom(self):
        # Vertical page: 3 columns -> must be ordered right-to-left!
        vpage = np.full((320, 260), 250, dtype=np.uint8)
        for x in (30, 110, 190):
            cv2.rectangle(vpage, (x, 30), (x + 28, 280), 20, -1)
        v_ink = to_clean_ink(vpage)
        self.assertTrue(detect_orientation(v_ink))
        v_seg = segment_page_lines(vpage, vertical=True)
        self.assertEqual(len(v_seg["boxes"]), 3)
        xs = [b[0] for b in v_seg["boxes"]]
        self.assertEqual(xs, sorted(xs, reverse=True))

        # Horizontal page: 3 lines -> must be ordered top-to-bottom!
        hpage = np.full((260, 340), 250, dtype=np.uint8)
        for y in (30, 110, 190):
            cv2.rectangle(hpage, (30, y), (300, y + 26), 20, -1)
        h_seg = segment_page_lines(hpage, vertical=False)
        self.assertEqual(len(h_seg["boxes"]), 3)
        ys = [b[1] for b in h_seg["boxes"]]
        self.assertEqual(ys, sorted(ys))

    def test_vlm_tier2_lazy_import_guard(self):
        self.assertTrue(callable(VyutpattiVLMTier2))
        try:
            import torch  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError) as ctx:
                VyutpattiVLMTier2("dummy")
            self.assertIn("[vlm]", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
