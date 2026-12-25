#!/usr/bin/env python3
"""Automated unit & regression tests for Vyutpatti-Tangut-OCR v3.0."""
from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

# Ensure src/ is importable without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vyutpatti_tangut_ocr.cass_grid import (
    detect_borderless_interlinear_tables,
    detect_lacuna_or_ellipsis,
    detect_tables_and_cells,
    segment_tangut_cell,
)
from vyutpatti_tangut_ocr.cass_phonology import (
    TangutPhonologyLexicon,
    joint_decode_column,
    joint_decode_multi_glyph,
    normalize_gong_phon,
    normalize_rhyme,
    phon_distance,
)
from vyutpatti_tangut_ocr.cass_table_ocr import (
    _stanza_tokens,
    escape_latex,
    export_audit_html,
    export_latex_expex,
    export_latex_gb4e,
    export_leipzig_gloss,
    normalize_leipzig_gloss_text,
    stitch_cross_page_stanzas,
)
from vyutpatti_tangut_ocr.cursive_lm_rescorer import CursiveLMRescorer, Vyutpatti4BCursiveRescorer
from vyutpatti_tangut_ocr.sequence_ocr import (
    clean_ipa_seq,
    clean_rhyme_seq,
    constrained_ctc_beam,
    fuse_candidate_lists,
)


def _make_mock_lexicon() -> TangutPhonologyLexicon:
    return TangutPhonologyLexicon(
        {
            "\U00017000": {"g": ["kjwi"], "n": ["kjwi"], "t": ["1"], "r": ["1.30"], "z": "王君"},
            "\U00017001": {"g": ["njɨ"], "n": ["njɨ"], "t": ["2"], "r": ["2.29"], "z": "國邦"},
            "\U00017002": {"g": ["·jɨ"], "n": ["·jɨ"], "t": ["2"], "r": [], "z": "言說"},
            "\U00017003": {"g": ["bjuu"], "n": ["bjuu"], "t": ["2"], "r": ["2.03"], "z": "依"},
        }
    )


class TestCASSGrid(unittest.TestCase):
    def test_detect_bordered_table_with_merged_cell(self):
        img = np.full((260, 420), 255, dtype=np.uint8)
        # Draw 3 rows: row 0 & 1 have 4 cols, row 2 has colspan=2 merged cells
        ys = [20, 80, 140, 200]
        xs = [20, 110, 200, 290, 380]
        for y in ys:
            cv2.line(img, (xs[0], y), (xs[-1], y), 0, 2)
        for x in xs:
            cv2.line(img, (x, ys[0]), (x, ys[2]), 0, 2)
        # Row 2 only has outer borders + middle border (2 merged cells of colspan=2)
        for x in (xs[0], xs[2], xs[-1]):
            cv2.line(img, (x, ys[2]), (x, ys[3]), 0, 2)

        tables, _, _ = detect_tables_and_cells(img)
        self.assertEqual(len(tables), 1)
        self.assertEqual(len(tables[0]["rows"]), 3)
        self.assertEqual(len(tables[0]["rows"][0]["cells"]), 4)
        self.assertEqual(len(tables[0]["rows"][1]["cells"]), 4)
        self.assertEqual(len(tables[0]["rows"][2]["cells"]), 2)

    def test_detect_three_line_and_borderless_table(self):
        # Construct a 4-row, 4-column interlinear layout with NO vertical rules
        img = np.full((260, 460), 255, dtype=np.uint8)
        col_xs = [40, 140, 240, 340]
        row_ys = [35, 85, 135, 185]
        for ry in row_ys:
            for cx in col_xs:
                cv2.rectangle(img, (cx, ry), (cx + 42, ry + 26), 0, -1)

        # Borderless fallback
        tabs_bl = detect_borderless_interlinear_tables(img)
        self.assertEqual(len(tabs_bl), 1)
        self.assertTrue(tabs_bl[0].get("borderless"))
        self.assertEqual(len(tabs_bl[0]["rows"]), 4)
        self.assertGreaterEqual(len(tabs_bl[0]["rows"][0]["cells"]), 4)

        # Three-line table (horizontal rules only, no vertical lines)
        img_3l = img.copy()
        for y in (22, 72, 122, 172, 224):
            cv2.line(img_3l, (20, y), (420, y), 0, 2)
        tabs_3l, _, _ = detect_tables_and_cells(img_3l, allow_borderless=True)
        self.assertEqual(len(tabs_3l), 1)
        self.assertEqual(len(tabs_3l[0]["rows"]), 4)
        self.assertGreaterEqual(len(tabs_3l[0]["rows"][0]["cells"]), 4)

    def test_borderless_intro_prose_does_not_hijack_stanza(self):
        img = np.full((300, 520), 255, dtype=np.uint8)
        # Line 0: continuous prose intro line (few wide clusters) directly above stanza
        cv2.rectangle(img, (30, 30), (240, 54), 0, -1)
        cv2.rectangle(img, (270, 30), (470, 54), 0, -1)
        # Lines 1, 2, 3: true 3-line borderless stanza with 6 aligned columns
        col_xs = [35, 115, 195, 275, 355, 435]
        for ry in (70, 110, 150):
            for cx in col_xs:
                cv2.rectangle(img, (cx, ry), (cx + 44, ry + 24), 0, -1)
        tabs = detect_borderless_interlinear_tables(img)
        self.assertEqual(len(tabs), 1)
        self.assertEqual(len(tabs[0]["rows"]), 3)
        self.assertGreaterEqual(len(tabs[0]["rows"][0]["cells"]), 6)

    def test_lacuna_and_ellipsis_detection(self):
        ink_sq = np.zeros((48, 48), dtype=np.float32)
        cv2.rectangle(ink_sq, (10, 10), (36, 36), 1.0, 2)
        self.assertEqual(detect_lacuna_or_ellipsis(ink_sq), "□")

        ink_el = np.zeros((48, 64), dtype=np.float32)
        for x in (10, 20, 30, 40, 50):
            cv2.circle(ink_el, (x, 24), 2, 1.0, -1)
        self.assertEqual(detect_lacuna_or_ellipsis(ink_el), "……")

    def test_segment_tangut_cell_strips_footnote(self):
        ink = np.zeros((60, 72), dtype=np.float32)
        # Main glyph box on left
        ink[10:50, 8:44] = 1.0
        # Tiny footnote dot in upper-right
        ink[10:20, 56:64] = 1.0
        seg = segment_tangut_cell(ink)
        self.assertIsNone(seg["special"])
        self.assertTrue(seg["has_footnote"])
        self.assertEqual(len(seg["glyph_inks"]), 1)


class TestCASSPhonology(unittest.TestCase):
    def test_normalization_and_distance(self):
        self.assertEqual(normalize_gong_phon("bju̱²"), "bjuu")
        self.assertEqual(normalize_gong_phon("ˑjɨ²"), "·jɨ")
        self.assertEqual(normalize_gong_phon("ꞏjɨ²"), "·jɨ")
        self.assertEqual(normalize_rhyme("1.2"), "1.20")
        self.assertEqual(normalize_rhyme("2.54."), "2.54")
        self.assertLess(phon_distance("kjwi", "kjwi"), 1e-6)
        self.assertLess(phon_distance("njɨ", "nji"), 0.25)

    def test_variant_preservation_and_qa_calibration(self):
        lex = _make_mock_lexicon()
        # High-confidence IPA diverging from lexicon should be preserved as a textual variant
        dec_var = joint_decode_column(
            [("\U00017000", 0.96)],
            [("mja¹", 0.91)],
            [("1.30", 0.90)],
            "王",
            lex,
        )
        self.assertEqual(dec_var["ipa"], "mja¹")
        self.assertTrue(dec_var["variant_preserved"])
        self.assertEqual(dec_var["qa"], "yellow")

        # Lexicon entry missing rhyme metadata should NOT trigger false yellow on crisp glyph
        dec_no_rh = joint_decode_column(
            [("\U00017002", 0.97)],
            [("·jɨ²", 0.88)],
            [("2.29", 0.80)],
            "言",
            lex,
        )
        self.assertEqual(dec_no_rh["qa"], "green")

    def test_joint_decode_multi_glyph(self):
        lex = _make_mock_lexicon()
        g1 = [("\U00017003", 0.52), ("\U00017000", 0.45)]
        g2 = [("\U00017001", 0.90), ("\U00017002", 0.08)]
        chs, probs, ipa, repaired = joint_decode_multi_glyph([g1, g2], [("kjwi¹njɨ²", 0.90)], lex)
        self.assertEqual(chs, ["\U00017000", "\U00017001"])
        self.assertEqual(ipa, "kjwi¹njɨ²")
        self.assertTrue(repaired)


class TestCASSTableExportersAndStitching(unittest.TestCase):
    def test_colspan_merging_and_latex_escaping(self):
        stanza = {
            "columns": [
                {
                    "col": 0,
                    "type": "GLYPH",
                    "char": "\U00017000",
                    "ipa": "kjwi¹",
                    "rhyme": "1.30",
                    "gloss": "國王_50%",
                    "qa": "green",
                    "gloss_span_id": "GLOSS_ZH:0",
                    "gloss_span_len": 2,
                    "gloss_span_pos": 0,
                },
                {
                    "col": 1,
                    "type": "GLYPH",
                    "char": "\U00017001",
                    "ipa": "njɨ²",
                    "rhyme": "2.29",
                    "gloss": "國王_50%",
                    "qa": "green",
                    "gloss_span_id": "GLOSS_ZH:0",
                    "gloss_span_len": 2,
                    "gloss_span_pos": 1,
                },
                {"col": 2, "type": "SEP", "char": "", "ipa": "", "rhyme": "", "gloss": "", "qa": "green"},
                {
                    "col": 3,
                    "type": "GLYPH",
                    "char": "\U00017002",
                    "ipa": "·jɨ²",
                    "rhyme": "-",
                    "gloss": "說&道",
                    "qa": "green",
                },
            ],
            "free_translation": "國王說：#1 比例 50% & 測試",
        }
        t_toks, ipa_toks, rh_toks, gl_toks = _stanza_tokens(stanza)
        self.assertEqual(t_toks, ["\U00017000\U00017001", "|", "\U00017002"])
        self.assertEqual(ipa_toks, ["kjwi¹-njɨ²", "|", "·jɨ²"])
        self.assertEqual(rh_toks, ["1.30-2.29", "|", "-"])
        self.assertEqual(gl_toks, ["國王_50%", "|", "說&道"])

        pages = [{"tables": [{"table_index": 0, "stanzas": [stanza]}]}]
        expex = export_latex_expex(pages)
        self.assertIn(r"國王\_50\%", expex)
        self.assertIn(r"說\&道", expex)
        self.assertIn(r"\#1", expex)

        gb4e = export_latex_gb4e(pages)
        self.assertIn(r"國王\_50\%", gb4e)

        gloss_md = export_leipzig_gloss(pages)
        self.assertIn("\\ex \U00017000\U00017001 | \U00017002", gloss_md)

        html_out = export_audit_html(pages)
        self.assertIn("colspan='2'", html_out)
        self.assertEqual(escape_latex("a_b%c&d#e"), r"a\_b\%c\&d\#e")

    def test_cross_page_stanza_stitching(self):
        p1 = {
            "tables": [
                {
                    "table_index": 0,
                    "stanzas": [
                        {
                            "present_roles": ["TANGUT", "RECON_IPA"],
                            "columns": [
                                {"col": 0, "type": "GLYPH", "char": "\U00017000", "ipa": "kjwi¹", "rhyme": "", "gloss": "", "bbox": [10, 10, 50, 50]},
                                {"col": 1, "type": "GLYPH", "char": "\U00017001", "ipa": "njɨ²", "rhyme": "", "gloss": "", "bbox": [60, 10, 100, 50]},
                            ],
                            "free_translation": "",
                        }
                    ],
                    "leading_orphan_rows": [],
                }
            ]
        }
        p2 = {
            "tables": [
                {
                    "table_index": 0,
                    "stanzas": [],
                    "leading_orphan_rows": [
                        {
                            "role": "RHYME_NUM",
                            "text": "",
                            "cells": [
                                {"idx": 0, "bbox": [10, 10, 50, 40], "cx": 30.0, "text": "1.30"},
                                {"idx": 1, "bbox": [60, 10, 100, 40], "cx": 80.0, "text": "2.29"},
                            ],
                        },
                        {
                            "role": "GLOSS_ZH",
                            "text": "",
                            "cells": [
                                {"idx": 0, "bbox": [10, 40, 50, 70], "cx": 30.0, "text": "王"},
                                {"idx": 1, "bbox": [60, 40, 100, 70], "cx": 80.0, "text": "國"},
                            ],
                        },
                        {"role": "FREE_TRANS", "text": "跨頁句譯測試。", "cells": []},
                    ],
                }
            ]
        }
        stitch_cross_page_stanzas([p1, p2])
        st = p1["tables"][0]["stanzas"][0]
        self.assertTrue(st.get("stitched_across_page"))
        self.assertEqual(st["columns"][0]["rhyme"], "1.30")
        self.assertEqual(st["columns"][1]["gloss"], "國")
        self.assertEqual(st["free_translation"], "跨頁句譯測試。")
        self.assertEqual(p2["tables"][0]["leading_orphan_rows"], [])


class TestSequenceOCRAndRescorer(unittest.TestCase):
    def test_constrained_ctc_beam_blocks_out_of_script_chars(self):
        # charset: 0=blank, 1='h', 2='趋'(Chinese hallucination!), 3='ū', 4='ṃ'
        charset = ["", "h", "趋", "ū", "ṃ"]
        idx = np.array([
            [1, 0, 2],
            [2, 3, 0],  # Top-1 is Chinese '趋', allowed Top-2 is 'ū'
            [4, 0, 2],
        ], dtype=np.int64)
        prob = np.array([
            [0.90, 0.08, 0.02],
            [0.70, 0.25, 0.05],
            [0.92, 0.06, 0.02],
        ], dtype=np.float32)
        cands = constrained_ctc_beam(idx, prob, charset, allowed_ids={0, 1, 3, 4}, beam_size=6, top_k=3)
        self.assertEqual(cands[0][0], "hūṃ")
        self.assertEqual(clean_ipa_seq("ˑjɨ²"), "·jɨ²")
        self.assertEqual(clean_rhyme_seq("1.2"), "1.20")

    def test_fuse_candidate_lists_prefers_seq_on_oov(self):
        # Local visual classifier is uncertain (0.28), neural sequence OCR is confident (0.91)
        fused = fuse_candidate_lists(
            [("wrong", 0.28), ("other", 0.22)],
            [("lhjịj²", 0.91), ("lhjij²", 0.09)],
            norm_fn=normalize_gong_phon,
        )
        self.assertEqual(fused[0][0], "lhjịj²")

    def test_cursive_lm_rescorer_bidir_rescue(self):
        class MockLM:
            def logp(self, ctx, c):
                # Prefer bigram AB over XB
                if ctx.endswith("A") and c == "B":
                    return -0.2
                if ctx == "" and c in ("A", "X"):
                    return -2.0
                return -4.5

        class MockNeural:
            def char_logps(self, seqs):
                out = {}
                for s in seqs:
                    if s == "AB":
                        out[s] = ([-0.4, -0.3], [-0.2, -0.4])
                    else:
                        out[s] = ([-3.0, -3.0], [-3.0, -3.0])
                return out

        rescorer = CursiveLMRescorer(lm=MockLM(), neural=MockNeural(), alpha=0.5, mu=0.7)
        # Position 0 slightly prefers X visually (0.52 vs 0.48), but bidirectional context locks AB!
        res = rescorer.rescore([[("X", 0.52), ("A", 0.48)], [("B", 0.95), ("Y", 0.05)]])
        self.assertEqual(res["text"], "AB")
        self.assertEqual(res["changed_positions"], [0])

    def test_leipzig_gloss_tag_normalization(self):
        self.assertEqual(normalize_leipzig_gloss_text("NEC"), "NEG")
        self.assertEqual(normalize_leipzig_gloss_text("IN8"), "INS")
        self.assertEqual(normalize_leipzig_gloss_text("OP"), "TOP")
        self.assertEqual(normalize_leipzig_gloss_text("虽一LNK"), "虽-LNK")
        self.assertEqual(normalize_leipzig_gloss_text("能-AMV"), "能-MV")
        self.assertEqual(normalize_leipzig_gloss_text("谋议"), "谋议")

    def test_4b_rescorer_lazy_import_guard(self):
        self.assertTrue(callable(Vyutpatti4BCursiveRescorer))
        # On CPU-only venv without torch, instantiating should raise clean ImportError mentioning [llm]
        try:
            import torch  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError) as ctx:
                Vyutpatti4BCursiveRescorer("dummy")
            self.assertIn("[llm]", str(ctx.exception))

    def test_v3_public_api_and_entrypoints(self):
        pkg = importlib.import_module("vyutpatti_tangut_ocr")
        self.assertEqual(pkg.__version__, "3.0.0")
        m_eng = importlib.import_module("vyutpatti_tangut_ocr.engine_v3")
        m_tab = importlib.import_module("vyutpatti_tangut_ocr.cass_table_ocr")
        m_dl = importlib.import_module("vyutpatti_tangut_ocr.download_weights")
        self.assertTrue(callable(m_eng.main))
        self.assertTrue(callable(m_tab.main))
        self.assertTrue(callable(m_dl.main))


if __name__ == "__main__":
    unittest.main()
