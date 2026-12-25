#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR: CASS Four-Line / Three-Line Interlinear Table OCR Engine
(社科院「四行對譯法」／陀羅尼「三行對譯表」專用結構化 OCR 與萊比錫／LaTeX 轉換工具).

Pipeline:
  1. Deskew + geometry-first morphological grid & merged-cell parsing (zero border bleed).
  2. Trained row-role classification (`TANGUT`, `RECON_IPA`, `RHYME_NUM`, `GLOSS_ZH`,
     `SANSKRIT_IAST`, `FREE_TRANS`, `PROSE_BLOCK`).
  3. Modality-specific local OCR:
     - `TANGUT`    : punctuation/footnote/lacuna pre-segmentation + `glyph_embed.onnx`
                     + confidence-gated printed-table residual adapter (Top-24).
     - `RECON_IPA` : local Gong Hwang-cherng IPA visual classifier (Top-8).
     - `RHYME_NUM` : local Sofronov rhyme-group visual classifier (Top-5).
     - `GLOSS_ZH`  : local Leipzig grammatical tag classifier + FlagRain `han_glyph.onnx` / `rec.onnx`.
     - `FREE_TRANS`: FlagRain horizontal Chinese recognizer (`rec.onnx`).
  4. Cross-row phonological-rhyme-gloss MAP joint decoding & bidirectional auto-repair.
  5. Export to Leipzig `gloss`, LaTeX (`expex` / `gb4e`), JSON, and Red/Yellow/Green Audit HTML.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .cass_grid import (
    crop_cell_ink,
    deskew_gray,
    detect_tables_and_cells,
    extract_cell_visual_descriptor,
    extract_row_features,
    is_empty_ink,
    segment_tangut_cell,
)
from .cass_phonology import (
    TangutPhonologyLexicon,
    joint_decode_column,
)
from .train_cass_table_ocr import (
    GLOSS_TAGS,
    GlyphEmbedRunner,
    get_flagrain_home,
    parse_page_range,
    softmax_logits,
)


def imread_gray(path: Path) -> np.ndarray:
    g = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        sys.exit(f"Cannot read image: {path}")
    return g


def _ink_to_png_b64(ink: np.ndarray) -> str:
    img = np.clip(255.0 * (1.0 - ink), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class CASSTableOCREngine:
    """End-to-end local CPU engine for CASS interlinear Tangut academic tables."""

    def __init__(
        self,
        flagrain_home: Optional[Path] = None,
        table_model_dir: Optional[Path] = None,
        threads: int = 4,
        enable_han_engine: bool = True,
    ) -> None:
        self.fg_home = flagrain_home or get_flagrain_home()
        self.model_dir = self.fg_home / "tangut-mixocr" / "weights" / "mixocr-v4.9"
        self.cursive_dir = self.fg_home / "cursive-model"
        self.table_dir = table_model_dir or (self.fg_home / "cass-table-model")

        embed_onnx = self.cursive_dir / "glyph_embed.onnx"
        glyph_json = self.model_dir / "glyph.json"
        adapter_npz = self.table_dir / "cass_table_adapter.npz"
        phon_json = self.table_dir / "tangut_phonology.json"

        for req in (embed_onnx, glyph_json, adapter_npz, phon_json):
            if not req.exists():
                raise FileNotFoundError(
                    f"Missing required model asset: {req}\n"
                    "Run `python3 -m vyutpatti_tangut_ocr.download_weights` first."
                )

        self.glyph_runner = GlyphEmbedRunner(embed_onnx, glyph_json, threads=threads)
        self.lexicon = TangutPhonologyLexicon.from_json(phon_json)

        data = np.load(adapter_npz, allow_pickle=False)
        self.row_W = data["row_W"].astype(np.float32)
        self.row_classes = [str(x) for x in data["row_classes"].tolist()]
        self.tangut_W_cls = data["tangut_W_cls"].astype(np.float32)
        self.tangut_protos = data["tangut_protos"].astype(np.float32)
        self.tangut_target_cids = data["tangut_target_cids"].astype(np.int32)
        self.rhyme_W = data["rhyme_W"].astype(np.float32)
        self.rhyme_classes = [str(x) for x in data["rhyme_classes"].tolist()]
        self.ipa_W = data["ipa_W"].astype(np.float32)
        self.ipa_classes = [str(x) for x in data["ipa_classes"].tolist()]
        self.tag_W = data["tag_W"].astype(np.float32)
        self.tag_classes = [str(x) for x in data["tag_classes"].tolist()]
        hp = data["hyperparams"].astype(np.float32)
        self.w_exp = float(hp[0])
        self.alpha_lin = float(hp[1])
        self.alpha_proto = float(hp[2])
        self.proto_thresh = float(hp[3])
        self.gate_ceil = float(hp[4])
        self.gate_span = float(hp[5])

        # Optional FlagRain Engine for Chinese single-char glosses (`han_glyph.onnx`) & merged sentence lines (`rec.onnx`)
        self.han_eng = None
        repo_web = self.fg_home / "tangut-mixocr" / "web"
        if enable_han_engine and repo_web.exists():
            if str(repo_web) not in sys.path:
                sys.path.insert(0, str(repo_web))
            try:
                from app.engine import Engine  # type: ignore

                self.han_eng = Engine(model_dir=self.model_dir, threads=threads, use_lm=False, use_nnlm=False)
            except Exception:
                self.han_eng = None

    def _row_glyph_conf(self, inks: List[np.ndarray]) -> Tuple[float, float]:
        sqs = []
        for ink in inks:
            if not is_empty_ink(ink):
                seg = segment_tangut_cell(ink)
                if seg["glyph_inks"]:
                    sq = self.glyph_runner.square_ink(seg["glyph_inks"][0])
                    if sq is not None:
                        sqs.append(sq)
                if len(sqs) >= 3:
                    break
        if not sqs:
            return 0.0, 0.0
        sc, _ = self.glyph_runner.infer_batch(sqs, w_exp=self.w_exp)
        z = sc / self.glyph_runner.temperature
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        return float(p.max(axis=1).mean()), float(p.max(axis=1).min())

    def classify_row(self, inks: List[np.ndarray], row_h: int, table_w: int) -> Tuple[str, float]:
        gc = self._row_glyph_conf(inks) if len(inks) > 1 else (0.0, 0.0)
        feat = extract_row_features(inks, row_h, table_w, gc)
        logits = np.append(feat, 1.0) @ self.row_W
        probs = softmax_logits(logits[None, :], temp=0.20)[0]
        best = int(np.argmax(probs))
        return self.row_classes[best], float(probs[best])

    def recognize_tangut_glyph_topk(self, glyph_ink: np.ndarray, top_k: int = 24) -> List[Tuple[str, float]]:
        sq = self.glyph_runner.square_ink(glyph_ink)
        if sq is None:
            return []
        sc, emb = self.glyph_runner.infer_batch([sq], w_exp=self.w_exp)
        sc0 = sc[0]
        z0 = sc0 / self.glyph_runner.temperature
        p0 = np.exp(z0 - z0.max())
        p0 /= p0.sum()
        maxp0 = float(p0.max())
        gate = float(np.clip((self.gate_ceil - maxp0) / self.gate_span, 0.0, 1.0))
        fused = sc0.copy()
        if gate > 1e-4:
            lin = np.append(emb[0], 1.0) @ self.tangut_W_cls
            proto = emb[0] @ self.tangut_protos.T
            delta = self.alpha_lin * np.maximum(lin, 0.0) + self.alpha_proto * np.maximum(proto - self.proto_thresh, 0.0)
            fused[self.tangut_target_cids] += gate * delta
        zf = fused / self.glyph_runner.temperature
        pf = np.exp(zf - zf.max())
        pf /= pf.sum()
        idxs = np.argsort(-pf)[:top_k]
        return [(self.glyph_runner.chars[int(j)], float(pf[int(j)])) for j in idxs]

    def recognize_ipa_topk(self, ink: np.ndarray, top_k: int = 8) -> List[Tuple[str, float]]:
        if is_empty_ink(ink):
            return []
        v = extract_cell_visual_descriptor(ink, 20, 52)
        lg = np.append(v, 1.0) @ self.ipa_W
        pr = softmax_logits(lg[None, :], temp=0.12)[0]
        idxs = np.argsort(-pr)[:top_k]
        return [(self.ipa_classes[int(j)], float(pr[int(j)])) for j in idxs]

    def recognize_rhyme_topk(self, ink: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        if is_empty_ink(ink):
            return []
        v = extract_cell_visual_descriptor(ink, 16, 36)
        lg = np.append(v, 1.0) @ self.rhyme_W
        pr = softmax_logits(lg[None, :], temp=0.12)[0]
        idxs = np.argsort(-pr)[:top_k]
        return [(self.rhyme_classes[int(j)], float(pr[int(j)])) for j in idxs]

    def recognize_gloss_cell(self, ink: np.ndarray) -> str:
        if is_empty_ink(ink):
            return ""
        v = extract_cell_visual_descriptor(ink, 16, 36)
        lg = np.append(v, 1.0) @ self.tag_W
        pr = softmax_logits(lg[None, :], temp=0.15)[0]
        best = int(np.argmax(pr))
        lbl = self.tag_classes[best]
        if lbl != "HAN_GLOSS" and float(pr[best]) >= 0.45:
            return lbl
        # Route Chinese gloss cell to FlagRain han_glyph / horizontal rec
        if self.han_eng is None:
            return ""
        ys, xs = np.nonzero(ink > 0.25)
        if len(ys) < 6:
            return ""
        crop_ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        ch, cw = crop_ink.shape
        # Single square Chinese character -> han_glyph.onnx
        if self.han_eng.extra and self.han_eng.extra.han_glyph is not None and cw <= ch * 1.45:
            p = self.han_eng.extra.han_glyph.predict(crop_ink)
            if p is not None:
                top = self.han_eng.extra.han_glyph.rank(p, 1)
                if top:
                    return self.han_eng.charset[top[0][0]]
        # Multi-character Chinese gloss -> horizontal rec.onnx
        gray_u8 = np.clip(255.0 * (1.0 - ink), 0, 255).astype(np.uint8)
        res = self.han_eng.line_result(gray_u8, vertical=False)
        return (res.get("text") or "").strip()

    def recognize_horizontal_line(self, ink: np.ndarray) -> str:
        if self.han_eng is None or is_empty_ink(ink):
            return ""
        gray_u8 = np.clip(255.0 * (1.0 - ink), 0, 255).astype(np.uint8)
        # Split multi-line merged prose into horizontal lines if tall
        hproj = (ink > 0.25).mean(axis=1)
        H = ink.shape[0]
        if H > 55:
            in_line = False
            bands = []
            start = 0
            for y in range(H):
                if hproj[y] >= 0.004 and not in_line:
                    in_line = True
                    start = max(0, y - 3)
                elif hproj[y] < 0.004 and in_line:
                    in_line = False
                    if y - start >= 12:
                        bands.append((start, min(H, y + 3)))
            if in_line and H - start >= 12:
                bands.append((start, H))
            if len(bands) >= 2:
                parts = []
                for y0, y1 in bands:
                    r = self.han_eng.line_result(gray_u8[y0:y1, :], vertical=False)
                    t = (r.get("text") or "").strip()
                    if t:
                        parts.append(t)
                return "".join(parts)
        res = self.han_eng.line_result(gray_u8, vertical=False)
        return (res.get("text") or "").strip()

    def process_page(self, gray: np.ndarray, *, deskew: bool = True, include_crops: bool = False) -> Dict:
        """Process a single scanned/rendered page containing CASS interlinear tables."""
        t0 = time.perf_counter()
        if deskew:
            gray = deskew_gray(gray)
        tables, h_mask, v_mask = detect_tables_and_cells(gray)

        out_tables = []
        for ti, tab in enumerate(tables):
            tw = tab["bbox"][2] - tab["bbox"][0]
            parsed_rows = []
            for ri, r in enumerate(tab["rows"]):
                inks = [crop_cell_ink(gray, bbox, h_mask, v_mask) for bbox in r["cells"]]
                role, role_conf = self.classify_row(inks, r["y1"] - r["y0"], tw)
                parsed_rows.append({
                    "row": ri,
                    "role": role,
                    "role_conf": round(role_conf, 3),
                    "bboxes": r["cells"],
                    "inks": inks,
                })

            # Group aligned interlinear stanzas (each starting at TANGUT row)
            stanzas = []
            prose_blocks = []
            idx = 0
            while idx < len(parsed_rows):
                pr = parsed_rows[idx]
                if pr["role"] == "TANGUT":
                    grp = {"TANGUT": pr}
                    k = idx + 1
                    while k < len(parsed_rows) and parsed_rows[k]["role"] in (
                        "RECON_IPA", "RHYME_NUM", "GLOSS_ZH", "SANSKRIT_IAST", "FREE_TRANS"
                    ):
                        rl = parsed_rows[k]["role"]
                        if rl in grp:
                            break
                        grp[rl] = parsed_rows[k]
                        k += 1
                    stanzas.append(self._decode_stanza(grp, include_crops=include_crops))
                    idx = k
                else:
                    if pr["role"] in ("FREE_TRANS", "PROSE_BLOCK") and len(pr["inks"]) == 1:
                        prose_blocks.append({
                            "row": pr["row"],
                            "role": pr["role"],
                            "text": self.recognize_horizontal_line(pr["inks"][0]),
                        })
                    idx += 1

            out_tables.append({
                "table_index": ti,
                "bbox": list(tab["bbox"]),
                "stanzas": stanzas,
                "prose_blocks": prose_blocks,
            })

        return {
            "width": int(gray.shape[1]),
            "height": int(gray.shape[0]),
            "tables": out_tables,
            "seconds": round(time.perf_counter() - t0, 2),
        }

    def _decode_stanza(self, grp: Dict, *, include_crops: bool = False) -> Dict:
        t_row = grp["TANGUT"]
        r_row = grp.get("RECON_IPA")
        rh_row = grp.get("RHYME_NUM")
        g_row = grp.get("GLOSS_ZH")
        skt_row = grp.get("SANSKRIT_IAST")
        ft_row = grp.get("FREE_TRANS")

        def _match_aux(aux_row, cx: float) -> Optional[np.ndarray]:
            if aux_row is None:
                return None
            for bbox, ink in zip(aux_row["bboxes"], aux_row["inks"]):
                if bbox[0] - 4 <= cx <= bbox[2] + 4:
                    return ink
            return None

        columns = []
        for ci, (bbox, t_ink) in enumerate(zip(t_row["bboxes"], t_row["inks"])):
            cx = 0.5 * (bbox[0] + bbox[2])
            ipa_ink = _match_aux(r_row, cx)
            rh_ink = _match_aux(rh_row, cx)
            gl_ink = _match_aux(g_row, cx)
            skt_ink = _match_aux(skt_row, cx)

            seg = segment_tangut_cell(t_ink)
            if seg["special"] == "" and (ipa_ink is None or is_empty_ink(ipa_ink)):
                columns.append({"col": ci, "type": "EMPTY", "char": "", "ipa": "", "rhyme": "", "gloss": "", "qa": "green"})
                continue

            if seg["special"] in ("□", "……"):
                columns.append({
                    "col": ci,
                    "type": "SPECIAL",
                    "char": seg["special"],
                    "ipa": "",
                    "rhyme": "",
                    "gloss": "",
                    "qa": "green",
                })
                continue

            # Multi-glyph cell (e.g. dhāraṇī double-glyph syllable like `kjwi¹njɨ²`)
            if len(seg["glyph_inks"]) >= 2:
                chars = []
                ipas = []
                vis_probs = []
                for g_ink in seg["glyph_inks"]:
                    cands = self.recognize_tangut_glyph_topk(g_ink, top_k=12)
                    if cands:
                        ch0, p0 = cands[0]
                        chars.append(ch0)
                        vis_probs.append(p0)
                        ent = self.lexicon.by_char.get(ch0)
                        ipas.append(ent["g"][0] + ({"1": "¹", "2": "²"}.get(ent["t"][0], "") if ent["t"] else "") if (ent and ent["g"]) else "?")
                skt_txt = self.recognize_horizontal_line(skt_ink) if skt_ink is not None else ""
                gl_txt = self.recognize_gloss_cell(gl_ink) if gl_ink is not None else skt_txt
                col_rec = {
                    "col": ci,
                    "type": "MULTI_GLYPH",
                    "char": "".join(chars),
                    "vis_prob": round(float(np.mean(vis_probs)) if vis_probs else 0.0, 4),
                    "ipa": "".join(ipas),
                    "rhyme": "",
                    "gloss": gl_txt,
                    "qa": "green" if (vis_probs and min(vis_probs) >= 0.75) else "yellow",
                    "repaired": [],
                }
                if include_crops:
                    col_rec["crop_b64"] = _ink_to_png_b64(t_ink)
                columns.append(col_rec)
                continue

            # Standard single-glyph column -> full Cross-Row Joint MAP Decoding!
            g_ink = seg["glyph_inks"][0] if seg["glyph_inks"] else t_ink
            t_cands = self.recognize_tangut_glyph_topk(g_ink, top_k=24)
            ipa_cands = self.recognize_ipa_topk(ipa_ink, top_k=8) if ipa_ink is not None else None
            rh_cands = self.recognize_rhyme_topk(rh_ink, top_k=5) if rh_ink is not None else None
            gl_txt = self.recognize_gloss_cell(gl_ink) if gl_ink is not None else (
                self.recognize_horizontal_line(skt_ink) if skt_ink is not None else ""
            )

            dec = joint_decode_column(t_cands, ipa_cands, rh_cands, gl_txt, self.lexicon)
            dec["col"] = ci
            dec["type"] = "GLYPH"
            dec["has_punct_right"] = seg["has_punct_right"]
            dec["has_footnote"] = seg["has_footnote"]
            if include_crops:
                dec["crop_b64"] = _ink_to_png_b64(t_ink)
                if ipa_ink is not None and not is_empty_ink(ipa_ink):
                    dec["ipa_crop_b64"] = _ink_to_png_b64(ipa_ink)
            columns.append(dec)

        # Strip trailing `<PAD>` empty columns while preserving internal `<SEP>` phrase breaks
        while columns and columns[-1]["type"] == "EMPTY":
            columns.pop()
        for c in columns:
            if c["type"] == "EMPTY":
                c["type"] = "SEP"

        free_trans = ""
        if ft_row is not None and ft_row["inks"]:
            free_trans = self.recognize_horizontal_line(ft_row["inks"][0])

        return {
            "columns": columns,
            "free_translation": free_trans,
        }


# ---------------------------------------------------------------------------
# Exporters: Leipzig `gloss`, LaTeX `expex`, LaTeX `gb4e`, Interactive Audit HTML
# ---------------------------------------------------------------------------
def _stanza_tokens(stanza: Dict) -> Tuple[List[str], List[str], List[str], List[str]]:
    t_toks, ipa_toks, rh_toks, gl_toks = [], [], [], []
    for c in stanza["columns"]:
        if c["type"] == "SEP":
            t_toks.append("|")
            ipa_toks.append("|")
            rh_toks.append("|")
            gl_toks.append("|")
            continue
        t_toks.append(c.get("char") or "□")
        ipa_toks.append(c.get("ipa") or "-")
        rh_toks.append(c.get("rhyme") or "-")
        gl_toks.append(c.get("gloss") or "-")
    return t_toks, ipa_toks, rh_toks, gl_toks


def export_leipzig_gloss(pages_results: List[Dict]) -> str:
    blocks = []
    for p_idx, page in enumerate(pages_results, 1):
        for tab in page["tables"]:
            for s_idx, st in enumerate(tab["stanzas"], 1):
                t_toks, ipa_toks, rh_toks, gl_toks = _stanza_tokens(st)
                if not t_toks:
                    continue
                lines = [
                    "```gloss",
                    f"\\ex {' '.join(t_toks)}",
                    f"\\gla {' '.join(ipa_toks)}",
                ]
                if any(r != "-" and r != "|" for r in rh_toks):
                    lines.append(f"\\glb {' '.join(rh_toks)}")
                    lines.append(f"\\glc {' '.join(gl_toks)}")
                else:
                    lines.append(f"\\glb {' '.join(gl_toks)}")
                if st.get("free_translation"):
                    lines.append(f"\\ft {st['free_translation']}")
                lines.append("```")
                blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def export_latex_expex(pages_results: List[Dict]) -> str:
    blocks = [
        "% Generated by Vyutpatti-Tangut-OCR (cass-table-v1) — requires \\usepackage{expex}",
    ]
    for page in pages_results:
        for tab in page["tables"]:
            for st in tab["stanzas"]:
                t_toks, ipa_toks, rh_toks, gl_toks = _stanza_tokens(st)
                if not t_toks:
                    continue
                lines = [
                    "\\ex",
                    "\\begingl",
                    f"\\gla {' '.join(t_toks)} //",
                    f"\\glb {' '.join(ipa_toks)} //",
                ]
                if any(r != "-" and r != "|" for r in rh_toks):
                    lines.append(f"\\glc {' '.join(rh_toks)} //")
                    lines.append(f"\\glc {' '.join(gl_toks)} //")
                else:
                    lines.append(f"\\glc {' '.join(gl_toks)} //")
                if st.get("free_translation"):
                    lines.append(f"\\glft {st['free_translation']} //")
                lines.extend(["\\endgl", "\\xe"])
                blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def export_latex_gb4e(pages_results: List[Dict]) -> str:
    blocks = [
        "% Generated by Vyutpatti-Tangut-OCR (cass-table-v1) — requires \\usepackage{gb4e}",
    ]
    for page in pages_results:
        for tab in page["tables"]:
            for st in tab["stanzas"]:
                t_toks, ipa_toks, _, gl_toks = _stanza_tokens(st)
                if not t_toks:
                    continue
                lines = [
                    "\\begin{exe}",
                    "\\ex",
                    f"\\glll {' '.join(t_toks)} \\\\",
                    f"      {' '.join(ipa_toks)} \\\\",
                    f"      {' '.join(gl_toks)} \\\\",
                ]
                if st.get("free_translation"):
                    lines.append(f"\\glt `{st['free_translation']}'")
                lines.append("\\end{exe}")
                blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def export_audit_html(pages_results: List[Dict]) -> str:
    rows_html = []
    counts = {"green": 0, "yellow": 0, "red": 0}
    for p_idx, page in enumerate(pages_results, 1):
        for tab in page["tables"]:
            for s_idx, st in enumerate(tab["stanzas"], 1):
                cells_html = []
                for c in st["columns"]:
                    qa = c.get("qa", "green")
                    counts[qa] = counts.get(qa, 0) + 1
                    cls = f"cell qa-{qa}"
                    img_tag = f"<img src='{c['crop_b64']}' />" if c.get("crop_b64") else ""
                    rep = f"<div class='rep'>{html.escape(', '.join(c.get('repaired', [])))}</div>" if c.get("repaired") else ""
                    cells_html.append(
                        f"<td class='{cls}'>{img_tag}"
                        f"<div class='t'>{html.escape(c.get('char',''))}</div>"
                        f"<div class='p'>{html.escape(c.get('ipa',''))}</div>"
                        f"<div class='r'>{html.escape(c.get('rhyme',''))}</div>"
                        f"<div class='g'>{html.escape(c.get('gloss',''))}</div>{rep}</td>"
                    )
                ft = html.escape(st.get("free_translation", ""))
                rows_html.append(
                    f"<h3>Page {p_idx} · Table {tab['table_index']+1} · Stanza {s_idx}</h3>"
                    f"<table><tr>{''.join(cells_html)}</tr></table>"
                    + (f"<p class='ft'>{ft}</p>" if ft else "")
                )

    return (
        "<!doctype html><html><head><meta charset='utf-8'><title>Vyutpatti-Tangut-OCR QA Audit</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1280px;margin:24px auto;padding:0 16px}"
        "table{border-collapse:collapse;margin-bottom:8px}td.cell{border:1px solid #cbd5e1;padding:6px;text-align:center;vertical-align:top;min-width:54px}"
        "td.qa-green{background:#f0fdf4}td.qa-yellow{background:#fefce8}td.qa-red{background:#fef2f2;border:2px solid #ef4444}"
        "img{max-height:36px;display:block;margin:0 auto 4px}.t{font-size:20px}.p{font-family:serif;font-size:13px}"
        ".r{color:#475569;font-size:11px}.g{font-size:13px;font-weight:600}.rep{font-size:10px;color:#b45309;margin-top:3px}"
        ".ft{margin:0 0 18px;color:#1e293b;font-size:14px}</style></head><body>"
        f"<h1>Vyutpatti-Tangut-OCR · CASS Table QA Audit</h1>"
        f"<p>Green (auto-verified): <b>{counts['green']}</b> · Yellow (auto-repaired): <b>{counts['yellow']}</b> · Red (manual check): <b>{counts['red']}</b></p>"
        + "\n".join(rows_html)
        + "</body></html>"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Vyutpatti-Tangut-OCR: CASS Four-Line / Three-Line Interlinear Table OCR")
    ap.add_argument("images", nargs="*", type=Path, help="Input page image(s)")
    ap.add_argument("--pdf", type=Path, help="Input PDF path")
    ap.add_argument("--pages", default="", help="PDF page range (e.g. 1-5)")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--format", choices=("gloss", "expex", "gb4e", "json"), default="gloss")
    ap.add_argument("--out", type=Path, help="Write primary output to file")
    ap.add_argument("--audit-html", type=Path, help="Write interactive Red/Yellow/Green QA audit HTML")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--no-han", action="store_true", help="Disable FlagRain Chinese gloss/translation engine")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    eng = CASSTableOCREngine(threads=args.threads, enable_han_engine=not args.no_han)
    include_crops = bool(args.audit_html)
    results = []

    for img_path in args.images:
        gray = imread_gray(img_path)
        res = eng.process_page(gray, deskew=not args.no_deskew, include_crops=include_crops)
        res["source"] = img_path.name
        results.append(res)

    if args.pdf:
        import pymupdf

        with pymupdf.open(str(args.pdf)) as doc:
            for pno in parse_page_range(args.pages, len(doc)):
                pix = doc[pno - 1].get_pixmap(dpi=args.dpi, colorspace=pymupdf.csGRAY)
                gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
                res = eng.process_page(gray, deskew=not args.no_deskew, include_crops=include_crops)
                res["source"] = f"{args.pdf.name}#p{pno}"
                results.append(res)

    if args.format == "gloss":
        output_text = export_leipzig_gloss(results)
    elif args.format == "expex":
        output_text = export_latex_expex(results)
    elif args.format == "gb4e":
        output_text = export_latex_gb4e(results)
    else:
        output_text = json.dumps(results, ensure_ascii=False, indent=2)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output_text, encoding="utf-8")
        print(f"Wrote {args.format} output -> {args.out}")
    else:
        print(output_text)

    if args.audit_html:
        args.audit_html.parent.mkdir(parents=True, exist_ok=True)
        args.audit_html.write_text(export_audit_html(results), encoding="utf-8")
        print(f"Wrote QA audit HTML -> {args.audit_html}")


if __name__ == "__main__":
    main()
