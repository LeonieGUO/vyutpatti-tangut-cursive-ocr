#!/usr/bin/env python3
"""
Train and strictly evaluate `Vyutpatti-Tangut-OCR` CASS Four-Line / Three-Line
Interlinear Table OCR (`cass-table-v1`) from any copyable CASS-format PDF.

Strict Zero-Leakage Protocol:
  - Page-level split (e.g. Pages 1-96 train, Pages 97-121 unseen holdout).
  - Evaluates under both Clean Print (200 DPI) and Realistic Scanned-Book
    Degraded Holdout (low-DPI downscale + Gaussian blur + paper noise/contrast fade).
  - Saves ONLY sanitized numerical weights (`cass_table_adapter.npz`), public
    phonological index (`tangut_phonology.json`), and aggregate benchmark metrics
    (`cass_table_meta.json`). No source PDF text or page images are redistributed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from .cass_grid import (
    crop_cell_ink,
    detect_tables_and_cells,
    extract_cell_visual_descriptor,
    extract_row_features,
    is_empty_ink,
    segment_tangut_cell,
)
from .cass_phonology import (
    TangutPhonologyLexicon,
    joint_decode_column,
    normalize_gong_phon,
    normalize_rhyme,
)


ROW_ROLES = [
    "TANGUT",
    "RECON_IPA",
    "RHYME_NUM",
    "GLOSS_ZH",
    "SANSKRIT_IAST",
    "FREE_TRANS",
    "PROSE_BLOCK",
]

GLOSS_TAGS = [
    "P1",
    "P2",
    "AGR",
    "ERG",
    "OBJ",
    "LOC",
    "NOM",
    "QUOT",
    "INSTR",
    "QUES",
    "△",
]


def get_flagrain_home() -> Path:
    return Path(os.environ.get("VYUTPATTI_FLAGRAIN_HOME") or (Path.home() / ".vyutpatti-flagrain"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_page_range(spec: str, total: int) -> List[int]:
    if not spec:
        return list(range(1, total + 1))
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = map(int, part.split("-"))
            out.extend(range(max(1, a), min(total, b) + 1))
        else:
            p = int(part)
            if 1 <= p <= total:
                out.append(p)
    return sorted(set(out))


def degrade_scanned_ink(ink: np.ndarray, rng: np.random.Generator, severity: str = "medium") -> np.ndarray:
    """
    Simulate realistic scanned academic monograph degradation on normalized ink [0, 1]:
    low-DPI resampling blur, light ink fade/bleed, slight subpixel shift, paper speckle.
    """
    H, W = ink.shape
    if H < 6 or W < 6:
        return ink.copy()
    if severity == "eval":
        scale = 0.56
        sigma = 0.85
        contrast = 0.82
        noise_std = 0.045
        shift_x = float(rng.uniform(-0.8, 0.8))
        shift_y = float(rng.uniform(-0.8, 0.8))
    else:
        scale = float(rng.uniform(0.50, 0.78))
        sigma = float(rng.uniform(0.45, 1.15))
        contrast = float(rng.uniform(0.72, 0.96))
        noise_std = float(rng.uniform(0.02, 0.06))
        shift_x = float(rng.uniform(-1.2, 1.2))
        shift_y = float(rng.uniform(-1.2, 1.2))

    # Downscale + upscale to simulate 110-150 DPI scan
    dw, dh = max(4, int(round(W * scale))), max(4, int(round(H * scale)))
    x = cv2.resize(ink, (dw, dh), interpolation=cv2.INTER_AREA)
    x = cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR)
    x = cv2.GaussianBlur(x, (0, 0), sigma)

    # Occasional ink dilation (heavy scan) or erosion (faint scan)
    r_op = rng.random()
    if r_op < 0.30:
        x = (x + cv2.dilate(x, np.ones((2, 2), np.uint8))) * 0.5
    elif r_op < 0.55:
        x = (x + cv2.erode(x, np.ones((2, 2), np.uint8))) * 0.5

    # Subpixel shift
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    x = cv2.warpAffine(x, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # Contrast + paper speckle noise
    x = x * contrast + rng.normal(0.0, noise_std, size=x.shape).astype(np.float32)
    x = np.clip(x, 0.0, 1.0)
    x[x < 0.10] = 0.0
    if x.max() > 0.25:
        p98 = float(np.percentile(x[x > 0.10], 98)) if np.any(x > 0.10) else 1.0
        x = np.clip(x / max(p98, 0.35), 0.0, 1.0)
    return x.astype(np.float32)


def _find_serif_fonts() -> List[str]:
    candidates = [
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "/Library/Fonts/Times New Roman.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    ]
    return [p for p in candidates if Path(p).exists()]


def render_synthetic_text_ink(text: str, font_path: str, size: int = 24, canvas_h: int = 38, canvas_w: int = 86) -> np.ndarray:
    """Render a short Latin/IPA/rhyme string onto a normalized ink patch [0, 1]."""
    img = Image.new("L", (canvas_w, canvas_h), 255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, size=size)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = max(2, (canvas_w - tw) // 2 - bbox[0])
    oy = max(2, (canvas_h - th) // 2 - bbox[1])
    draw.text((ox, oy), text, fill=0, font=font)
    arr = np.array(img, dtype=np.float32)
    return np.clip((255.0 - arr) / 255.0, 0.0, 1.0)


def extract_spans_fast(page, scale: float) -> List[Tuple[float, float, int, str]]:
    spans = []
    idx = 0
    for blk in page.get_text("rawdict")["blocks"]:
        if blk["type"] != 0:
            continue
        for ln in blk["lines"]:
            for sp in ln["spans"]:
                for ch in sp["chars"]:
                    c = ch["c"]
                    if c.strip():
                        bx0, by0, bx1, by1 = ch["bbox"]
                        spans.append(((bx0 + bx1) * 0.5 * scale, (by0 + by1) * 0.5 * scale, idx, c))
                        idx += 1
    return spans


def classify_gt_row(texts: List[str], n_cols: int) -> str:
    non_empty = [t for t in texts if t]
    if not non_empty:
        return "EMPTY"
    if n_cols == 1:
        joined = "".join(non_empty)
        if joined.startswith("译文") or joined.startswith("出处") or len(joined) > 65:
            return "PROSE_BLOCK"
        return "FREE_TRANS"
    joined = " ".join(non_empty)
    n_tangut = sum(1 for c in joined if 0x17000 <= ord(c) <= 0x187FF or c == "□")
    n_rhyme = sum(1 for t in non_empty if re.fullmatch(r"[12]\.\d{1,2}\.?|[?？]", t))
    n_han = sum(1 for c in joined if 0x4E00 <= ord(c) <= 0x9FFF)
    n_gloss_tag = sum(1 for t in non_empty if re.fullmatch(r"(P1|P2|AGR|ERG|OBJ|LOC|NOM|QUOT|INSTR|QUES|△)", t))
    n_latin = sum(1 for c in joined if c.isalpha() and ord(c) < 0x0400)
    if n_tangut >= max(1, len(non_empty) * 0.4):
        return "TANGUT"
    if n_rhyme >= max(1, len(non_empty) * 0.5):
        return "RHYME_NUM"
    if (n_han + n_gloss_tag) >= max(1, len(non_empty) * 0.4) and n_latin < n_han * 2 + n_gloss_tag * 4:
        return "GLOSS_ZH"
    if n_latin >= max(2, len(non_empty) * 0.8):
        return "RECON_IPA"
    return "OTHER"


def strip_tangut_gt_char(text: str) -> str:
    """Extract canonical Tangut Unicode character(s) or `□` / `……` from a GT cell string."""
    if "□" in text:
        return "□"
    if "…" in text:
        return "……"
    tchars = [c for c in text if 0x17000 <= ord(c) <= 0x187FF]
    return "".join(tchars)


def fit_ridge_classifier(X: np.ndarray, y: np.ndarray, n_classes: int, lam: float = 1.0, sample_weights: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Solve L2-regularized multi-class ridge regression (with bias term) in closed form:
      W = (X^T S X + lam * I)^{-1} X^T S Y
    Returns W of shape (D + 1, n_classes) float32.
    """
    N, D = X.shape
    Xb = np.hstack([X, np.ones((N, 1), dtype=np.float32)])
    if sample_weights is not None:
        w = sample_weights.astype(np.float32)
        Xw = Xb * w[:, None]
    else:
        Xw = Xb
    A = Xw.T @ Xb
    reg = np.full(D + 1, lam, dtype=np.float64)
    reg[-1] = 1e-4
    A = A.astype(np.float64) + np.diag(reg)

    B = np.zeros((D + 1, n_classes), dtype=np.float64)
    # Accumulate Xw^T Y without materializing giant dense Y
    for i in range(N):
        B[:, int(y[i])] += Xw[i]
    W = np.linalg.solve(A, B)
    return W.astype(np.float32)


def softmax_logits(logits: np.ndarray, temp: float = 0.15) -> np.ndarray:
    z = logits / temp
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / (e.sum(axis=1, keepdims=True) + 1e-8)).astype(np.float32)


class GlyphEmbedRunner:
    """Fast batched ONNX runner for `glyph_embed.onnx` returning scores + 1024-dim embeddings."""

    def __init__(self, embed_onnx: Path, glyph_json: Path, threads: int = 4) -> None:
        meta = json.loads(glyph_json.read_text(encoding="utf-8"))
        self.chars: List[str] = meta["chars"]
        self.char_to_id: Dict[str, int] = {c: i for i, c in enumerate(self.chars)}
        self.temperature = float(meta["temperature"])

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(embed_onnx), so, providers=["CPUExecutionProvider"])

    @staticmethod
    def square_ink(ink: np.ndarray) -> Optional[np.ndarray]:
        img = np.rint(255.0 * np.clip(ink, 0.0, 1.0)).astype(np.uint8)
        y, x = np.nonzero(img > 32)
        if len(y) < 8:
            return None
        src = img[y.min():y.max() + 1, x.min():x.max() + 1]
        h, w = [max(4, round(66 * n / max(src.shape))) for n in src.shape]
        out = np.zeros((96, 96), np.uint8)
        a, b = (96 - h) // 2, (96 - w) // 2
        out[a:a + h, b:b + w] = cv2.resize(
            src, (w, h), interpolation=cv2.INTER_AREA if max(src.shape) > 66 else cv2.INTER_CUBIC
        )
        return out.astype(np.float32) / 255.0

    def infer_batch(self, sq_imgs: List[np.ndarray], batch_size: int = 64, w_exp: float = 0.55) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (scores [N, V], emb1024 [N, 1024])."""
        N = len(sq_imgs)
        if N == 0:
            return np.zeros((0, len(self.chars)), np.float32), np.zeros((0, 1024), np.float32)
        all_sc = []
        all_emb = []
        for i in range(0, N, batch_size):
            sub = np.stack(sq_imgs[i:i + batch_size])[:, None].astype(np.float32)
            sc, be, ee = self.sess.run(None, {"image": sub})
            be = be / (np.linalg.norm(be, axis=1, keepdims=True) + 1e-8)
            ee = ee / (np.linalg.norm(ee, axis=1, keepdims=True) + 1e-8)
            comb = np.concatenate([(1.0 - w_exp) * be, w_exp * ee], axis=1)
            comb /= np.linalg.norm(comb, axis=1, keepdims=True) + 1e-8
            all_sc.append(sc.astype(np.float32))
            all_emb.append(comb.astype(np.float32))
        return np.vstack(all_sc), np.vstack(all_emb)


def extract_dataset_from_pdf(
    pdf_path: Path,
    page_numbers: List[int],
    dpi: int = 200,
) -> Dict:
    """Extract aligned table blocks, rows, and cells from a copyable CASS PDF."""
    doc = pymupdf.open(str(pdf_path))
    scale = dpi / 72.0

    blocks = []
    rows_data = []

    for pno in page_numbers:
        page = doc[pno - 1]
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
        tabs, h_mask, v_mask = detect_tables_and_cells(gray)
        spans = extract_spans_fast(page, scale)

        for ti, tab in enumerate(tabs):
            tw = tab["bbox"][2] - tab["bbox"][0]
            parsed_rows = []
            for ri, r in enumerate(tab["rows"]):
                y0, y1 = r["y0"], r["y1"]
                row_spans = [s for s in spans if y0 <= s[1] <= y1]
                txts = []
                inks = []
                for bbox in r["cells"]:
                    x0, cy0, x1, cy1 = bbox
                    inside = [s for s in row_spans if x0 <= s[0] <= x1]
                    inside.sort(key=lambda z: z[2])
                    txts.append("".join(z[3] for z in inside))
                    inks.append(crop_cell_ink(gray, bbox, h_mask, v_mask))
                role = classify_gt_row(txts, len(r["cells"]))
                rec = {
                    "page": pno,
                    "table": ti,
                    "row": ri,
                    "role": role,
                    "row_h": y1 - y0,
                    "table_w": tw,
                    "bboxes": r["cells"],
                    "texts": txts,
                    "inks": inks,
                }
                parsed_rows.append(rec)
                if role in ROW_ROLES:
                    rows_data.append(rec)

            # Group consecutive aligned (TANGUT, RECON_IPA, [RHYME_NUM], [GLOSS_ZH], [FREE_TRANS]) tuples
            idx = 0
            while idx < len(parsed_rows):
                if parsed_rows[idx]["role"] == "TANGUT":
                    grp = {"page": pno, "table": ti, "TANGUT": parsed_rows[idx]}
                    k = idx + 1
                    while k < len(parsed_rows) and parsed_rows[k]["role"] in ("RECON_IPA", "RHYME_NUM", "GLOSS_ZH", "FREE_TRANS"):
                        rl = parsed_rows[k]["role"]
                        if rl in grp:
                            break
                        grp[rl] = parsed_rows[k]
                        k += 1
                    blocks.append(grp)
                    idx = k
                else:
                    idx += 1

    return {"rows": rows_data, "blocks": blocks}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & evaluate Vyutpatti CASS Interlinear Table OCR (cass-table-v1)")
    ap.add_argument("--pdf", type=Path, required=True, help="Copyable CASS interlinear PDF for training & holdout evaluation")
    ap.add_argument("--train-pages", default="1-96", help="Training page range (default: 1-96)")
    ap.add_argument("--test-pages", default="97-121", help="Unseen holdout test page range (default: 97-121)")
    ap.add_argument("--webdata", type=Path, default=None, help="Path to public tangut_chars.json to build tangut_phonology.json")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for weights (default: ~/.vyutpatti-flagrain/cass-table-model)")
    ap.add_argument("--eval-out", type=Path, default=None, help="Optional path to write sanitized benchmark report JSON")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reuse-tangut-adapter", action="store_true", help="Reuse cached tangut_W_cls/protos from existing cass_table_adapter.npz")
    args = ap.parse_args()

    t_start = time.time()
    rng = np.random.default_rng(42)

    fg_home = get_flagrain_home()
    out_dir = args.out_dir or (fg_home / "cass-table-model")
    out_dir.mkdir(parents=True, exist_ok=True)

    embed_onnx = fg_home / "cursive-model" / "glyph_embed.onnx"
    glyph_json = fg_home / "tangut-mixocr" / "weights" / "mixocr-v4.9" / "glyph.json"
    if not embed_onnx.exists() or not glyph_json.exists():
        sys.exit(f"Missing FlagRain glyph_embed.onnx or glyph.json under {fg_home}")

    # 1. Build or load public Tangut phonology lexicon
    phon_path = out_dir / "tangut_phonology.json"
    if args.webdata and args.webdata.exists():
        print(f"[1/6] Building public Tangut phonology index -> {phon_path.name}")
        lexicon = TangutPhonologyLexicon.build_from_webdata(args.webdata, phon_path)
    elif phon_path.exists():
        lexicon = TangutPhonologyLexicon.from_json(phon_path)
    else:
        sys.exit("Provide --webdata path to tangut_chars.json on first run.")
    print(f"      Lexicon chars: {len(lexicon.by_char)}")

    # 2. Extract strict page-split datasets
    doc = pymupdf.open(str(args.pdf))
    total_pages = len(doc)
    doc.close()
    train_pnos = parse_page_range(args.train_pages, total_pages)
    test_pnos = parse_page_range(args.test_pages, total_pages)
    assert not (set(train_pnos) & set(test_pnos)), "Train and test page splits MUST NOT overlap!"

    print(f"[2/6] Extracting ground-truth tables (train={len(train_pnos)} pages, unseen test={len(test_pnos)} pages, dpi={args.dpi})...")
    train_ds = extract_dataset_from_pdf(args.pdf, train_pnos, dpi=args.dpi)
    test_ds = extract_dataset_from_pdf(args.pdf, test_pnos, dpi=args.dpi)
    print(f"      Train: {len(train_ds['rows'])} rows, {len(train_ds['blocks'])} aligned blocks")
    print(f"      Test : {len(test_ds['rows'])} rows, {len(test_ds['blocks'])} aligned blocks")

    glyph_runner = GlyphEmbedRunner(embed_onnx, glyph_json, threads=args.threads)

    # 3. Train Row-Role Classifier (on Pages 1-96 + degraded + synthetic Sanskrit IAST rows)
    print("[3/6] Training Row-Role Classifier...", flush=True)
    serif_fonts = _find_serif_fonts()
    role_to_id = {r: i for i, r in enumerate(ROW_ROLES)}

    def batch_row_glyph_confs(rows_inks_list: List[List[np.ndarray]]) -> List[Tuple[float, float]]:
        """Vectorized batched ONNX confidence lookup for up to 2 sampled cells per multi-col row."""
        all_sqs: List[np.ndarray] = []
        slices: List[Tuple[int, int]] = []
        for inks in rows_inks_list:
            start = len(all_sqs)
            if len(inks) > 1:
                for ink in inks:
                    if not is_empty_ink(ink):
                        seg = segment_tangut_cell(ink)
                        if seg["glyph_inks"]:
                            sq = glyph_runner.square_ink(seg["glyph_inks"][0])
                            if sq is not None:
                                all_sqs.append(sq)
                        if len(all_sqs) - start >= 2:
                            break
            slices.append((start, len(all_sqs)))
        if not all_sqs:
            return [(0.0, 0.0)] * len(rows_inks_list)
        sc, _ = glyph_runner.infer_batch(all_sqs, batch_size=64)
        z = sc / glyph_runner.temperature
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        maxp = p.max(axis=1)
        out = []
        for a, b in slices:
            if b > a:
                sub = maxp[a:b]
                out.append((float(sub.mean()), float(sub.min())))
            else:
                out.append((0.0, 0.0))
        return out

    tr_valid_rows = [r for r in train_ds["rows"] if r["role"] in role_to_id]
    tr_clean_inks = [r["inks"] for r in tr_valid_rows]
    tr_deg_inks = [
        [degrade_scanned_ink(ink, rng) if not is_empty_ink(ink) else ink for ink in r["inks"]]
        for r in tr_valid_rows
    ]
    gc_tr_all = batch_row_glyph_confs(tr_clean_inks + tr_deg_inks)
    gc_tr_clean = gc_tr_all[:len(tr_valid_rows)]
    gc_tr_deg = gc_tr_all[len(tr_valid_rows):]

    X_row_tr, y_row_tr = [], []
    for i, r in enumerate(tr_valid_rows):
        X_row_tr.append(extract_row_features(tr_clean_inks[i], r["row_h"], r["table_w"], gc_tr_clean[i]))
        y_row_tr.append(role_to_id[r["role"]])
        X_row_tr.append(extract_row_features(tr_deg_inks[i], r["row_h"], r["table_w"], gc_tr_deg[i]))
        y_row_tr.append(role_to_id[r["role"]])

    # Add synthetic SANSKRIT_IAST rows (short 1-4 char IAST syllables, 9 cols, for 3-row dhāraṇī tables)
    if serif_fonts:
        iast_pool = ["ta", "dya", "thā", "ci", "le", "mi", "ba", "nan", "ko", "ki", "li", "śri", "ma", "ti",
                     "kuṇ", "ṭa", "dun", "du", "bhi", "svā", "hā", "oṃ", "hūṃ", "phaṭ", "na", "mo", "bha", "ga", "va", "te"]
        for _ in range(120):
            fp = serif_fonts[int(rng.integers(0, len(serif_fonts)))]
            sz = int(rng.integers(18, 26))
            inks_syn = []
            for ci in range(9):
                if ci in (3, 7, 8) and rng.random() < 0.35:
                    inks_syn.append(np.zeros((38, 86), np.float32))
                else:
                    tok = iast_pool[int(rng.integers(0, len(iast_pool)))]
                    im = render_synthetic_text_ink(tok, fp, size=sz, canvas_h=38, canvas_w=86)
                    if rng.random() < 0.5:
                        im = degrade_scanned_ink(im, rng)
                    inks_syn.append(im)
            X_row_tr.append(extract_row_features(inks_syn, 38, 9 * 86, (0.04, 0.01)))
            y_row_tr.append(role_to_id["SANSKRIT_IAST"])

    X_row_tr = np.stack(X_row_tr).astype(np.float32)
    y_row_tr = np.array(y_row_tr, dtype=np.int32)
    row_W = fit_ridge_classifier(X_row_tr, y_row_tr, len(ROW_ROLES), lam=2.0)

    # Evaluate Row-Role Classifier on unseen test pages (Clean + Degraded)
    te_valid_rows = [r for r in test_ds["rows"] if r["role"] in role_to_id]
    te_clean_inks = [r["inks"] for r in te_valid_rows]
    te_deg_inks = [
        [degrade_scanned_ink(ink, rng, severity="eval") if not is_empty_ink(ink) else ink for ink in r["inks"]]
        for r in te_valid_rows
    ]
    gc_te_all = batch_row_glyph_confs(te_clean_inks + te_deg_inks)
    gc_te_clean = gc_te_all[:len(te_valid_rows)]
    gc_te_deg = gc_te_all[len(te_valid_rows):]

    row_acc_clean_hits, row_acc_deg_hits = 0, 0
    row_test_n = len(te_valid_rows)
    for i, r in enumerate(te_valid_rows):
        gt_y = role_to_id[r["role"]]
        fc = extract_row_features(te_clean_inks[i], r["row_h"], r["table_w"], gc_te_clean[i])
        if int(np.argmax(np.append(fc, 1.0) @ row_W)) == gt_y:
            row_acc_clean_hits += 1
        fd = extract_row_features(te_deg_inks[i], r["row_h"], r["table_w"], gc_te_deg[i])
        if int(np.argmax(np.append(fd, 1.0) @ row_W)) == gt_y:
            row_acc_deg_hits += 1
    row_acc_clean = row_acc_clean_hits / max(row_test_n, 1)
    row_acc_deg = row_acc_deg_hits / max(row_test_n, 1)
    print(f"      Row-Role Holdout Acc ({row_test_n} rows): Clean={row_acc_clean*100:.2f}%, Degraded={row_acc_deg*100:.2f}%", flush=True)

    # 4. Train Printed-Table Tangut Residual Adapter (on Pages 1-96 clean + degraded crops)
    adapter_path = out_dir / "cass_table_adapter.npz"
    if args.reuse_tangut_adapter and adapter_path.exists():
        print("[4/6] Reusing trained Printed-Table Tangut Residual Adapter weights...", flush=True)
        prev = np.load(adapter_path, allow_pickle=False)
        tangut_W_cls = prev["tangut_W_cls"].astype(np.float32)
        tangut_protos = prev["tangut_protos"].astype(np.float32)
        target_cids = prev["tangut_target_cids"].astype(np.int32)
        K_tangut = len(target_cids)
    else:
        print("[4/6] Training Printed-Table Tangut Residual Adapter...", flush=True)
        tr_glyph_sqs = []
        tr_glyph_cids = []
        tr_glyph_weights = []
        char_counts_tr = Counter()

        for r in train_ds["rows"]:
            if r["role"] != "TANGUT":
                continue
            for txt, ink in zip(r["texts"], r["inks"]):
                gt_ch = strip_tangut_gt_char(txt)
                if len(gt_ch) != 1 or gt_ch not in glyph_runner.char_to_id:
                    continue
                seg = segment_tangut_cell(ink)
                if not seg["glyph_inks"]:
                    continue
                g_ink = seg["glyph_inks"][0]
                cid = glyph_runner.char_to_id[gt_ch]
                if char_counts_tr[cid] >= 18:
                    continue
                char_counts_tr[cid] += 1
                sq_c = glyph_runner.square_ink(g_ink)
                if sq_c is not None:
                    tr_glyph_sqs.append(sq_c)
                    tr_glyph_cids.append(cid)
                    tr_glyph_weights.append(1.0)
                for _ in range(2):
                    sq_d = glyph_runner.square_ink(degrade_scanned_ink(g_ink, rng))
                    if sq_d is not None:
                        tr_glyph_sqs.append(sq_d)
                        tr_glyph_cids.append(cid)
                        tr_glyph_weights.append(0.75)

        target_cids = np.array(sorted(char_counts_tr.keys()), dtype=np.int32)
        cid_to_loc = {int(c): i for i, c in enumerate(target_cids)}
        K_tangut = len(target_cids)
        print(f"      Extracting dual embeddings for {len(tr_glyph_sqs)} Tangut table specimens ({K_tangut} unique chars)...", flush=True)
        _, tr_embs = glyph_runner.infer_batch(tr_glyph_sqs, batch_size=64)
        y_tloc = np.array([cid_to_loc[c] for c in tr_glyph_cids], dtype=np.int32)
        w_t = np.array(tr_glyph_weights, dtype=np.float32)

        tangut_W_cls = fit_ridge_classifier(tr_embs, y_tloc, K_tangut, lam=1.2, sample_weights=w_t)
        tangut_protos = np.zeros((K_tangut, 1024), dtype=np.float32)
        for loc in range(K_tangut):
            mask = y_tloc == loc
            cvec = tr_embs[mask].mean(axis=0)
            tangut_protos[loc] = cvec / (np.linalg.norm(cvec) + 1e-8)

    # 5. Train Local Rhyme, IPA, and Gloss-Tag Recognizers (class-balanced Ridge!)
    print("[5/6] Training Local Rhyme, Gong IPA, and Grammatical Gloss Tag Recognizers...", flush=True)

    # 5a. Rhyme Number Classifier (16x36 visual descriptor, class-balanced)
    rhyme_samples: Dict[str, List[np.ndarray]] = defaultdict(list)
    for r in train_ds["rows"]:
        if r["role"] != "RHYME_NUM":
            continue
        for txt, ink in zip(r["texts"], r["inks"]):
            nr = normalize_rhyme(txt)
            if not nr or is_empty_ink(ink):
                continue
            if nr == "？":
                nr = "?"
            if not (re.fullmatch(r"[12]\.\d{2}", nr) or nr == "?"):
                continue
            if len(rhyme_samples[nr]) >= 30:
                continue
            rhyme_samples[nr].append(extract_cell_visual_descriptor(ink, 16, 36))
            rhyme_samples[nr].append(extract_cell_visual_descriptor(degrade_scanned_ink(ink, rng), 16, 36))

    all_lex_rhymes = sorted({r for ent in lexicon.by_char.values() for r in ent["r"] if re.fullmatch(r"[12]\.\d{2}", r)})
    if serif_fonts:
        for rh in all_lex_rhymes:
            if len(rhyme_samples[rh]) < 4:
                for fp in serif_fonts[:2]:
                    im = render_synthetic_text_ink(rh, fp, size=20, canvas_h=34, canvas_w=64)
                    rhyme_samples[rh].append(extract_cell_visual_descriptor(im, 16, 36))
                    rhyme_samples[rh].append(extract_cell_visual_descriptor(degrade_scanned_ink(im, rng), 16, 36))

    rhyme_classes = sorted(rhyme_samples.keys())
    X_rh, y_rh, w_rh = [], [], []
    for ci, lbl in enumerate(rhyme_classes):
        vecs = rhyme_samples[lbl]
        cw = 1.0 / (len(vecs) ** 0.75)
        for v in vecs:
            X_rh.append(v)
            y_rh.append(ci)
            w_rh.append(cw)
    rhyme_W = fit_ridge_classifier(np.stack(X_rh), np.array(y_rh, np.int32), len(rhyme_classes), lam=0.25, sample_weights=np.array(w_rh, np.float32))
    print(f"      Rhyme recognizer: {len(rhyme_classes)} classes, {len(X_rh)} training views", flush=True)

    # 5b. Gong IPA Reconstruction Classifier (20x52 visual descriptor, class-balanced)
    ipa_samples: Dict[str, List[np.ndarray]] = defaultdict(list)
    for r in train_ds["rows"]:
        if r["role"] != "RECON_IPA":
            continue
        for txt, ink in zip(r["texts"], r["inks"]):
            lbl = txt.strip()
            if not lbl or is_empty_ink(ink):
                continue
            if len(ipa_samples[lbl]) >= 28:
                continue
            ipa_samples[lbl].append(extract_cell_visual_descriptor(ink, 20, 52))
            ipa_samples[lbl].append(extract_cell_visual_descriptor(degrade_scanned_ink(ink, rng), 20, 52))

    all_lex_ipas = sorted({g for ent in lexicon.by_char.values() for g in ent["g"] if g and len(g) <= 9})
    if serif_fonts:
        for ip in all_lex_ipas:
            if ip not in ipa_samples:
                fp = serif_fonts[0]
                im = render_synthetic_text_ink(ip, fp, size=20, canvas_h=36, canvas_w=88)
                ipa_samples[ip].append(extract_cell_visual_descriptor(im, 20, 52))
                ipa_samples[ip].append(extract_cell_visual_descriptor(degrade_scanned_ink(im, rng), 20, 52))

    ipa_classes = sorted(ipa_samples.keys())
    X_ip, y_ip, w_ip = [], [], []
    for ci, lbl in enumerate(ipa_classes):
        vecs = ipa_samples[lbl]
        cw = 1.0 / (len(vecs) ** 0.70)
        for v in vecs:
            X_ip.append(v)
            y_ip.append(ci)
            w_ip.append(cw)
    ipa_W = fit_ridge_classifier(np.stack(X_ip), np.array(y_ip, np.int32), len(ipa_classes), lam=0.30, sample_weights=np.array(w_ip, np.float32))
    print(f"      Gong IPA recognizer: {len(ipa_classes)} classes, {len(X_ip)} training views", flush=True)

    # 5c. Grammatical Gloss Tag vs Han-Gloss Classifier (16x36 visual descriptor, class-balanced)
    tag_classes = GLOSS_TAGS + ["HAN_GLOSS"]
    tag_to_id = {t: i for i, t in enumerate(tag_classes)}
    tag_samples: Dict[int, List[np.ndarray]] = defaultdict(list)
    for r in train_ds["rows"]:
        if r["role"] != "GLOSS_ZH":
            continue
        for txt, ink in zip(r["texts"], r["inks"]):
            t = txt.strip()
            if not t or is_empty_ink(ink):
                continue
            tid = tag_to_id[t] if t in tag_to_id else tag_to_id["HAN_GLOSS"]
            cap = 450 if tid == tag_to_id["HAN_GLOSS"] else 50
            if len(tag_samples[tid]) >= cap:
                continue
            tag_samples[tid].append(extract_cell_visual_descriptor(ink, 16, 36))
            tag_samples[tid].append(extract_cell_visual_descriptor(degrade_scanned_ink(ink, rng), 16, 36))
    X_tg, y_tg, w_tg = [], [], []
    for tid, vecs in tag_samples.items():
        cw = 1.0 / (len(vecs) ** 0.55)
        for v in vecs:
            X_tg.append(v)
            y_tg.append(tid)
            w_tg.append(cw)
    tag_W = fit_ridge_classifier(np.stack(X_tg), np.array(y_tg, np.int32), len(tag_classes), lam=0.5, sample_weights=np.array(w_tg, np.float32))
    print(f"      Gloss tag recognizer: {len(tag_classes)} classes, {len(X_tg)} training views", flush=True)

    # 6. Strict Zero-Leakage Holdout Evaluation on Unseen Pages 97-121 (Clean & Degraded)
    print("[6/6] Running strict zero-leakage evaluation on unseen holdout pages...", flush=True)

    def evaluate_split(degraded: bool) -> Dict:
        n_lacuna = 0
        lacuna_hits = 0
        rng_ev = np.random.default_rng(2026)

        # Collect all evaluation items first so ONNX glyph inference runs in fast batches of 64!
        eval_items = []
        raw_sqs = []
        clean_sqs = []

        for blk in test_ds["blocks"]:
            t_row = blk["TANGUT"]
            r_row = blk.get("RECON_IPA")
            rh_row = blk.get("RHYME_NUM")
            g_row = blk.get("GLOSS_ZH")

            for ci in range(len(t_row["texts"])):
                gt_ch = strip_tangut_gt_char(t_row["texts"][ci])
                t_ink = t_row["inks"][ci]
                if degraded and not is_empty_ink(t_ink):
                    t_ink = degrade_scanned_ink(t_ink, rng_ev, severity="eval")

                if gt_ch == "□":
                    n_lacuna += 1
                    if segment_tangut_cell(t_ink)["special"] == "□":
                        lacuna_hits += 1
                    continue

                if len(gt_ch) != 1 or gt_ch not in glyph_runner.char_to_id:
                    continue

                tb0, _, tb1, _ = t_row["bboxes"][ci]
                tcx = 0.5 * (tb0 + tb1)

                def _match_col(aux_row):
                    if aux_row is None:
                        return "", None
                    for ab, atxt, aink in zip(aux_row["bboxes"], aux_row["texts"], aux_row["inks"]):
                        if ab[0] - 4 <= tcx <= ab[2] + 4:
                            return atxt.strip(), aink
                    return "", None

                gt_ipa, ipa_ink = _match_col(r_row)
                gt_rhyme, rh_ink = _match_col(rh_row)
                gt_gloss, gl_ink = _match_col(g_row)

                if degraded:
                    if ipa_ink is not None and not is_empty_ink(ipa_ink):
                        ipa_ink = degrade_scanned_ink(ipa_ink, rng_ev, severity="eval")
                    if rh_ink is not None and not is_empty_ink(rh_ink):
                        rh_ink = degrade_scanned_ink(rh_ink, rng_ev, severity="eval")
                    if gl_ink is not None and not is_empty_ink(gl_ink):
                        gl_ink = degrade_scanned_ink(gl_ink, rng_ev, severity="eval")

                sq_raw = glyph_runner.square_ink(t_ink)
                seg = segment_tangut_cell(t_ink)
                g_ink = seg["glyph_inks"][0] if seg["glyph_inks"] else t_ink
                sq_clean = glyph_runner.square_ink(g_ink)
                if sq_clean is None:
                    continue

                raw_idx = len(raw_sqs) if sq_raw is not None else -1
                if sq_raw is not None:
                    raw_sqs.append(sq_raw)
                clean_idx = len(clean_sqs)
                clean_sqs.append(sq_clean)
                eval_items.append((gt_ch, gt_ipa, ipa_ink, gt_rhyme, rh_ink, gt_gloss, gl_ink, raw_idx, clean_idx))

        sc_raw_all, _ = glyph_runner.infer_batch(raw_sqs, batch_size=64) if raw_sqs else (None, None)
        sc_clean_all, emb_clean_all = glyph_runner.infer_batch(clean_sqs, batch_size=64) if clean_sqs else (None, None)

        n_tangut = len(eval_items)
        raw_base_t1 = clean_base_t1 = clean_base_t5 = adapt_t1 = adapt_t5 = joint_t1 = 0
        n_ipa = ipa_raw_exact = ipa_raw_norm = ipa_repaired_exact = ipa_repaired_norm = 0
        n_rhyme = rhyme_raw_exact = rhyme_repaired_exact = 0
        n_tag = tag_hits = 0
        qa_counts = Counter()

        for gt_ch, gt_ipa, ipa_ink, gt_rhyme, rh_ink, gt_gloss, gl_ink, raw_idx, clean_idx in eval_items:
            if raw_idx >= 0 and glyph_runner.chars[int(np.argmax(sc_raw_all[raw_idx]))] == gt_ch:
                raw_base_t1 += 1

            sc0 = sc_clean_all[clean_idx]
            emb0 = emb_clean_all[clean_idx]
            z0 = sc0 / glyph_runner.temperature
            p0 = np.exp(z0 - z0.max())
            p0 /= p0.sum()
            top5_base = [glyph_runner.chars[int(j)] for j in np.argsort(-p0)[:5]]
            if top5_base[0] == gt_ch:
                clean_base_t1 += 1
            if gt_ch in top5_base:
                clean_base_t5 += 1

            maxp0 = float(p0.max())
            gate = float(np.clip((0.985 - maxp0) / 0.25, 0.0, 1.0))
            fused = sc0.copy()
            if gate > 1e-4:
                lin = np.append(emb0, 1.0) @ tangut_W_cls
                proto = emb0 @ tangut_protos.T
                delta = 42.0 * np.maximum(lin, 0.0) + 18.0 * np.maximum(proto - 0.35, 0.0)
                fused[target_cids] += gate * delta
            zf = fused / glyph_runner.temperature
            pf = np.exp(zf - zf.max())
            pf /= pf.sum()
            top24_idx = np.argsort(-pf)[:24]
            top24_cands = [(glyph_runner.chars[int(j)], float(pf[int(j)])) for j in top24_idx]
            if top24_cands[0][0] == gt_ch:
                adapt_t1 += 1
            if gt_ch in [c for c, _ in top24_cands[:5]]:
                adapt_t5 += 1

            ipa_cands = None
            if ipa_ink is not None and not is_empty_ink(ipa_ink):
                v_ip = extract_cell_visual_descriptor(ipa_ink, 20, 52)
                lg_ip = np.append(v_ip, 1.0) @ ipa_W
                pr_ip = softmax_logits(lg_ip[None, :], temp=0.12)[0]
                top_ip = np.argsort(-pr_ip)[:8]
                ipa_cands = [(ipa_classes[int(j)], float(pr_ip[int(j)])) for j in top_ip]

            rhyme_cands = None
            if rh_ink is not None and not is_empty_ink(rh_ink):
                v_rh = extract_cell_visual_descriptor(rh_ink, 16, 36)
                lg_rh = np.append(v_rh, 1.0) @ rhyme_W
                pr_rh = softmax_logits(lg_rh[None, :], temp=0.12)[0]
                top_rh = np.argsort(-pr_rh)[:5]
                rhyme_cands = [(rhyme_classes[int(j)], float(pr_rh[int(j)])) for j in top_rh]

            pred_tag = ""
            if gl_ink is not None and not is_empty_ink(gl_ink):
                v_tg = extract_cell_visual_descriptor(gl_ink, 16, 36)
                lg_tg = np.append(v_tg, 1.0) @ tag_W
                pred_tag = tag_classes[int(np.argmax(lg_tg))]
                if gt_gloss in GLOSS_TAGS:
                    n_tag += 1
                    if pred_tag == gt_gloss:
                        tag_hits += 1

            decoded = joint_decode_column(
                top24_cands, ipa_cands, rhyme_cands, pred_tag if pred_tag != "HAN_GLOSS" else "", lexicon
            )
            if decoded["char"] == gt_ch:
                joint_t1 += 1
            qa_counts[decoded["qa"]] += 1

            if gt_ipa and ipa_cands:
                n_ipa += 1
                if decoded["raw_ipa"] == gt_ipa:
                    ipa_raw_exact += 1
                if normalize_gong_phon(decoded["raw_ipa"]) == normalize_gong_phon(gt_ipa):
                    ipa_raw_norm += 1
                if decoded["ipa"] == gt_ipa:
                    ipa_repaired_exact += 1
                if normalize_gong_phon(decoded["ipa"]) == normalize_gong_phon(gt_ipa):
                    ipa_repaired_norm += 1

            gt_rh_norm = normalize_rhyme(gt_rhyme)
            if re.fullmatch(r"[12]\.\d{2}", gt_rh_norm) and rhyme_cands:
                n_rhyme += 1
                if normalize_rhyme(decoded["raw_rhyme"]) == gt_rh_norm:
                    rhyme_raw_exact += 1
                if normalize_rhyme(decoded["rhyme"]) == gt_rh_norm:
                    rhyme_repaired_exact += 1

        return {
            "tangutSamples": n_tangut,
            "tangutRawCellBaselineTop1": round(raw_base_t1 / max(n_tangut, 1), 4),
            "tangutCleanSegBaselineTop1": round(clean_base_t1 / max(n_tangut, 1), 4),
            "tangutCleanSegBaselineTop5": round(clean_base_t5 / max(n_tangut, 1), 4),
            "tangutTableAdapterTop1": round(adapt_t1 / max(n_tangut, 1), 4),
            "tangutTableAdapterTop5": round(adapt_t5 / max(n_tangut, 1), 4),
            "tangutJointDecodedTop1": round(joint_t1 / max(n_tangut, 1), 4),
            "lacunaSamples": n_lacuna,
            "lacunaRecall": round(lacuna_hits / max(n_lacuna, 1), 4) if n_lacuna else None,
            "ipaSamples": n_ipa,
            "ipaRawExact": round(ipa_raw_exact / max(n_ipa, 1), 4),
            "ipaRawPhonNorm": round(ipa_raw_norm / max(n_ipa, 1), 4),
            "ipaRepairedExact": round(ipa_repaired_exact / max(n_ipa, 1), 4),
            "ipaRepairedPhonNorm": round(ipa_repaired_norm / max(n_ipa, 1), 4),
            "rhymeSamples": n_rhyme,
            "rhymeRawExact": round(rhyme_raw_exact / max(n_rhyme, 1), 4),
            "rhymeRepairedExact": round(rhyme_repaired_exact / max(n_rhyme, 1), 4),
            "glossTagSamples": n_tag,
            "glossTagAcc": round(tag_hits / max(n_tag, 1), 4) if n_tag else None,
            "qaDistribution": dict(qa_counts),
        }

    eval_clean = evaluate_split(degraded=False)
    eval_deg = evaluate_split(degraded=True)

    print("\n=== Unseen Holdout Pages 97-121 Results ===")
    print("Clean 200 DPI Print:", json.dumps(eval_clean, indent=2, ensure_ascii=False))
    print("Degraded Scanned Book:", json.dumps(eval_deg, indent=2, ensure_ascii=False))

    # Save compact sanitized weights (float16 linear weights -> ~14 MB total)
    adapter_path = out_dir / "cass_table_adapter.npz"
    np.savez_compressed(
        adapter_path,
        row_W=row_W.astype(np.float32),
        row_classes=np.array(ROW_ROLES),
        tangut_W_cls=tangut_W_cls.astype(np.float16),
        tangut_protos=tangut_protos.astype(np.float16),
        tangut_target_cids=target_cids.astype(np.int32),
        rhyme_W=rhyme_W.astype(np.float16),
        rhyme_classes=np.array(rhyme_classes),
        ipa_W=ipa_W.astype(np.float16),
        ipa_classes=np.array(ipa_classes),
        tag_W=tag_W.astype(np.float32),
        tag_classes=np.array(tag_classes),
        hyperparams=np.array([0.55, 42.0, 18.0, 0.35, 0.985, 0.25], dtype=np.float32),
    )

    meta = {
        "version": "cass-table-v1",
        "baseModel": "mixocr-v4.9",
        "baseGlyphSha256": sha256_file(fg_home / "tangut-mixocr" / "weights" / "mixocr-v4.9" / "glyph.onnx"),
        "trainedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "adapterSizeMB": round(adapter_path.stat().st_size / (1024 * 1024), 2),
        "datasetSummary": {
            "trainPages": len(train_pnos),
            "unseenHoldoutPages": len(test_pnos),
            "trainRows": len(train_ds["rows"]),
            "testRows": len(test_ds["rows"]),
            "tangutAdaptedChars": int(K_tangut),
            "ipaClasses": len(ipa_classes),
            "rhymeClasses": len(rhyme_classes),
            "glossTagClasses": len(tag_classes),
            "lexiconChars": len(lexicon.by_char),
            "sources": [
                "Modern scholarly CASS four-line/five-line interlinear Tangut editions (Unicode Tangut + Gong Hwang-cherng reconstruction + Sofronov rhyme codes + Leipzig/Chinese glosses)",
                "Public Unicode Tangut + Gong Hwang-cherng / Li Fanwen phonological lexicon",
            ],
        },
        "benchmarks": {
            "rowRoleHoldout": {
                "samples": row_test_n,
                "cleanAcc": round(row_acc_clean, 4),
                "degradedAcc": round(row_acc_deg, 4),
            },
            "unseenHoldoutClean200DPI": eval_clean,
            "unseenHoldoutDegradedScan": eval_deg,
        },
        "elapsedSeconds": round(time.time() - t_start, 1),
    }

    meta_path = out_dir / "cass_table_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.eval_out:
        args.eval_out.parent.mkdir(parents=True, exist_ok=True)
        args.eval_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved sanitized weights -> {adapter_path} ({meta['adapterSizeMB']} MB)")
    print(f"Saved benchmark report  -> {meta_path}")
    print(f"Total time: {meta['elapsedSeconds']}s")


if __name__ == "__main__":
    main()
