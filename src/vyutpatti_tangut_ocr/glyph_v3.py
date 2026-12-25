#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v3.0 — Clean-Room Radical-Aware Single-Glyph Engine (`glyph_v3.py`).

Wraps `vyutpatti_glyph_v3_int8.onnx` (all 6,176 Unicode 16.0 Tangut characters +
512-dim ArcFace visual embedding + Tangut IDS component logits) with optional
native few-shot cursive prototype retrieval (no ONNX patching required).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort


def extract_clean_glyph_ink(gray: np.ndarray) -> np.ndarray:
    """
    Adaptive local-illumination ink extractor for both clean modern prints AND
    yellowed/aged Khara-Khoto woodblock & brush manuscripts (strips thin side
    column border fragments cleanly).
    """
    g = gray.astype(np.float32)
    h, w = g.shape
    p90 = float(np.percentile(g, 90))

    # Crisp modern white-paper print -> fast global normalization
    if p90 >= 215.0 and float(np.percentile(g, 50)) >= 200.0:
        ink = np.clip((p90 - g) / max(p90, 1.0), 0.0, 1.0)
        ink[ink < 0.14] = 0.0
        return ink.astype(np.float32)

    # Aged / darkened / unevenly lit manuscript paper -> smooth local background subtraction + Otsu floor
    sig = max(8.0, min(h, w) * 0.22)
    bg = cv2.GaussianBlur(g, (0, 0), sig)
    diff = np.clip(bg - g, 0.0, 255.0)
    d_max = float(diff.max())
    if d_max < 8.0:
        return np.zeros((h, w), dtype=np.float32)

    d_u8 = np.clip(diff * (255.0 / d_max), 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(d_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr_f = max(float(thr) / 255.0 * d_max * 0.65, 14.0)
    fg = diff[diff > thr_f]
    hi = float(np.percentile(fg, 95)) if len(fg) >= 8 else max(d_max, thr_f + 20.0)
    ink = np.clip((diff - thr_f * 0.45) / max(hi - thr_f * 0.45, 18.0), 0.0, 1.0)
    ink[diff < thr_f * 0.60] = 0.0

    # Strip thin vertical column borders hugging the extreme left/right edges
    bw = (ink > 0.22).astype(np.uint8)
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    for cid in range(1, n_cc):
        x, y, cw, ch, _ = st[cid]
        if (x <= 1 or x + cw >= w - 1) and ch > h * 0.55 and cw < w * 0.14:
            ink[lbl == cid] = 0.0
    return ink.astype(np.float32)


def normalize_ink_96(gray_or_ink: np.ndarray, long_side: int = 66) -> Optional[np.ndarray]:
    """Convert raw grayscale uint8 image or float32 ink [0, 1] into centered 96x96 float32 ink."""
    if gray_or_ink.dtype == np.uint8:
        ink = extract_clean_glyph_ink(gray_or_ink)
    else:
        ink = np.clip(gray_or_ink.astype(np.float32), 0.0, 1.0)

    ys, xs = np.nonzero(ink > 0.14)
    if len(ys) < 6:
        return None
    src = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    sh, sw = src.shape
    scale = long_side / float(max(sh, sw))
    nh, nw = max(4, int(round(sh * scale))), max(4, int(round(sw * scale)))
    resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    out = np.zeros((96, 96), dtype=np.float32)
    oy, ox = (96 - nh) // 2, (96 - nw) // 2
    out[oy : oy + nh, ox : ox + nw] = np.clip(resized, 0.0, 1.0)
    return out


class VyutpattiGlyphV3:
    """Clean-room Radical-Aware Dual-Head ConvNeXt + ArcFace Tangut glyph recognizer."""

    def __init__(self, model_dir: Path, threads: int = 4) -> None:
        meta_path = model_dir / "vyutpatti_glyph_v3.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing Glyph-v3 metadata: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.chars: List[str] = self.meta["chars"]
        self.char_to_id: Dict[str, int] = {c: i for i, c in enumerate(self.chars)}
        self.rad_vocab: List[str] = self.meta.get("radVocab", [])
        self.temperature: float = float(self.meta.get("temperature", 1.0))

        onnx_name = self.meta.get("onnxFile", "vyutpatti_glyph_v3_int8.onnx")
        onnx_path = model_dir / onnx_name
        if not onnx_path.exists():
            onnx_path = model_dir / "vyutpatti_glyph_v3.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"Missing Glyph-v3 ONNX weights under {model_dir}")

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

        # Optional native few-shot cursive prototype bank (directly on 512d ArcFace embedding!)
        self.proto_embs: Optional[np.ndarray] = None
        self.proto_cids: Optional[np.ndarray] = None
        proto_path = model_dir / "cursive_prototypes_v3.npz"
        if proto_path.exists():
            pz = np.load(proto_path, allow_pickle=False)
            self.proto_embs = pz["proto_embs"].astype(np.float32)
            self.proto_cids = pz["proto_cids"].astype(np.int32)

    def infer_batch(
        self,
        imgs_96: List[np.ndarray],
        *,
        three_view: bool = True,
        cursive_boost: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (probs [N, 6176], emb [N, 512], rad_probs [N, R])."""
        n = len(imgs_96)
        if n == 0:
            return (
                np.zeros((0, len(self.chars)), np.float32),
                np.zeros((0, 512), np.float32),
                np.zeros((0, len(self.rad_vocab)), np.float32),
            )

        batch = []
        k = np.ones((2, 2), np.uint8)
        for x in imgs_96:
            batch.append(x)
            if three_view:
                batch.append((x + cv2.dilate(x, k, iterations=1)) * 0.5)
                batch.append((x + cv2.erode(x, k, iterations=1)) * 0.5)

        n_views = 3 if three_view else 1
        sc_l, emb_l, rad_l = [], [], []
        for i in range(0, len(batch), 48):
            chunk = np.stack(batch[i : i + 48])[:, None].astype(np.float32)
            sc, emb, rad = self.sess.run(None, {"image": chunk})
            sc_l.append(sc); emb_l.append(emb); rad_l.append(rad)

        sc = np.concatenate(sc_l).reshape(n, n_views, -1).mean(axis=1)
        emb = np.concatenate(emb_l).reshape(n, n_views, -1).mean(axis=1)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        rad = np.concatenate(rad_l).reshape(n, n_views, -1).mean(axis=1)
        rad_probs = 1.0 / (1.0 + np.exp(-np.clip(rad, -20.0, 20.0)))

        # Optional ArcFace few-shot cursive prototype fusion
        if cursive_boost > 0.0 and self.proto_embs is not None and self.proto_cids is not None:
            sims = emb @ self.proto_embs.T  # (N, M)
            for i in range(n):
                top_m = np.argsort(-sims[i])[:12]
                for m_idx in top_m:
                    sim_v = float(sims[i, m_idx])
                    if sim_v > 0.45:
                        sc[i, int(self.proto_cids[m_idx])] += cursive_boost * (sim_v - 0.45)

        z = sc / max(self.temperature, 1e-4)
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True) + 1e-12
        return p.astype(np.float32), emb.astype(np.float32), rad_probs.astype(np.float32)

    def recognize(
        self,
        gray_or_ink: np.ndarray,
        *,
        top_k: int = 24,
        three_view: bool = True,
        cursive_boost: float = 0.0,
    ) -> Dict:
        sq = normalize_ink_96(gray_or_ink)
        if sq is None:
            return {"char": "", "candidates": [], "radicals": []}
        probs, emb, rad_p = self.infer_batch([sq], three_view=three_view, cursive_boost=cursive_boost)
        p0 = probs[0]
        top_ids = np.argsort(-p0)[:top_k]
        cands = [(self.chars[int(j)], round(float(p0[int(j)]), 6)) for j in top_ids]
        top_rads = []
        if len(self.rad_vocab):
            r_ids = np.argsort(-rad_p[0])[:6]
            top_rads = [(self.rad_vocab[int(j)], round(float(rad_p[0, int(j)]), 3)) for j in r_ids if rad_p[0, int(j)] >= 0.35]
        return {
            "char": cands[0][0] if cands else "",
            "candidates": cands,
            "radicals": top_rads,
            "embedding": emb[0],
        }

    def recognize_topk(
        self,
        gray_or_ink: np.ndarray,
        *,
        top_k: int = 24,
        three_view: bool = False,
        cursive_boost: float = 0.0,
    ) -> List[Tuple[str, float]]:
        """Fast Top-K Tangut character candidates from a single grayscale or ink crop."""
        res = self.recognize(gray_or_ink, top_k=top_k, three_view=three_view, cursive_boost=cursive_boost)
        return res["candidates"]
