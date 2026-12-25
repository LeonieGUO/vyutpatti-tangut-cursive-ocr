#!/usr/bin/env python3
"""
Script-Constrained Neural Sequence OCR (`sequence_ocr.py`) for CASS Interlinear Tables.

Reuses FlagRain's horizontal neural CRNN (`rec.onnx`) with strict script-specific
CTC prefix beam search masks so IPA reconstructions, Sofronov rhyme codes, and
Sanskrit IAST transliterations can be recognized across ANY font, book layout,
or out-of-vocabulary syllable—completely eliminating Chinese/Tangut character
hallucinations inside Latin/IPA/IAST cells.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple

import cv2
import numpy as np


# Phonological / transliteration alphabets supported by `mixocr-v4.9` charset
IPA_ALPHABET: Tuple[str, ...] = tuple(
    list("abcdefghijklmnopqrstuvwxyzɨəŋɣśźịạọụẹãĩũẽõ·ˑꞏʔ'¹²12-/?()[]")
    + ["a̱", "e̱", "i̱", "o̱", "u̱", "ə̱", "ɨ̱", "\u0331", "\u0323", "\u0303"]
)

RHYME_ALPHABET: Tuple[str, ...] = tuple(list("0123456789.?？"))

IAST_ALPHABET: Tuple[str, ...] = tuple(
    list("abcdefghijklmnopqrstuvwxyzāīūṛṝḷṅñṭḍṇśṣṃḥ'-() ")
)

GLOSS_TAG_ALPHABET: Tuple[str, ...] = tuple(
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789△/-()")
)


def _lse(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def clean_ipa_seq(text: str) -> str:
    """Normalize visual dot variants emitted by neural CTC (`ˑ`/`ꞏ` -> `·`)."""
    if not text:
        return ""
    s = text.strip()
    s = s.replace("\u02d1", "·").replace("\ua78f", "·")
    return s


def clean_rhyme_seq(text: str) -> str:
    s = text.strip().replace("？", "?")
    if s == "?":
        return "?"
    m = re.search(r"([12])\.(\d{1,2})", s)
    if m:
        tone, num = m.group(1), m.group(2)
        if len(num) == 1:
            num = num + "0"
        return f"{tone}.{num}"
    return s


def clean_iast_seq(text: str) -> str:
    s = re.sub(r"\s+", " ", text.strip())
    return s


def constrained_ctc_beam(
    idx: np.ndarray,
    prob: np.ndarray,
    charset: List[str],
    allowed_ids: Set[int],
    *,
    beam_size: int = 10,
    top_k: int = 8,
    min_frame_prob: float = 1e-4,
) -> List[Tuple[str, float]]:
    """
    CTC prefix beam search strictly constrained to `allowed_ids` (must include 0 = blank).

    Re-normalizes per-frame probability mass over allowed tokens in the top-K frame
    predictions so out-of-script tokens (e.g., Chinese/Tangut chars in an IAST/IPA cell)
    can never be emitted.

    Returns Top-K `(text, posterior_prob)` sorted descending by probability.
    """
    if idx.ndim == 3:
        idx, prob = idx[0], prob[0]
    T = len(idx)
    if T == 0:
        return []

    # beams: prefix tuple of token ids -> (log_p_blank, log_p_non_blank)
    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(T):
        # Collect allowed token probabilities at frame t and renormalize
        raw_pairs: List[Tuple[int, float]] = []
        for k, p in zip(idx[t].tolist(), prob[t].tolist()):
            if k in allowed_ids and p >= min_frame_prob:
                raw_pairs.append((int(k), float(p)))

        if not raw_pairs:
            # No allowed token in frame top-K -> treat frame as blank
            raw_pairs = [(0, 1.0)]

        mass = sum(p for _, p in raw_pairs)
        norm_lp: Dict[int, float] = {}
        for k, p in raw_pairs:
            norm_lp[k] = math.log(max(p / max(mass, 1e-12), 1e-12))

        lp_blank = norm_lp.get(0, math.log(1e-6))
        cands = [(k, lp) for k, lp in norm_lp.items() if k != 0]

        next_beams: Dict[Tuple[int, ...], List[float]] = defaultdict(lambda: [-math.inf, -math.inf])
        for pre, (pb, pnb) in beams.items():
            ptot = _lse(pb, pnb)
            # Extend with blank
            nb_same = next_beams[pre]
            nb_same[0] = _lse(nb_same[0], ptot + lp_blank)
            # Continue same trailing non-blank token
            if pre and pre[-1] in norm_lp:
                nb_same[1] = _lse(nb_same[1], pnb + norm_lp[pre[-1]])

            for k, lp_k in cands:
                new_pre = pre + (k,)
                nb_new = next_beams[new_pre]
                if pre and k == pre[-1]:
                    # Repeated identical char requires separating blank
                    nb_new[1] = _lse(nb_new[1], pb + lp_k)
                else:
                    nb_new[1] = _lse(nb_new[1], ptot + lp_k)

        ranked = sorted(
            next_beams.items(),
            key=lambda kv: _lse(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_size]
        beams = {k: (v[0], v[1]) for k, v in ranked}

    # Merge identical strings (if any) and convert log-scores to normalized posteriors
    str_scores: Dict[str, float] = {}
    for seq, (pb, pnb) in beams.items():
        s = "".join(charset[k] for k in seq).strip()
        sc = _lse(pb, pnb)
        if s in str_scores:
            str_scores[s] = _lse(str_scores[s], sc)
        else:
            str_scores[s] = sc

    items = [(s, sc) for s, sc in str_scores.items() if s]
    if not items:
        return []
    items.sort(key=lambda x: -x[1])
    items = items[:top_k]
    max_sc = items[0][1]
    exps = [math.exp(sc - max_sc) for _, sc in items]
    z = sum(exps) + 1e-12
    return [(s, e / z) for (s, _), e in zip(items, exps)]


def fuse_candidate_lists(
    local_cands: Optional[List[Tuple[str, float]]],
    seq_cands: Optional[List[Tuple[str, float]]],
    *,
    local_weight: float = 0.55,
    seq_weight: float = 0.45,
    top_k: int = 8,
    norm_fn=None,
) -> List[Tuple[str, float]]:
    """
    Fuse a local visual classifier's Top-K candidates with neural sequence OCR Top-K.

    Automatically shifts weight toward the neural sequence OCR when the local visual
    classifier is uncertain (e.g., unseen book font or out-of-vocabulary syllable).
    """
    if not local_cands and not seq_cands:
        return []
    if not seq_cands:
        return list(local_cands[:top_k]) if local_cands else []
    if not local_cands:
        return list(seq_cands[:top_k])

    local_top = float(local_cands[0][1])
    seq_top = float(seq_cands[0][1])

    # Adaptive confidence gating: if local visual classifier has low confidence (< 0.45)
    # while neural sequence OCR is crisp, trust neural sequence OCR more heavily.
    w_loc = local_weight
    w_seq = seq_weight
    if local_top < 0.45 and seq_top >= 0.55:
        w_loc, w_seq = 0.25, 0.75
    elif local_top >= 0.80 and seq_top < 0.45:
        w_loc, w_seq = 0.78, 0.22

    # Aggregate by exact display string; also give small cross-agreement bonus when normalized forms match
    scores: Dict[str, float] = defaultdict(float)
    seq_norms: Dict[str, float] = {}
    if norm_fn is not None:
        for s, p in seq_cands:
            ns = norm_fn(s)
            if ns:
                seq_norms[ns] = max(seq_norms.get(ns, 0.0), float(p))

    for s, p in local_cands:
        bonus = 0.0
        if norm_fn is not None:
            ns = norm_fn(s)
            if ns and ns in seq_norms:
                bonus = 0.15 * seq_norms[ns]
        scores[s] += w_loc * float(p) + bonus

    for s, p in seq_cands:
        scores[s] += w_seq * float(p)

    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    tot = sum(v for _, v in ranked) + 1e-12
    return [(s, v / tot) for s, v in ranked]


class ScriptConstrainedSeqOCR:
    """
    Zero-extra-weight script-constrained neural sequence recognizer backed by
    FlagRain's `rec.onnx` (and optional `horizontal.onnx`).
    """

    def __init__(self, han_eng) -> None:
        self.eng = han_eng
        self.charset: List[str] = list(han_eng.charset)
        self.c2i: Dict[str, int] = {c: i for i, c in enumerate(self.charset)}
        self.ipa_ids = self._build_allowed(IPA_ALPHABET)
        self.rhyme_ids = self._build_allowed(RHYME_ALPHABET)
        self.iast_ids = self._build_allowed(IAST_ALPHABET)
        self.tag_ids = self._build_allowed(GLOSS_TAG_ALPHABET)

    def _build_allowed(self, chars: Iterable[str]) -> Set[int]:
        ids: Set[int] = {0}
        for c in chars:
            if c in self.c2i:
                ids.add(self.c2i[c])
        return ids

    def _prepare_tight_ink(self, ink: np.ndarray) -> Optional[np.ndarray]:
        """Crop tightly around ink with balanced padding and run FlagRain `to_input`."""
        ys, xs = np.nonzero(ink > 0.22)
        if len(ys) < 4:
            return None
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = ink[y0:y1, x0:x1]
        ch, cw = crop.shape
        pad_y = max(4, int(round(ch * 0.28)))
        pad_x = max(6, int(round(ch * 0.35)))
        padded = np.pad(crop, ((pad_y, pad_y), (pad_x, pad_x)), constant_values=0.0).astype(np.float32)

        from app.preprocess import to_input  # type: ignore

        x = to_input(padded)
        if isinstance(x, tuple):
            x = x[0]
        return x.astype(np.float32)

    def _run_rec(self, ink: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        x = self._prepare_tight_ink(ink)
        if x is None:
            return None
        idx, prob = self.eng.rec.run(None, {"image": x[None, None]})
        return idx, prob

    def recognize_ipa_topk(self, ink: np.ndarray, top_k: int = 8) -> List[Tuple[str, float]]:
        out = self._run_rec(ink)
        if out is None:
            return []
        idx, prob = out
        raw = constrained_ctc_beam(idx, prob, self.charset, self.ipa_ids, beam_size=12, top_k=top_k)
        merged: Dict[str, float] = defaultdict(float)
        for s, p in raw:
            cs = clean_ipa_seq(s)
            if cs:
                merged[cs] += p
        ranked = sorted(merged.items(), key=lambda x: -x[1])[:top_k]
        tot = sum(v for _, v in ranked) + 1e-12
        return [(s, v / tot) for s, v in ranked]

    def recognize_rhyme_topk(self, ink: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        out = self._run_rec(ink)
        if out is None:
            return []
        idx, prob = out
        raw = constrained_ctc_beam(idx, prob, self.charset, self.rhyme_ids, beam_size=12, top_k=top_k * 2)
        merged: Dict[str, float] = defaultdict(float)
        for s, p in raw:
            cs = clean_rhyme_seq(s)
            if cs == "?" or re.fullmatch(r"[12]\.\d{2}", cs):
                merged[cs] += p
        if not merged:
            # Fallback to raw non-empty candidates if malformed
            for s, p in raw[:top_k]:
                merged[clean_rhyme_seq(s)] += p
        ranked = sorted(merged.items(), key=lambda x: -x[1])[:top_k]
        tot = sum(v for _, v in ranked) + 1e-12
        return [(s, v / tot) for s, v in ranked]

    def recognize_iast_topk(self, ink: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        out = self._run_rec(ink)
        if out is None:
            return []
        idx, prob = out
        raw = constrained_ctc_beam(idx, prob, self.charset, self.iast_ids, beam_size=12, top_k=top_k)
        merged: Dict[str, float] = defaultdict(float)
        for s, p in raw:
            cs = clean_iast_seq(s)
            if cs:
                merged[cs] += p
        ranked = sorted(merged.items(), key=lambda x: -x[1])[:top_k]
        tot = sum(v for _, v in ranked) + 1e-12
        return [(s, v / tot) for s, v in ranked]
