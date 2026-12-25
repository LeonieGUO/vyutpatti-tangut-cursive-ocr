#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v3.0 — Clean-Room Bidirectional Tangut Language Model (`bilm_v3.py`).

Combines:
  1. `vyutpatti_ngram_v3.npz` (2.5 MB): Interpolated Kneser-Ney 5-gram Tangut LM.
  2. `vyutpatti_bilm_v3_int8.onnx` (6.2 MB): 4-layer Joint Bidirectional Tangut Masked
     Transformer (all 6,176 Unicode Tangut chars + [PAD]/[UNK]/[BOS]/[EOS]/[MASK]).

Capabilities:
  - Fast CPU Top-K OCR sequence rescoring (2-pass joint left+right masked cloze).
  - Native historical manuscript lacuna (`□`) restoration (`restore_lacunae`).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
MASK_ID = 4


def _h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


class VyutpattiNgramLM:
    """Compact clean-room interpolated Kneser-Ney character n-gram LM (NumPy only)."""

    def __init__(self, path: Path) -> None:
        z = np.load(path, allow_pickle=False)
        self.order = int(z["order"])
        self.D = float(z["discount"])
        self.ctx_key = z["ctx_key"]
        self.ctx_tot = z["ctx_tot"]
        self.ctx_types = z["ctx_types"]
        self.ent_key = z["ent_key"]
        self.ent_cnt = z["ent_cnt"]
        self.p_uni = dict(zip(str(z["uni_chars"]), z["uni_p"].tolist()))
        self.p_unk = float(z["p_unk"])
        self._cache: Dict[Tuple[str, str], float] = {}

    @staticmethod
    def _find(keys: np.ndarray, k: int) -> int:
        i = int(np.searchsorted(keys, k))
        return i if i < len(keys) and keys[i] == k else -1

    def prob(self, ctx: str, ch: str) -> float:
        ctx = ctx[-(self.order - 1) :] if self.order > 1 else ""
        key = (ctx, ch)
        v = self._cache.get(key)
        if v is not None:
            return v
        p = self.p_uni.get(ch, self.p_unk)
        for k in range(1, len(ctx) + 1):
            h = ctx[-k:]
            i = self._find(self.ctx_key, _h64(h))
            if i < 0:
                break
            tot, types = int(self.ctx_tot[i]), int(self.ctx_types[i])
            j = self._find(self.ent_key, _h64(h + "\x00" + ch))
            n = int(self.ent_cnt[j]) if j >= 0 else 0
            p = max(n - self.D, 0.0) / tot + (self.D * types / tot) * p
        if len(self._cache) > 200_000:
            self._cache.clear()
        self._cache[key] = p
        return p

    def logp(self, ctx: str, ch: str) -> float:
        return math.log(max(self.prob(ctx, ch), 1e-12))


class VyutpattiBiLMV3:
    """Joint Bidirectional Tangut Masked Transformer ONNX engine (CPU, ~6.2 MB INT8)."""

    def __init__(self, model_dir: Path, threads: int = 4) -> None:
        meta_path = model_dir / "vyutpatti_bilm_v3.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing BiLM-v3 metadata: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.vocab: List[str] = self.meta["vocab"]
        self.c2i: Dict[str, int] = {c: i for i, c in enumerate(self.vocab)}
        self.max_len: int = int(self.meta.get("max_len", 128))

        onnx_name = self.meta.get("onnx_file", "vyutpatti_bilm_v3_int8.onnx")
        onnx_path = model_dir / onnx_name
        if not onnx_path.exists():
            onnx_path = model_dir / "vyutpatti_bilm_v3.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"Missing BiLM-v3 ONNX weights under {model_dir}")

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

        ngram_path = model_dir / "vyutpatti_ngram_v3.npz"
        self.ngram: Optional[VyutpattiNgramLM] = VyutpattiNgramLM(ngram_path) if ngram_path.exists() else None

    def masked_slot_logps(self, chars_seq: List[str], positions: List[int]) -> Dict[int, np.ndarray]:
        """Score every requested position simultaneously via joint left+right masked attention."""
        if not positions:
            return {}
        limit = self.max_len - 2
        ids = [BOS_ID] + [self.c2i.get(c, UNK_ID) for c in chars_seq[:limit]] + [EOS_ID]
        batch = []
        valid_pos = []
        for pos in positions:
            if 0 <= pos < min(len(chars_seq), limit):
                row = list(ids)
                row[pos + 1] = MASK_ID
                batch.append(row)
                valid_pos.append(pos)
        if not batch:
            return {}
        logits = self.sess.run(None, {"input_ids": np.array(batch, dtype=np.int64)})[0]
        out: Dict[int, np.ndarray] = {}
        for bi, pos in enumerate(valid_pos):
            lg = logits[bi, pos + 1, :].astype(np.float32)
            lg = lg - lg.max()
            out[pos] = lg - np.log(np.exp(lg).sum() + 1e-12)
        return out

    def restore_lacunae(self, text: str, top_k: int = 5) -> List[Dict]:
        """Predict top-K candidates for every lacuna `□` in a Tangut line."""
        chars = list(text)
        lacuna_pos = [i for i, c in enumerate(chars) if c == "□"]
        if not lacuna_pos:
            return []
        slot_lps = self.masked_slot_logps(chars, lacuna_pos)
        results = []
        for pos in lacuna_pos:
            lp = slot_lps.get(pos)
            if lp is None:
                continue
            # Exclude special tokens 0..4
            lp_clean = lp.copy()
            lp_clean[:5] = -1e9
            top_ids = np.argsort(-lp_clean)[:top_k]
            probs = np.exp(lp_clean[top_ids])
            cands = [(self.vocab[int(j)], round(float(p), 4)) for j, p in zip(top_ids, probs)]
            results.append({"position": pos, "candidates": cands})
        return results

    def rescore(
        self,
        seq_cands: List[List[Tuple[str, float]]],
        *,
        alpha_ng: float = 0.30,
        alpha_bi: float = 0.45,
        gamma: float = 0.25,
        beam_size: int = 16,
        passes: int = 2,
    ) -> Dict:
        """
        Rescore an ordered sequence of per-character Top-K visual Tangut candidates
        using clean-room 5-gram beam search + 2-pass joint bidirectional masked cloze.
        """
        n = len(seq_cands)
        if n == 0:
            return {"text": "", "raw_top1_text": "", "changed_positions": []}
        raw_chars = [c[0][0] if c else "" for c in seq_cands]
        raw_text = "".join(raw_chars)
        if n == 1:
            return {"text": raw_text, "raw_top1_text": raw_text, "changed_positions": []}

        # Stage A: N-gram beam search
        if self.ngram is not None:
            beams = [("", 0.0)]
            for i in range(n):
                nxt = []
                for pre, sc in beams:
                    for ch, pv in seq_cands[i][:12]:
                        vlp = math.log(max(float(pv), 1e-6))
                        ng = self.ngram.logp(pre, ch) - gamma * self.ngram.logp("", ch)
                        nxt.append((pre + ch, sc + vlp + alpha_ng * ng))
                nxt.sort(key=lambda x: -x[1])
                beams = nxt[:beam_size]
            cur = list(beams[0][0])
        else:
            cur = list(raw_chars)

        # Stage B: Iterative joint bidirectional masked cloze refinement
        for _ in range(passes):
            uncertain = [i for i in range(n) if seq_cands[i] and float(seq_cands[i][0][1]) < 0.94 and len(seq_cands[i]) >= 2]
            if not uncertain:
                break
            slot_lps = self.masked_slot_logps(cur, uncertain)
            changed = False
            new_cur = list(cur)
            for pos in uncertain:
                lp_vec = slot_lps.get(pos)
                if lp_vec is None:
                    continue
                best_ch = cur[pos]
                best_sc = -1e18
                for ch, pv in seq_cands[pos][:16]:
                    vlp = math.log(max(float(pv), 1e-6))
                    tid = self.c2i.get(ch, UNK_ID)
                    uni = self.ngram.logp("", ch) if self.ngram is not None else 0.0
                    bi_lp = float(lp_vec[tid]) - gamma * uni
                    ng_lp = (self.ngram.logp("".join(cur[:pos]), ch) - gamma * uni) if self.ngram is not None else 0.0
                    sc = vlp + alpha_bi * bi_lp + 0.15 * ng_lp
                    if sc > best_sc:
                        best_sc = sc
                        best_ch = ch
                if best_ch != cur[pos]:
                    new_cur[pos] = best_ch
                    changed = True
            cur = new_cur
            if not changed:
                break

        best_text = "".join(cur)
        changed_pos = [i for i in range(n) if i < len(best_text) and best_text[i] != raw_chars[i]]
        return {"text": best_text, "raw_top1_text": raw_text, "changed_positions": changed_pos}
