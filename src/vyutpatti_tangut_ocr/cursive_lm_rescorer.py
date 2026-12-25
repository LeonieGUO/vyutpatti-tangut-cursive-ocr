#!/usr/bin/env python3
"""
Top-K Bidirectional Language Model Rescorer (`cursive_lm_rescorer.py`) for
Cursive & Handwritten Tangut Manuscripts.

Bridges the gap between isolated cursive glyph Top-1 accuracy (e.g. 56.7% on
unseen Khara-Khoto `Tang. 5116`) and Top-24 recall (85.7%) by rescoring ordered
sequences of per-character Top-K visual candidates with FlagRain's public
interpolated Kneser-Ney character 5-gram LM (`lm.npz`) and bidirectional neural
Tangut LM (`nnlm.onnx`), followed by a bidirectional contextual polish pass.

Runs purely on CPU via NumPy + ONNX Runtime (zero PyTorch dependency).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple


class CursiveLMRescorer:
    """
    Two-stage contextual sequence decoder over per-position visual Top-K Tangut candidates:
      Stage 1: Left-to-right beam search with CompactLM (5-gram Kneser-Ney).
      Stage 2: Bidirectional NeuralLM (`nnlm.onnx`) N-best rescoring + uncertain-slot
               bidirectional contextual polish (uses both left and right context).
    """

    def __init__(
        self,
        lm=None,
        neural=None,
        *,
        alpha: float = 0.42,
        mu: float = 0.65,
        gamma: float = 0.35,
        beam_size: int = 24,
        k_expand: int = 12,
        polish_conf_cutoff: float = 0.90,
        polish_top_k: int = 10,
    ) -> None:
        self.lm = lm
        self.neural = neural
        self.alpha = float(alpha)
        self.mu = float(mu)
        self.gamma = float(gamma)
        self.beam_size = int(beam_size)
        self.k_expand = int(k_expand)
        self.polish_conf_cutoff = float(polish_conf_cutoff)
        self.polish_top_k = int(polish_top_k)

    def _ngram_step(self, prefix: str, ch: str) -> float:
        if self.lm is None:
            return 0.0
        lp = self.lm.logp(prefix, ch)
        if self.gamma:
            lp -= self.gamma * self.lm.logp("", ch)
        return float(lp)

    def _score_sequences_bidir(
        self,
        seqs: List[str],
        vis_maps: List[Dict[str, float]],
    ) -> List[Tuple[str, float]]:
        """Score full candidate sequences using visual log-probs + n-gram + bidirectional NNLM."""
        if not seqs:
            return []

        nn_probs = self.neural.char_logps(seqs) if self.neural is not None else None
        scored: List[Tuple[str, float]] = []

        for s in seqs:
            vis_sum = 0.0
            ng_sum = 0.0
            nn_sum = 0.0
            uni_sum = 0.0
            fwd, bwd = nn_probs.get(s, ([None] * len(s), [None] * len(s))) if nn_probs else ([None] * len(s), [None] * len(s))

            for i, ch in enumerate(s):
                p_v = vis_maps[i].get(ch, 1e-6)
                vis_sum += math.log(max(float(p_v), 1e-6))

                if self.lm is not None:
                    ng_i = float(self.lm.logp(s[:i], ch))
                    uni_i = float(self.lm.logp("", ch))
                else:
                    ng_i = 0.0
                    uni_i = 0.0

                ng_sum += ng_i
                uni_sum += uni_i

                f_i, b_i = fwd[i], bwd[i]
                if f_i is not None and b_i is not None:
                    nn_sum += 0.5 * (float(f_i) + float(b_i))
                elif f_i is not None:
                    nn_sum += float(f_i)
                elif b_i is not None:
                    nn_sum += float(b_i)
                else:
                    nn_sum += ng_i

            if self.neural is not None and self.lm is not None:
                lm_term = (1.0 - self.mu) * ng_sum + self.mu * nn_sum - self.gamma * uni_sum
            elif self.neural is not None:
                lm_term = nn_sum
            elif self.lm is not None:
                lm_term = ng_sum - self.gamma * uni_sum
            else:
                lm_term = 0.0

            scored.append((s, vis_sum + self.alpha * lm_term))

        scored.sort(key=lambda x: -x[1])
        return scored

    def rescore(
        self,
        seq_cands: List[List[Tuple[str, float]]],
        *,
        return_nbest: bool = False,
    ) -> Dict:
        """
        Rescore an ordered list of per-position Top-K visual candidates
        `[[(char, prob), ...], ...]`.

        Returns dict:
          - `text`: rescored string
          - `raw_top1_text`: original visual Top-1 string
          - `changed_positions`: list of changed indices
          - `nbest`: optional list of (seq, score)
        """
        n = len(seq_cands)
        if n == 0:
            return {"text": "", "raw_top1_text": "", "changed_positions": [], "nbest": []}

        raw_chars = [c[0][0] if c else "" for c in seq_cands]
        raw_text = "".join(raw_chars)
        if n == 1 or (self.lm is None and self.neural is None):
            return {
                "text": raw_text,
                "raw_top1_text": raw_text,
                "changed_positions": [],
                "nbest": [(raw_text, 0.0)] if return_nbest else [],
            }

        vis_maps: List[Dict[str, float]] = []
        top_lists: List[List[Tuple[str, float]]] = []
        for cands in seq_cands:
            if not cands:
                vis_maps.append({"": 1.0})
                top_lists.append([("", 1.0)])
                continue
            vm = {ch: float(p) for ch, p in cands}
            vis_maps.append(vm)
            top_lists.append(cands[: self.k_expand])

        # Stage 1: Left-to-right beam search with CompactLM
        beams: List[Tuple[str, float]] = [("", 0.0)]
        for i in range(n):
            next_beams: List[Tuple[str, float]] = []
            cands_i = top_lists[i]
            for pre, sc in beams:
                for ch, p_v in cands_i:
                    v_lp = math.log(max(float(p_v), 1e-6))
                    lm_lp = self._ngram_step(pre, ch) if ch else 0.0
                    next_beams.append((pre + ch, sc + v_lp + self.alpha * lm_lp))
            next_beams.sort(key=lambda x: -x[1])
            beams = next_beams[: self.beam_size]

        # Always include the raw visual Top-1 sequence in the candidate pool
        cand_seqs = list(dict.fromkeys([s for s, _ in beams] + [raw_text]))

        # Stage 2: Full bidirectional NNLM + n-gram rescoring
        scored = self._score_sequences_bidir(cand_seqs, vis_maps)
        best_seq, best_sc = scored[0]

        # Stage 3: Bidirectional contextual polish on uncertain positions
        # Captures right-to-left constraints that left-to-right Stage 1 beam might have pruned
        if self.neural is not None and n >= 2:
            cur_chars = list(best_seq)
            uncertain = [
                i for i in range(n)
                if top_lists[i] and float(top_lists[i][0][1]) < self.polish_conf_cutoff and len(top_lists[i]) >= 2
            ]
            # Evaluate single-slot mutations in one batched neural LM call
            mut_seqs: List[str] = [best_seq]
            mut_meta: List[Tuple[int, str]] = [(-1, "")]
            seen_mut = {best_seq}
            for i in uncertain:
                for ch, _ in top_lists[i][: self.polish_top_k]:
                    if ch == cur_chars[i]:
                        continue
                    trial = "".join(cur_chars[:i] + [ch] + cur_chars[i + 1 :])
                    if trial not in seen_mut:
                        seen_mut.add(trial)
                        mut_seqs.append(trial)
                        mut_meta.append((i, ch))
            if len(mut_seqs) > 1:
                mut_scored = dict(self._score_sequences_bidir(mut_seqs, vis_maps))
                # Greedily apply independent position improvements that beat best_seq, then verify combined
                improved_chars = list(cur_chars)
                any_imp = False
                for i in uncertain:
                    best_ch_i = cur_chars[i]
                    best_sc_i = mut_scored[best_seq]
                    for ch, _ in top_lists[i][: self.polish_top_k]:
                        if ch == cur_chars[i]:
                            continue
                        trial = "".join(cur_chars[:i] + [ch] + cur_chars[i + 1 :])
                        sc_t = mut_scored.get(trial, -1e18)
                        if sc_t > best_sc_i + 1e-4:
                            best_sc_i = sc_t
                            best_ch_i = ch
                    if best_ch_i != cur_chars[i]:
                        improved_chars[i] = best_ch_i
                        any_imp = True
                if any_imp:
                    cand_comb = "".join(improved_chars)
                    final_check = self._score_sequences_bidir([best_seq, cand_comb], vis_maps)
                    if final_check[0][0] == cand_comb:
                        best_seq, best_sc = final_check[0]
                        scored = [(best_seq, best_sc)] + [x for x in scored if x[0] != best_seq]

        changed = [i for i in range(n) if i < len(best_seq) and best_seq[i] != raw_chars[i]]
        return {
            "text": best_seq,
            "raw_top1_text": raw_text,
            "changed_positions": changed,
            "nbest": scored[:10] if return_nbest else [],
        }
