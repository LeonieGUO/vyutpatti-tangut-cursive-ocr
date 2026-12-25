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


class Vyutpatti4BCursiveRescorer:
    """
    Optional GPU Causal LLM Beam Rescorer backed by `Vyutpatti-Tangut-4B`
    (`XiajieGuo/vyutpatti-tangut-4b-base`, `XiajieGuo/vyutpatti-tangut-4b-sft`, etc.).

    Uses lazy `torch` and `transformers` imports so CPU-only installs never require
    PyTorch. Because `Vyutpatti-Tangut-4B` encodes every Unicode Tangut character as
    one atomic token (+6,176 native vocabulary), exact KV-cached beam search over
    ordered Top-K cursive glyph candidates runs in one batched forward step per glyph.
    """

    def __init__(
        self,
        model_id_or_path: str = "XiajieGuo/vyutpatti-tangut-4b-base",
        *,
        alpha: float = 0.55,
        gamma: float = 0.25,
        beam_size: int = 16,
        k_expand: int = 12,
        device: Optional[str] = None,
    ) -> None:
        try:
            import torch
            import torch.nn.functional as F
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Vyutpatti4BCursiveRescorer requires optional GPU/LLM dependencies.\n"
                "Install with: `pip install 'vyutpatti-tangut-ocr[llm]'` (torch, transformers, accelerate)."
            ) from exc

        self._torch = torch
        self._F = F
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.beam_size = int(beam_size)
        self.k_expand = int(k_expand)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id_or_path,
            torch_dtype=dtype,
            device_map=self.device if self.device.startswith("cuda") else None,
            trust_remote_code=True,
        )
        if not self.device.startswith("cuda"):
            self.model.to(self.device)
        self.model.eval()

        self.bos_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else self.tokenizer.eos_token_id
        self._char_cache: Dict[str, Optional[int]] = {}
        with torch.inference_mode():
            bos_out = self.model(input_ids=torch.tensor([[self.bos_id]], dtype=torch.long, device=self.device))
            self._unigram_lp = F.log_softmax(bos_out.logits[0, -1, :].float(), dim=-1)

    def _char_tid(self, ch: str) -> Optional[int]:
        if ch not in self._char_cache:
            ids = self.tokenizer.encode(ch, add_special_tokens=False)
            self._char_cache[ch] = ids[0] if len(ids) == 1 else None
        return self._char_cache[ch]

    @staticmethod
    def _gather_pkv(cache, indices):
        if hasattr(cache, "batch_select_indices"):
            cache.batch_select_indices(indices)
            return cache
        if hasattr(cache, "key_cache"):
            for li in range(len(cache.key_cache)):
                cache.key_cache[li] = cache.key_cache[li].index_select(0, indices)
                cache.value_cache[li] = cache.value_cache[li].index_select(0, indices)
            return cache
        return tuple((k.index_select(0, indices), v.index_select(0, indices)) for k, v in cache)

    def rescore(
        self,
        seq_cands: List[List[Tuple[str, float]]],
        *,
        return_nbest: bool = False,
    ) -> Dict:
        torch = self._torch
        F = self._F
        n = len(seq_cands)
        if n == 0:
            return {"text": "", "raw_top1_text": "", "changed_positions": [], "nbest": []}
        raw_chars = [c[0][0] if c else "" for c in seq_cands]
        raw_text = "".join(raw_chars)
        if n == 1:
            return {"text": raw_text, "raw_top1_text": raw_text, "changed_positions": [], "nbest": [(raw_text, 0.0)] if return_nbest else []}

        with torch.inference_mode():
            inp0 = torch.tensor([[self.bos_id]], dtype=torch.long, device=self.device)
            out0 = self.model(input_ids=inp0, use_cache=True)
            lp0 = F.log_softmax(out0.logits[0, -1, :].float(), dim=-1)
            pkv = out0.past_key_values

            init_items = []
            for ch, p_v in seq_cands[0][: self.k_expand]:
                tid = self._char_tid(ch)
                if tid is None:
                    continue
                v_lp = math.log(max(float(p_v), 1e-6))
                lm_lp = float(lp0[tid].item()) - self.gamma * float(self._unigram_lp[tid].item())
                init_items.append((v_lp + self.alpha * lm_lp, [ch], [tid]))
            if not init_items:
                return {"text": raw_text, "raw_top1_text": raw_text, "changed_positions": [], "nbest": []}

            init_items.sort(key=lambda x: -x[0])
            beams = init_items[: self.beam_size]
            pkv = self._gather_pkv(pkv, torch.zeros(len(beams), dtype=torch.long, device=self.device))

            for pos in range(1, n):
                last_tids = torch.tensor([[b[2][-1]] for b in beams], dtype=torch.long, device=self.device)
                out = self.model(input_ids=last_tids, past_key_values=pkv, use_cache=True)
                lps = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)
                pkv = out.past_key_values

                valid_cands = []
                for ch, pv in seq_cands[pos][: self.k_expand]:
                    tid = self._char_tid(ch)
                    if tid is not None:
                        valid_cands.append((ch, math.log(max(float(pv), 1e-6)), tid))
                if not valid_cands:
                    fb = seq_cands[pos][0][0] if seq_cands[pos] else ""
                    beams = [(sc, chs + [fb], tids + [self.bos_id]) for sc, chs, tids in beams]
                    continue

                cand_tids = torch.tensor([t for _, _, t in valid_cands], dtype=torch.long, device=self.device)
                cand_vlp = torch.tensor([v for _, v, _ in valid_cands], dtype=torch.float32, device=self.device)
                cand_uni = self._unigram_lp[cand_tids]
                lm_mat = lps[:, cand_tids] - self.gamma * cand_uni.unsqueeze(0)
                base_sc = torch.tensor([b[0] for b in beams], dtype=torch.float32, device=self.device).unsqueeze(1)
                tot_mat = base_sc + cand_vlp.unsqueeze(0) + self.alpha * lm_mat

                flat = tot_mat.reshape(-1)
                k_keep = min(self.beam_size, flat.numel())
                top_vals, top_idxs = torch.topk(flat, k_keep)
                n_c = len(valid_cands)

                new_beams = []
                parent_idxs = []
                for val, fidx in zip(top_vals.tolist(), top_idxs.tolist()):
                    bi = fidx // n_c
                    ci = fidx % n_c
                    ch, _, tid = valid_cands[ci]
                    _, prev_chs, prev_tids = beams[bi]
                    new_beams.append((val, prev_chs + [ch], prev_tids + [tid]))
                    parent_idxs.append(bi)
                beams = new_beams
                if pos < n - 1:
                    pkv = self._gather_pkv(pkv, torch.tensor(parent_idxs, dtype=torch.long, device=self.device))

        best_seq = "".join(beams[0][1])
        changed = [i for i in range(n) if i < len(best_seq) and best_seq[i] != raw_chars[i]]
        return {
            "text": best_seq,
            "raw_top1_text": raw_text,
            "changed_positions": changed,
            "nbest": [("".join(b[1]), round(float(b[0]), 4)) for b in beams[:10]] if return_nbest else [],
        }
