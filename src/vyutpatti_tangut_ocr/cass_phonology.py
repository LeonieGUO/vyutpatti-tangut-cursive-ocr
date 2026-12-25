#!/usr/bin/env python3
"""
Tangut Phonological & Lexical Index + Cross-Row Joint MAP Decoder for
CASS Four-Line / Three-Line Interlinear Academic Tables.

Unifies classic Gong Hwang-cherng (`i̱`, `u̱`, `¹²`) and modern CASS Gong
(`ii`, `uu`, `j`, Sofronov rhyme numbers `1.xx`/`2.xx`) notations, computes
OCR-confusion-aware phonological edit distance, and performs bidirectional
cross-row decoding:
  - Row 2 (IPA) + Row 3 (Rhyme) + Row 4 (Gloss) -> Row 1 Tangut re-ranking
  - Locked Row 1 Tangut -> Row 2 (IPA) & Row 3 (Rhyme) auto-repair
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Common OCR character-confusion pairs in Gong Hwang-cherng IPA (low substitution cost)
_IPA_LOW_COST_PAIRS = {
    frozenset(("ɨ", "i")),
    frozenset(("ɨ", "t")),
    frozenset(("ɨ", "l")),
    frozenset(("ɨ", "j")),
    frozenset(("ś", "s")),
    frozenset(("ź", "z")),
    frozenset(("ŋ", "n")),
    frozenset(("ŋ", "g")),
    frozenset(("ə", "e")),
    frozenset(("ə", "a")),
    frozenset(("ɣ", "y")),
    frozenset(("ɣ", "v")),
    frozenset(("·", "'")),
    frozenset(("·", ".")),
    frozenset(("j", "i")),
    frozenset(("u", "w")),
}


def strip_tone_and_punct(s: str) -> Tuple[str, str]:
    """Extract trailing tone (`1` or `2`) if present and return (base, tone)."""
    s = s.strip()
    tone = ""
    if s.endswith(("¹", "1")):
        tone = "1"
        s = s[:-1]
    elif s.endswith(("²", "2")):
        tone = "2"
        s = s[:-1]
    return s, tone


def normalize_gong_phon(s: str, keep_diacritics: bool = False) -> str:
    """
    Normalize Gong Hwang-cherng / CASS Tangut phonetic reconstruction into a
    unified canonical form so `bju̱²` == `bjuu`, `nji̱j¹` == `njiij`, `gia¹` == `gja`,
    `lhjịj²` == `lhjij` (when keep_diacritics=False).
    """
    if not s:
        return ""
    s = unicodedata.normalize("NFD", s.strip().lower())
    # Convert macron-below (U+0331) on vowels -> doubled vowel (`a̱` -> `aa`, `i̱` -> `ii`, `u̱` -> `uu`, `o̱` -> `oo`, `e̱` -> `ee`)
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        # Collect combining marks following ch
        marks = []
        j = i + 1
        while j < len(s) and unicodedata.combining(s[j]):
            marks.append(s[j])
            j += 1
        has_macron_below = "\u0331" in marks
        has_underdot = "\u0323" in marks
        has_tilde = "\u0303" in marks
        has_acute = "\u0301" in marks

        # Reconstruct base symbol cleanly
        if ch == "s" and has_acute:
            base = "ś"
        elif ch == "z" and has_acute:
            base = "ź"
        else:
            base = ch

        if keep_diacritics:
            piece = base
            if has_underdot:
                piece += "\u0323"
            if has_tilde:
                piece += "\u0303"
            out.append(piece)
            if has_macron_below and ch in "aeiouəɨ":
                out.append(base)
        else:
            out.append(base)
            if has_macron_below and ch in "aeiouəɨ":
                out.append(base)
        i = j

    res = "".join(out)
    res = re.sub(r"[¹²12?？\s.,;:]+", "", res)
    # Normalize `·` / `ꞏ` (U+A78F Sinological dot) / `ˑ` (U+02D1) / `'` / `ʔ` glottal stop prefix -> standard `·` (U+00B7)
    res = res.replace("\ua78f", "·").replace("\u02d1", "·").replace("'", "·").replace("ʔ", "·")
    # Classic Gong `gia` / `kia` / `nia` / `tia` / `dia` / `lia` / `mia` / `pia` / `bia` before vowel -> `j`
    res = re.sub(r"([bcdfghklmnprstvwxzśźŋɣ])i([aeouə])", r"\1j\2", res)
    return unicodedata.normalize("NFC", res)


def normalize_rhyme(s: str) -> str:
    """Normalize Sofronov / Gong rhyme code (e.g. `1.2` -> `1.20`, `2.10.` -> `2.10`)."""
    s = s.strip().rstrip(".")
    m = re.fullmatch(r"([12])\.(\d{1,2})", s)
    if not m:
        return s
    tone, num = m.group(1), m.group(2)
    # Handle PDF typo like `1.2` for `1.20` (note: single-digit rhyme in CASS is always `1.0x` when < 10)
    if len(num) == 1:
        num = num + "0"
    return f"{tone}.{num}"


def phon_distance(a: str, b: str) -> float:
    """
    OCR-confusion-aware weighted Levenshtein distance between two normalized
    Gong Hwang-cherng phonetic readings (normalized to [0, 1] by max length).
    """
    na = normalize_gong_phon(a, keep_diacritics=False)
    nb = normalize_gong_phon(b, keep_diacritics=False)
    if not na and not nb:
        return 0.0
    if not na or not nb:
        return 1.0
    if na == nb:
        return 0.0

    m, n = len(na), len(nb)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = float(i)
    for j in range(n + 1):
        dp[0][j] = float(j)

    for i in range(1, m + 1):
        ca = na[i - 1]
        for j in range(1, n + 1):
            cb = nb[j - 1]
            if ca == cb:
                cost = 0.0
            elif frozenset((ca, cb)) in _IPA_LOW_COST_PAIRS:
                cost = 0.20
            else:
                cost = 1.0
            ins_cost = 0.35 if cb in ("·", "j", "w") else 0.85
            del_cost = 0.35 if ca in ("·", "j", "w") else 0.85
            dp[i][j] = min(dp[i - 1][j] + del_cost, dp[i][j - 1] + ins_cost, dp[i - 1][j - 1] + cost)

    return min(1.0, dp[m][n] / float(max(m, n)))


class TangutPhonologyLexicon:
    """Compact public-domain Tangut Unicode -> (Gong IPA, tone, rhyme, zh gloss) index."""

    def __init__(self, entries: Dict[str, Dict]) -> None:
        self.by_char = entries

    @classmethod
    def from_json(cls, path: Path) -> "TangutPhonologyLexicon":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data.get("chars", data))

    @classmethod
    def build_from_webdata(cls, webdata_path: Path, out_path: Optional[Path] = None) -> "TangutPhonologyLexicon":
        """Build compact sanitized phonological index from public Unicode/Gong/Li char table."""
        raw = json.loads(webdata_path.read_text(encoding="utf-8"))
        entries: Dict[str, Dict] = {}
        for row in raw:
            ch = row[0]
            if not (0x17000 <= ord(ch) <= 0x187FF):
                continue
            lfw = (row[3] or "").strip()
            ghc_raw = (row[4] or "").strip()
            rhyme_raw = (row[5] or "").strip()
            zh_raw = (row[8] or "").strip()

            readings: List[str] = []
            norm_readings: List[str] = []
            tones: List[str] = []
            for part in re.split(r"[/,; ]+", ghc_raw):
                part = part.strip()
                if not part:
                    continue
                base, tone = strip_tone_and_punct(part)
                # Convert classic Gong macron-below into CASS doubled-vowel display form
                cass_disp = normalize_gong_phon(base, keep_diacritics=True)
                norm = normalize_gong_phon(base, keep_diacritics=False)
                if cass_disp and cass_disp not in readings:
                    readings.append(cass_disp)
                if norm and norm not in norm_readings:
                    norm_readings.append(norm)
                if tone and tone not in tones:
                    tones.append(tone)

            rhymes: List[str] = []
            for rp in re.split(r"[/,; ]+", rhyme_raw):
                rp = normalize_rhyme(rp)
                if re.fullmatch(r"[12]\.\d{2}", rp) and rp not in rhymes:
                    rhymes.append(rp)

            # Extract concise Chinese gloss tokens (single chars & short morphemes)
            zh_clean = re.sub(r"[【】\[\]\(\)（）A-Za-z0-9\.\,\;、，。；：“”\s]+", " ", zh_raw).strip()
            zh_chars = "".join(dict.fromkeys(c for c in zh_clean if 0x4E00 <= ord(c) <= 0x9FFF))[:16]

            entries[ch] = {
                "g": readings,       # canonical Gong readings (with diacritics, toneless)
                "n": norm_readings,  # ascii-folded Gong normalized readings
                "t": tones,          # tone numbers ("1" / "2")
                "r": rhymes,         # Sofronov rhyme numbers ("1.11", "2.54")
                "z": zh_chars,       # Chinese gloss char set
            }

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    {
                        "version": "tangut-phonology-v1",
                        "source": "Public Unicode Tangut + Gong Hwang-cherng / Li Fanwen / Sofronov phonological indices",
                        "charCount": len(entries),
                        "chars": entries,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
        return cls(entries)

    def min_phon_dist(self, ch: str, ipa_str: str) -> float:
        ent = self.by_char.get(ch)
        if not ent or not ent["n"] or not ipa_str:
            return 0.65
        return min(phon_distance(r, ipa_str) for r in ent["n"])

    def rhyme_match(self, ch: str, rhyme_str: str) -> float:
        """Returns 1.0 for exact rhyme match, 0.35 for same tone, 0.0 for mismatch, 0.25 if unknown."""
        ent = self.by_char.get(ch)
        nr = normalize_rhyme(rhyme_str)
        if not ent or not re.fullmatch(r"[12]\.\d{2}", nr):
            return 0.25
        if ent["r"]:
            if nr in ent["r"]:
                return 1.0
            if any(r[0] == nr[0] for r in ent["r"]):
                return 0.20
            return 0.0
        # Fallback to tone check if rhyme table entry is missing (e.g. `杂上6`)
        if ent["t"]:
            return 0.55 if nr[0] in ent["t"] else 0.05
        return 0.25

    def gloss_match(self, ch: str, gloss_str: str) -> float:
        ent = self.by_char.get(ch)
        if not ent or not ent["z"] or not gloss_str:
            return 0.0
        zh_in = [c for c in gloss_str if 0x4E00 <= ord(c) <= 0x9FFF]
        if not zh_in:
            return 0.0
        hits = sum(1 for c in zh_in if c in ent["z"])
        return min(1.0, hits / float(len(zh_in)))

    def best_canonical_ipa(self, ch: str, raw_ipa: str) -> Tuple[str, float]:
        """Return the canonical Gong reading of `ch` closest to `raw_ipa`, plus distance."""
        ent = self.by_char.get(ch)
        if not ent or not ent["g"]:
            return raw_ipa, 1.0
        best_r = ent["g"][0]
        best_d = 1.0
        for g_disp, g_norm in zip(ent["g"], ent["n"]):
            d = phon_distance(g_norm, raw_ipa)
            if d < best_d:
                best_d = d
                best_r = g_disp
        return best_r, best_d

    def best_canonical_rhyme(self, ch: str, raw_rhyme: str) -> Tuple[str, bool]:
        ent = self.by_char.get(ch)
        nr = normalize_rhyme(raw_rhyme)
        if not ent or not ent["r"]:
            return raw_rhyme, False
        if nr in ent["r"]:
            return nr, True
        return ent["r"][0], False


def joint_decode_column(
    tangut_cands: List[Tuple[str, float]],
    ipa_cands: Optional[List[Tuple[str, float]]],
    rhyme_cands: Optional[List[Tuple[str, float]]],
    gloss_text: str,
    lexicon: TangutPhonologyLexicon,
    *,
    w_ipa: float = 4.2,
    w_rhyme: float = 3.2,
    w_gloss: float = 1.2,
) -> Dict:
    """
    Cross-row MAP joint decoder for a single aligned column in a CASS table.

    Fuses visual Tangut Top-K distribution with IPA Top-K, Rhyme Top-K, and Gloss,
    then performs bidirectional IPA/Rhyme auto-repair and assigns QA tier:
      - `green` : Top-1 Tangut agrees cleanly with phonology/rhyme
      - `yellow`: Tangut rescued from Top-2..24 or IPA/Rhyme snapped via lexicon
      - `red`   : Hard visual/phonological conflict requiring manual verification
    """
    import math

    if not tangut_cands:
        raw_ipa = ipa_cands[0][0] if ipa_cands else ""
        raw_rhyme = rhyme_cands[0][0] if rhyme_cands else ""
        return {
            "char": "",
            "vis_top1": "",
            "vis_prob": 0.0,
            "ipa": raw_ipa,
            "raw_ipa": raw_ipa,
            "rhyme": raw_rhyme,
            "raw_rhyme": raw_rhyme,
            "gloss": gloss_text,
            "qa": "red" if (raw_ipa or raw_rhyme) else "green",
            "repaired": [],
        }

    raw_ipa = ipa_cands[0][0] if ipa_cands else ""
    raw_ipa_prob = ipa_cands[0][1] if ipa_cands else 0.0
    raw_rhyme = rhyme_cands[0][0] if rhyme_cands else ""
    raw_rhyme_prob = rhyme_cands[0][1] if rhyme_cands else 0.0

    # Score every Tangut visual candidate jointly against IPA, Rhyme, and Gloss
    scored = []
    for rank_idx, (ch, p_vis) in enumerate(tangut_cands):
        log_vis = math.log(max(float(p_vis), 1e-6))

        # IPA match: best score across Top-K visual IPA candidates weighted by their probability
        ipa_bonus = 0.0
        best_ipa_dist = 1.0
        if ipa_cands:
            best_s = -1e9
            for r_str, p_r in ipa_cands[:8]:
                d = lexicon.min_phon_dist(ch, r_str)
                # Reward exact/near match proportional to IPA visual confidence
                s = (1.0 - 1.5 * d) * (0.45 + 0.55 * min(1.0, float(p_r) * 2.0))
                if s > best_s:
                    best_s = s
                    best_ipa_dist = d
            ipa_bonus = w_ipa * max(-0.6, best_s)

        # Rhyme match: best score across Top-5 visual Rhyme candidates
        rhyme_bonus = 0.0
        best_rhyme_hit = 0.0
        if rhyme_cands:
            best_rs = -1e9
            for rh_str, p_rh in rhyme_cands[:5]:
                m = lexicon.rhyme_match(ch, rh_str)
                s = (m - 0.25) * (0.45 + 0.55 * min(1.0, float(p_rh) * 2.0))
                if s > best_rs:
                    best_rs = s
                    best_rhyme_hit = m
            rhyme_bonus = w_rhyme * best_rs

        gloss_bonus = w_gloss * lexicon.gloss_match(ch, gloss_text)
        total = log_vis + ipa_bonus + rhyme_bonus + gloss_bonus
        scored.append((total, rank_idx, ch, float(p_vis), best_ipa_dist, best_rhyme_hit))

    scored.sort(key=lambda x: -x[0])
    _, best_rank, best_ch, best_vis_p, best_d, best_rh = scored[0]
    vis_top1 = tangut_cands[0][0]
    vis_top1_p = float(tangut_cands[0][1])

    repaired: List[str] = []
    if best_ch != vis_top1:
        repaired.append(f"tangut:{vis_top1}->{best_ch}(rank={best_rank + 1})")

    # Bidirectional self-correction: Row 1 (locked Tangut) -> Row 2 (IPA) & Row 3 (Rhyme)
    final_ipa = raw_ipa
    variant_preserved = False
    ipa_minor_snap = False
    if raw_ipa and best_ch:
        canon_ipa, d_raw = lexicon.best_canonical_ipa(best_ch, raw_ipa)
        # Preserve authentic book-specific textual variants / alternative reconstructions when
        # visual IPA recognition is crisp and high-confidence (>= 0.82) even if it diverges from lexicon.
        if canon_ipa and normalize_gong_phon(canon_ipa, True) != normalize_gong_phon(raw_ipa, True):
            norm_same = normalize_gong_phon(canon_ipa, False) == normalize_gong_phon(raw_ipa, False)
            if raw_ipa_prob >= 0.82 and d_raw > 0.25:
                variant_preserved = True
            elif (best_vis_p >= 0.72 and raw_ipa_prob < 0.65) or (
                best_vis_p >= 0.90 and 0.15 < d_raw <= 0.50 and raw_ipa_prob < 0.82
            ):
                _, raw_tone = strip_tone_and_punct(raw_ipa)
                if raw_tone:
                    tone_sup = "¹" if raw_tone == "1" else "²"
                    final_ipa = canon_ipa + tone_sup
                else:
                    final_ipa = canon_ipa
                repaired.append(f"ipa:{raw_ipa}->{final_ipa}")
                if norm_same or d_raw <= 0.22:
                    ipa_minor_snap = True

    final_rhyme = raw_rhyme
    rhyme_minor_snap = False
    if raw_rhyme and raw_rhyme not in ("?", "？") and best_ch:
        canon_rh, exact = lexicon.best_canonical_rhyme(best_ch, raw_rhyme)
        if not exact and canon_rh and ((best_vis_p >= 0.85 and raw_rhyme_prob < 0.85) or (best_vis_p >= 0.75 and raw_rhyme_prob < 0.55)):
            top5_rhymes = {normalize_rhyme(r) for r, _ in (rhyme_cands or [])[:5]}
            nr_raw = normalize_rhyme(raw_rhyme)
            one_char_diff = len(canon_rh) == len(nr_raw) and sum(a != b for a, b in zip(canon_rh, nr_raw)) <= 1
            if canon_rh in top5_rhymes or raw_rhyme_prob < 0.55 or one_char_diff:
                final_rhyme = canon_rh
                repaired.append(f"rhyme:{raw_rhyme}->{final_rhyme}")
                if canon_rh in top5_rhymes or one_char_diff:
                    rhyme_minor_snap = True

    # Calibrated QA tier assignment:
    # Avoid false yellow/red alarms when lexicon lacks rhyme metadata (best_rh == 0.25)
    # or when a high-confidence Tangut glyph triggers only minor diacritic/digit normalization.
    lex_ent = lexicon.by_char.get(best_ch)
    rhyme_in_lex = bool(lex_ent and (lex_ent["r"] or lex_ent["t"]))
    rhyme_missing_or_q = (not rhyme_cands) or (raw_rhyme in ("", "?", "？")) or (not rhyme_in_lex)
    rhyme_ok = rhyme_missing_or_q or (best_rh >= 0.55)
    tangut_rescued = best_ch != vis_top1

    only_minor_repairs = (
        (not tangut_rescued)
        and (not variant_preserved)
        and all(
            (r.startswith("ipa:") and ipa_minor_snap) or (r.startswith("rhyme:") and rhyme_minor_snap)
            for r in repaired
        )
    )

    if (not tangut_rescued) and (not variant_preserved) and best_vis_p >= 0.78 and best_d <= 0.25 and rhyme_ok and (not repaired or only_minor_repairs):
        qa = "green"
    elif (not variant_preserved) and best_d <= 0.45 and (best_vis_p >= 0.40 or best_rh >= 0.55):
        qa = "yellow"
    elif variant_preserved and best_vis_p >= 0.75:
        qa = "yellow"
    else:
        qa = "red"

    return {
        "char": best_ch,
        "vis_top1": vis_top1,
        "vis_prob": round(best_vis_p, 4),
        "vis_top1_prob": round(vis_top1_p, 4),
        "ipa": final_ipa,
        "raw_ipa": raw_ipa,
        "ipa_prob": round(float(raw_ipa_prob), 4),
        "rhyme": final_rhyme,
        "raw_rhyme": raw_rhyme,
        "rhyme_prob": round(float(raw_rhyme_prob), 4),
        "gloss": gloss_text,
        "phon_dist": round(best_d, 3),
        "qa": qa,
        "repaired": repaired,
        "variant_preserved": variant_preserved,
    }


def joint_decode_multi_glyph(
    glyph_cands_list: List[List[Tuple[str, float]]],
    ipa_cands: Optional[List[Tuple[str, float]]],
    lexicon: TangutPhonologyLexicon,
    *,
    w_ipa: float = 3.5,
) -> Tuple[List[str], List[float], str, List[str]]:
    """
    Jointly decode a multi-glyph cell (e.g., 2-character dhāraṇī transcription cell
    such as `kjwi¹njɨ²`) by matching concatenated Tangut candidate readings against
    observed IPA candidates.
    """
    import math

    if not glyph_cands_list:
        return [], [], "", []

    # Fast exact beam over up to 3 glyphs (top-6 each)
    beam: List[Tuple[float, List[str], List[float], List[str]]] = [(0.0, [], [], [])]
    for g_cands in glyph_cands_list:
        top = g_cands[:6]
        if not top:
            continue
        next_beam = []
        for sc, chs, probs, ipas in beam:
            for ch, p in top:
                ent = lexicon.by_char.get(ch)
                g_ipa = (
                    ent["g"][0] + ({"1": "¹", "2": "²"}.get(ent["t"][0], "") if ent["t"] else "")
                    if (ent and ent["g"])
                    else ""
                )
                next_beam.append((sc + math.log(max(float(p), 1e-6)), chs + [ch], probs + [float(p)], ipas + [g_ipa]))
        next_beam.sort(key=lambda x: -x[0])
        beam = next_beam[:24]

    if not beam:
        return [], [], "", []

    raw_ipa = ipa_cands[0][0] if ipa_cands else ""
    best_item = beam[0]
    best_total = -1e18
    for vis_sc, chs, probs, ipas in beam:
        comb_ipa = "".join(ipas)
        bonus = 0.0
        if ipa_cands and comb_ipa:
            best_s = -1e9
            for r_str, p_r in ipa_cands[:6]:
                d = phon_distance(comb_ipa, r_str)
                s = (1.0 - 1.5 * d) * (0.45 + 0.55 * min(1.0, float(p_r) * 2.0))
                if s > best_s:
                    best_s = s
            bonus = w_ipa * max(-0.6, best_s)
        tot = vis_sc + bonus
        if tot > best_total:
            best_total = tot
            best_item = (vis_sc, chs, probs, ipas)

    _, chosen_chs, chosen_probs, chosen_ipas = best_item
    vis_top1_chs = [gc[0][0] for gc in glyph_cands_list if gc]
    repaired: List[str] = []
    if chosen_chs != vis_top1_chs:
        repaired.append(f"multi_tangut:{''.join(vis_top1_chs)}->{''.join(chosen_chs)}")

    final_ipa = raw_ipa if raw_ipa else "".join(i or "?" for i in chosen_ipas)
    return chosen_chs, chosen_probs, final_ipa, repaired
