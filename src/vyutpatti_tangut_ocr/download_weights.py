#!/usr/bin/env python3
"""
Download Vyutpatti-Tangut-OCR v3.0 clean-room ONNX weights from Hugging Face Hub
(`XiajieGuo/vyutpatti-tangut-ocr`) into `~/.vyutpatti-ocr/` (`VYUTPATTI_OCR_HOME`):
  - `bilm_v3/`  : Joint Bidirectional Tangut Masked Transformer INT8 ONNX + 5-gram LM (~8.7 MB)
  - `glyph_v3/` : Radical-Aware ConvNeXt + ArcFace INT8 ONNX for 6,176 Unicode Tangut chars (~28.3 MB)
  - `line_v3/`  : Unified Multi-Script SVTR-CTC INT8 ONNX (Tangut+Han+IPA+Rhyme+IAST+Leipzig, ~19.5 MB)
  - `table_v3/` : CASS interlinear table classifiers + Tangut phonology lexicon (~8.0 MB)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO = "XiajieGuo/vyutpatti-tangut-ocr"


def default_ocr_home() -> Path:
    return Path(os.environ.get("VYUTPATTI_OCR_HOME") or (Path.home() / ".vyutpatti-ocr"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Vyutpatti-Tangut-OCR v3.0 clean-room weights from Hugging Face Hub.")
    ap.add_argument("--repo-id", default=DEFAULT_REPO)
    ap.add_argument("--ocr-home", type=Path, default=default_ocr_home())
    ap.add_argument("--only", choices=("all", "core", "table"), default="all")
    args = ap.parse_args()

    args.ocr_home.mkdir(parents=True, exist_ok=True)
    patterns = []
    if args.only in ("all", "core"):
        patterns.extend([
            "bilm_v3/vyutpatti_bilm_v3_int8.onnx",
            "bilm_v3/vyutpatti_ngram_v3.npz",
            "bilm_v3/vyutpatti_bilm_v3.json",
            "glyph_v3/vyutpatti_glyph_v3_int8.onnx",
            "glyph_v3/vyutpatti_glyph_v3.json",
            "line_v3/vyutpatti_line_v3_int8.onnx",
            "line_v3/vyutpatti_line_v3.json",
        ])
    if args.only in ("all", "table"):
        patterns.extend([
            "table_v3/cass_table_v3_classifiers.npz",
            "table_v3/tangut_phonology.json",
        ])

    out = snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(args.ocr_home),
        allow_patterns=patterns,
    )
    print(f"Downloaded Vyutpatti-Tangut-OCR v3.0 weights -> {out}")


if __name__ == "__main__":
    main()
