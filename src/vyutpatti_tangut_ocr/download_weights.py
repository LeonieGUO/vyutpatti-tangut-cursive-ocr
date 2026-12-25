#!/usr/bin/env python3
"""
Download Vyutpatti-Tangut-OCR weights from Hugging Face Hub (`XiajieGuo/vyutpatti-tangut-ocr`):
  - Cursive & Khara-Khoto Manuscript Adapter (`mixocr-v4.9-cursive-v2`) -> ~/.vyutpatti-flagrain/cursive-model/
  - CASS Interlinear Table OCR Adapter (`cass-table-v1`) -> ~/.vyutpatti-flagrain/cass-table-model/
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO = "XiajieGuo/vyutpatti-tangut-ocr"


def default_flagrain_home() -> Path:
    return Path(os.environ.get("VYUTPATTI_FLAGRAIN_HOME") or (Path.home() / ".vyutpatti-flagrain"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Vyutpatti-Tangut-OCR weights from Hugging Face Hub.")
    ap.add_argument("--repo-id", default=DEFAULT_REPO)
    ap.add_argument("--flagrain-home", type=Path, default=default_flagrain_home())
    ap.add_argument("--only", choices=("all", "cursive", "table"), default="all")
    args = ap.parse_args()

    cursive_dir = args.flagrain_home / "cursive-model"
    table_dir = args.flagrain_home / "cass-table-model"

    if args.only in ("all", "cursive"):
        cursive_dir.mkdir(parents=True, exist_ok=True)
        p1 = snapshot_download(
            repo_id=args.repo_id,
            local_dir=str(cursive_dir),
            allow_patterns=["cursive_adapter.npz", "glyph_embed.onnx", "model_meta.json", "cursive_atlas.json"],
        )
        print(f"Downloaded cursive-v2 weights -> {p1}")

    if args.only in ("all", "table"):
        table_dir.mkdir(parents=True, exist_ok=True)
        p2 = snapshot_download(
            repo_id=args.repo_id,
            local_dir=str(table_dir),
            allow_patterns=["cass_table_adapter.npz", "tangut_phonology.json", "cass_table_meta.json"],
        )
        print(f"Downloaded cass-table-v1 weights -> {p2}")


if __name__ == "__main__":
    main()
