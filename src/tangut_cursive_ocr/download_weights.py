#!/usr/bin/env python3
"""Download Vyutpatti-Tangut-Cursive-OCR weights from Hugging Face Hub to ~/.vyutpatti-flagrain/cursive-model/."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO = "XiajieGuo/vyutpatti-tangut-cursive-ocr"


def default_target_dir() -> Path:
    base = Path(os.environ.get("VYUTPATTI_FLAGRAIN_HOME") or (Path.home() / ".vyutpatti-flagrain"))
    return base / "cursive-model"


def main() -> None:
    ap = argparse.ArgumentParser(description="Download cursive Tangut OCR adapter weights from Hugging Face Hub.")
    ap.add_argument("--repo-id", default=DEFAULT_REPO)
    ap.add_argument("--out-dir", type=Path, default=default_target_dir())
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(args.out_dir),
        allow_patterns=["cursive_adapter.npz", "glyph_embed.onnx", "model_meta.json", "cursive_atlas.json"],
    )
    print(f"Downloaded {args.repo_id} weights to: {path}")


if __name__ == "__main__":
    main()
