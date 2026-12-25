#!/usr/bin/env python3
"""
Download Vyutpatti-Tangut-OCR weights from Hugging Face Hub (`XiajieGuo/vyutpatti-tangut-ocr`)
and optionally bootstrap the upstream MIT-licensed FlagRain `tangut-mixocr` (`mixocr-v4.9`) backbone:
  - Cursive & Khara-Khoto Manuscript Adapter (`mixocr-v4.9-cursive-v2`) -> ~/.vyutpatti-flagrain/cursive-model/
  - CASS Interlinear Table OCR Adapter (`cass-table-v1`) -> ~/.vyutpatti-flagrain/cass-table-model/
  - Upstream FlagRain `tangut-mixocr` (`mixocr-v4.9`) -> ~/.vyutpatti-flagrain/tangut-mixocr/
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO = "XiajieGuo/vyutpatti-tangut-ocr"
UPSTREAM_GIT_URL = "https://github.com/FlagRain/tangut-mixocr.git"


def default_flagrain_home() -> Path:
    return Path(os.environ.get("VYUTPATTI_FLAGRAIN_HOME") or (Path.home() / ".vyutpatti-flagrain"))


def check_upstream_backbone(flagrain_home: Path) -> bool:
    repo_dir = flagrain_home / "tangut-mixocr"
    model_dir = repo_dir / "weights" / "mixocr-v4.9"
    required = [
        repo_dir / "web" / "app" / "engine.py",
        model_dir / "rec.onnx",
        model_dir / "glyph.onnx",
        model_dir / "glyph.json",
        model_dir / "charset.json",
    ]
    return all(p.exists() for p in required)


def bootstrap_upstream(flagrain_home: Path) -> None:
    repo_dir = flagrain_home / "tangut-mixocr"
    if check_upstream_backbone(flagrain_home):
        print(f"Upstream tangut-mixocr (mixocr-v4.9) already present -> {repo_dir}")
        return
    git_bin = shutil.which("git")
    if not git_bin:
        sys.exit(
            "git is required to bootstrap upstream tangut-mixocr.\n"
            f"Please clone {UPSTREAM_GIT_URL} manually into {repo_dir}."
        )
    flagrain_home.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        print(f"Cloning upstream FlagRain tangut-mixocr -> {repo_dir} ...")
        subprocess.run([git_bin, "clone", "--depth", "1", UPSTREAM_GIT_URL, str(repo_dir)], check=True)
    else:
        print(f"Updating existing tangut-mixocr repo -> {repo_dir} ...")
        subprocess.run([git_bin, "-C", str(repo_dir), "pull", "--ff-only"], check=False)

    if not check_upstream_backbone(flagrain_home):
        print(
            f"[warn] Upstream repo cloned to {repo_dir}, but weights/mixocr-v4.9/ files were not all found.\n"
            "If Git LFS files were not fetched automatically, run `git lfs pull` inside that directory.",
            file=sys.stderr,
        )
    else:
        print(f"Upstream tangut-mixocr (mixocr-v4.9) ready -> {repo_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Vyutpatti-Tangut-OCR weights from Hugging Face Hub.")
    ap.add_argument("--repo-id", default=DEFAULT_REPO)
    ap.add_argument("--flagrain-home", type=Path, default=default_flagrain_home())
    ap.add_argument("--only", choices=("all", "cursive", "table"), default="all")
    ap.add_argument(
        "--with-upstream",
        action="store_true",
        help="Also clone/verify upstream FlagRain tangut-mixocr (mixocr-v4.9) backbone",
    )
    args = ap.parse_args()

    if args.with_upstream:
        bootstrap_upstream(args.flagrain_home)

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

    if not check_upstream_backbone(args.flagrain_home):
        print(
            "\n[note] Upstream FlagRain `tangut-mixocr` (`mixocr-v4.9`) was not found under "
            f"{args.flagrain_home / 'tangut-mixocr'}.\n"
            "Run with `--with-upstream` to automatically clone and verify the base OCR backbone."
        )


if __name__ == "__main__":
    main()
