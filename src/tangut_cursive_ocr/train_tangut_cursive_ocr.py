#!/usr/bin/env python3
"""Backwards-compatible entrypoint forwarding to `vyutpatti_tangut_ocr.train_tangut_cursive_ocr`."""
from vyutpatti_tangut_ocr.train_tangut_cursive_ocr import *  # noqa: F401,F403
from vyutpatti_tangut_ocr.train_tangut_cursive_ocr import main

if __name__ == "__main__":
    main()
