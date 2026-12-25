# Vyutpatti-Tangut-OCR v3.0

**100% Clean-Room, Multi-Script Historical & Philological Tangut (西夏文) OCR Suite**
**全自主架構、多文字西夏文歷史文獻與對譯表格 OCR 引擎（零第三方西夏文 OCR 依賴）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Weights on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--ocr-yellow)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-green)](pyproject.toml)

`Vyutpatti-Tangut-OCR v3.0` is a fully independent, clean-room OCR suite engineered specifically for **Tangut philology, Khara-Khoto (黑水城) woodblock & brushed manuscripts, and CASS four-line / three-line interlinear academic tables (社科院「四行對譯法」／陀羅尼「三行對譯表」)**.

All core neural models (`Vyutpatti-Glyph-v3.1`, `Vyutpatti-Line-v3`, `Vyutpatti-BiLM-v3`) are trained from scratch by Vyutpatti, exported to compact **INT8 ONNX (~64.5 MB total including CASS table classifiers)**, and run fast on **pure CPU** with zero PyTorch requirement — plus optional GPU **Tier-2 VLM** proofreading (`XiajieGuo/vyutpatti-tangut-vlm-ocr-3b`) for severely degraded manuscripts.

---

## Architecture Overview (v3.0 Clean-Room Stack)

```text
Input Scan / PDF (Woodblock, Brushed Manuscript, or Academic Interlinear Monograph)
 │
 ├──► [1] Clean-Room Layout & Table Engine (`layout_v3.py`, `cass_grid.py`)
 │      • Auto vertical (R→L) vs horizontal (T→B) page segmentation
 │      • Bordered, three-line, and borderless interlinear table grid parser
 │      • Adaptive local-illumination ink extraction for aged/yellowed paper
 │
 ├──► [2] Vyutpatti-Glyph-v3.1 (28.3 MB INT8 ONNX · Radical-Aware ConvNeXt + ArcFace)
 │      • All 6,176 Unicode 16.0 Tangut characters + 402 Tangut IDS component logits + 512d ArcFace
 │      • Trained across modern & historical woodblock typefaces (Wenhai, Yinchuan, Noto, N4694),
 │        public BabelStone cursive specimens, and Khara-Khoto manuscript crops
 │
 ├──► [3] Vyutpatti-Line-v3 (19.5 MB INT8 ONNX · Unified 7-Modality SVTR-CTC)
 │      • Single 11,867-token unified recognizer for:
 │        Tangut (H/V) · Classical/Modern Han · Gong/Sofronov IPA (Regular & Italic) ·
 │        Sofronov Rhyme Codes · Sanskrit IAST (Regular & Italic) · Leipzig Glosses
 │      • Script-constrained CTC prefix beam decoding eliminates cross-script hallucinations
 │
 ├──► [4] Vyutpatti-BiLM-v3 (8.7 MB total: 6.2 MB INT8 Masked Transformer + 2.5 MB 5-gram)
 │      • Joint left+right bidirectional masked cloze rescoring (all 6,176 Tangut chars)
 │      • Native historical manuscript lacuna (`□`) restoration (`--mode restore`)
 │
 ├──► [5] Cross-Row Phonological Joint Decoder (`cass_phonology.py`, `cass_table_ocr.py`)
 │      • Tangut × Gong IPA × Sofronov Rhyme × Gloss MAP verification & variant preservation
 │      • Merged `colspan >= 2` word grouping, cross-page stanza stitching,
 │        Leipzig `gloss` / LaTeX `expex` / `gb4e` / Red-Yellow-Green Audit HTML export
 │
 └──► [Optional Tier-2 GPU] Vyutpatti-Tangut-VLM-OCR-3B (`vlm_tier2.py`, `[vlm]` extra)
        • Whole-line multimodal proofreading for severely damaged/cursive folios
```

---

## Benchmarks (Verified Clean-Room v3.0)

### 1. Weight Footprint & CPU Load Speed

| Component | Architecture | Format | Size |
| :--- | :--- | :--- | ---: |
| **Vyutpatti-Glyph-v3.1** | Radical-Aware ConvNeXt + ArcFace (6,176 Tangut + 402 IDS) | INT8 ONNX | **28.3 MB** |
| **Vyutpatti-Line-v3** | Unified 7-Modality SVTR-CTC (11,867 tokens) | INT8 ONNX | **19.5 MB** |
| **Vyutpatti-BiLM-v3** | 4L Joint Bidirectional Masked Transformer + Kneser-Ney 5-gram | INT8 ONNX + NPZ | **8.7 MB** |
| **CASS Table Classifiers & Lexicon** | Pure-OpenCV geometric/visual heads + Tangut phonology index | NPZ + JSON | **8.0 MB** |
| **Total Pure-CPU Suite** | **100% Clean-Room (`~/.vyutpatti-ocr`)** | **CPU ONNX** | **~64.5 MB** |

Cold-start CPU load time for the complete v3.0 stack: **0.14 s** (Apple Silicon / x86 CPU).

### 2. Glyph & Manuscript Recognition (`Vyutpatti-Glyph-v3.1` + `Vyutpatti-BiLM-v3`)

| Benchmark (Strictly Held-Out / Blind) | Metric | Result |
| :--- | :--- | :---: |
| **Clean Printed Tangut** (Noto Serif / Yinchuan / N4694, 6,176 chars) | Top-1 | **99.2% – 100.0%** |
| **Heavy Degraded Woodblock Simulation** (2,000 glyphs) | Top-1 | **100.00%** |
| **Unseen BabelStone Cursive Holdout** (71 glyphs) | Top-1 / Top-5 | **53.52% / 67.61%** |
| **Strictly Blind Khara-Khoto `Tang. 5116`** (848 real manuscript glyphs, INT8 CPU, raw visual) | Top-1 / Top-5 / Top-24 | **51.77% / 71.34% / 86.20%** |
| **BiLM-v3 Bidirectional Rescoring Gain** (`Tang. 5116` / `Tang. 2892`, 2.5–3.6 s CPU) | Top-1 Gain | **+10.85 pts / +14.11 pts** |

### 3. Unified 7-Modality Line Recognition (`Vyutpatti-Line-v3`, 19.5 MB INT8 ONNX)

- Validation CER across all 7 philological modalities (4 Tangut fonts, 4 Han fonts, 26 Latin/IPA/IAST fonts): **`4.87%` CER** (`86.33%` exact line match).
- Pure-CPU inference speed: **8–32 ms per line/cell**.
- Zero-shot cross-font exact recognition verified on unseen **Times New Roman (Regular & Italic)**, **Arial Unicode**, **TangutYinchuan**, and **Songti** for Tangut, Gong IPA, Sofronov Rhyme codes, Sanskrit IAST, and Leipzig tags.

### 4. CASS Interlinear Academic Table OCR (`vyutpatti-table-ocr`)

- Supports bordered tables, three-line academic tables, and **borderless interlinear layouts**.
- Preserves legitimate phonological/textual variants (`variant_preserved`) with calibrated Red/Yellow/Green QA audit HTML.
- Groups merged `colspan >= 2` glosses into single aligned compound tokens and stitches stanzas split across PDF page boundaries.
- Exports directly to Markdown ` ```gloss ` (Leipzig), LaTeX `expex`, LaTeX `gb4e`, structured JSON, and Audit HTML.

---

## Installation & Quick Start

```bash
pip install vyutpatti-tangut-ocr
# Or editable from source:
pip install -e .

# Optional GPU extras:
# pip install -e ".[vlm]"   # Tier-2 VLM proofreading (Qwen2.5-VL / Vyutpatti-Tangut-VLM-OCR-3B)
# pip install -e ".[llm]"   # Optional 4B causal LLM rescorer
```

### 1. Download Clean-Room v3.0 Weights (~64.5 MB from Hugging Face)

```bash
vyutpatti-ocr-download
# Weights are stored in ~/.vyutpatti-ocr/ (override with VYUTPATTI_OCR_HOME)
```

### 2. General Tangut Page, Line, Glyph & Lacuna Restoration CLI (`vyutpatti-ocr`)

```bash
# Auto-detect vertical (R→L) or horizontal (T→B) page & read all lines
vyutpatti-ocr folio.png --mode page --out folio.json

# Read a single vertical Tangut manuscript column
vyutpatti-ocr column.png --mode line --direction v --script tangut

# Read a single glyph with Top-24 candidates + Tangut IDS radical predictions
vyutpatti-ocr glyph.png --mode glyph

# Restore missing/damaged characters (`□`) using joint bidirectional masked attention
vyutpatti-ocr --mode restore --restore-text "𗼇𘂜□𗢳𗖵"

# Optional GPU Tier-2 VLM proofreading on severely degraded lines
vyutpatti-ocr folio.png --mode page --vlm-model XiajieGuo/vyutpatti-tangut-vlm-ocr-3b
```

### 3. CASS Four-Line / Three-Line Interlinear Table OCR (`vyutpatti-table-ocr`)

```bash
# Extract Leipzig gloss blocks + interactive Red/Yellow/Green QA Audit HTML from a PDF
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format gloss --out out.md --audit-html audit.html

# Export directly to LaTeX `expex` or `gb4e`
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format expex --out out.tex
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format gb4e --out out_gb4e.tex
```

### 4. Python API

```python
from pathlib import Path
from vyutpatti_tangut_ocr import VyutpattiOCREngine
from vyutpatti_tangut_ocr.engine_v3 import imread_gray

engine = VyutpattiOCREngine()
page = engine.read_page(imread_gray(Path("folio.png")))
for ln in page["lines"]:
    print(ln["text"])

# Bidirectional lacuna restoration
print(engine.restore_lacunae("𗼇𘂜□𗢳𗖵", top_k=5))
```

---

## Testing

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## Acknowledgments / 致謝

- Early v1/v2 prototyping of this project drew inspiration from the open-source MIT-licensed [FlagRain/tangut-mixocr](https://github.com/FlagRain/tangut-mixocr) project. Starting from **v3.0**, `Vyutpatti-Tangut-OCR` is a 100% independent clean-room codebase and model suite with no third-party OCR code or weights bundled or required.
- Structural supervision and historical woodblock/cursive glyph coverage gratefully utilize open scholarly resources from **Andrew West (BabelStone)** (`TangutIDS.txt`, `BabelStoneTangutWenhai.ttf`, and public BabelStone cursive specimens), the **Unicode Consortium** (`TangutSources.txt`, Unicode 16.0 Tangut block), **Google Noto Serif Tangut**, **Tangut Yinchuan**, and **Tangut N4694**.
- Phonological reconstruction lookup tables follow the established systems of **Gong Hwang-cherng (龔煌城)**, **Gong Xun (龔勳)**, and **M. V. Sofronov**.

## License

MIT License — see [LICENSE](LICENSE).
