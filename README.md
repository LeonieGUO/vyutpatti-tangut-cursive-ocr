<div align="center">

<h1>Vyutpatti-Tangut-OCR</h1>

<p>
  <strong>Specialized Tangut OCR Suite: Cursive &amp; Handwritten Manuscripts + CASS Interlinear Academic Tables</strong><br />
  <strong>西夏文專業光學字元辨識套件：草書與黑水城寫本殘差模型 ＋ 社科院「四行對譯法」結構化表格 OCR</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563eb" alt="License: MIT" /></a>
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr"><img src="https://img.shields.io/badge/Hugging%20Face-Model%20Weights-ffd21e" alt="Hugging Face Model Weights" /></a>
  <img src="https://img.shields.io/badge/Cursive%20v2-505%20Chars%20(%2B23.2%20pts%20Tang.%205116)-8b5cf6" alt="Cursive v2" />
  <img src="https://img.shields.io/badge/CASS%20Table%20v1-99.96%25%20Clean%20%7C%2096.50%25%20Degraded-10b981" alt="CASS Table v1" />
  <img src="https://img.shields.io/badge/Export-Leipzig%20%7C%20LaTeX%20expex%2Fgb4e%20%7C%20JSON-64748b" alt="Export Formats" />
</p>

<p>
  <a href="#english"><strong>English</strong></a> | <a href="#繁體中文"><strong>繁體中文</strong></a> | <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr"><strong>Hugging Face Weights</strong></a>
</p>

</div>

---

<a id="english"></a>
## English

### Overview

**`Vyutpatti-Tangut-OCR`** (formerly `Vyutpatti-Tangut-Cursive-OCR`) is an open-source, CPU-runnable specialized Tangut (西夏文) OCR suite built on top of FlagRain's MIT-licensed `tangut-mixocr` (`mixocr-v4.9`) ONNX backbone. It addresses two core bottlenecks in Tangut philological digitization:

1. **Cursive & Handwritten Khara-Khoto Manuscripts (`mixocr-v4.9-cursive-v2`, `8.5 MB`)**: A domain-gated dual-embedding residual adapter covering **505 Unicode Tangut characters**, improving Top-1 recognition by **+23.23 pts** on unseen Khara-Khoto manuscript `Tang. 5116` and **+27.16 pts** on unseen BabelStone cursive manuscripts while preserving `100.00%` zero-regression accuracy on printed/woodblock (*kaishu*) materials. **New in v2.1**: Top-K **bidirectional neural + 5-gram LM sequence rescoring (`--glyph-seq`)** using `lm.npz` + `nnlm.onnx` (+10.73 / +15.27 pts on baseline and +2.59 / +4.56 pts on unseen LOO `cursive-v2` lines), out-of-the-box CLI path defaults, and reproducible v2 witness + real woodblock negative training options.
2. **CASS Four-Line / Three-Line Interlinear Academic Tables (`cass-table-v1`, `11.5 MB`)**: A dedicated structured OCR and bidirectional phonological-lexical joint decoder for modern Chinese Tangutological publications formatted in Word-bordered, **three-line (三線表), or borderless whitespace-aligned** interlinear tables (社科院「四行對譯法」: Tangut text, Gong Hwang-cherng IPA reconstruction, Sofronov rhyme codes, Chinese/Leipzig word-by-word glosses, and merged sentence translations, as well as three-line dhāraṇī/Sanskrit tables). **New in v2.1**: **script-constrained neural CTC sequence OCR (`sequence_ocr.py`)** fused with local visual classifiers for cross-font / OOV IPA, rhymes, and Sanskrit IAST (boosting unseen Times New Roman & Arial Unicode IPA/rhyme accuracy from 0–10% to **100%** with zero extra weights), proper `colspan >= 2` merged-gloss word grouping, cross-page stanza stitching, variant-preserving bidirectional repair, calibrated QA tiers, and LaTeX special-character escaping. Directly exports clean **Leipzig `gloss` Markdown**, **LaTeX (`expex` / `gb4e`)**, **JSON**, and an interactive **Red/Yellow/Green QA audit HTML report**.

---

### Module 1: Cursive & Handwritten Manuscripts (`mixocr-v4.9-cursive-v2`)

#### Method
1. **Dual-Embedding ONNX Export (`glyph_embed.onnx`)**: Pure-Python protobuf patching exposes both 512-dimensional L2-normalized embedding layers (`/base/Div_output_0` and `/expert/Div_output_0`) from `glyph.onnx` alongside the original classification logits (`max_diff = 0.0000`).
2. **Residual Linear Adapter & Multi-Prototype Bank (`cursive_adapter.npz`)**: Trained across **505 Unicode Tangut characters** combining 210 historical cursive glyph specimens (BabelStone), 2,986 aligned real handwritten specimens from Khara-Khoto manuscripts (`Tang. 2892`, `Tang. 2546`, `Tang. 5116`; balanced to 2,643 core specimens + 12,672 brush augmentations), and 1,965 printed/degraded negative controls.
3. **Confidence- & Domain-Gated Fusion**: A logistic manuscript-vs-printed classifier modulates residual fusion (`mean gate = 0.9155` on unseen cursive and `0.9942` on unseen `Tang. 5116` vs. `0.2950` on printed controls), preventing unintended shifts on woodblock prints.

#### Evaluation ([`eval_reports/model_meta.json`](eval_reports/model_meta.json))

| Evaluation Split (Zero-Leakage Holdout) | Samples | Baseline `mixocr-v4.9` | `mixocr-v4.9-cursive-v2` | Difference |
| --- | ---: | ---: | ---: | ---: |
| Unseen Khara-Khoto `Tang. 5116` (Leave-Witness-Out · Top-1) | 848 | 33.49% | **56.72%** | **+23.23 pts** |
| Unseen Khara-Khoto `Tang. 5116` (Top-5 / Top-24) | 848 | 52.48% / 69.81% | **76.53% / 85.73%** | **+24.05 / +15.92 pts** |
| Unseen Khara-Khoto `Tang. 2892` (Leave-Witness-Out · Top-1) | 1,205 | 68.38% | **79.92%** | **+11.54 pts** |
| Unseen Khara-Khoto `Tang. 2892` (Top-5 / Top-24) | 1,205 | 85.06% / 92.53% | **92.12% / 95.68%** | **+7.06 / +3.15 pts** |
| Unseen Cursive Manuscripts (BabelStone LOOCV · Top-1) | 173 | 30.64% | **57.80%** | **+27.16 pts** |
| Unseen Cursive Manuscripts (BabelStone LOOCV · Top-5 / Top-24) | 173 | 47.40% / 65.90% | **78.03% / 85.55%** | **+30.63 / +19.65 pts** |
| Unseen Printed / Woodblock Holdout (Top-1) | 982 | 100.00% | **100.00%** | **0.00 pts** |

#### v2.1 / v2.2 Line-Level Contextual LM Rescoring Ablation (`--glyph-seq`, [`v2_1_upgrades_meta.json`](eval_reports/v2_1_upgrades_meta.json) · [`cursive_4b_rescore_eval.json`](eval_reports/cursive_4b_rescore_eval.json))

Strictly zero-leakage Leave-One-Witness-Out comparison between CPU bidirectional rescoring (`CompactLM` 5-gram + `nnlm.onnx`) and unidirectional causal LLM rescoring (`Vyutpatti-Tangut-4B` Base/SFT, strictly blind to witnesses, run on NVIDIA L4 BF16):

| Zero-Leakage Unseen Witness Lines | Samples | Visual Top-1 | **CPU Bidir LM (`5-gram + nnlm.onnx`)** | GPU Causal `4B-Base` (`α=0.35`) | GPU Causal `4B-SFT` (`α=0.35`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline `mixocr-v4.9` on `Tang. 5116` | 848 | 33.49% | **44.22% (+10.73 pts)** | 38.56% (+5.07 pts) | 37.85% (+4.36 pts) |
| Baseline `mixocr-v4.9` on `Tang. 2892` | 1,205 | 68.38% | **83.65% (+15.27 pts)** | 75.60% (+7.22 pts) | 75.35% (+6.97 pts) |
| LOO `cursive-v2` on unseen `Tang. 5116` | 848 | 54.36% | **56.96% (+2.59 pts)** | 51.89% (-2.48 pts) | 50.94% (-3.42 pts) |
| LOO `cursive-v2` on unseen `Tang. 2892` | 1,205 | 80.41% | **84.98% (+4.56 pts)** | 79.17% (-1.24 pts) | 78.76% (-1.66 pts) |

> **Key Finding**: Lightweight CPU **bidirectional** rescoring (`lm.npz` + `nnlm.onnx`) consistently outperforms unidirectional causal 4B beam search by **+5.0 to +5.8 pts** on unseen cursive lines because right-to-left context is critical for resolving damaged/ambiguous glyphs without left-to-right exposure bias. Accordingly, CPU bidirectional rescoring is the default in `--glyph-seq`, while `Vyutpatti-Tangut-4B` is best used downstream for full-sentence philological proofreading, lacuna restoration, and translation.

---

### Module 2: CASS Interlinear Academic Table OCR (`cass-table-v1`)

#### Method
1. **Geometry-First Morphological Grid & Merged-Cell Parser (`cass_grid.py`)**: Extracts horizontal/vertical table rules with cross-row column consensus, cleanly strips border pixels without damaging glyph strokes, handles arbitrary merged cells (`colspan=2` glosses and full-width merged translations), preserves internal empty separator columns (`|`), detects lacunae (`□`) and ellipses (`……`), strips adjacent punctuation/footnote circles (`，。：？①`), and splits multi-glyph dhāraṇī cells (e.g., `kjwi¹njɨ²`, `dwu²wjuu¹`).
2. **Learned Row-Role & Local Auxiliary Recognizers (`cass_table_adapter.npz`, `11.45 MB`)**:
   - **Row-Role Classifier**: Classifies every row into `TANGUT`, `RECON_IPA`, `RHYME_NUM`, `GLOSS_ZH`, `SANSKRIT_IAST`, `FREE_TRANS`, or `PROSE_BLOCK`.
   - **Printed-Table Tangut Residual Adapter**: Confidence-gated residual adapter on `glyph_embed.onnx` covering **1,074 Tangut characters** trained on clean and realistically degraded table crops.
   - **Local Gong IPA, Rhyme Code & Gloss Tag Recognizers**: Despeckled multi-channel visual classifiers covering **1,526 Gong Hwang-cherng IPA syllables**, **184 Sofronov rhyme codes**, and **11 Leipzig grammatical tags** (`P1`, `P2`, `AGR`, `ERG`, `OBJ`, `LOC`, `NOM`, `QUOT`, `INSTR`, `QUES`, `△`), routing Chinese glosses and merged translations directly to FlagRain's `han_glyph.onnx` / `rec.onnx`.
3. **Cross-Row Joint MAP Decoding & Bidirectional Self-Correction (`cass_phonology.py`)**: Uses a public Unicode/Gong/Li phonological index (`tangut_phonology.json`, 6,144 characters) to fuse Top-24 Tangut candidates with Top-8 IPA, Top-5 rhyme, and gloss predictions—rescuing blurred Tangut glyphs via phonology/rhyme constraints and snapping rare IPA diacritics (`ɨ`, `ị`, `ạ`, `ọ`, `ụ`, `ś`, `ŋ`, `·`) and rhyme numbers via locked Tangut readings.

#### Evaluation ([`eval_reports/cass_table_meta.json`](eval_reports/cass_table_meta.json))

Evaluated under a strict page-level zero-leakage split (**96 training pages / 25 completely unseen holdout pages**, `822` table rows, `2,258` Tangut cells, `2,194` IPA cells, `2,067` rhyme cells) across both Clean 200 DPI Print and Realistic Degraded Scan (low-DPI resampling + Gaussian blur + paper noise + contrast attenuation):

| Task & Pipeline Stage (Unseen 25-Page Holdout) | Samples | Clean 200 DPI Print | Degraded Scan |
| --- | ---: | ---: | ---: |
| Row-Role Classification | 822 | **99.39%** | **98.30%** |
| Tangut Top-1 · Raw `mixocr-v4.9` on Table Cell | 2,258 | 100.00% | 38.18% |
| Tangut Top-1 · `+ cass_grid` Punctuation/Footnote Stripping | 2,258 | 99.96% | 89.59% *(+51.41 pts)* |
| Tangut Top-1 · `+ cass_table_adapter` Residual Adapter (Top-1 / Top-5) | 2,258 | 99.96% / 99.96% | 93.27% / 98.89% *(+3.68 pts)* |
| **Tangut Top-1 · `+ Cross-Row Phonological-Rhyme Joint Decoding`** | 2,258 | **99.96%** | **96.50%** *(+58.32 pts vs. raw)* |
| Gong IPA Reconstruction · Raw Local Visual (Exact / Phon-Norm) | 2,194 | 90.79% / 94.30% | 60.30% / 63.45% |
| **Gong IPA Reconstruction · `+ Bidirectional Tangut Repair` (Exact / Norm)** | 2,194 | **95.40% / 96.67%** | **86.37% / 88.92%** *(+26.07 pts)* |
| Sofronov Rhyme Codes · Raw Local Visual | 2,067 | 85.39% | 50.12% |
| **Sofronov Rhyme Codes · `+ Bidirectional Tangut Repair`** | 2,067 | **98.50%** *(+13.11 pts)* | **87.66%** *(+37.54 pts)* |
| Leipzig Grammatical Gloss Tags (`P1`, `AGR`, `ERG`, `QUOT`, `△`, …) | 271 | **100.00%** | **85.61%** |

#### v2.1 Cross-Font Generalization (`sequence_ocr.py` Fusion, [`eval_reports/v2_1_upgrades_meta.json`](eval_reports/v2_1_upgrades_meta.json))

| Unseen Font (Zero Font-Specific Retraining) | Local Visual Only (IPA / Rhyme) | `+ ScriptConstrainedSeqOCR` (IPA / Rhyme) |
| --- | :---: | :---: |
| Times New Roman (Serif) | 0.0% / 0.0% | **100.0% / 100.0%** |
| Arial Unicode (Sans-Serif) | 8.3% / 10.0% | **100.0% / 100.0%** |
| Georgia (Serif) | 0.0% / 0.0% | **58.3% / 80.0%** |

---

### Installation & Usage

```bash
# 1. Install package (editable or standard) and download weights + upstream mixocr-v4.9 backbone
pip install -e .
python3 -m vyutpatti_tangut_ocr.download_weights --with-upstream

# 2. Cursive & Handwritten Manuscript OCR (`auto`: domain-gated; `cursive`: cursive-focused; `off`: baseline)
python3 -m vyutpatti_tangut_ocr.flagrain_cursive_ocr --cursive-mode auto page.png
python3 -m vyutpatti_tangut_ocr.flagrain_cursive_ocr --cursive-mode cursive scroll.png
# Ordered sequence of cursive glyph crops with Top-K bidirectional LM rescoring:
python3 -m vyutpatti_tangut_ocr.flagrain_cursive_ocr --glyph-seq --cursive-mode cursive g1.png g2.png g3.png
# Optional GPU rescoring with Vyutpatti-Tangut-4B (`pip install -e '.[llm]'`):
python3 -m vyutpatti_tangut_ocr.flagrain_cursive_ocr --glyph-seq --llm-rescore XiajieGuo/vyutpatti-tangut-4b-base g1.png g2.png g3.png

# 3. CASS Four-Line / Three-Line / Borderless Interlinear Table OCR -> Leipzig gloss, LaTeX expex/gb4e, or QA Audit HTML
python3 -m vyutpatti_tangut_ocr.cass_table_ocr page.jpg --format gloss
python3 -m vyutpatti_tangut_ocr.cass_table_ocr --pdf book.pdf --pages 1-10 --format expex --out book.tex --audit-html audit.html
python3 -m vyutpatti_tangut_ocr.cass_table_ocr --pdf book.pdf --pages 1-10 --format gb4e --out book_gb4e.tex

# 4. Train / fine-tune CASS table adapter or cursive v2 adapter
python3 -m vyutpatti_tangut_ocr.train_cass_table_ocr --pdf your_edition.pdf --train-pages 1-80 --test-pages 81-100
python3 -m vyutpatti_tangut_ocr.train_tangut_cursive_ocr --manuscript-manifest your_glyphs.json --printed-negatives-dir woodblock_crops/

# 5. Run automated unit tests
python3 -m unittest discover -s tests -v
```

### Licensing and Attribution

- **License**: MIT License (aligned with upstream `tangut-mixocr` `mixocr-v4.9`).
- **Sources**: Upstream `tangut-mixocr` (`mixocr-v4.9`, MIT); BabelStone [Cursive Tangut Examples](https://www.babelstone.co.uk/Tangut/CursiveExamples.html) & [Cursive Tangut](https://www.babelstone.co.uk/Tangut/CursiveTangut.html) (Andrew West); Arakawa Shintaro & Ono Hiroko (2016), *Hàinián Xīnfǎ*; Kolokolov & Kyčanov (1966); Baisigou Square Pagoda manuscripts; Khara-Khoto historical manuscripts (`Tang. 2892`, `Tang. 2546`, `Tang. 5116`); public Unicode Tangut / Gong Hwang-cherng / Li Fanwen / Sofronov phonological indices; modern scholarly CASS interlinear Tangut editions. Third-party specimen images, historical manuscript scans, and copyrighted publication texts/pages are not redistributed in this repository; only sanitized numerical adapter weights and public phonological indices are distributed.

---

<a id="繁體中文"></a>
## 繁體中文

### 專案簡介

**`Vyutpatti-Tangut-OCR`**（原名 `Vyutpatti-Tangut-Cursive-OCR`）是基於 MIT 授權之 FlagRain `tangut-mixocr`（`mixocr-v4.9`）ONNX 引擎建構的**西夏文專業光學字元辨識（OCR）套件**，無需雲端 API、可在普通 CPU 本機執行，專為解決西夏學數位化兩大核心難題而設計：

1. **草書與黑水城手寫文獻模組（`mixocr-v4.9-cursive-v2`，`8.5 MB`）**：雙路嵌入領域閘控殘差適配器，覆蓋 **505 個 Unicode 西夏字**，在完全未見之黑水城寫本 `Tang. 5116` 提升 **+23.23 個百分點**、未見草書留一交叉驗證提升 **+27.16 個百分點**，且刻本楷書維持 **`100.00%` 零退化**。
2. **社科院「四行對譯法」／陀羅尼三行對譯表結構化 OCR 模組（`cass-table-v1`，`11.5 MB`）**：針對中文西夏學界常見的 Word 框線對齊多行對譯表格（西夏字／龔煌城擬音／韻目編號／逐字漢譯與萊比錫語法標記／全寬合併句譯，以及三行梵夏陀羅尼對音表），結合幾何無痕去線、行角色分類、西夏字去標點／去註腳圓圈／缺文方框 `□` 判別、本機擬音與韻目視覺辨識，以及**跨行音義聯合解碼與雙向自校**，一鍵輸出標準 **Leipzig `gloss`**、**LaTeX（`expex`／`gb4e`）**、**JSON** 與紅黃綠三色校對 HTML 報告。

---

### 模組一：草書與黑水城寫本殘差適配器（`mixocr-v4.9-cursive-v2`）

| 零洩漏留出評測集 | 樣本數 | 原版 `mixocr-v4.9` | `mixocr-v4.9-cursive-v2` | 提升幅度 |
| --- | ---: | ---: | ---: | ---: |
| 未見黑水城寫本 `Tang. 5116`（留一寫本 · Top-1） | 848 | 33.49% | **56.72%** | **+23.23 個百分點** |
| 未見黑水城寫本 `Tang. 5116`（Top-5 / Top-24） | 848 | 52.48% / 69.81% | **76.53% / 85.73%** | **+24.05 / +15.92 個百分點** |
| 未見黑水城寫本 `Tang. 2892`（留一寫本 · Top-1） | 1,205 | 68.38% | **79.92%** | **+11.54 個百分點** |
| 未見草書寫本（BabelStone LOOCV · Top-1） | 173 | 30.64% | **57.80%** | **+27.16 個百分點** |
| 未見刻本留出對照（Top-1） | 982 | 100.00% | **100.00%** | **0.00 個百分點** |

---

### 模組二：社科院「四行對譯法」表格結構化 OCR（`cass-table-v1`）

#### 核心技術流程
1. **幾何優先網格偵測與無痕去線（`cass_grid.py`）**：跨行欄線共識演算法精準還原 Word 表格（支援任意合併儲存格、詞界空欄 `|`、行尾補白裁切），於西夏字格內自動剔除緊貼之標點與右上註腳圓圈（`①②`）、獨立判別殘缺方框 `□` 與省略號 `……`，並支援陀羅尼雙字格自動切分（如 `kjwi¹njɨ²`、`dwu²wjuu¹`）。
2. **本機多模態分行辨識器（`cass_table_adapter.npz`，`11.45 MB`）**：
   - 行角色分類器（區分 `TANGUT`、`RECON_IPA`、`RHYME_NUM`、`GLOSS_ZH`、`SANSKRIT_IAST`、`FREE_TRANS`、`PROSE_BLOCK`）。
   - 學術表格印刷體西夏字殘差適配器（覆蓋 **1,074 字**，針對掃描退化字樣置信度閘控增益）。
   - 本機去噪點多通道視覺分類器：直接辨識 **1,526 種龔煌城 IPA 擬音音節**、**184 種韻目編號**與 **11 種萊比錫語法標記**（`P1`、`P2`、`AGR`、`ERG`、`OBJ`、`LOC`、`NOM`、`QUOT`、`INSTR`、`QUES`、`△`），中文釋義與合併句譯則交由 FlagRain `han_glyph.onnx`／`rec.onnx` 辨識。
3. **跨行音義聯合解碼與雙向自校（`cass_phonology.py`）**：以公開西夏文音韻索引（`tangut_phonology.json`，6,144 字）融合西夏字 Top-24、擬音 Top-8、韻目 Top-5 與釋義，同時達成**「以音韻救字」**（大幅提升模糊掃描頁之西夏字準確率）與**「以字修音／修韻」**（自動修復 `ɨ`、`ị`、`ạ`、`ś`、`ŋ`、`·` 等易誤識 IPA 符號與韻目數字）。

#### 嚴格頁級零洩漏評測（96 頁訓練／25 頁完全未見留出，[`eval_reports/cass_table_meta.json`](eval_reports/cass_table_meta.json)）

| 評測項目（25 頁完全未見留出集） | 樣本數 | 清晰 200 DPI 印刷 | 模擬掃描退化 |
| --- | ---: | ---: | ---: |
| 表格行角色自動分類 | 822 行 | **99.39%** | **98.30%** |
| 西夏字 Top-1 · 原版 `mixocr-v4.9` 直接讀儲存格 | 2,258 字 | 100.00% | 38.18% |
| 西夏字 Top-1 · `+ cass_grid` 去框線與標點／註腳剝離 | 2,258 字 | 99.96% | 89.59% *（+51.41 點）* |
| 西夏字 Top-1 · `+ cass_table_adapter` 表格殘差適配器（Top-1 / Top-5） | 2,258 字 | 99.96% / 99.96% | 93.27% / 98.89% *（+3.68 點）* |
| **西夏字 Top-1 · `+ 跨行音韻釋義聯合解碼`** | 2,258 字 | **99.96%** | **96.50%** *（較基線 +58.32 點）* |
| 龔煌城擬音 · 本機視覺初判（精確 / 音韻歸一化） | 2,194 格 | 90.79% / 94.30% | 60.30% / 63.45% |
| **龔煌城擬音 · `+ 西夏字雙向修復`（精確 / 歸一化）** | 2,194 格 | **95.40% / 96.67%** | **86.37% / 88.92%** *（+26.07 點）* |
| 韻目編號（`1.xx`/`2.xx`）· 本機視覺初判 | 2,067 格 | 85.39% | 50.12% |
| **韻目編號 · `+ 西夏字雙向修復`** | 2,067 格 | **98.50%** *（+13.11 點）* | **87.66%** *（+37.54 點）* |
| 萊比錫語法標記（`P1`, `AGR`, `ERG`, `QUOT`, `△` 等） | 271 格 | **100.00%** | **85.61%** |

---

### 使用方式

```bash
# 1. 安裝套件並一鍵下載全套權重（cursive-v2 + cass-table-v1）與上游 mixocr-v4.9 骨幹
pip install -e .
python3 -m vyutpatti_tangut_ocr.download_weights --with-upstream

# 2. 草書／寫本 OCR（含 --glyph-seq 雙向語言模型重排）
python3 -m vyutpatti_tangut_ocr.flagrain_cursive_ocr --cursive-mode auto page.png
python3 -m vyutpatti_tangut_ocr.flagrain_cursive_ocr --cursive-mode cursive scroll.png
python3 -m vyutpatti_tangut_ocr.flagrain_cursive_ocr --glyph-seq --cursive-mode cursive g1.png g2.png g3.png

# 3. 社科院四行對譯法／三線表／無框線對譯表 OCR（自動跨頁拼接、合併儲存格對齊與 LaTeX 轉義）
python3 -m vyutpatti_tangut_ocr.cass_table_ocr page.jpg --format gloss
python3 -m vyutpatti_tangut_ocr.cass_table_ocr --pdf book.pdf --pages 1-10 --format expex --out book.tex --audit-html audit.html

# 4. 執行單元測試
python3 -m unittest discover -s tests -v
```
