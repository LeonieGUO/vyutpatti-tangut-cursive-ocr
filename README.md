<div align="center">

<h1>Vyutpatti-Tangut-Cursive-OCR · 西夏草書零遺忘 OCR</h1>

<p>
  <strong>Zero-Forgetting Hybrid Cursive Tangut (西夏草書) Residual OCR Adapter on <code>tangut-mixocr</code> (<code>mixocr-v4.9</code>)</strong><br />
  <strong>面向西夏草書寫本的輕量級零遺忘殘差 OCR 適配器（2.3 MB · CPU 毫秒級推論）</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563eb" alt="License: MIT" /></a>
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-cursive-ocr"><img src="https://img.shields.io/badge/Hugging%20Face-Model%20Weights-ffd21e" alt="Hugging Face Model Weights" /></a>
  <img src="https://img.shields.io/badge/LOOCV%20Top--1-30.64%25%20%E2%86%92%2061.27%25-10b981" alt="LOOCV Top-1 30.64% to 61.27%" />
  <img src="https://img.shields.io/badge/LOOCV%20Top--5-47.40%25%20%E2%86%92%2082.66%25-059669" alt="LOOCV Top-5 47.40% to 82.66%" />
  <img src="https://img.shields.io/badge/Printed%20Regression-0.00%25-8b5cf6" alt="Printed Regression 0.00%" />
  <a href="https://github.com/LeonieGUO/vyutpatti"><img src="https://img.shields.io/badge/Companion-Vyutpatti%20Workbench-b45309" alt="Vyutpatti Workbench" /></a>
</p>

<p>
  <a href="#english"><strong>English</strong></a> | <a href="#繁體中文"><strong>繁體中文</strong></a> | <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-cursive-ocr"><strong>Hugging Face Weights</strong></a> | <a href="https://github.com/LeonieGUO/vyutpatti"><strong>Vyutpatti Workbench</strong></a>
</p>

</div>

---

<a id="english"></a>
## English

### Overview

**`Vyutpatti-Tangut-Cursive-OCR`** (`mixocr-v4.9-cursive-v1`) is a dedicated, lightweight (**2.3 MB** adapter) **zero-forgetting cursive Tangut (西夏草書) OCR enhancement** built on top of FlagRain's MIT-licensed `tangut-mixocr` (`mixocr-v4.9`) ONNX recognizer.

Standard Tangut OCR models perform strongly on regular woodblock prints (*kaishu* / 刻本楷書) but drop sharply on running/cursive manuscripts (*caoshu* / 草書, such as Baisigou Square Pagoda manuscripts and Khara-Khoto handwritten scrolls). This repository solves that gap on standard CPU hardware without degrading woodblock accuracy.

### Architecture (Zero-Forgetting Hybrid Cursive Residual Adapter)

1. **Lossless Dual-Embedding ONNX Patch (`glyph_embed.onnx`)**: Pure-Python protobuf graph patcher (zero external `onnx` package dependency) that exposes `glyph.onnx`'s dual 512-dim L2-normalized visual embeddings (`/base/Div_output_0` and `/expert/Div_output_0`) alongside original `scores` with `0.0000` numerical divergence.
2. **Calligraphic Residual Linear Adapter + Multi-Prototype Cosine Bank (`cursive_adapter.npz`)**: Trained on **108 Unicode Tangut characters / 210 historical cursive glyph specimens** (`2,100` brush, slant, dilation/erosion, and aspect-jitter calligraphic augmentations) combined with **774 printed/degraded woodblock negative controls** (`Tangut N4694` + `Noto Serif Tangut`).
3. **Confidence-Calibrated Cursive-vs-Printed Domain Gate**: Dynamically gates the residual fusion so printed/woodblock Tangut maintains **100.00% zero regression**, while cursive strokes are rescued cleanly across Top-1 to Top-24 candidates.

### Benchmarks (Strict Zero-Leakage LOOCV & Unseen Printed Holdout)

Evaluated via strict **Leave-One-Out Cross-Validation (LOOCV)** across all multi-form characters (zero augmentation leakage across folds) plus an unseen 387-sample printed/woodblock holdout ([`eval_reports/model_meta.json`](eval_reports/model_meta.json)):

| Evaluation Split | Samples | Baseline `mixocr-v4.9` | **`mixocr-v4.9-cursive-v1`** | Gain |
| --- | ---: | ---: | ---: | ---: |
| **Unseen Real Cursive Manuscripts (LOOCV · Top-1)** | 173 | 30.64% | **61.27%** | **+30.63 pts (2.00×)** |
| **Unseen Real Cursive Manuscripts (LOOCV · Top-5)** | 173 | 47.40% | **82.66%** | **+35.26 pts** |
| **Unseen Real Cursive Manuscripts (LOOCV · Top-10)** | 173 | 54.91% | **85.55%** | **+30.64 pts** |
| **Unseen Real Cursive Manuscripts (LOOCV · Top-24)** | 173 | 65.90% | **89.02%** | **+23.12 pts** |
| **Unseen Printed / Woodblock Holdout (Top-1)** | 387 | 100.00% | **100.00%** | **0.00% regression** |

- Mean domain gate score: **`0.9237`** on unseen cursive manuscripts vs. **`0.2365`** on printed woodblock controls.
- Adapter size: **`2.3 MB`** (`2,401,443` bytes).

### Quick Start

#### 1. Install Dependencies & Download Weights from Hugging Face Hub

```bash
pip install -r requirements.txt
python3 src/tangut_cursive_ocr/download_weights.py
```

This downloads `cursive_adapter.npz`, `glyph_embed.onnx`, `model_meta.json`, and `cursive_atlas.json` from [`XiajieGuo/vyutpatti-tangut-cursive-ocr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-cursive-ocr) into `~/.vyutpatti-flagrain/cursive-model/`.

#### 2. Run OCR Inference (`auto` / `cursive` / `off`)

```bash
# Auto mode: zero regression on woodblock prints, automatic cursive rescue
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode auto manuscript_page.png

# Dedicated cursive manuscript mode: for full cursive scrolls (e.g., Baisigou / Khara-Khoto)
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode cursive cursive_scroll.png

# Pure upstream baseline comparison
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode off page.png
```

#### 3. Reproduce Training & LOOCV from Scratch

```bash
python3 src/tangut_cursive_ocr/train_tangut_cursive_ocr.py
```

### Licensing & Scholarly Attribution

- **License**: **MIT License** (aligned with upstream FlagRain `tangut-mixocr` `mixocr-v4.9`).
- **Upstream & Scholarly Sources**:
  - FlagRain `tangut-mixocr` (`mixocr-v4.9`, MIT License)
  - Andrew West — BabelStone [Cursive Tangut Examples](https://www.babelstone.co.uk/Tangut/CursiveExamples.html) & [Cursive Tangut](https://www.babelstone.co.uk/Tangut/CursiveTangut.html)
  - Arakawa Shintaro & Ono Hiroko (2016), *Hàinián Xīnfǎ*; Kolokolov & Kyčanov (1966); Baisigou Square Pagoda manuscripts *(third-party reference plates are not redistributed in this repository; `train_tangut_cursive_ocr.py` fetches them on demand from upstream for reproducibility)*.

---

<a id="繁體中文"></a>
## 繁體中文

### 專案簡介

**`Vyutpatti-Tangut-Cursive-OCR`**（`mixocr-v4.9-cursive-v1`）是一個專門針對**西夏草書（Cursive Tangut）寫本**打造的輕量級（僅 **2.3 MB**）**零遺忘混合殘差 OCR 適配器**，建構於 MIT 授權的 FlagRain `tangut-mixocr`（`mixocr-v4.9`）ONNX 引擎之上，可直接在普通電腦 CPU 上毫秒級運行。

既有西夏文 OCR 模型在刻本楷書上表現良好，但遇到拜寺溝方塔草書卷、黑水城手寫草書殘片時辨識率大幅滑落。本專案在不對刻本楷書造成任何退化（`0.00%` 退化）的前提下，將未見真實草書寫本的 Top-1 辨識率直接翻倍。

### 核心架構

1. **無損雙嵌入 ONNX 補丁（`glyph_embed.onnx`）**：以純 Python Protobuf 補丁器（不需額外安裝 `onnx`）無損導出 `glyph.onnx` 的雙路 512 維 L2 歸一化視覺特徵（`/base/Div_output_0`、`/expert/Div_output_0`），與原版分數誤差為 `0.0000`。
2. **書法筆觸增強殘差適配器＋多原型餘弦庫（`cursive_adapter.npz`）**：基於 **108 個 Unicode 西夏字／210 筆真實歷史草書字例**（2,100 筆毛筆傾角、墨暈膨脹／侵蝕與長寬比擾動增強）搭配 **774 筆刻本退化負樣本**（`Tangut N4694`、`Noto Serif Tangut`）訓練 L2 正則化線性殘差層與多原型檢索庫。
3. **信心校準之草書／刻本領域閘控**：自動判別輸入字塊為草書寫本或刻本楷書（未見草書平均閘控分 **`0.9237`** vs 刻本 **`0.2365`**），確保刻本零遺忘、草書大幅救援。

### 評測成績（嚴格零洩漏留一交叉驗證 LOOCV ＋ 刻本留出對照）

完整數據見 [`eval_reports/model_meta.json`](eval_reports/model_meta.json)：

| 評測切分 | 樣本數 | 原版 `mixocr-v4.9` | **`mixocr-v4.9-cursive-v1`** | 增幅 |
| --- | ---: | ---: | ---: | ---: |
| **未見真實西夏草書寫本（LOOCV · Top-1）** | 173 | 30.64% | **61.27%** | **+30.63 個百分點（2.00×）** |
| **未見真實西夏草書寫本（LOOCV · Top-5）** | 173 | 47.40% | **82.66%** | **+35.26 個百分點** |
| **未見真實西夏草書寫本（LOOCV · Top-10）** | 173 | 54.91% | **85.55%** | **+30.64 個百分點** |
| **未見真實西夏草書寫本（LOOCV · Top-24）** | 173 | 65.90% | **89.02%** | **+23.12 個百分點** |
| **未見刻本／印本留出對照（Top-1）** | 387 | 100.00% | **100.00%** | **0.00% 退化（零遺忘）** |

### 快速使用

```bash
# 1. 安裝相依套件並從 Hugging Face 下載權重至 ~/.vyutpatti-flagrain/cursive-model/
pip install -r requirements.txt
python3 src/tangut_cursive_ocr/download_weights.py

# 2. 執行 OCR（支援 auto / cursive / off 三種模式）
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode auto manuscript_page.png
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode cursive cursive_scroll.png
```

---

## Repository Structure / 目錄結構

```text
vyutpatti-tangut-cursive-ocr/
├── README.md                                        # Bilingual docs / 中英文說明
├── LICENSE                                          # MIT License / 授權協議
├── CITATION.cff                                     # Citation metadata / 學術引用資訊
├── pyproject.toml                                   # Package config / 套件設定
├── requirements.txt                                 # Python dependencies / 相依套件
├── src/tangut_cursive_ocr/
│   ├── __init__.py
│   ├── download_weights.py                          # Download weights from Hugging Face Hub / 一鍵下載權重
│   ├── flagrain_cursive_ocr.py                      # Standalone OCR CLI runner / 獨立推論工具
│   └── train_tangut_cursive_ocr.py                  # Training, ONNX patcher & LOOCV / 訓練與評測腳本
└── eval_reports/
    └── model_meta.json                              # Full LOOCV & printed holdout metrics / 完整評測紀錄
```

## Related Projects & Contact / 相關專案與聯絡

- **Model Weights / 模型權重**：[`XiajieGuo/vyutpatti-tangut-cursive-ocr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-cursive-ocr)（Hugging Face Hub）
- **Companion Workbench / 配套工作台**：[`LeonieGUO/vyutpatti`](https://github.com/LeonieGUO/vyutpatti)
- **Tangut Native LLM / 西夏原生大模型**：[`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut)
- **Author / 作者**：Xiajie Guo（Universität Hamburg / 漢堡大學，[xiajie.guo@studium.uni-hamburg.de](mailto:xiajie.guo@studium.uni-hamburg.de)）
