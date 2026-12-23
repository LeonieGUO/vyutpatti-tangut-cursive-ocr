<div align="center">

<h1>Vyutpatti-Tangut-Cursive-OCR</h1>

<p>
  <strong>Cursive Tangut Residual OCR Adapter for <code>tangut-mixocr</code> (<code>mixocr-v4.9</code>)</strong><br />
  <strong>基於 <code>tangut-mixocr</code>（<code>mixocr-v4.9</code>）之西夏草書 OCR 殘差適配器</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563eb" alt="License: MIT" /></a>
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-cursive-ocr"><img src="https://img.shields.io/badge/Hugging%20Face-Model%20Weights-ffd21e" alt="Hugging Face Model Weights" /></a>
  <img src="https://img.shields.io/badge/LOOCV%20Top--1-30.64%25%20%E2%86%92%2061.27%25-10b981" alt="LOOCV Top-1 30.64% to 61.27%" />
  <img src="https://img.shields.io/badge/Printed%20Holdout-100.00%25-64748b" alt="Printed Holdout 100.00%" />
</p>

<p>
  <a href="#english"><strong>English</strong></a> | <a href="#繁體中文"><strong>繁體中文</strong></a> | <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-cursive-ocr"><strong>Hugging Face Weights</strong></a>
</p>

</div>

---

<a id="english"></a>
## English

### Overview

**`Vyutpatti-Tangut-Cursive-OCR`** (`mixocr-v4.9-cursive-v1`) is a domain-gated residual OCR adapter (`2.3 MB`) built on top of FlagRain's MIT-licensed `tangut-mixocr` (`mixocr-v4.9`) ONNX recognizer. It is designed to improve recognition accuracy on cursive Tangut (*caoshu*) manuscripts while preserving baseline performance on printed and woodblock (*kaishu*) materials.

### Method

1. **Dual-Embedding ONNX Export (`glyph_embed.onnx`)**: A Python protobuf patcher exposes the two 512-dimensional L2-normalized embedding layers (`/base/Div_output_0` and `/expert/Div_output_0`) from `glyph.onnx` alongside the original classification logits (`max_diff = 0.0000`).
2. **Residual Linear Adapter and Prototype Bank (`cursive_adapter.npz`)**: Trained on 210 historical cursive glyph specimens covering 108 Unicode Tangut characters (expanded with 2,100 geometric/brush augmentations) together with 774 printed and degraded negative controls rendered from `Tangut N4694` and `Noto Serif Tangut`.
3. **Domain Gate**: A logistic cursive-vs-printed classifier modulates the residual fusion weight (`mean gate score = 0.9237` on unseen cursive specimens vs. `0.2365` on printed controls), limiting unintended shifts on printed characters.

### Evaluation

All multi-form characters (`71` characters, `173` specimens) are evaluated under strict **Leave-One-Out Cross-Validation (LOOCV)** with no augmentation leakage across folds, alongside a `387`-sample unseen printed holdout ([`eval_reports/model_meta.json`](eval_reports/model_meta.json)):

| Evaluation Split | Samples | Baseline `mixocr-v4.9` | `mixocr-v4.9-cursive-v1` | Difference |
| --- | ---: | ---: | ---: | ---: |
| Unseen Cursive Manuscripts (LOOCV · Top-1) | 173 | 30.64% | **61.27%** | +30.63 pts |
| Unseen Cursive Manuscripts (LOOCV · Top-5) | 173 | 47.40% | **82.66%** | +35.26 pts |
| Unseen Cursive Manuscripts (LOOCV · Top-10) | 173 | 54.91% | **85.55%** | +30.64 pts |
| Unseen Cursive Manuscripts (LOOCV · Top-24) | 173 | 65.90% | **89.02%** | +23.12 pts |
| Unseen Printed / Woodblock Holdout (Top-1) | 387 | 100.00% | **100.00%** | 0.00 pts |

### Usage

```bash
# 1. Install dependencies and download weights from Hugging Face Hub
pip install -r requirements.txt
python3 src/tangut_cursive_ocr/download_weights.py

# 2. Run inference (`auto`: domain-gated; `cursive`: cursive-focused; `off`: upstream baseline)
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode auto page.png
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode cursive scroll.png

# 3. Reproduce training and LOOCV evaluation
python3 src/tangut_cursive_ocr/train_tangut_cursive_ocr.py
```

### Limitations

- Current cursive training coverage is restricted to **108 Unicode Tangut characters** (`210` attested specimens); unseen characters outside this inventory rely on the upstream `mixocr-v4.9` backbone.
- Recognition results on heavily abraded manuscripts or ligatured strokes require manual philological verification against primary witnesses.

### Licensing and Attribution

- **License**: MIT License (aligned with upstream `tangut-mixocr` `mixocr-v4.9`).
- **Sources**: Upstream `tangut-mixocr` (`mixocr-v4.9`, MIT); BabelStone [Cursive Tangut Examples](https://www.babelstone.co.uk/Tangut/CursiveExamples.html) & [Cursive Tangut](https://www.babelstone.co.uk/Tangut/CursiveTangut.html) (Andrew West); Arakawa Shintaro & Ono Hiroko (2016), *Hàinián Xīnfǎ*; Kolokolov & Kyčanov (1966); Baisigou Square Pagoda manuscripts. Third-party specimen images are not redistributed in this repository; `train_tangut_cursive_ocr.py` fetches them directly from upstream.

---

<a id="繁體中文"></a>
## 繁體中文

### 專案簡介

**`Vyutpatti-Tangut-Cursive-OCR`**（`mixocr-v4.9-cursive-v1`）是基於 MIT 授權之 FlagRain `tangut-mixocr`（`mixocr-v4.9`）ONNX 辨識模型開發的西夏草書殘差適配器（`2.3 MB`），用於提升西夏草書寫本的辨識準確率，同時維持刻本楷書原有的基準表現。

### 方法說明

1. **雙路嵌入 ONNX 補丁（`glyph_embed.onnx`）**：透過純 Python Protobuf 腳本於 `glyph.onnx` 中匯出兩組 512 維 L2 歸一化視覺嵌入（`/base/Div_output_0` 與 `/expert/Div_output_0`），並與原輸出分數保持數值一致（`max_diff = 0.0000`）。
2. **殘差線性層與原型檢索庫（`cursive_adapter.npz`）**：使用 108 個 Unicode 西夏字、210 筆歷史草書字例（輔以 2,100 筆幾何與筆觸增強）以及 774 筆刻本退化負樣本（`Tangut N4694` 與 `Noto Serif Tangut`）進行訓練。
3. **領域閘控**：以草書／刻本二元分類器調節殘差融合權重（未見草書平均閘控值 `0.9237`，刻本對照 `0.2365`），避免對刻本辨識造成干擾。

### 評測結果

對全部多異體字例（`71` 字、`173` 筆樣本）執行嚴格**留一交叉驗證（LOOCV，折間無增強資料洩漏）**，並另以 `387` 筆未見刻本樣本作為對照（完整數據見 [`eval_reports/model_meta.json`](eval_reports/model_meta.json)）：

| 評測切分 | 樣本數 | 原版 `mixocr-v4.9` | `mixocr-v4.9-cursive-v1` | 變化 |
| --- | ---: | ---: | ---: | ---: |
| 未見草書寫本（LOOCV · Top-1） | 173 | 30.64% | **61.27%** | +30.63 個百分點 |
| 未見草書寫本（LOOCV · Top-5） | 173 | 47.40% | **82.66%** | +35.26 個百分點 |
| 未見草書寫本（LOOCV · Top-10） | 173 | 54.91% | **85.55%** | +30.64 個百分點 |
| 未見草書寫本（LOOCV · Top-24） | 173 | 65.90% | **89.02%** | +23.12 個百分點 |
| 未見刻本留出對照（Top-1） | 387 | 100.00% | **100.00%** | 0.00 個百分點 |

### 使用方式

```bash
# 1. 安裝相依套件並自 Hugging Face Hub 下載權重至 ~/.vyutpatti-flagrain/cursive-model/
pip install -r requirements.txt
python3 src/tangut_cursive_ocr/download_weights.py

# 2. 執行辨識（auto：自動閘控；cursive：草書優先；off：原版基線）
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode auto page.png
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode cursive scroll.png
```

### 使用限制

- 現有草書訓練字例涵蓋 **108 個 Unicode 西夏字**（`210` 筆歷史樣本）；未涵蓋字形仍主要依賴上游 `mixocr-v4.9` 模型。
- 面對嚴重殘損或連筆草書寫本，辨識結果仍須對照原件圖版進行人工校核。

---

## Repository Structure / 目錄結構

```text
vyutpatti-tangut-cursive-ocr/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── requirements.txt
├── src/tangut_cursive_ocr/
│   ├── __init__.py
│   ├── download_weights.py
│   ├── flagrain_cursive_ocr.py
│   └── train_tangut_cursive_ocr.py
└── eval_reports/
    └── model_meta.json
```

## Related Links & Contact / 相關連結與聯絡

- **Model Weights / 模型權重**：[`XiajieGuo/vyutpatti-tangut-cursive-ocr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-cursive-ocr)
- **Workbench / 配套工作台**：[`LeonieGUO/vyutpatti`](https://github.com/LeonieGUO/vyutpatti)
- **Tangut LLM / 西夏語語言模型**：[`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut)
- **Author / 作者**：Xiajie Guo（Universität Hamburg / 漢堡大學，[xiajie.guo@studium.uni-hamburg.de](mailto:xiajie.guo@studium.uni-hamburg.de)）
