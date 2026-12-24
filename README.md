<div align="center">

<h1>Vyutpatti-Tangut-Cursive-OCR</h1>

<p>
  <strong>Cursive &amp; Handwritten Tangut Optical Character Recognition Residual Model</strong><br />
  <strong>西夏草書與黑水城寫本光學字元辨識（OCR）殘差模型</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563eb" alt="License: MIT" /></a>
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-cursive-ocr"><img src="https://img.shields.io/badge/Hugging%20Face-Model%20Weights-ffd21e" alt="Hugging Face Model Weights" /></a>
  <img src="https://img.shields.io/badge/Coverage-505%20Tangut%20Chars%20(v2)-8b5cf6" alt="Coverage 505 Tangut Chars" />
  <img src="https://img.shields.io/badge/Unseen%20Khara--Khoto%205116-33.49%25%20%E2%86%92%2056.72%25-10b981" alt="Unseen Khara-Khoto 5116 33.49% to 56.72%" />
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

**`Vyutpatti-Tangut-Cursive-OCR`** (`mixocr-v4.9-cursive-v2`) is a domain-gated residual OCR adapter (`8.5 MB`) built on top of FlagRain's MIT-licensed `tangut-mixocr` (`mixocr-v4.9`) ONNX recognizer. It improves recognition accuracy on both **cursive (*caoshu*)** and **semi-cursive handwritten Khara-Khoto manuscripts** while maintaining `100.00%` zero-regression accuracy on printed/woodblock (*kaishu*) materials.

### Method

1. **Dual-Embedding ONNX Export (`glyph_embed.onnx`)**: A pure-Python protobuf patcher exposes the two 512-dimensional L2-normalized embedding layers (`/base/Div_output_0` and `/expert/Div_output_0`) from `glyph.onnx` alongside the original classification logits (`max_diff = 0.0000`).
2. **Residual Linear Adapter and Multi-Prototype Bank (`cursive_adapter.npz`)**:
   - **`v2` expansion (`505` Unicode Tangut characters, 4.68× wider than `v1`'s `108` characters)**: Trained on 210 historical cursive glyph specimens (BabelStone) combined with 2,986 aligned real handwritten specimens extracted from Khara-Khoto historical manuscripts (`Tang. 2892`, `Tang. 2546`, `Tang. 5116`; balanced to 2,643 core training specimens + 12,672 brush augmentations) and 1,965 printed/degraded negative controls (`Tangut N4694` and `Noto Serif Tangut`).
3. **Confidence- & Domain-Gated Fusion**: A logistic manuscript-vs-printed classifier modulates the residual fusion weight (`mean gate score = 0.9155` on unseen cursive and `0.9942` on unseen `Tang. 5116` vs. `0.2950` on printed controls), preventing unintended shifts on woodblock prints.

### Evaluation

Evaluated under three strict zero-leakage protocols ([`eval_reports/model_meta.json`](eval_reports/model_meta.json)):
1. **Leave-One-Manuscript-Out (Khara-Khoto Unseen Witness Holdout)**: Entire manuscripts (`Tang. 5116`, `848` glyphs; and `Tang. 2892`, `1,205` glyphs) held out completely during training.
2. **BabelStone Cursive LOOCV**: Strict Leave-One-Out Cross-Validation on all `173` multi-form cursive specimens (`71` characters) with zero augmentation leakage.
3. **Unseen Printed / Woodblock Holdout**: `982` unseen rendered/degraded woodblock glyphs across target and non-target characters.

| Evaluation Split | Samples | Baseline `mixocr-v4.9` | `mixocr-v4.9-cursive-v2` | Difference |
| --- | ---: | ---: | ---: | ---: |
| Unseen Khara-Khoto `Tang. 5116` (Leave-Witness-Out · Top-1) | 848 | 33.49% | **56.72%** | **+23.23 pts** |
| Unseen Khara-Khoto `Tang. 5116` (Top-5 / Top-24) | 848 | 52.48% / 69.81% | **76.53% / 85.73%** | **+24.05 / +15.92 pts** |
| Unseen Khara-Khoto `Tang. 2892` (Leave-Witness-Out · Top-1) | 1,205 | 68.38% | **79.92%** | **+11.54 pts** |
| Unseen Khara-Khoto `Tang. 2892` (Top-5 / Top-24) | 1,205 | 85.06% / 92.53% | **92.12% / 95.68%** | **+7.06 / +3.15 pts** |
| Unseen Cursive Manuscripts (BabelStone LOOCV · Top-1) | 173 | 30.64% | **57.80%** | **+27.16 pts** |
| Unseen Cursive Manuscripts (BabelStone LOOCV · Top-5 / Top-24) | 173 | 47.40% / 65.90% | **78.03% / 85.55%** | **+30.63 / +19.65 pts** |
| Unseen Printed / Woodblock Holdout (Top-1) | 982 | 100.00% | **100.00%** | **0.00 pts** |

### Usage

```bash
# 1. Install dependencies and download v2 weights from Hugging Face Hub
pip install -r requirements.txt
python3 src/tangut_cursive_ocr/download_weights.py

# 2. Run inference (`auto`: domain-gated; `cursive`: cursive-focused; `off`: upstream baseline)
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode auto page.png
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode cursive scroll.png
```

### Limitations

- Current cursive/handwritten adapter coverage spans **505 Unicode Tangut characters**; unseen characters outside this inventory fall back cleanly to the upstream `mixocr-v4.9` backbone.
- Recognition results on heavily abraded manuscripts or ligatured strokes require manual philological verification against primary witnesses.

### Licensing and Attribution

- **License**: MIT License (aligned with upstream `tangut-mixocr` `mixocr-v4.9`).
- **Sources**: Upstream `tangut-mixocr` (`mixocr-v4.9`, MIT); BabelStone [Cursive Tangut Examples](https://www.babelstone.co.uk/Tangut/CursiveExamples.html) & [Cursive Tangut](https://www.babelstone.co.uk/Tangut/CursiveTangut.html) (Andrew West); Arakawa Shintaro & Ono Hiroko (2016), *Hàinián Xīnfǎ*; Kolokolov & Kyčanov (1966); Baisigou Square Pagoda manuscripts; Khara-Khoto historical manuscripts (`Tang. 2892`, `Tang. 2546`, `Tang. 5116`). Third-party specimen images and historical manuscript scans are not redistributed in this repository; only numerical adapter weights are distributed.

---

<a id="繁體中文"></a>
## 繁體中文

### 專案簡介

**`Vyutpatti-Tangut-Cursive-OCR`**（`mixocr-v4.9-cursive-v2`）是基於 MIT 授權之 FlagRain `tangut-mixocr`（`mixocr-v4.9`）ONNX 辨識模型開發的西夏草書與寫本殘差適配器（`8.5 MB`），用於顯著提升西夏草書與黑水城行草寫本的辨識準確率，同時確保刻本楷書維持 `100.00%` 零退化表現。

### 方法說明

1. **雙路嵌入 ONNX 補丁（`glyph_embed.onnx`）**：透過純 Python Protobuf 腳本於 `glyph.onnx` 中匯出兩組 512 維 L2 歸一化視覺嵌入（`/base/Div_output_0` 與 `/expert/Div_output_0`），並與原輸出分數保持數值一致（`max_diff = 0.0000`）。
2. **殘差線性層與原型檢索庫（`cursive_adapter.npz`）**：`v2` 將覆蓋字集由 `v1` 的 `108` 字擴充 **4.68×** 至 **505 個 Unicode 西夏字**，整合 210 筆歷史草書字例與自黑水城歷史寫本（`Tang. 2892`、`Tang. 2546`、`Tang. 5116`）對齊擷取之 2,986 筆真實手寫字樣（經類別平衡後採 2,643 筆核心樣本與 12,672 筆筆觸增強），搭配 1,965 筆刻本退化負樣本共同訓練。
3. **領域閘控**：以寫本／刻本二元分類器調節殘差融合權重（未見草書平均閘控值 `0.9155`、未見 `Tang. 5116` 寫本 `0.9942`，刻本對照僅 `0.2950`），避免對刻本辨識造成干擾。

### 評測結果

執行三組嚴格零洩漏基準評測（完整數據見 [`eval_reports/model_meta.json`](eval_reports/model_meta.json)）：

| 評測切分 | 樣本數 | 原版 `mixocr-v4.9` | `mixocr-v4.9-cursive-v2` | 變化 |
| --- | ---: | ---: | ---: | ---: |
| 未見黑水城寫本 `Tang. 5116`（留一寫本交叉驗證 · Top-1） | 848 | 33.49% | **56.72%** | **+23.23 個百分點** |
| 未見黑水城寫本 `Tang. 5116`（Top-5 / Top-24） | 848 | 52.48% / 69.81% | **76.53% / 85.73%** | **+24.05 / +15.92 個百分點** |
| 未見黑水城寫本 `Tang. 2892`（留一寫本交叉驗證 · Top-1） | 1,205 | 68.38% | **79.92%** | **+11.54 個百分點** |
| 未見黑水城寫本 `Tang. 2892`（Top-5 / Top-24） | 1,205 | 85.06% / 92.53% | **92.12% / 95.68%** | **+7.06 / +3.15 個百分點** |
| 未見草書寫本（BabelStone LOOCV · Top-1） | 173 | 30.64% | **57.80%** | **+27.16 個百分點** |
| 未見草書寫本（BabelStone LOOCV · Top-5 / Top-24） | 173 | 47.40% / 65.90% | **78.03% / 85.55%** | **+30.63 / +19.65 個百分點** |
| 未見刻本留出對照（Top-1） | 982 | 100.00% | **100.00%** | **0.00 個百分點** |

### 使用方式

```bash
# 1. 安裝相依套件並自 Hugging Face Hub 下載 v2 權重至 ~/.vyutpatti-flagrain/cursive-model/
pip install -r requirements.txt
python3 src/tangut_cursive_ocr/download_weights.py

# 2. 執行辨識（auto：自動閘控；cursive：草書優先；off：原版基線）
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode auto page.png
python3 src/tangut_cursive_ocr/flagrain_cursive_ocr.py --cursive-mode cursive scroll.png
```

---

## Related Links & Contact / 相關連結與聯絡

- **Model Weights / 模型權重**：[`XiajieGuo/vyutpatti-tangut-cursive-ocr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-cursive-ocr)
- **Workbench / 配套工作台**：[`LeonieGUO/vyutpatti`](https://github.com/LeonieGUO/vyutpatti)
- **Tangut LLM / 西夏語語言模型**：[`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut)
- **Author / 作者**：Xiajie Guo（Universität Hamburg / 漢堡大學，[xiajie.guo@studium.uni-hamburg.de](mailto:xiajie.guo@studium.uni-hamburg.de)）
