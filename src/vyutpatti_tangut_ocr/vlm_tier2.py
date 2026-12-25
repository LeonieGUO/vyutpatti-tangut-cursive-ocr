#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v3.0 — Optional GPU Tier-2 VLM Engine (`vlm_tier2.py`).

Wraps `XiajieGuo/vyutpatti-tangut-vlm-ocr-3b` (Qwen2.5-VL-3B-Instruct adapted
on Tangut historical manuscripts & woodblocks) as an optional high-accuracy GPU
Tier-2 recognizer for severely damaged, blurred, or cursive manuscript lines.

Uses strictly lazy imports (`torch`, `transformers`) so pure-CPU ONNX users
incur zero PyTorch or GPU dependency overhead.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

DEFAULT_VLM_MODEL = "XiajieGuo/vyutpatti-tangut-vlm-ocr-3b"


class VyutpattiVLMTier2:
    """Optional GPU Vision-Language OCR backend (`Vyutpatti-Tangut-VLM-OCR-3B`)."""

    def __init__(
        self,
        model_id_or_path: str = DEFAULT_VLM_MODEL,
        *,
        device: Optional[str] = None,
        max_new_tokens: int = 128,
    ) -> None:
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "VyutpattiVLMTier2 requires optional GPU VLM dependencies.\n"
                "Install with: `pip install 'vyutpatti-tangut-ocr[vlm]'` (torch, transformers, accelerate)."
            ) from exc

        self._torch = torch
        self.max_new_tokens = int(max_new_tokens)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32

        self.processor = AutoProcessor.from_pretrained(model_id_or_path, trust_remote_code=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id_or_path,
            torch_dtype=dtype,
            device_map=self.device if self.device.startswith("cuda") else None,
            trust_remote_code=True,
        )
        if not self.device.startswith("cuda"):
            self.model.to(self.device)
        self.model.eval()

    def recognize_line(self, image: np.ndarray | Image.Image, *, draft_text: str = "") -> str:
        """Transcribe a historical Tangut manuscript line image (optionally proofreading a draft)."""
        torch = self._torch
        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
        if draft_text:
            prompt = (
                "Transcribe the Tangut characters in this historical manuscript image accurately. "
                f"Initial OCR draft (may contain errors): {draft_text}\n"
                "Output ONLY the corrected Unicode Tangut text."
            )
        else:
            prompt = (
                "Transcribe all Tangut characters in this historical manuscript image into exact Unicode Tangut. "
                "Output ONLY the transcribed Tangut text."
            )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_in], images=[pil_img], return_tensors="pt", padding=True).to(self.device)

        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(gen, skip_special_tokens=True).strip()
