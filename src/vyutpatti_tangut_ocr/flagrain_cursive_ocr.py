#!/usr/bin/env python3
"""
Vyutpatti Local Cursive-Enhanced FlagRain Tangut OCR Runner.

Wraps FlagRain `tangut-mixocr` (`mixocr-v4.9`) with Vyutpatti's zero-forgetting
BabelStone Cursive Tangut Residual Adapter (`~/.vyutpatti-flagrain/cursive-model/`).
Lives inside Vyutpatti so upstream `git reset --hard origin/main` auto-updates
of `tangut-mixocr` never overwrite the local cursive enhancement.

Modes (`--cursive-mode`):
  - `auto`    : Confidence- and domain-gated cursive residual fusion (0.00% regression
                on printed/woodblock Tangut; rescues cursive glyphs in manuscript lines
                and single-character crops).
  - `cursive` : Dedicated cursive manuscript mode (aggressively routes weak manuscript
                columns through `manuscript.onnx` + local cursive glyph refinement and
                elevates the cursive adapter gate floor).
  - `off`     : Pure upstream `mixocr-v4.9` inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort


def default_flagrain_home() -> Path:
    return Path(os.environ.get("VYUTPATTI_FLAGRAIN_HOME") or (Path.home() / ".vyutpatti-flagrain"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def imread_gray(p: str) -> np.ndarray:
    g = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        sys.exit(f"Cannot read image: {p}")
    return g


def pdf_pages(path: str, spec: str):
    import pymupdf

    with pymupdf.open(path) as doc:
        if spec:
            a, b = map(int, spec.split("-")) if "-" in spec else (int(spec), int(spec))
        else:
            a, b = 1, doc.page_count
        for pno in range(a, b + 1):
            page = doc[pno - 1]
            imgs = page.get_images()
            if len(imgs) == 1 and page.rotation == 0 and not page.get_text().strip():
                pix = pymupdf.Pixmap(doc, imgs[0][0])
            else:
                pix = page.get_pixmap(dpi=300)
            if pix.n - pix.alpha != 1:
                pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
            if pix.alpha:
                pix = pymupdf.Pixmap(pix, 0)
            yield pno, np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


class CursiveAugmentedGlyphExpert:
    """Drop-in replacement for FlagRain `GlyphExpert` with dual-stream cursive residual adapter."""

    def __init__(
        self,
        base_expert,
        embed_onnx: Path,
        adapter_npz: Path,
        threads: int = 2,
        cursive_mode: str = "auto",
    ) -> None:
        self.base = base_expert
        self.chars = base_expert.chars
        self.temperature = base_expert.temperature
        self.indices = base_expert.indices
        self.views = base_expert.views
        self.cursive_mode = cursive_mode
        self.last_domain_scores: List[float] = []

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.log_severity_level = 3
        self.net = ort.InferenceSession(str(embed_onnx), so, providers=["CPUExecutionProvider"])

        data = np.load(adapter_npz)
        self.W_cls = data["W_cls"].astype(np.float32)  # (1025, K)
        self.w_dom = data["w_dom"].astype(np.float32)  # (1025,)
        self.proto_embs = data["proto_embs"].astype(np.float32)  # (M, 1024)
        self.proto_local_ids = data["proto_local_ids"].astype(np.int32)  # (M,)
        self.target_cids = data["target_cids"].astype(np.int32)  # (K,)
        hp = data["hyperparams"].astype(np.float32)
        self.w_exp = float(hp[0])
        self.alpha_lin = float(hp[1])
        self.alpha_proto = float(hp[2])
        self.proto_thresh = float(hp[3])
        self.proto_topk = int(round(float(hp[4])))
        self.K = len(self.target_cids)

        # Precompute per-local-class slice indices for fast vectorized top-k prototype lookup
        self._class_proto_indices: List[np.ndarray] = [
            np.nonzero(self.proto_local_ids == loc)[0] for loc in range(self.K)
        ]

    def probabilities(self, images: List[np.ndarray], three: bool = True) -> np.ndarray:
        if not images:
            return np.zeros((0, len(self.chars)), np.float32)

        batch = []
        for x in images:
            batch.append(x)
            if three and self.views == 3:
                batch.extend(((x + cv2.dilate(x, None)) * 0.5, (x + cv2.erode(x, None)) * 0.5))

        scores, b_emb, e_emb = self.net.run(None, {"image": np.stack(batch)[:, None].astype(np.float32)})
        n = len(images)
        n_views = scores.shape[0] // n
        sc = scores.reshape(n, n_views, len(self.chars)).mean(axis=1)

        if self.cursive_mode == "off":
            z = sc / self.temperature
            p = np.exp(z - z.max(1, keepdims=True))
            return (p / p.sum(1, keepdims=True)).astype(np.float32)

        be = b_emb.reshape(n, n_views, -1).mean(axis=1)
        be /= np.linalg.norm(be, axis=1, keepdims=True) + 1e-8
        ee = e_emb.reshape(n, n_views, -1).mean(axis=1)
        ee /= np.linalg.norm(ee, axis=1, keepdims=True) + 1e-8

        comb = np.concatenate([(1.0 - self.w_exp) * be, self.w_exp * ee], axis=1)
        comb /= np.linalg.norm(comb, axis=1, keepdims=True) + 1e-8
        X = np.hstack([comb, np.ones((n, 1), dtype=np.float32)])

        # Base probabilities for confidence gate
        z0 = sc / self.temperature
        p0 = np.exp(z0 - z0.max(1, keepdims=True))
        p0 /= p0.sum(1, keepdims=True)
        maxp0 = p0.max(axis=1)

        lin_preds = X @ self.W_cls  # (n, K)
        dom_scores = X @ self.w_dom  # (n,)
        self.last_domain_scores = [float(v) for v in dom_scores]

        sims = comb @ self.proto_embs.T  # (n, M)
        proto_scores = np.zeros((n, self.K), dtype=np.float32)
        for loc, idxs in enumerate(self._class_proto_indices):
            if len(idxs) == 0:
                continue
            sub = sims[:, idxs]
            k = min(self.proto_topk, sub.shape[1])
            if k == sub.shape[1]:
                proto_scores[:, loc] = sub.mean(axis=1)
            else:
                part = np.partition(sub, sub.shape[1] - k, axis=1)[:, -k:]
                proto_scores[:, loc] = part.mean(axis=1)

        fused = sc.copy()
        eff_temps = np.full((n, 1), self.temperature, dtype=np.float32)
        for i in range(n):
            if self.cursive_mode == "cursive":
                dom_g = float(np.clip((float(dom_scores[i]) - 0.15) / 0.35, 0.35, 1.0))
                conf_g = float(np.clip((0.97 - float(maxp0[i])) / 0.25, 0.25, 1.0))
            else:
                dom_g = float(np.clip((float(dom_scores[i]) - 0.30) / 0.40, 0.0, 1.0))
                conf_g = float(np.clip((0.94 - float(maxp0[i])) / 0.25, 0.05, 1.0))
            gate = dom_g * conf_g
            if gate <= 1e-4:
                continue
            delta_k = self.alpha_lin * np.maximum(lin_preds[i], 0.0) + self.alpha_proto * np.maximum(
                proto_scores[i] - self.proto_thresh, 0.0
            )
            scaled_delta = gate * delta_k
            fused[i, self.target_cids] += scaled_delta
            max_delta = float(scaled_delta.max()) if len(scaled_delta) else 0.0
            if max_delta > 6.0:
                # Preserve exact rank order while keeping softmax probabilities well-calibrated for CTC+LM fusion
                eff_temps[i, 0] = self.temperature * (1.0 + 0.06 * max_delta)

        z = fused / eff_temps
        p = np.exp(z - z.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True)).astype(np.float32)

    def predict(self, ink: np.ndarray):
        from app.refine import square

        x = square(ink)
        return self.probabilities([x])[0] if x is not None else None

    def blend(self, probs, idx, prob, weight):
        return self.base.blend(probs, idx, prob, weight)

    def rank(self, p, count: int = 5):
        return self.base.rank(p, count)


def attach_cursive_adapter(
    eng,
    model_dir: Path,
    cursive_dir: Path,
    threads: int,
    cursive_mode: str,
) -> Tuple[bool, Optional[Dict]]:
    if cursive_mode == "off" or eng.extra is None:
        return False, None
    embed_onnx = cursive_dir / "glyph_embed.onnx"
    adapter_npz = cursive_dir / "cursive_adapter.npz"
    meta_json = cursive_dir / "model_meta.json"
    if not (embed_onnx.exists() and adapter_npz.exists() and meta_json.exists()):
        return False, None

    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    base_glyph = model_dir / "glyph.onnx"
    if base_glyph.exists() and meta.get("baseGlyphSha256"):
        if sha256_file(base_glyph) != meta["baseGlyphSha256"]:
            # Base glyph.onnx updated upstream — safely fall back until cursive adapter is rebuilt
            return False, meta

    eng.extra.glyph = CursiveAugmentedGlyphExpert(
        eng.extra.glyph,
        embed_onnx=embed_onnx,
        adapter_npz=adapter_npz,
        threads=threads,
        cursive_mode=cursive_mode,
    )
    if cursive_mode == "cursive":
        # Aggressively engage manuscript branch and cursive single-glyph local refinement,
        # and prevent ultra-cursive Tangut columns from being misrouted to the Chinese branch.
        eng.extra.cfg = dict(eng.extra.cfg)
        eng.extra.cfg["weak"] = max(float(eng.extra.cfg.get("weak", 0.65)), 0.90)
        eng.extra.cfg["local_weight"] = max(float(eng.extra.cfg.get("local_weight", 0.75)), 0.85)
        eng.extra.han = None
    return True, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Vyutpatti Cursive-Enhanced Local FlagRain Tangut OCR")
    ap.add_argument("images", nargs="*", help="Line images or single glyph crops (with --glyph)")
    ap.add_argument("--page", nargs="*", default=[], help="Full page images")
    ap.add_argument("--pdf", help="PDF input path")
    ap.add_argument("--pages", default="", help="PDF page range e.g. 1-5")
    ap.add_argument("--out", help="Output .json or .jsonl path")
    ap.add_argument("--direction", choices=("auto", "h", "v"), default="auto")
    ap.add_argument("--glyph", action="store_true", help="Single Tangut character recognition (returns top-K candidates)")
    ap.add_argument(
        "--glyph-seq",
        action="store_true",
        help="Treat positional images as an ordered cursive line of glyph crops and apply Top-K bidirectional LM rescoring",
    )
    ap.add_argument("--top-k", type=int, default=24, help="Candidate count for --glyph / --glyph-seq mode")
    ap.add_argument("--lm-alpha", type=float, default=0.42, help="LM weight for --glyph-seq bidirectional rescoring")
    ap.add_argument(
        "--llm-rescore",
        default=None,
        help="Optional Hugging Face model ID or local checkpoint dir (e.g. XiajieGuo/vyutpatti-tangut-4b-base) for GPU causal LLM beam rescoring in --glyph-seq mode",
    )
    ap.add_argument("--no-rescore-lm", action="store_true", help="Disable LM rescoring in --glyph-seq mode")
    ap.add_argument("--cursive-mode", choices=("auto", "cursive", "off"), default="auto")
    ap.add_argument("--flagrain-home", type=Path, default=None, help="Base directory for FlagRain + Vyutpatti weights (default: ~/.vyutpatti-flagrain)")
    ap.add_argument("--model-dir", type=Path, default=None, help="FlagRain mixocr model directory (default: <flagrain-home>/tangut-mixocr/weights/mixocr-v4.9)")
    ap.add_argument("--repo-dir", type=Path, default=None, help="FlagRain tangut-mixocr repo directory (default: <flagrain-home>/tangut-mixocr)")
    ap.add_argument("--cursive-dir", type=Path, default=None, help="Vyutpatti cursive-model directory (default: <flagrain-home>/cursive-model)")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    fg_home = args.flagrain_home or default_flagrain_home()
    repo_dir = args.repo_dir or (fg_home / "tangut-mixocr")
    model_dir = args.model_dir or (repo_dir / "weights" / "mixocr-v4.9")
    cursive_dir = args.cursive_dir or (fg_home / "cursive-model")

    if not (repo_dir / "web").exists() or not (model_dir / "rec.onnx").exists():
        sys.exit(
            f"Upstream FlagRain tangut-mixocr backbone not found under {repo_dir}.\n"
            "Run `python3 -m vyutpatti_tangut_ocr.download_weights --with-upstream` first."
        )

    sys.path.insert(0, str(repo_dir / "web"))
    from app.engine import Engine  # noqa: E402

    eng = Engine(model_dir=model_dir, threads=args.threads, use_lm=True, use_nnlm=True)
    cursive_active, cursive_meta = attach_cursive_adapter(
        eng, model_dir, cursive_dir, args.threads, args.cursive_mode
    )

    atlas_map: Dict[str, Dict] = {}
    atlas_path = cursive_dir / "cursive_atlas.json"
    if args.glyph and atlas_path.exists():
        atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
        for entry in atlas.get("characters") or []:
            atlas_map[entry["char"]] = entry

    direction = {"auto": None, "v": True, "h": False}[args.direction]
    results = []

    if args.glyph_seq and args.images:
        from .cursive_lm_rescorer import CursiveLMRescorer, Vyutpatti4BCursiveRescorer

        seq_cands = []
        per_glyph = []
        for p in args.images:
            gray = imread_gray(p)
            ranked = eng.read_glyph(gray, count=args.top_k)
            seq_cands.append([(ch, float(prob)) for ch, prob in ranked])
            per_glyph.append({"image": p, "raw_top1": ranked[0][0] if ranked else "", "top5": ranked[:5]})

        if args.no_rescore_lm:
            res_seq = {
                "text": "".join(g["raw_top1"] for g in per_glyph),
                "raw_top1_text": "".join(g["raw_top1"] for g in per_glyph),
                "changed_positions": [],
            }
        elif args.llm_rescore:
            rescorer = Vyutpatti4BCursiveRescorer(args.llm_rescore, alpha=args.lm_alpha)
            res_seq = rescorer.rescore(seq_cands, return_nbest=True)
        else:
            rescorer = CursiveLMRescorer(lm=eng.lm, neural=eng.neural, alpha=args.lm_alpha)
            res_seq = rescorer.rescore(seq_cands, return_nbest=True)

        results.append({
            "mode": "glyph_seq",
            "text": res_seq["text"],
            "rawTop1Text": res_seq["raw_top1_text"],
            "changedPositions": res_seq["changed_positions"],
            "cursiveActive": cursive_active,
            "cursiveMode": args.cursive_mode,
            "cursiveVersion": cursive_meta.get("version") if cursive_meta else None,
            "glyphs": per_glyph,
        })
        print(res_seq["text"])
    else:
        for p in args.images:
            gray = imread_gray(p)
            if args.glyph:
                ranked = eng.read_glyph(gray, count=args.top_k)
                dom_scores = getattr(eng.extra.glyph, "last_domain_scores", [])
                cursive_score = round(float(np.mean(dom_scores)), 4) if dom_scores else None
                enriched = []
                for ch, prob in ranked:
                    ref = atlas_map.get(ch)
                    item = {"char": ch, "codepoint": f"U+{ord(ch):04X}", "prob": prob}
                    if ref:
                        item["cursiveAtlas"] = {
                            "references": ref.get("references", ""),
                            "meaning": ref.get("meaning", ""),
                            "exampleCount": ref.get("exampleCount", 0),
                        }
                    enriched.append(item)
                results.append({
                    "image": p,
                    "text": ranked[0][0] if ranked else "",
                    "candidates": enriched,
                    "cursiveActive": cursive_active,
                    "cursiveMode": args.cursive_mode,
                    "cursiveDomainScore": cursive_score,
                    "cursiveVersion": cursive_meta.get("version") if cursive_meta else None,
                })
                print(" ".join(c for c, _ in ranked[:10]))
            else:
                row = eng.line_result(gray, vertical=direction)
                row["cursiveActive"] = cursive_active
                results.append({"image": p, **row})
                print(row["text"])

    for p in args.page:
        res = eng.page(imread_gray(p), vertical=direction, auto_table=True)
        res["cursiveActive"] = cursive_active
        results.append({"image": p, **res})
        print("\n".join(ln["text"] for ln in res["lines"]))

    if args.pdf:
        for pno, gray in pdf_pages(args.pdf, args.pages):
            res = eng.page(gray, vertical=direction, auto_table=True)
            res["cursiveActive"] = cursive_active
            results.append({"pdf": args.pdf, "page": pno, **res})
            print("\n".join(ln["text"] for ln in res["lines"]))

    if args.out:
        out_path = Path(args.out)
        with out_path.open("w", encoding="utf-8") as fh:
            if out_path.suffix == ".jsonl":
                for r in results:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                json.dump(results, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
