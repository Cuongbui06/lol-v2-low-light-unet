"""Tăng sáng ảnh bằng checkpoint đã train.

Ví dụ:
    python predict.py --ckpt checkpoints/run_best_v2.pt \
        --input samples/low --output out --post

    # chỉ dùng UNet, không hậu xử lý
    python predict.py --ckpt checkpoints/run_best_v2.pt \
        --input samples/low --output out
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.lol_infer import enhance, imread_rgb  # noqa: E402
from src.lol_model import load_model  # noqa: E402
from src.postprocess import PostParams, postprocess  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# Console Windows thuong la cp1252: khong de Unicode trong duong dan lam crash.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/run_best_v2.pt",
                    help="Checkpoint .pt (mac dinh: checkpoints/run_best_v2.pt)")
    ap.add_argument("--input", required=True, help="File anh hoac thu muc")
    ap.add_argument("--output", required=True)
    ap.add_argument("--post", action="store_true", help="Bat hau xu ly Lop 2")
    ap.add_argument("--profile", default="",
                    help="Ten profile trong profiles.json (mac dinh: profile "
                         "default cua file, hien tai la 'contest')")
    ap.add_argument("--profiles", default="results/v2/profiles.json")
    ap.add_argument("--params", default="results/v2/postprocess_contest.json",
                    help="Fallback khi khong co profiles.json")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    params = PostParams()
    if args.post:
        prof_path = Path(args.profiles)
        if prof_path.exists():
            raw = json.loads(prof_path.read_text(encoding="utf-8"))
            key = args.profile or raw.get("default") or next(iter(raw["profiles"]))
            if key not in raw["profiles"]:
                raise SystemExit("Khong co profile '%s' (co: %s)"
                                 % (key, ", ".join(raw["profiles"])))
            params = PostParams(**raw["profiles"][key]["params"])
            print("Profile: %s" % key)
        else:
            pf = Path(args.params)
            if pf.exists():
                params = PostParams(**json.loads(pf.read_text(encoding="utf-8"))["params"])
                print(f"Post-process: {params.to_dict()}")
            else:
                print(f"Khong thay {pf}, dung tham so mac dinh")

    model, meta = load_model(args.ckpt, device=device)
    print(f"Checkpoint epoch {meta['epoch']} | val_loss {meta['val_loss']:.4f}")

    src = Path(args.input)
    dst = Path(args.output)
    dst.mkdir(parents=True, exist_ok=True)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"Khong co anh trong {src}")

    t0 = time.time()
    for i, f in enumerate(files, 1):
        img = imread_rgb(f)
        out = enhance(model, img, device=device)
        if args.post:
            out = postprocess(out, params)
        out_u8 = np.round(out * 255).astype(np.uint8)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR))
        if not ok:
            raise SystemExit("Khong ghi duoc anh: %s" % f.name)
        buf.tofile(str(dst / f"{f.stem}_enhanced.png"))
        print(f"  [{i}/{len(files)}] {f.name} -> {f.stem}_enhanced.png")

    print(f"Xong {len(files)} anh trong {time.time()-t0:.1f}s -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
