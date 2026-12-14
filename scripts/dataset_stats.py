"""Thống kê 4 chỉ số trên ảnh gốc (Low/Normal) để làm mốc tham chiếu.

Chạy: python scripts/dataset_stats.py [--data <thu_muc_Real_captured>]

Mặc định đọc data/Real_captured, hoặc thư mục trong biến môi trường LOLV2_DATA.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lol_infer import imread_rgb  # noqa: E402
from src.lol_metrics import metrics_np  # noqa: E402


def stats(folder: Path):
    vals = []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        img = imread_rgb(f).astype(np.float32) / 255.0
        vals.append(metrics_np(img))
    v = np.array(vals)
    return dict(MLI=float(v[:, 0].mean()), CI=float(v[:, 1].mean()),
                E=float(v[:, 2].mean()), AG=float(v[:, 3].mean()), n=len(v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get(
        "LOLV2_DATA", str(ROOT / "data" / "Real_captured")))
    base = Path(ap.parse_args().data)
    out = {}
    for split in ("Train", "Test"):
        for kind in ("Low", "Normal"):
            out[f"{split}/{kind}"] = stats(base / split / kind)
    print(json.dumps(out, indent=2))
