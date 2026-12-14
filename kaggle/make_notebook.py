"""Sinh file .ipynb từ script trong kaggle/ để upload thẳng lên Kaggle.

Notebook chỉ có MỘT ô code (phần hướng dẫn nằm trong comment) để tránh lỗi
dán nhầm ô markdown vào ô code.

Chạy: python kaggle/make_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

JOBS = [
    ("train_kaggle.py", "train_lolv2.ipynb", """# ============================================================================
# LOL-v2 low-light enhancement - UNet v2 (1 cell, chay tren Kaggle)
#
# Cach chay:
#   1. Add Input -> dataset private chua Real_captured (Low/Normal)
#   2. Settings -> Accelerator -> GPU T4 x2
#   3. Save Version -> Save & Run All (Commit)
#
# Script tu: nap du lieu -> train 120 epoch (early stop 30) -> danh gia Test
# Sua cau hinh o phan CONFIG ben duoi: BASE (32/48/64), EPOCHS, SMOKE.
# ============================================================================

"""),
    ("train_v3.py", "train_lolv2_v3.ipynb", """# ============================================================================
# LOL-v2 low-light enhancement - UNet v3 (perceptual loss, 1 cell)
#
# Cach chay:
#   1. Add Input -> dataset chua Real_captured (Low/Normal)
#      + checkpoint v2 (run_best_v2.pt) neu muon fine-tune (khuyen nghi)
#   2. Settings -> Accelerator -> GPU T4, bat Internet (tai weight VGG16)
#   3. Save Version -> Save & Run All (Commit)
#
# v3 = fine-tune tu v2, crop 256, them perceptual (VGG16) + gradient + chroma
# loss de sua loi "anh mo, bac mau" cua v2. Chon checkpoint theo PSNR + 10*SSIM.
# Cau hinh o phan CONFIG: CROP, BATCH, EPOCHS, LR, LOL_VGG=0 neu offline.
# ============================================================================

"""),
]

nb_meta = {
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

for src_name, out_name, header in JOBS:
    src = (HERE / src_name).read_text(encoding="utf-8")
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": (header + src).splitlines(keepends=True),
            },
        ],
        **nb_meta,
    }
    out = HERE / out_name
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Da ghi {out} ({out.stat().st_size/1024:.1f} KB), 1 cell code")
