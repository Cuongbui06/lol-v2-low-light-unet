"""Sinh file .ipynb từ train_kaggle.py để upload thẳng lên Kaggle.

Notebook chỉ có MỘT ô code (phần hướng dẫn nằm trong comment) để tránh lỗi
dán nhầm ô markdown vào ô code.

Chạy: python kaggle/make_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "train_kaggle.py").read_text(encoding="utf-8")

header = """# ============================================================================
# LOL-v2 low-light enhancement - UNet (1 cell, chay tren Kaggle)
#
# Cach chay:
#   1. Add Input -> dataset private chua Real_captured (Low/Normal)
#   2. Settings -> Accelerator -> GPU T4 x2
#   3. Save Version -> Save & Run All (Commit)
#
# Script tu: nap du lieu -> train 120 epoch (early stop 30) -> danh gia Test
# Sua cau hinh o phan CONFIG ben duoi: BASE (32/48/64), EPOCHS, SMOKE.
# ============================================================================

"""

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
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = HERE / "train_lolv2.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Da ghi {out} ({out.stat().st_size/1024:.1f} KB), 1 cell code")
