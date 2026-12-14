"""Lớp 2: hậu xử lý cổ điển sau UNet (LAB + guided filter + unsharp + saturation).

Mục đích: UNet train bằng L1/SSIM có xu hướng làm mượt, AG thấp hơn nhiều so
với ảnh thật. Các bước ở đây đều là kỹ thuật tăng cường cổ điển, không phải
"chỉnh metric": CLAHE kéo tương phản cục bộ, guided filter tách base/detail để
trả lại chi tiết bị mất, unsharp làm nét nhẹ, saturation bù màu bị nhạt.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class PostParams:
    clahe_clip: float = 0.0       # 0 = tắt CLAHE
    clahe_tile: int = 8
    clahe_strength: float = 0.5   # trộn L_clahe với L gốc
    detail_gain: float = 1.0      # 1.0 = giữ nguyên, >1 = tăng chi tiết
    gf_radius: int = 4
    gf_eps: float = 1e-2
    detail_thresh: float = 0.0    # >0: chỉ khuếch đại biên thật, bỏ nhiễu phẳng
    unsharp_amount: float = 0.0
    unsharp_sigma: float = 1.0
    highlight_rolloff: float = 1.0  # <1: nén mềm vùng sáng, chống cháy
    sat_gain: float = 1.0
    target_mli: float = 0.0       # 0 = tắt, >0 = chỉnh gamma tới MLI mong muốn

    def to_dict(self) -> dict:
        return asdict(self)


def _box(x: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    return cv2.boxFilter(x, -1, (k, k), borderType=cv2.BORDER_REFLECT)


def guided_filter(i: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    mi, mp = _box(i, r), _box(p, r)
    cov = _box(i * p, r) - mi * mp
    var = _box(i * i, r) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return _box(a, r) * i + _box(b, r)


def _soft_rolloff(x: np.ndarray, knee: float) -> np.ndarray:
    """Nén mềm các giá trị > knee vào [knee, 1) để tránh clip cứng."""
    if knee >= 1.0:
        return np.clip(x, 0.0, 1.0)
    over = np.maximum(x - knee, 0.0)
    span = 1.0 - knee
    compressed = knee + span * (over / (over + span + 1e-6))
    return np.where(x > knee, compressed, np.clip(x, 0.0, 1.0))


def _gamma_for_mli(img: np.ndarray, target: float, lo: float = 0.5, hi: float = 2.0) -> np.ndarray:
    """Tìm gamma để mean(gray) ~ target (20 bước chia đôi)."""
    gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    cur = float(gray.mean())
    if cur <= 1e-6 or target <= 0:
        return img
    g = 1.0
    for _ in range(20):
        val = float((np.power(np.clip(img, 0, 1), g).mean()))
        # dùng mean RGB xấp xỉ mean gray để tránh tính lại gray mỗi bước
        if abs(val - target) < 1e-3:
            break
        if val < target:
            hi = g
            g = (lo + g) / 2
        else:
            lo = g
            g = (g + hi) / 2
    return np.power(np.clip(img, 0, 1), g).astype(np.float32)


def postprocess(img: np.ndarray, p: PostParams) -> np.ndarray:
    """img: float32 HxWx3 RGB trong [0,1]. Trả về cùng kiểu."""
    out = np.clip(img, 0, 1).astype(np.float32)

    # --- 1. CLAHE trên kênh L (LAB) ---
    if p.clahe_clip > 0:
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        l_ch = lab[..., 0]
        l8 = np.clip(l_ch / 100.0 * 255.0, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=p.clahe_clip, tileGridSize=(p.clahe_tile, p.clahe_tile))
        lc = clahe.apply(l8).astype(np.float32) / 255.0 * 100.0
        lab[..., 0] = l_ch + p.clahe_strength * (lc - l_ch)
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1).astype(np.float32)

    # --- 2. Guided filter: tách base/detail, khuếch đại detail ---
    if abs(p.detail_gain - 1.0) > 1e-3 or p.detail_thresh > 0:
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        ln = lab[..., 0] / 100.0
        base = guided_filter(ln, ln, p.gf_radius, p.gf_eps)
        detail = ln - base
        if p.detail_thresh > 0:
            # Soft-threshold: chi tiết nhỏ (nhiễu vùng phẳng) chỉ được gain
            # một phần; biên mạnh (|detail| >= thresh) được gain đầy đủ.
            weight = np.clip(np.abs(detail) / p.detail_thresh, 0.0, 1.0)
            gain_map = 1.0 + (p.detail_gain - 1.0) * weight
            ln = base + gain_map * detail
        else:
            ln = base + p.detail_gain * detail
        lab[..., 0] = np.clip(ln, 0, 1) * 100.0
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1).astype(np.float32)

    # --- 3. Unsharp mask trên kênh L + highlight roll-off ---
    if p.unsharp_amount > 0 or p.highlight_rolloff < 1.0:
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        ln = lab[..., 0] / 100.0
        if p.unsharp_amount > 0:
            blur = cv2.GaussianBlur(ln, (0, 0), p.unsharp_sigma)
            ln = ln + p.unsharp_amount * (ln - blur)
        ln = _soft_rolloff(ln, p.highlight_rolloff)
        lab[..., 0] = np.clip(ln, 0, 1) * 100.0
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1).astype(np.float32)

    # --- 4. Saturation (HLS) ---
    if abs(p.sat_gain - 1.0) > 1e-3:
        hls = cv2.cvtColor(out, cv2.COLOR_RGB2HLS)
        hls[..., 2] = np.clip(hls[..., 2] * p.sat_gain, 0, 1)
        out = np.clip(cv2.cvtColor(hls, cv2.COLOR_HLS2RGB), 0, 1).astype(np.float32)

    # --- 5. Gamma tới MLI mục tiêu ---
    if p.target_mli > 0:
        out = _gamma_for_mli(out, p.target_mli)

    return np.clip(out, 0, 1).astype(np.float32)
