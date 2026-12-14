"""4 chỉ số no-reference của cuộc thi + PSNR/SSIM để kiểm tra chất lượng.

Định nghĩa phải khớp tuyệt đối với Cell 2/4 của notebook Kaggle:
  gray = 0.299R + 0.587G + 0.114B, ảnh trong [0, 1]
  MLI  = mean(gray)
  CI   = std(gray)
  E    = -sum(p * log2(p)), histogram 256 bins trên [0, 1]
  AG   = mean(sqrt((dx^2 + dy^2) / 2)), sai phân tiến
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def to_gray(img: np.ndarray) -> np.ndarray:
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def metrics_np(img: np.ndarray) -> np.ndarray:
    """img: float32 HxWx3 trong [0, 1]. Trả về [MLI, CI, E, AG]."""
    g = to_gray(img)
    h, _ = np.histogram(g, bins=256, range=(0.0, 1.0))
    p = h.astype(np.float64)
    p = p / p.sum()
    p = p[p > 0]
    e = float(-(p * np.log2(p)).sum())
    dx = np.diff(g, axis=1)[:-1, :]
    dy = np.diff(g, axis=0)[:, :-1]
    ag = float(np.sqrt((dx * dx + dy * dy) / 2).mean())
    return np.array([g.mean(), g.std(), e, ag], dtype=np.float64)


def psnr_np(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(((pred - gt) ** 2).mean())
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def _win(ch: int, sz: int = 11, sg: float = 1.5) -> torch.Tensor:
    c = torch.arange(sz, dtype=torch.float32) - sz // 2
    g = torch.exp(-(c ** 2) / (2 * sg ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).expand(ch, 1, sz, sz).contiguous()


@torch.no_grad()
def ssim_torch(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """pred, gt: 1xCxHxW trong [0, 1]. SSIM gaussian 11x11, sigma 1.5, trung bình kênh."""
    w = _win(pred.shape[1]).to(pred.device)
    k = w.shape[0]
    pad = 11 // 2
    m1 = F.conv2d(pred, w, padding=pad, groups=k)
    m2 = F.conv2d(gt, w, padding=pad, groups=k)
    s1 = F.conv2d(pred * pred, w, padding=pad, groups=k) - m1 ** 2
    s2 = F.conv2d(gt * gt, w, padding=pad, groups=k) - m2 ** 2
    s12 = F.conv2d(pred * gt, w, padding=pad, groups=k) - m1 * m2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * m1 * m2 + c1) * (2 * s12 + c2)) / ((m1 ** 2 + m2 ** 2 + c1) * (s1 + s2 + c2))
    return float(ssim_map.mean().item())


_SSIM_KERNEL = None


def _gauss_kernel(sz: int = 11, sg: float = 1.5) -> np.ndarray:
    global _SSIM_KERNEL
    if _SSIM_KERNEL is None:
        c = np.arange(sz, dtype=np.float32) - sz // 2
        g = np.exp(-(c ** 2) / (2 * sg ** 2))
        g = g / g.sum()
        _SSIM_KERNEL = (g[:, None] @ g[None, :]).astype(np.float32)
    return _SSIM_KERNEL


def ssim_np(pred: np.ndarray, gt: np.ndarray) -> float:
    """SSIM nhanh bằng OpenCV, khớp với ssim_torch (zero padding như F.conv2d)."""
    import cv2

    c1, c2 = 0.01 ** 2, 0.03 ** 2

    def f(a):
        # Gaussian 11x11 sigma 1.5, zero padding giống F.conv2d(padding=5)
        return cv2.GaussianBlur(a, (11, 11), 1.5, borderType=cv2.BORDER_CONSTANT)

    vals = []
    for ch in range(pred.shape[2]):
        x = np.ascontiguousarray(pred[..., ch], dtype=np.float32)
        y = np.ascontiguousarray(gt[..., ch], dtype=np.float32)
        mx, my = f(x), f(y)
        sxx = f(x * x) - mx * mx
        syy = f(y * y) - my * my
        sxy = f(x * y) - mx * my
        m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
        vals.append(float(m.mean()))
    return float(np.mean(vals))


def clip_ratio(pred_u8: np.ndarray) -> float:
    """Tỉ lệ pixel bị kẹp ở 0 hoặc 255 (dấu hiệu cháy/đen mất chi tiết)."""
    return float(((pred_u8 <= 0) | (pred_u8 >= 255)).mean())


# Mean và population SD (ddof=0) của 5 baseline trong Bảng 1, trang 4,
# CuocThi_XLA_1.pdf: AWF, AGCWD, SDD, CLAHE, RRM (không tính Input).
# Kiểm chứng: áp công thức cho AWF ra zbar = 1.4477, khớp mốc 1.4479 của đề
# (sai khác do bảng in làm tròn 4 chữ số).
COMPETITION_STATS = {
    "MLI": (0.25346000, 0.04647772),
    "CI": (0.14870000, 0.04552419),
    "E": (6.67920000, 0.33038990),
    "AG": (0.05878000, 0.03246742),
}


def competition_z(metrics: dict) -> dict:
    """Trả về z từng chỉ số và zbar theo đúng công thức đề.

    metrics phải có MLI, CI, E, AG. Dùng dict thay vì np.ndarray để không
    phụ thuộc thứ tự cột.
    """
    z = {}
    for k, (mu, sd) in COMPETITION_STATS.items():
        z[f"z_{k}"] = float((metrics[k] - mu) / sd)
    z["zbar"] = float(sum(z.values()) / len(COMPETITION_STATS))
    return z
