"""Suy luận: đọc ảnh, pad cho chia hết 16, chạy UNet, trả về ảnh float [0,1].

Ảnh lớn (cạnh dài > 3200 px) được chạy theo tile có chồng lấn và blend bằng
cửa sổ sin² để tránh tràn RAM và giảm vết nối. Ảnh nhỏ chạy một lần như cũ.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def imread_rgb(path) -> np.ndarray:
    """cv2.imread không đọc được path Unicode trên Windows -> dùng imdecode."""
    import cv2

    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def pad16(x: torch.Tensor):
    h, w = x.shape[-2:]
    ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


@torch.no_grad()
def _forward(model, img_u8: np.ndarray, device: str) -> np.ndarray:
    x = torch.from_numpy(np.ascontiguousarray(img_u8)).float().div(255)
    x = x.permute(2, 0, 1)[None].to(device)
    xp, h, w = pad16(x)
    y = model(xp)[:, :, :h, :w].clamp(0, 1)
    return y[0].permute(1, 2, 0).cpu().numpy()


def _starts(n: int, tile: int, step: int) -> list[int]:
    if n <= tile:
        return [0]
    starts = list(range(0, n - tile + 1, step))
    if starts[-1] != n - tile:
        starts.append(n - tile)
    return starts


def _window(n: int) -> np.ndarray:
    """Cửa sổ sin^2, khác 0 ở mép để không chia cho 0."""
    w = np.sin(np.linspace(0, np.pi, n, dtype=np.float32)) ** 2
    return np.clip(w, 1e-3, 1.0)


@torch.no_grad()
def enhance_tiled(
    model,
    img_u8: np.ndarray,
    device: str = "cpu",
    tile_size: int = 1536,
    overlap: int = 192,
) -> np.ndarray:
    h, w = img_u8.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.float32)
    wsum = np.zeros((h, w, 1), dtype=np.float32)

    step = max(1, tile_size - overlap)
    ys = _starts(h, tile_size, step)
    xs = _starts(w, tile_size, step)

    for y0 in ys:
        y1 = min(y0 + tile_size, h)
        for x0 in xs:
            x1 = min(x0 + tile_size, w)
            patch = img_u8[y0:y1, x0:x1]
            pred = _forward(model, patch, device)

            wy = _window(y1 - y0)[:, None, None]
            wx = _window(x1 - x0)[None, :, None]
            ww = wy * wx
            out[y0:y1, x0:x1] += pred * ww
            wsum[y0:y1, x0:x1] += ww

    return np.clip(out / np.maximum(wsum, 1e-8), 0, 1).astype(np.float32)


@torch.no_grad()
def enhance(
    model,
    img_u8: np.ndarray,
    device="cpu",
    *,
    tile_size: int = 1536,
    tile_overlap: int = 192,
    auto_tile_above: int = 3200,
) -> np.ndarray:
    """img_u8: HxWx3 uint8 RGB. Trả về HxWx3 float32 trong [0,1].

    Ảnh có cạnh dài > auto_tile_above sẽ được chạy theo tile; đặt
    auto_tile_above=0 để buộc chạy tile (dùng khi kiểm thử).
    """
    h, w = img_u8.shape[:2]
    if auto_tile_above <= 0 or max(h, w) > auto_tile_above:
        return enhance_tiled(model, img_u8, device, tile_size, tile_overlap)
    return _forward(model, img_u8, device)
