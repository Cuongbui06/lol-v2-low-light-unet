"""Kiến trúc UNet nhỏ cho bài toán tăng sáng ảnh thiếu sáng (LOL-v2).

Phải khớp 100% với Cell 2 của notebook Kaggle, nếu không sẽ không load được
`run_best.pt`.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        g = min(8, cout)
        self.b = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(g, cout),
            nn.SiLU(True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(g, cout),
            nn.SiLU(True),
        )

    def forward(self, x):
        return self.b(x)


class UNet(nn.Module):
    def __init__(self, base: int = 32, residual: bool = False):
        super().__init__()
        b = base
        self.residual = residual
        self.e1, self.e2 = DoubleConv(3, b), DoubleConv(b, b * 2)
        self.e3, self.e4 = DoubleConv(b * 2, b * 4), DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)

        self.u3 = nn.ConvTranspose2d(b * 8, b * 4, 2, 2)
        self.d3 = DoubleConv(b * 8, b * 4)
        self.u2 = nn.ConvTranspose2d(b * 4, b * 2, 2, 2)
        self.d2 = DoubleConv(b * 4, b * 2)
        self.u1 = nn.ConvTranspose2d(b * 2, b, 2, 2)
        self.d1 = DoubleConv(b * 2, b)
        self.out = nn.Conv2d(b, 3, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        x4 = self.e4(self.pool(x3))
        y3 = self.d3(torch.cat([self.u3(x4), x3], 1))
        y2 = self.d2(torch.cat([self.u2(y3), x2], 1))
        y1 = self.d1(torch.cat([self.u1(y2), x1], 1))
        if self.residual:
            # v3: dự đoán phần chênh cộng vào ảnh gốc, giữ cấu trúc đầu vào
            return torch.clamp(x + self.out(y1), 0.0, 1.0)
        return torch.sigmoid(self.out(y1))


def load_checkpoint(path, device="cpu"):
    """Load checkpoint, chấp nhận cả file có/không có numpy scalar."""
    try:
        ck = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        ck = torch.load(path, map_location=device, weights_only=False)
    return ck


def load_model(path, device="cpu"):
    ck = load_checkpoint(path, device=device)
    residual = bool(ck.get("residual", False))
    model = UNet(int(ck.get("base", 32)), residual=residual)
    model.load_state_dict(ck["model"])
    model.eval().to(device)
    meta = {
        "epoch": int(ck.get("epoch", -1)),
        "val_loss": float(ck.get("val_loss", float("nan"))),
        "base": int(ck.get("base", 32)),
        "residual": residual,
    }
    return model, meta
