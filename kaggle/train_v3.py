"""Train v3: UNet BASE=48, residual output, perceptual loss (VGG16) + gradient + chroma.

Mục tiêu: sửa điểm yếu thị giác của v2 (ảnh mờ, bạc màu, mất texture, quá sáng) —
v2 tối ưu L1/SSIM nên hội tụ về "trung bình", nhìn như có sương mù. v3 thay đổi:

    - BASE=48 (4.3M tham số) thay vì 32: bottleneck rộng hơn, giữ nhiều thông tin hơn
    - residual output: pred = clamp(x + out(y1), 0, 1); lớp out zero-init để lúc đầu
      model đúng bằng ảnh gốc, học phần "cần thêm" thay vì vẽ lại toàn ảnh
    - pretrain Synthetic 900 cặp 384x384 (mặc định 8 epoch) rồi mới fine-tune
      Real_captured (620 train / 69 val, seed 827)
    - loss: L1 + SSIM + perceptual VGG16 + Sobel + chroma (0.30) + AG (0.20)
      + MLI (0.06); KHÔNG dùng adversarial loss (GAN bịa texture, giảm thông tin thật)
    - crop 256, batch 4 (vừa GPU T4), fp32 (T4 + GroupNorm + fp16 = NaN)
    - chọn checkpoint theo PSNR + 10*SSIM trên validation; đo thêm LPIPS ở Test
      nếu có package `lpips` (chỉ để báo cáo, không dùng chọn checkpoint)

Lưu ý: checkpoint v2 là BASE=32 nên KHÔNG nạp chung shape với BASE=48. Script tự
kiểm tra shape: nếu không khớp (hoặc tìm thấy Synthetic) thì train từ đầu trên
pretrain Synthetic. Với BASE=32 (LOL_BASE=32), script vẫn nạp được encoder/decoder
v2 và để lớp out zero-init để bắt đầu residual đúng nghĩa.

Cách dùng trên Kaggle:
  1. Add Input: dataset chứa Real_captured (Low/Normal), Synthetic (Low/Normal,
     tuỳ chọn nhưng khuyến nghị cho pretrain).
  2. Accelerator: GPU T4. Bật Internet để tải weight VGG16.
  3. Mở kaggle/train_lolv2_v3.ipynb, Run All.

Chạy local (CPU rất chậm, chỉ nên dùng SMOKE=1 để kiểm tra):
  $env:LOL_SMOKE="1"; $env:LOL_PRE_EPOCHS="1"; $env:LOL_EPOCHS="2";
  $env:LOL_CROP="128"; $env:LOL_BATCH="2"; python kaggle/train_v3.py
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================ CONFIG ============================
SEED = 827
CROP = int(os.environ.get("LOL_CROP", "256"))
BATCH = int(os.environ.get("LOL_BATCH", "4"))
EPOCHS = int(os.environ.get("LOL_EPOCHS", "40"))
LR = float(os.environ.get("LOL_LR", "3e-5"))
LR_MIN = 1e-6
WD = 1e-4
BASE = int(os.environ.get("LOL_BASE", "48"))
RESIDUAL = os.environ.get("LOL_RESIDUAL", "1") == "1"
PRE_EPOCHS = int(os.environ.get("LOL_PRE_EPOCHS", "8"))
PRE_LR = float(os.environ.get("LOL_PRE_LR", "1e-4"))
PRE_BATCH = int(os.environ.get("LOL_PRE_BATCH", str(BATCH)))
PATIENCE = 12
AMP = False                     # T4 + GroupNorm + fp16 = NaN (xem v2)
CLIP = 1.0
SMOKE = os.environ.get("LOL_SMOKE", "0") == "1"
RUN_TEST = True
USE_LOCAL_COPY = True
TAG = "v3"

# Trọng số loss: L1 dẫn dắt độ sáng; chroma/MLI tăng so với bản nháp để chống
# bạc màu và quá sáng; perceptual/Sobel thêm texture; AG anchor giữ độ sắc nét.
W_L1 = 1.00
W_SSIM = 0.25
W_PERC = 0.08
W_GRAD = 0.05
W_CHROMA = 0.30
W_AG = 0.20
W_MLI = 0.06

USE_VGG = os.environ.get("LOL_VGG", "1") == "1"
USE_LPIPS = os.environ.get("LOL_LPIPS", "1") == "1"

COMP_STATS = {  # mean, population SD của 5 baseline trong đề (giống src/lol_metrics.py)
    "MLI": (0.25346000, 0.04647772),
    "CI": (0.14870000, 0.04552419),
    "E": (6.67920000, 0.33038990),
    "AG": (0.05878000, 0.03246742),
}

WORK = Path("/kaggle/working") if Path("/kaggle").exists() else Path(".")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# ================================================================


def key_of(name: str):
    m = re.findall(r"\d+", Path(name).stem)
    return m[-1] if m else None


def _pair_dirs(low_dir: Path, normal_dir: Path):
    """Ghép cặp Low/Normal: ưu tiên trùng tên file; fallback theo số cuối tên."""
    if not low_dir.is_dir() or not normal_dir.is_dir():
        return []
    lows = sorted(f for f in low_dir.iterdir() if f.is_file())
    normals = sorted(f for f in normal_dir.iterdir() if f.is_file())
    by_stem = {f.stem: f for f in normals}
    exact = [(f, by_stem[f.stem]) for f in lows if f.stem in by_stem]
    if exact and len(exact) >= max(1, len(lows) // 2):
        return exact
    by_key = {key_of(f.name): f for f in normals if key_of(f.name)}
    return [(f, by_key[key_of(f.name)]) for f in lows if key_of(f.name) in by_key]


def find_split_root() -> Path:
    cands = list(Path("/kaggle/input").rglob("Real_captured")) if Path("/kaggle/input").exists() else []
    env_root = os.environ.get("LOLV2_DATA")
    if env_root:
        cands.append(Path(env_root))
    cands += [Path("data/Real_captured"), Path("../data/Real_captured")]
    for c in cands:
        if (c / "Train" / "Low").is_dir() and (c / "Train" / "Normal").is_dir():
            return c
    raise SystemExit("Khong tim thay Real_captured/Train/{Low,Normal}")


def find_synthetic_root(real_root: Path) -> Path | None:
    """Tìm thư mục Synthetic (Train/{Low,Normal}) cho pretrain."""
    cands = list(Path("/kaggle/input").rglob("Synthetic")) if Path("/kaggle/input").exists() else []
    env_root = os.environ.get("LOLV2_SYNTHETIC")
    if env_root:
        cands.insert(0, Path(env_root))
    cands += [real_root.parent / "Synthetic", Path("data/Synthetic"), Path("../data/Synthetic")]
    for c in cands:
        if (c / "Train" / "Low").is_dir() and (c / "Train" / "Normal").is_dir():
            return c
    return None


def find_v2_ckpt() -> Path | None:
    """Tìm checkpoint v2 để fine-tune (chỉ dùng khi BASE khớp và không pretrain)."""
    env = os.environ.get("LOL_V2_CKPT")
    cands = [Path(env)] if env else []
    if Path("/kaggle/input").exists():
        cands += list(Path("/kaggle/input").rglob("run_best_v2.pt"))
    cands += [Path("checkpoints/run_best_v2.pt"), Path("../checkpoints/run_best_v2.pt")]
    for c in cands:
        if c.is_file():
            return c
    return None


def collect_pairs(root: Path, splits=("Train", "Test")):
    out = {}
    for split in splits:
        pairs = _pair_dirs(root / split / "Low", root / split / "Normal")
        if pairs:
            out[split] = pairs
    return out


def localize(root: Path) -> Path:
    if not USE_LOCAL_COPY or not str(root).startswith("/kaggle/input"):
        return root
    dst = WORK / "data" / root.name
    if not dst.exists():
        import shutil

        t0 = time.time()
        shutil.copytree(root, dst)
        print(f"Copy dataset -> {dst} ({time.time()-t0:.0f}s)")
    return dst


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        g = min(8, cout)
        self.b = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(g, cout), nn.SiLU(True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(g, cout), nn.SiLU(True))

    def forward(self, x):
        return self.b(x)


class UNet(nn.Module):
    def __init__(self, base=48, residual=True):
        super().__init__()
        b = base
        self.residual = residual
        self.e1, self.e2 = DoubleConv(3, b), DoubleConv(b, b * 2)
        self.e3, self.e4 = DoubleConv(b * 2, b * 4), DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)
        self.u3, self.d3 = nn.ConvTranspose2d(b * 8, b * 4, 2, 2), DoubleConv(b * 8, b * 4)
        self.u2, self.d2 = nn.ConvTranspose2d(b * 4, b * 2, 2, 2), DoubleConv(b * 4, b * 2)
        self.u1, self.d1 = nn.ConvTranspose2d(b * 2, b, 2, 2), DoubleConv(b * 2, b)
        self.out = nn.Conv2d(b, 3, 1)
        if residual:
            # Khởi đầu đúng bằng ảnh gốc: model học phần chênh (delta) cần thêm.
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        x4 = self.e4(self.pool(x3))
        y3 = self.d3(torch.cat([self.u3(x4), x3], 1))
        y2 = self.d2(torch.cat([self.u2(y3), x2], 1))
        y1 = self.d1(torch.cat([self.u1(y2), x1], 1))
        if self.residual:
            return torch.clamp(x + self.out(y1), 0.0, 1.0)
        return torch.sigmoid(self.out(y1))


def try_load_weights(model, ck_path, residual, base):
    """Nạp checkpoint nếu shape khớp. Trả về (ok, ck_dict|None)."""
    try:
        ck = torch.load(ck_path, map_location="cpu")
    except Exception as exc:
        print(f"Khong doc duoc checkpoint {ck_path} ({type(exc).__name__}: {exc}) -> bo qua.")
        return False, None
    state = ck.get("model", ck)
    msd = model.state_dict()
    same_keys = set(state.keys()) == set(msd.keys())
    same_shapes = same_keys and all(state[k].shape == msd[k].shape for k in state)
    if not same_shapes:
        ck_base = ck.get("base") if isinstance(ck, dict) else None
        print(f"Khong nap {Path(ck_path).name}: base {ck_base} khac base {base} hoac khac kien truc "
              f"-> khoi tao moi (zero-init out).")
        return False, None
    if residual and not bool(ck.get("residual", False)):
        skip = [k for k in ("out.weight", "out.bias") if k in state]
        state = {k: v for k, v in state.items() if k not in skip}
        model.load_state_dict(state, strict=False)
        print(f"Da nap encoder/decoder tu {Path(ck_path).name}; lop out zero-init de bat dau residual.")
    else:
        model.load_state_dict(state, strict=True)
        print(f"Da nap trong so tu {Path(ck_path).name} (epoch {ck.get('epoch')}).")
    return True, ck


class VGGPerceptual(nn.Module):
    """VGG16 pretrained, chỉ lấy feature; đóng băng toàn bộ tham số."""

    SLICES = (4, 9, 16, 23)   # sau relu1_2, relu2_2, relu3_3, relu4_3
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, device):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg = vgg.to(device)
        self.slices = set(self.SLICES)

    def forward(self, x):
        m = torch.tensor(self.MEAN, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(self.STD, device=x.device).view(1, 3, 1, 1)
        x = (x - m) / s
        feats = []
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.slices:
                feats.append(x)
        return feats


class LPIPSEval:
    """LPIPS (net=vgg) chỉ để đánh giá cuối; thiếu package thì bỏ qua."""

    def __init__(self, device):
        import lpips

        net = lpips.LPIPS(net="vgg").to(device).eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net

    @torch.no_grad()
    def __call__(self, pred, gt):
        return float(self.net(pred * 2.0 - 1.0, gt * 2.0 - 1.0).mean().item())


def _win(ch, sz=11, sg=1.5):
    c = torch.arange(sz, dtype=torch.float32) - sz // 2
    g = torch.exp(-(c ** 2) / (2 * sg ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).expand(ch, 1, sz, sz).contiguous()


def ssim(pred, gt):
    w = _win(pred.shape[1]).to(pred.device)
    k = w.shape[0]
    m1 = F.conv2d(pred, w, padding=5, groups=k)
    m2 = F.conv2d(gt, w, padding=5, groups=k)
    s1 = F.conv2d(pred * pred, w, padding=5, groups=k) - m1 ** 2
    s2 = F.conv2d(gt * gt, w, padding=5, groups=k) - m2 ** 2
    s12 = F.conv2d(pred * gt, w, padding=5, groups=k) - m1 * m2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * m1 * m2 + c1) * (2 * s12 + c2))
            / ((m1 ** 2 + m2 ** 2 + c1) * (s1 + s2 + c2))).mean()


def gray_t(x):
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def ag_gray(g):
    dx = g[:, :, 1:] - g[:, :, :-1]
    dy = g[:, 1:, :] - g[:, :-1, :]
    dx = dx[:, :-1, :]
    dy = dy[:, :, :-1]
    return torch.sqrt((dx * dx + dy * dy) / 2 + 1e-8).mean(dim=(1, 2))


def sobel_mag(g):
    kx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]],
                      device=g.device, dtype=g.dtype).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(g, kx, padding=1)
    gy = F.conv2d(g, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def chroma_t(x):
    """Cb/Cr xấp xỉ (R-Y, B-Y): dùng để phạt màu bạc."""
    y = gray_t(x).unsqueeze(1)
    return torch.cat([x[:, 0:1] - y, x[:, 2:3] - y], dim=1)


class LossV3(nn.Module):
    def __init__(self, device, use_vgg=True):
        super().__init__()
        self.perc = None
        if use_vgg:
            try:
                self.perc = VGGPerceptual(device)
                print("Perceptual: VGG16 (relu1_2..relu4_3) da nap")
            except Exception as exc:  # offline / khong co torchvision
                print("Khong nap duoc VGG16 (%s: %s) -> bo perceptual loss."
                      % (type(exc).__name__, exc))
                print("  Tren Kaggle: torchvision co san. Local: pip install torchvision")

    def forward(self, pred, gt):
        l1 = F.l1_loss(pred, gt)
        s = ssim(pred, gt)
        gp, gg = gray_t(pred), gray_t(gt)
        ag = (ag_gray(gp) - ag_gray(gg)).abs().mean()
        mli = (gp.mean(dim=(1, 2)) - gg.mean(dim=(1, 2))).abs().mean()
        grad = F.l1_loss(sobel_mag(pred.mean(1, keepdim=True)),
                         sobel_mag(gt.mean(1, keepdim=True)))
        chroma = F.l1_loss(chroma_t(pred), chroma_t(gt))
        perc = pred.new_zeros(())
        if self.perc is not None:
            fp, fg = self.perc(pred), self.perc(gt)
            perc = sum(F.l1_loss(a, b) for a, b in zip(fp, fg)) / len(fp)
        loss = (W_L1 * l1 + W_SSIM * (1 - s) + W_PERC * perc + W_GRAD * grad
                + W_CHROMA * chroma + W_AG * ag + W_MLI * mli)
        return loss, dict(l1=l1.item(), ssim=s.item(), perc=float(perc.detach()), grad=grad.item(),
                          chroma=chroma.item(), ag=ag.item(), mli=mli.item())


def metrics_np(img):
    g = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    h, _ = np.histogram(g, bins=256, range=(0.0, 1.0))
    p = h.astype(np.float64)
    p = p / p.sum()
    p = p[p > 0]
    e = float(-(p * np.log2(p)).sum())
    dx = np.diff(g, axis=1)[:-1, :]
    dy = np.diff(g, axis=0)[:, :-1]
    return np.array([g.mean(), g.std(), e, float(np.sqrt((dx * dx + dy * dy) / 2).mean())])


def chroma_np(img_u8):
    import cv2

    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    return float(np.sqrt((lab[..., 1] - 128) ** 2 + (lab[..., 2] - 128) ** 2).mean())


def clip_ratio_u8(img_u8):
    return float(((img_u8 <= 0) | (img_u8 >= 255)).mean())


def pad16(x):
    h, w = x.shape[-2:]
    ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


@torch.no_grad()
def enhance(model, img):
    x = torch.from_numpy(np.ascontiguousarray(img)).float().div(255).permute(2, 0, 1)[None].to(DEV)
    xp, h, w = pad16(x)
    y = model(xp)[:, :, :h, :w].clamp(0, 1)
    return (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def imread_u8(path):
    import cv2

    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_pairs_ram(pairs, name=""):
    arr = []
    t0 = time.time()
    for i, (lp, npth) in enumerate(pairs, 1):
        arr.append((imread_u8(lp), imread_u8(npth)))
        if i % 100 == 0:
            print(f"  nap {name} {i}/{len(pairs)} ({time.time()-t0:.0f}s)")
    print(f"  {name}: {len(arr)} cap, RAM ~{sum(a.nbytes+b.nbytes for a, b in arr)/1e9:.2f} GB, "
          f"{time.time()-t0:.0f}s")
    return arr


class PairDS(torch.utils.data.Dataset):
    def __init__(self, arrays, crop, train=True):
        self.arr, self.crop, self.train = arrays, crop, train

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        lo, gt = self.arr[i]
        if self.train:
            h, w = lo.shape[:2]
            y = random.randint(0, h - self.crop)
            x = random.randint(0, w - self.crop)
            lo = lo[y:y + self.crop, x:x + self.crop]
            gt = gt[y:y + self.crop, x:x + self.crop]
            if random.random() < 0.5:
                lo, gt = lo[:, ::-1], gt[:, ::-1]
        lo = torch.from_numpy(np.ascontiguousarray(lo)).float().div(255).permute(2, 0, 1)
        gt = torch.from_numpy(np.ascontiguousarray(gt)).float().div(255).permute(2, 0, 1)
        return lo, gt


@torch.no_grad()
def evaluate_full(model, dl_va, lossfn):
    """Đánh giá full ảnh validation: loss, PSNR, SSIM, MLI, CI, E, AG."""
    model.eval()
    tot, ms = 0.0, []
    for lo, gt in dl_va:
        lo, gt = lo.to(DEV), gt.to(DEV)
        xp, h, w = pad16(lo)
        pred = model(xp)[:, :, :h, :w].clamp(0, 1)
        l, _ = lossfn(pred, gt)
        tot += float(l)
        mse = float(((pred - gt) ** 2).mean())
        ms.append([10 * np.log10(1.0 / max(mse, 1e-12)), float(ssim(pred, gt)),
                   *metrics_np(pred[0].permute(1, 2, 0).cpu().numpy())])
    model.train()
    a = np.mean(ms, axis=0)
    return tot / max(len(ms), 1), a


def make_loaders(pair_list, train_crop, batch, shuffle, drop_last, name=""):
    arr = load_pairs_ram(pair_list, name)
    ds = PairDS(arr, train_crop, train=shuffle)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=shuffle, num_workers=2, pin_memory=(DEV == "cuda"),
        drop_last=drop_last)
    return arr, dl


def run_pretrain(model, syn_root, lossfn):
    """Pretrain trên Synthetic (900 cặp 384x384), chọn best theo PSNR+10*SSIM."""
    data = collect_pairs(syn_root)
    syn_tr = data.get("Train", [])
    syn_va = data.get("Test", [])
    if not syn_tr:
        print(f"Synthetic khong co cap Train/Low-Normal: {syn_root} -> bo qua pretrain.")
        return False
    if not syn_va:
        rs = np.random.RandomState(SEED)
        perm = rs.permutation(len(syn_tr))
        n = max(1, int(round(len(syn_tr) * 0.1)))
        vi = set(perm[:n].tolist())
        syn_va = [p for i, p in enumerate(syn_tr) if i in vi]
        syn_tr = [p for i, p in enumerate(syn_tr) if i not in vi]
    if SMOKE:
        syn_tr, syn_va = syn_tr[:16], syn_va[:4]
    print(f"Pretrain Synthetic: {syn_root} | train {len(syn_tr)} | val {len(syn_va)} | "
          f"epochs {PRE_EPOCHS} | lr {PRE_LR} | batch {PRE_BATCH}")

    _arr_tr, dl_tr = make_loaders(syn_tr, CROP, PRE_BATCH, True, True, "syn-train")
    _arr_va, dl_va = make_loaders(syn_va, CROP, 1, False, False, "syn-val")

    opt = torch.optim.AdamW(model.parameters(), lr=PRE_LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, PRE_EPOCHS), eta_min=PRE_LR * 0.1)
    best_score, best_ep, hist = -1e9, -1, []
    t0 = time.time()
    model.train()
    for ep in range(1, PRE_EPOCHS + 1):
        tl, nb = 0.0, 0
        for lo, gt in dl_tr:
            lo, gt = lo.to(DEV, non_blocking=True), gt.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(lo)
            loss, _ = lossfn(pred, gt)
            if not torch.isfinite(loss):
                print(f"  ! pre ep {ep}: loss khong huu han, bo qua batch")
                continue
            loss.backward()
            try:
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
                opt.step()
            except RuntimeError:
                print(f"  ! pre ep {ep}: grad khong huu han, bo qua batch")
                opt.zero_grad(set_to_none=True)
                continue
            tl += float(loss.detach())
            nb += 1
        sched.step()
        val, a = evaluate_full(model, dl_va, lossfn)
        psnr, s_val = float(a[0]), float(a[1])
        score = psnr + 10.0 * s_val
        hist.append(dict(epoch=ep, train_loss=tl / max(nb, 1), val_loss=val,
                         val_psnr=psnr, val_ssim=s_val, score=score,
                         MLI=float(a[2]), CI=float(a[3]), E=float(a[4]), AG=float(a[5]),
                         lr=sched.get_last_lr()[0]))
        print(f"pre ep {ep:2d}/{PRE_EPOCHS} | tr {tl/max(nb,1):.4f} | va {val:.4f} | "
              f"PSNR {psnr:.2f} SSIM {s_val:.4f} | score {score:.2f} | "
              f"{time.time()-t0:.0f}s", flush=True)
        if score > best_score:
            best_score, best_ep = score, ep
            torch.save({"model": model.state_dict(), "epoch": ep, "val_loss": val,
                        "val_psnr": psnr, "val_ssim": s_val, "base": BASE,
                        "residual": RESIDUAL, "loss_version": 3,
                        "stage": "pretrain_synthetic"}, WORK / "v3_pretrained.pt")
            print("  -> luu v3_pretrained.pt")
        pd.DataFrame(hist).to_csv(WORK / "v3_pre_history.csv", index=False)

    if best_ep < 0:
        print("Pretrain khong co epoch hop le -> tiep tuc khoi tao moi.")
        return False
    ck = torch.load(WORK / "v3_pretrained.pt", map_location=DEV)
    model.load_state_dict(ck["model"], strict=True)
    model.train()
    print(f"Pretrain xong: best score {best_score:.3f} (epoch {best_ep}) -> fine-tune Real_captured")
    return True


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if DEV == "cuda":
        torch.backends.cudnn.benchmark = True

    root = localize(find_split_root())
    data = collect_pairs(root)
    tr_pairs = data.get("Train", [])
    TE = data.get("Test", [])
    if not tr_pairs:
        raise SystemExit("Khong tim thay cap Train/Low-Normal trong Real_captured")

    perm = np.random.RandomState(SEED).permutation(len(tr_pairs))
    n_val = int(round(len(tr_pairs) * 0.1))
    val_idx = set(perm[:n_val].tolist())
    TR = [p for i, p in enumerate(tr_pairs) if i not in val_idx]
    VA = [p for i, p in enumerate(tr_pairs) if i in val_idx]
    if SMOKE:
        TR, VA, TE = TR[:16], VA[:4], TE[:4]
    print(f"Device: {DEV} | Real Train {len(TR)} | Val {len(VA)} | Test {len(TE)}")

    lossfn = LossV3(DEV, use_vgg=USE_VGG).to(DEV)

    model = UNet(BASE, residual=RESIDUAL).to(DEV)
    ck_path = None
    init_note = "random"
    pretrained = False
    if PRE_EPOCHS > 0:
        syn_root = find_synthetic_root(root)
        if syn_root is not None:
            syn_root = localize(syn_root)
            pretrained = run_pretrain(model, syn_root, lossfn)
            if pretrained:
                init_note = "pretrain_synthetic"
        else:
            print(f"Khong tim thay Synthetic -> bo qua pretrain ({PRE_EPOCHS} epoch). "
                  f"Dat LOLV2_SYNTHETIC hoac LOL_PRE_EPOCHS=0.")
    if not pretrained and not SMOKE:
        ck_path = find_v2_ckpt()
        if ck_path:
            ok, ck = try_load_weights(model, ck_path, RESIDUAL, BASE)
            if ok:
                init_note = str(ck_path)
        else:
            print("Khong thay checkpoint v2 -> train tu dau.")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params/1e6:.2f}M | base={BASE} | residual={RESIDUAL} | crop={CROP} | "
          f"batch={BATCH} | lr={LR} | epochs={EPOCHS} | vgg={USE_VGG} | init={init_note}")

    tr_arr, dl_tr = make_loaders(TR, CROP, BATCH, True, True, "real-train")
    va_arr, dl_va = make_loaders(VA, CROP, 1, False, False, "real-val")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, EPOCHS), eta_min=LR_MIN)

    best_score, best_ep, bad, hist = -1e9, -1, 0, []
    t_start = time.time()
    model.train()
    for ep in range(1, EPOCHS + 1):
        tl, nb = 0.0, 0
        for lo, gt in dl_tr:
            lo, gt = lo.to(DEV, non_blocking=True), gt.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(lo)
            loss, parts = lossfn(pred, gt)
            if not torch.isfinite(loss):
                print(f"  ! ep {ep}: loss khong huu han, bo qua batch")
                continue
            loss.backward()
            try:
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
                opt.step()
            except RuntimeError:
                print(f"  ! ep {ep}: grad khong huu han, bo qua batch")
                opt.zero_grad(set_to_none=True)
                continue
            tl += float(loss.detach())
            nb += 1
        sched.step()

        val, a = evaluate_full(model, dl_va, lossfn)
        psnr, s_val = float(a[0]), float(a[1])
        score = psnr + 10.0 * s_val
        hist.append(dict(epoch=ep, train_loss=tl / max(nb, 1), val_loss=val,
                         val_psnr=psnr, val_ssim=s_val, score=score,
                         MLI=float(a[2]), CI=float(a[3]), E=float(a[4]), AG=float(a[5]),
                         lr=sched.get_last_lr()[0]))
        print(f"ep {ep:3d}/{EPOCHS} | tr {tl/max(nb,1):.4f} | va {val:.4f} | "
              f"PSNR {psnr:.2f} SSIM {s_val:.4f} | score {score:.2f} | "
              f"{time.time()-t_start:.0f}s", flush=True)

        if score > best_score:
            best_score, best_ep, bad = score, ep, 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val_loss": val,
                        "val_psnr": psnr, "val_ssim": s_val, "base": BASE,
                        "residual": RESIDUAL, "loss_version": 3,
                        "stage": "finetune_real"}, WORK / f"{TAG}_best.pt")
            print("  -> luu best")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                    "val_loss": val, "val_psnr": psnr, "val_ssim": s_val,
                    "base": BASE, "residual": RESIDUAL, "loss_version": 3},
                   WORK / f"{TAG}_last.pt")
        pd.DataFrame(hist).to_csv(WORK / f"{TAG}_history.csv", index=False)
        if bad >= PATIENCE:
            print(f"Dung som ({PATIENCE} epoch khong cai thien)")
            break

    cfg = dict(tag="v3", seed=SEED, crop=CROP, batch=BATCH, epochs=EPOCHS, lr=LR, wd=WD,
               base=BASE, residual=RESIDUAL, amp=AMP, patience=PATIENCE,
               pre_epochs=PRE_EPOCHS, pre_lr=PRE_LR, pre_batch=PRE_BATCH,
               init=init_note, init_ckpt=str(ck_path) if ck_path else None,
               loss=dict(l1=W_L1, ssim=W_SSIM, perceptual=W_PERC, grad=W_GRAD,
                         chroma=W_CHROMA, ag=W_AG, mli=W_MLI, adversarial=0.0),
               n_params=int(n_params), n_train=len(TR), n_val=len(VA),
               best_score=best_score, best_epoch=best_ep, smoke=SMOKE)
    (WORK / f"{TAG}_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"XONG. best score {best_score:.3f} (epoch {best_ep})")

    if not RUN_TEST or not TE:
        return

    ck = torch.load(WORK / f"{TAG}_best.pt", map_location=DEV)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    lpips_net = None
    if USE_LPIPS:
        try:
            lpips_net = LPIPSEval(DEV)
            print("LPIPS: da nap (net=vgg) - chi de bao cao")
        except Exception as exc:
            print(f"Bo qua LPIPS ({type(exc).__name__}: {exc}). Cai bang: pip install lpips")

    rows = []
    for i, (lp, npth) in enumerate(TE, 1):
        import cv2

        lo = imread_u8(lp)
        gt = imread_u8(npth).astype(np.float32) / 255
        pr_u8 = enhance(model, lo)
        pr = pr_u8.astype(np.float32) / 255
        mm = metrics_np(pr)
        psnr = float(10 * np.log10(1.0 / max(((pr - gt) ** 2).mean(), 1e-12)))
        pt = torch.from_numpy(pr).permute(2, 0, 1)[None].to(DEV)
        gtt = torch.from_numpy(gt).permute(2, 0, 1)[None].to(DEV)
        lp_val = float("nan")
        if lpips_net is not None:
            try:
                lp_val = lpips_net(pt, gtt)
            except Exception as exc:
                print(f"  LPIPS loi o {lp.name}: {type(exc).__name__}: {exc} -> tat LPIPS")
                lpips_net = None
        rows.append(dict(image=lp.name, MLI=mm[0], CI=mm[1], E=mm[2], AG=mm[3],
                         PSNR=psnr, SSIM=float(ssim(pt, gtt)),
                         clip_ratio=clip_ratio_u8(pr_u8), LPIPS=lp_val,
                         chroma=chroma_np(pr_u8),
                         gt_chroma=chroma_np((gt * 255).round().astype(np.uint8))))
        if i <= 6:
            vis = np.hstack([lo, pr_u8, (gt * 255).round().astype(np.uint8)])
            cv2.imwrite(str(WORK / f"v3_compare_{i-1:02d}.png"),
                        cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        if i % 20 == 0:
            print(f"  test {i}/{len(TE)}")

    df = pd.DataFrame(rows)
    res = {k: float(df[k].mean()) for k in
           ("MLI", "CI", "E", "AG", "PSNR", "SSIM", "chroma", "gt_chroma")}
    res["clip"] = float(df["clip_ratio"].mean())
    res["max_clip"] = float(df["clip_ratio"].max())
    res["clip_over_1pct"] = int((df["clip_ratio"] >= 0.01).sum())
    valid_lp = df["LPIPS"].dropna().to_numpy()
    res["LPIPS"] = float(np.mean(valid_lp)) if valid_lp.size else None
    res["zbar"] = float(sum((res[k] - mu) / sd for k, (mu, sd) in COMP_STATS.items()) / 4)
    res["n"] = len(df)
    (WORK / "metrics_test_v3.json").write_text(json.dumps(res, indent=2))
    df.to_csv(WORK / "per_image_test_v3.csv", index=False)
    print("TEST:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in res.items()}))


if __name__ == "__main__":
    main()
