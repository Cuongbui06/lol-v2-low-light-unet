"""Train v3: fine-tune UNet v2 với perceptual loss (VGG16) + gradient + chroma.

Mục tiêu: sửa điểm yếu thị giác của v2 (ảnh mờ, bạc màu, mất texture) — v2 tối
ưu L1/SSIM nên hội tụ về "trung bình", nhìn như có sương mù. v3 thêm:

    - perceptual loss (VGG16 relu1_2..relu4_3): bắt texture/mép như mắt người
    - gradient loss (Sobel L1): giữ chi tiết tần số cao
    - chroma loss (Cb/Cr): chống bạc màu
    - AG anchor nhẹ: giữ độ sắc nét gần ảnh thật, không tự bịa nét
    - crop 256 thay vì 128: nhiều ngữ cảnh hơn, ít ghép mảng

Chọn checkpoint theo PSNR + 10*SSIM trên validation (proxy cho "nhìn giống ảnh
thật"), không chọn theo loss huấn luyện.

Cách dùng trên Kaggle:
  1. Add Input: dataset chứa Real_captured (Low/Normal), và checkpoint v2
     (run_best_v2.pt) nếu muốn fine-tune.
  2. Accelerator: GPU T4. Bật Internet nếu cần tải weight VGG16.
  3. Dán cả file này vào 1 cell, Run All.

Chạy local (CPU rất chậm, chỉ nên dùng SMOKE=1 để kiểm tra):
  set LOL_SMOKE=1 && python kaggle/train_v3.py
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
BATCH = int(os.environ.get("LOL_BATCH", "8"))
EPOCHS = int(os.environ.get("LOL_EPOCHS", "40"))
LR = float(os.environ.get("LOL_LR", "3e-5"))
LR_MIN = 1e-6
WD = 1e-4
BASE = int(os.environ.get("LOL_BASE", "32"))
AMP = False                     # T4 + GroupNorm + fp16 = NaN (xem v2)
CLIP = 1.0
SMOKE = os.environ.get("LOL_SMOKE", "0") == "1"
RUN_TEST = True
USE_LOCAL_COPY = True
TAG = "v3"

# Trọng số loss (đã cân để L1 vẫn dẫn dắt độ sáng, perceptual chỉ thêm texture)
W_L1 = 1.00
W_SSIM = 0.25
W_PERC = 0.08
W_GRAD = 0.05
W_CHROMA = 0.15
W_AG = 0.20
W_MLI = 0.03

USE_VGG = os.environ.get("LOL_VGG", "1") == "1"

WORK = Path("/kaggle/working") if Path("/kaggle").exists() else Path(".")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# ================================================================


def key_of(name: str):
    m = re.findall(r"\d+", Path(name).stem)
    return m[-1] if m else None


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


def find_v2_ckpt() -> Path | None:
    """Tìm checkpoint v2 để fine-tune (Kaggle input hoặc local)."""
    env = os.environ.get("LOL_V2_CKPT")
    cands = [Path(env)] if env else []
    if Path("/kaggle/input").exists():
        cands += list(Path("/kaggle/input").rglob("run_best_v2.pt"))
    cands += [Path("checkpoints/run_best_v2.pt"), Path("../checkpoints/run_best_v2.pt")]
    for c in cands:
        if c.is_file():
            return c
    return None


def collect_pairs(root: Path):
    out = {}
    for split in ("Train", "Test"):
        low_dir, normal_dir = root / split / "Low", root / split / "Normal"
        if not low_dir.is_dir():
            continue
        norm = {key_of(f.name): f for f in sorted(normal_dir.iterdir()) if key_of(f.name)}
        pairs = [(f, norm[key_of(f.name)]) for f in sorted(low_dir.iterdir())
                 if key_of(f.name) in norm]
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
    def __init__(self, base=32):
        super().__init__()
        b = base
        self.e1, self.e2 = DoubleConv(3, b), DoubleConv(b, b * 2)
        self.e3, self.e4 = DoubleConv(b * 2, b * 4), DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)
        self.u3, self.d3 = nn.ConvTranspose2d(b * 8, b * 4, 2, 2), DoubleConv(b * 8, b * 4)
        self.u2, self.d2 = nn.ConvTranspose2d(b * 4, b * 2, 2, 2), DoubleConv(b * 4, b * 2)
        self.u1, self.d1 = nn.ConvTranspose2d(b * 2, b, 2, 2), DoubleConv(b * 2, b)
        self.out = nn.Conv2d(b, 3, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        x4 = self.e4(self.pool(x3))
        y3 = self.d3(torch.cat([self.u3(x4), x3], 1))
        y2 = self.d2(torch.cat([self.u2(y3), x2], 1))
        y1 = self.d1(torch.cat([self.u1(y2), x1], 1))
        return torch.sigmoid(self.out(y1))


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
        return loss, dict(l1=l1.item(), ssim=s.item(), perc=float(perc), grad=grad.item(),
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


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    root = localize(find_split_root())
    data = collect_pairs(root)
    tr_pairs = data["Train"]
    TE = data.get("Test", [])

    perm = np.random.RandomState(SEED).permutation(len(tr_pairs))
    n_val = int(round(len(tr_pairs) * 0.1))
    val_idx = set(perm[:n_val].tolist())
    TR = [p for i, p in enumerate(tr_pairs) if i not in val_idx]
    VA = [p for i, p in enumerate(tr_pairs) if i in val_idx]
    if SMOKE:
        TR, VA, TE = TR[:16], VA[:4], TE[:4]
    print(f"Device: {DEV} | Train {len(TR)} | Val {len(VA)} | Test {len(TE)}")

    model = UNet(BASE).to(DEV)
    ck_path = None if SMOKE else find_v2_ckpt()
    if ck_path:
        ck = torch.load(ck_path, map_location="cpu")
        model.load_state_dict(ck["model"])
        print(f"Fine-tune tu {ck_path} (epoch {ck.get('epoch')}, val {ck.get('val_loss'):.4f})")
    else:
        print("Khong thay checkpoint v2 -> train tu dau")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params/1e6:.2f}M | base={BASE} | crop={CROP} | lr={LR} | vgg={USE_VGG}")

    tr_arr = load_pairs_ram(TR, "train")
    va_arr = load_pairs_ram(VA, "val")
    dl_tr = torch.utils.data.DataLoader(
        PairDS(tr_arr, CROP), batch_size=BATCH, shuffle=True, num_workers=2,
        pin_memory=True, drop_last=True)
    dl_va = torch.utils.data.DataLoader(
        PairDS(va_arr, CROP, train=False), batch_size=1, shuffle=False, num_workers=2)

    lossfn = LossV3(DEV, use_vgg=USE_VGG).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR_MIN)

    @torch.no_grad()
    def evaluate():
        """Đánh giá full ảnh val: PSNR/SSIM so với GT (chọn checkpoint theo đây)."""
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

        val, a = evaluate()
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
                        "loss_version": 3}, WORK / f"{TAG}_best.pt")
            print("  -> luu best")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                    "val_loss": val, "base": BASE, "loss_version": 3}, WORK / f"{TAG}_last.pt")
        pd.DataFrame(hist).to_csv(WORK / f"{TAG}_history.csv", index=False)
        if bad >= 12:
            print("Dung som (12 epoch khong cai thien)")
            break

    cfg = dict(seed=SEED, crop=CROP, batch=BATCH, epochs=EPOCHS, lr=LR, wd=WD, base=BASE,
               amp=AMP, init_from=str(ck_path) if ck_path else None,
               loss=dict(l1=W_L1, ssim=W_SSIM, perceptual=W_PERC, grad=W_GRAD,
                         chroma=W_CHROMA, ag=W_AG, mli=W_MLI),
               n_train=len(TR), n_val=len(VA), best_score=best_score, best_epoch=best_ep,
               smoke=SMOKE)
    (WORK / f"{TAG}_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"XONG. best score {best_score:.3f} (epoch {best_ep})")

    if not RUN_TEST or not TE:
        return

    ck = torch.load(WORK / f"{TAG}_best.pt", map_location=DEV)
    model.load_state_dict(ck["model"])
    model.eval()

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
        rows.append(dict(image=lp.name, MLI=mm[0], CI=mm[1], E=mm[2], AG=mm[3],
                         PSNR=psnr, SSIM=float(ssim(pt, gtt)),
                         chroma=chroma_np(pr_u8), gt_chroma=chroma_np((gt * 255).round().astype(np.uint8))))
        if i <= 6:
            vis = np.hstack([lo, pr_u8, (gt * 255).round().astype(np.uint8)])
            cv2.imwrite(str(WORK / f"v3_compare_{i-1:02d}.png"),
                        cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        if i % 20 == 0:
            print(f"  test {i}/{len(TE)}")

    df = pd.DataFrame(rows)
    res = {k: float(df[k].mean()) for k in
           ("MLI", "CI", "E", "AG", "PSNR", "SSIM", "chroma", "gt_chroma")}
    res["n"] = len(df)
    (WORK / "metrics_test_v3.json").write_text(json.dumps(res, indent=2))
    df.to_csv(WORK / "per_image_test_v3.csv", index=False)
    print("TEST:", json.dumps({k: round(v, 4) for k, v in res.items()}))


if __name__ == "__main__":
    main()
