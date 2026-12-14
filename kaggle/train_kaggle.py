"""Train UNet tăng sáng trên LOL-v2 Real_captured, chạy 1 cell trên Kaggle.

Bản này sửa lỗi của run trước:
  - Tắt AMP fp16 (nguyên nhân grad -> inf từ epoch 25 và NaN ở epoch 52)
  - LR 1e-4 thay vì 2e-4
  - Chặn NaN: bỏ qua batch nếu loss/grad không hữu hạn
  - Lưu best/last/history/config, đánh giá test 1 lần ở cuối

Cách dùng trên Kaggle:
  1. Add Data: dataset private chứa Real_captured (Low/Normal).
  2. Dán toàn bộ file này vào 1 cell, Run All.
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
CROP = 128
BATCH = 8
EPOCHS = int(os.environ.get("LOL_EPOCHS", "120"))
PATIENCE = 30
LR = 1e-4
LR_MIN = 1e-6
WD = 1e-4
BASE = int(os.environ.get("LOL_BASE", "32"))   # 32: 1.93M | 48: 4.3M | 64: 7.8M
AMP = False          # T4 + GroupNorm + fp16 = cong thuc NaN cua run truoc
CLIP = 1.0
SMOKE = os.environ.get("LOL_SMOKE", "0") == "1"   # 1: 20 anh, dung de test nhanh
RUN_TEST = True      # danh gia test 1 lan sau khi train
USE_LOCAL_COPY = True  # copy /kaggle/input -> /kaggle/working cho nhanh
WORK = Path("/kaggle/working") if Path("/kaggle").exists() else Path(".")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TAG = "smoke" if SMOKE else "run"
# ================================================================


def key_of(name: str):
    m = re.findall(r"\d+", Path(name).stem)
    return m[-1] if m else None


def find_split_root() -> Path:
    """Tìm thư mục Real_captured có Train/Low, Train/Normal."""
    cands = list(Path("/kaggle/input").rglob("Real_captured")) if Path("/kaggle/input").exists() else []
    env_root = os.environ.get("LOLV2_DATA")
    if env_root:
        cands.append(Path(env_root))
    cands.append(Path("data/Real_captured"))
    for c in cands:
        if (c / "Train" / "Low").is_dir() and (c / "Train" / "Normal").is_dir():
            return c
    raise SystemExit("Khong tim thay Real_captured/Train/{Low,Normal}")


def collect_pairs(root: Path):
    out = {}
    for split in ("Train", "Test"):
        low_dir, normal_dir = root / split / "Low", root / split / "Normal"
        if not low_dir.is_dir():
            continue
        norm = {key_of(f.name): f for f in sorted(normal_dir.iterdir()) if key_of(f.name)}
        pairs = [(f, norm[key_of(f.name)]) for f in sorted(low_dir.iterdir()) if key_of(f.name) in norm]
        out[split] = pairs
    return out


def localize(pairs, root: Path) -> Path:
    """Copy dataset sang /kaggle/working để đọc nhanh (input chậm ~0.6s/ảnh)."""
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
    return (((2 * m1 * m2 + c1) * (2 * s12 + c2)) / ((m1 ** 2 + m2 ** 2 + c1) * (s1 + s2 + c2))).mean()


def gray_t(x):
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def soft_entropy_gray(g, bins=64, stride=4):
    """Entropy khả vi xấp xỉ bằng histogram mềm (tam giác), lấy mẫu stride.

    g: BxHxW (gray). Dùng gray cho khớp định nghĩa chỉ số của cuộc thi.
    """
    xs = g[:, ::stride, ::stride].unsqueeze(-1)
    centers = (torch.arange(bins, device=g.device, dtype=g.dtype) + 0.5) / bins
    d = (xs - centers).abs()
    w = (1 - d * bins).clamp_min(0)
    p = w.sum(dim=(1, 2))
    p = p / p.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return -(p * (p + 1e-8).log2()).sum(dim=1)


def ag_gray(g):
    dx = g[:, :, 1:] - g[:, :, :-1]
    dy = g[:, 1:, :] - g[:, :-1, :]
    dx = dx[:, :-1, :]
    dy = dy[:, :, :-1]
    return torch.sqrt((dx * dx + dy * dy) / 2 + 1e-8).mean(dim=(1, 2))


def crit(pred, gt):
    l1 = F.l1_loss(pred, gt)
    s = ssim(pred, gt)
    gp, gg = gray_t(pred), gray_t(gt)
    mli = (gp.mean(dim=(1, 2)) - gg.mean(dim=(1, 2))).abs().mean()
    ci = (gp.std(dim=(1, 2)) - gg.std(dim=(1, 2))).abs().mean()
    e = (soft_entropy_gray(gp) - soft_entropy_gray(gg)).abs().mean()
    ag = (ag_gray(gp) - ag_gray(gg)).abs().mean()
    loss = l1 + 0.3 * (1 - s) + 0.05 * mli + 0.05 * ci + 0.05 * e + 0.15 * ag
    return loss, dict(l1=l1.item(), mli=mli.item(), ci=ci.item(), e=e.item(), ag=ag.item())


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
    """Đọc PNG/JPG an toàn với path Unicode (cv2.imread lỗi trên Windows)."""
    import cv2

    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_pairs_ram(pairs, name=""):
    """Nạp toàn bộ cặp ảnh vào RAM (689 cặp ~ 1.0 GB) để epoch nhanh."""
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

    raw_root = find_split_root()
    root = localize(raw_root, raw_root)
    data = collect_pairs(root)
    tr_pairs, te_pairs = data["Train"], data.get("Test", [])

    perm = np.random.RandomState(SEED).permutation(len(tr_pairs))
    n_val = int(round(len(tr_pairs) * 0.1))
    val_idx = set(perm[:n_val].tolist())
    TR = [p for i, p in enumerate(tr_pairs) if i not in val_idx]
    VA = [p for i, p in enumerate(tr_pairs) if i in val_idx]
    TE = te_pairs
    if SMOKE:
        TR, VA, TE = TR[:20], VA[:5], TE[:5]
    print(f"Device: {DEV} | Train {len(TR)} | Val {len(VA)} | Test {len(TE)}")

    model = UNet(BASE).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params/1e6:.2f}M | base={BASE} | AMP={AMP} | lr={LR}")

    tr_arr = load_pairs_ram(TR, "train")
    va_arr = load_pairs_ram(VA, "val")
    dl_tr = torch.utils.data.DataLoader(
        PairDS(tr_arr, CROP), batch_size=BATCH, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    dl_va = torch.utils.data.DataLoader(
        PairDS(va_arr, CROP, train=False), batch_size=1, shuffle=False, num_workers=2)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR_MIN)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if AMP else None

    best_val, best_ep, bad = float("inf"), -1, 0
    hist = []
    t_start = time.time()

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot, ms, n = 0.0, [], 0
        for lo, gt in dl_va:
            lo, gt = lo.to(DEV), gt.to(DEV)
            xp, h, w = pad16(lo)
            pred = model(xp)[:, :, :h, :w].clamp(0, 1)
            l, _ = crit(pred, gt)
            tot += float(l)
            ms.append(metrics_np(pred[0].permute(1, 2, 0).cpu().numpy()))
            n += 1
        model.train()
        m = np.mean(ms, axis=0)
        return tot / max(n, 1), m

    model.train()
    for ep in range(1, EPOCHS + 1):
        tl, nb = 0.0, 0
        for lo, gt in dl_tr:
            lo, gt = lo.to(DEV, non_blocking=True), gt.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=AMP, dtype=torch.float16):
                pred = model(lo)
                loss, _ = crit(pred, gt)
            if not torch.isfinite(loss):
                print(f"  ! ep {ep}: loss khong huu han, bo qua batch")
                opt.zero_grad(set_to_none=True)
                continue
            if AMP:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                try:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
                except RuntimeError:
                    print(f"  ! ep {ep}: grad khong huu han, bo qua batch")
                    opt.zero_grad(set_to_none=True)
                    scaler.update()
                    continue
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                try:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
                    opt.step()
                except RuntimeError:
                    print(f"  ! ep {ep}: grad khong huu han, bo qua batch")
                    opt.zero_grad(set_to_none=True)
                    continue
            tl += loss.detach().item()
            nb += 1
        sched.step()

        val, m = evaluate()
        hist.append(dict(epoch=ep, train_loss=tl / max(nb, 1), val_loss=val,
                         MLI=m[0], CI=m[1], E=m[2], AG=m[3], lr=sched.get_last_lr()[0]))
        print(f"ep {ep:3d}/{EPOCHS} | tr {tl/max(nb,1):.4f} | va {val:.4f} | "
              f"MLI {m[0]:.3f} CI {m[1]:.3f} E {m[2]:.2f} AG {m[3]:.4f} | {time.time()-t_start:.0f}s")

        if np.isfinite(val) and val < best_val - 1e-5:
            best_val, best_ep, bad = val, ep, 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val_loss": val, "base": BASE}, WORK / f"{TAG}_best.pt")
            print("  -> luu best")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                    "val_loss": val, "base": BASE}, WORK / f"{TAG}_last.pt")
        pd.DataFrame(hist).to_csv(WORK / f"{TAG}_history.csv", index=False)
        if bad >= PATIENCE:
            print(f"Dung som (khong cai thien {PATIENCE} epoch)")
            break

    cfg = dict(seed=SEED, crop=CROP, batch=BATCH, epochs=EPOCHS, lr=LR, wd=WD, base=BASE,
               loss="L1+0.3(1-SSIM)+0.05MLI+0.05CI+0.05E+0.15AG", smoke=SMOKE,
               n_train=len(TR), n_val=len(VA), best_val=best_val, best_epoch=best_ep, amp=AMP)
    (WORK / f"{TAG}_config.json").write_text(json.dumps(cfg, indent=2))
    import hashlib

    sha = hashlib.sha256((WORK / f"{TAG}_best.pt").read_bytes()).hexdigest()
    print(f"SHA256 best.pt: {sha}")
    print(f"XONG. best_val = {best_val:.4f} (epoch {best_ep})")

    if not RUN_TEST or not TE:
        return

    # ------------------------- TEST (1 lan) -------------------------
    lock = WORK / "test_eval.log"
    if lock.exists() and not SMOKE:
        print("!!! Test da danh gia roi:" + lock.read_text())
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
                         PSNR=psnr, SSIM=float(ssim(pt, gtt))))
        if i <= 6:
            vis = np.hstack([lo, pr_u8, (gt * 255).round().astype(np.uint8)])
            cv2.imwrite(str(WORK / f"compare_{i-1:02d}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        if i % 20 == 0:
            print(f"  test {i}/{len(TE)}")

    df = pd.DataFrame(rows)
    res = {k: float(df[k].mean()) for k in ("MLI", "CI", "E", "AG", "PSNR", "SSIM")}
    res["n"] = len(df)
    (WORK / "metrics_test.json").write_text(json.dumps(res, indent=2))
    df.to_csv(WORK / "per_image_test.csv", index=False)
    lock.write_text(json.dumps(res, indent=2))
    print("TEST:", json.dumps({k: round(v, 4) for k, v in res.items()}))


if __name__ == "__main__":
    main()
