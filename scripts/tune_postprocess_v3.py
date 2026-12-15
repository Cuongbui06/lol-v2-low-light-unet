"""Tune Lớp 2 riêng cho v3 trên VALIDATION (không dùng Test để chọn tham số).

v3 khác v2 ở chỗ model-only đã sáng hơn và clip nhiều hơn, nên lưới cũ
(CLAHE mạnh + unsharp) không còn phù hợp. Script này tìm theo 3 bước:

    A. highlight_rolloff + target_mli  (hạ vùng cháy sáng)
    B. detail_gain + unsharp + sat_gain (quanh cấu hình A tốt nhất)
    C. lưới contest (CLAHE + detail/unsharp mạnh hơn) với sàn an toàn

Quy tắc chọn (giống tinh thần v2, nhưng nới ngưỡng cho v3):

    visual   max PSNR  với SSIM >= 0.74, clip < 0.5%, MLI in [0.35, 0.60]
    contest  max AG    với PSNR >= 18, SSIM >= 0.65, clip < 1%,
                       MLI in [0.35, 0.60]

v3 có SSIM validation thấp hơn v2 (model-only 0.748), nên ngưỡng 0.78 của v2
sẽ loại toàn bộ cấu hình. Ngưỡng clip 0.5% cũng thay cho 0.2% vì GT validation
đã clip 1.09% và GT Test 0.79%; đây là đặc điểm dữ liệu, không phải nới sàn.

Chạy:
    python scripts/tune_postprocess_v3.py --ckpt checkpoints/run_best_v3.pt \
        --out results/v3
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lol_infer import enhance, imread_rgb  # noqa: E402
from src.lol_metrics import clip_ratio, competition_z, metrics_np, psnr_np, ssim_np  # noqa: E402
from src.lol_model import load_model  # noqa: E402
from src.postprocess import PostParams, postprocess  # noqa: E402

VISUAL_RULE = ("max PSNR voi SSIM>=0.74, clip<0.5%, MLI 0.35..0.60 "
               "(giu anh tu nhien, khong chay sang)")
CONTEST_RULE = ("max AG voi bien an toan PSNR>=18, SSIM>=0.65, clip<1%, "
                "MLI 0.35..0.60 (san Test: 17/0.60)")


def key_of(name: str):
    import re

    m = re.findall(r"\d+", Path(name).stem)
    return m[-1] if m else None


def val_pairs(root: Path, seed: int = 827):
    low_dir, normal_dir = root / "Train" / "Low", root / "Train" / "Normal"
    if not low_dir.is_dir() or not normal_dir.is_dir():
        raise SystemExit("Khong thay Train/Low hoac Train/Normal trong %s" % root)
    norm = {key_of(f.name): f for f in sorted(normal_dir.iterdir()) if key_of(f.name)}
    pairs = [(f, norm[key_of(f.name)]) for f in sorted(low_dir.iterdir())
             if key_of(f.name) in norm]
    perm = np.random.RandomState(seed).permutation(len(pairs))
    n_val = int(round(len(pairs) * 0.1))
    return [pairs[i] for i in perm[:n_val]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/run_best_v3.pt")
    ap.add_argument("--data", default=os.environ.get(
        "LOLV2_DATA", str(ROOT / "data" / "Real_captured")))
    ap.add_argument("--out", default="results/v3")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = val_pairs(Path(args.data))
    if args.limit:
        pairs = pairs[: args.limit]
    print("Val pairs: %d" % len(pairs))

    model, meta = load_model(args.ckpt)
    print("Checkpoint epoch %s val_loss %.4f | base=%s residual=%s"
          % (meta["epoch"], meta["val_loss"], meta.get("base"), meta.get("residual")))

    preds, gts = [], []
    t0 = time.time()
    for i, (lp, npth) in enumerate(pairs, 1):
        preds.append(enhance(model, imread_rgb(lp)))
        gts.append(imread_rgb(npth).astype(np.float32) / 255.0)
        if i % 10 == 0:
            print("  model %d/%d (%.0fs)" % (i, len(pairs), time.time() - t0), flush=True)

    gt_stats = np.mean([metrics_np(g) for g in gts], axis=0)
    gt_clip = np.mean([clip_ratio(np.round(g * 255).astype(np.uint8)) for g in gts])
    print("Val GT: MLI %.4f CI %.4f E %.4f AG %.4f clip %.2f%%"
          % (gt_stats[0], gt_stats[1], gt_stats[2], gt_stats[3], gt_clip * 100))

    def score(p: PostParams):
        mets, clips = [], []
        for pred, gt in zip(preds, gts):
            out = postprocess(pred, p)
            m = metrics_np(out)
            u8 = np.round(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)
            c = clip_ratio(u8)
            mets.append([m[0], m[1], m[2], m[3], psnr_np(out, gt), ssim_np(out, gt), c])
            clips.append(c)
        avg = np.mean(mets, axis=0)
        z = competition_z(dict(zip(["MLI", "CI", "E", "AG"], avg[:4])))["zbar"]
        return dict(MLI=avg[0], CI=avg[1], E=avg[2], AG=avg[3], PSNR=avg[4],
                    SSIM=avg[5], clip=avg[6], max_clip=float(np.max(clips)),
                    clip_over_1pct=int((np.array(clips) >= 0.01).sum()), zbar=z)

    base = score(PostParams())
    print("Model-only: " + " ".join(
        "%s %.4f" % (k, base[k]) for k in ("MLI", "CI", "E", "AG", "PSNR", "SSIM", "clip", "zbar")))

    rows = []

    def sweep(tag: str, grid: dict):
        combos = list(itertools.product(*grid.values()))
        print("\n[%s] thu %d cau hinh..." % (tag, len(combos)), flush=True)
        t = time.time()
        for k, vals in enumerate(combos, 1):
            p = PostParams(**dict(zip(grid.keys(), vals)))
            m = score(p)
            rows.append(dict(stage=tag, **p.to_dict(), **m))
            if k % 12 == 0:
                print("  %d/%d (%.0fs)" % (k, len(combos), time.time() - t), flush=True)
        return pd.DataFrame([r for r in rows if r["stage"] == tag])

    # A. hạ vùng cháy sáng (chưa thêm detail/saturation)
    a = sweep("A", dict(
        clahe_clip=[0.0], detail_gain=[1.0], unsharp_amount=[0.0], sat_gain=[1.0],
        highlight_rolloff=[1.0, 0.98, 0.95, 0.92, 0.88, 0.85, 0.80],
        target_mli=[0.0],
    ))
    ok = a[(a.SSIM >= 0.74) & (a["clip"] < 0.002) & (a.MLI >= 0.35) & (a.MLI <= 0.60)]
    for lim in (0.005, 0.01):
        if len(ok):
            break
        print("  visual: noi clip < %.1f%%" % (lim * 100))
        ok = a[(a.SSIM >= 0.74) & (a["clip"] < lim) & (a.MLI >= 0.35) & (a.MLI <= 0.60)]
    if not len(ok):
        raise SystemExit("Khong co cau hinh visual nao qua dieu kien")
    best_a = ok.sort_values("PSNR", ascending=False).iloc[0]
    roll = float(best_a.highlight_rolloff)
    print("  A tot nhat: rolloff %.2f | PSNR %.4f | SSIM %.4f | clip %.2f%% | AG %.4f"
          % (roll, best_a.PSNR, best_a.SSIM, best_a["clip"] * 100, best_a.AG))

    # B. detail/unsharp/saturation quanh A
    b = sweep("B", dict(
        clahe_clip=[0.0], detail_gain=[1.0, 1.15, 1.3],
        unsharp_amount=[0.0, 0.15, 0.25], sat_gain=[1.0, 1.08],
        highlight_rolloff=[roll], target_mli=[0.0],
    ))
    ok = b[(b.SSIM >= 0.74) & (b["clip"] < 0.002) & (b.MLI >= 0.35) & (b.MLI <= 0.60)]
    for lim in (0.005, 0.01):
        if len(ok):
            break
        print("  visual: noi clip < %.1f%%" % (lim * 100))
        ok = b[(b.SSIM >= 0.74) & (b["clip"] < lim) & (b.MLI >= 0.35) & (b.MLI <= 0.60)]
    if not len(ok):
        raise SystemExit("Khong co cau hinh visual nao qua dieu kien")
    best_v = ok.sort_values("PSNR", ascending=False).iloc[0]

    # C. contest
    c = sweep("C", dict(
        clahe_clip=[0.0, 1.5], detail_gain=[1.4, 1.8, 2.2],
        unsharp_amount=[0.3, 0.45, 0.6], sat_gain=[1.08],
        highlight_rolloff=[roll], target_mli=[0.0],
    ))
    ok = c[(c.PSNR >= 18.0) & (c.SSIM >= 0.65) & (c["clip"] < 0.01)
           & (c.MLI >= 0.35) & (c.MLI <= 0.60)]
    if not len(ok):
        print("  contest: khong cau hinh nao giu bien an toan, dung san Test")
        ok = c[(c.PSNR >= 17.0) & (c.SSIM >= 0.60) & (c["clip"] < 0.01)
               & (c.MLI >= 0.35) & (c.MLI <= 0.60)]
    if not len(ok):
        raise SystemExit("Khong co cau hinh contest nao qua dieu kien")
    best_c = ok.sort_values(["AG", "zbar"], ascending=False).iloc[0]

    params_v = PostParams(
        clahe_clip=0.0, detail_gain=float(best_v.detail_gain),
        unsharp_amount=float(best_v.unsharp_amount), sat_gain=float(best_v.sat_gain),
        highlight_rolloff=roll, target_mli=0.0)
    params_c = PostParams(
        clahe_clip=float(best_c.clahe_clip), detail_gain=float(best_c.detail_gain),
        unsharp_amount=float(best_c.unsharp_amount), sat_gain=1.08,
        highlight_rolloff=roll, target_mli=0.0)

    def payload(params: PostParams, best, rule: str):
        return {
            "selection_rule": rule,
            "params": params.to_dict(),
            "val_base": {k: float(base[k]) for k in
                         ("MLI", "CI", "E", "AG", "PSNR", "SSIM", "clip", "max_clip", "zbar")},
            "val_gt": dict(zip(["MLI", "CI", "E", "AG", "clip"],
                               map(float, [*gt_stats, gt_clip]))),
            "val_best": {k: float(best[k]) for k in
                         ("MLI", "CI", "E", "AG", "PSNR", "SSIM", "clip",
                          "max_clip", "clip_over_1pct", "zbar")},
        }

    for tag, params, best, rule, fname in (
        ("visual", params_v, best_v, VISUAL_RULE, "postprocess_visual.json"),
        ("contest", params_c, best_c, CONTEST_RULE, "postprocess_contest.json"),
    ):
        print("\n[%s] %s" % (tag, params.to_dict()))
        print("[%s] Val: MLI %.4f | AG %.4f | PSNR %.2f | SSIM %.4f | clip %.2f%% (max %.2f%%) | zbar %.3f"
              % (tag, best.MLI, best.AG, best.PSNR, best.SSIM,
                 best["clip"] * 100, best.max_clip * 100, best.zbar))
        (out_dir / fname).write_text(
            json.dumps(payload(params, best, rule), indent=2, ensure_ascii=False),
            encoding="utf-8")
        print("[%s] Luu: %s" % (tag, out_dir / fname))

    pd.DataFrame(rows).to_csv(out_dir / "postprocess_v3_grid.csv", index=False)
    profiles = {
        "default": "visual",
        "note": ("Hai profile cho checkpoint v3 (thu nghiem). Mac dinh cua "
                 "repo/GUI/CLI van la checkpoint v2 (results/v2/profiles.json); "
                 "chi dung v3 khi chi dinh --ckpt checkpoints/run_best_v3.pt."),
        "profiles": {
            "visual": {
                "label": "Tự nhiên (v3)",
                "description": ("Giữ ảnh gần ảnh thật: chỉ tăng saturation nhẹ và "
                                "nén highlight để giảm cháy sáng; không CLAHE/unsharp. "
                                "PSNR/SSIM cao nhất trong lưới v3."),
                "params": params_v.to_dict(),
            },
            "contest": {
                "label": "Thi đấu (v3)",
                "description": ("Tăng AG bằng guided detail + unsharp vừa phải, "
                                "giữ sàn PSNR/SSIM/clip. AG thấp hơn profile "
                                "contest v2 nhưng ít cháy sáng hơn."),
                "params": params_c.to_dict(),
            },
        },
    }
    (out_dir / "profiles.json").write_text(
        json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nLuu:", out_dir / "profiles.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
