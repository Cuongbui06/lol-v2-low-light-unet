"""Tìm tham số Lớp 2 (hậu xử lý) trên tập VALIDATION, không đụng vào Test.

Quy tắc chọn duy nhất — profile "Thi đấu":

    max AG  với  PSNR >= 19.0, SSIM >= 0.65, clip < 1%, MLI in [0.35, 0.60]

Sàn tuyệt đối của đề là PSNR >= 17, SSIM >= 0.60; giữ biên an toàn cao hơn vì
Test có domain shift (cấu hình chỉ vừa chạm sàn trên validation đã rớt
PSNR/SSIM trên Test).

Chạy:
    python scripts/tune_postprocess.py --ckpt checkpoints/run_best_v2.pt \
        --out results/v2

Ghi ra:
    results/v2/postprocess_grid.csv    - toàn bộ 96 cấu hình + chỉ số
    results/v2/postprocess_contest.json- tham số được chọn + số liệu validation
    results/v2/profiles.json           - profile duy nhất cho GUI/CLI

Dữ liệu: đặt LOL-v2 tại data/Real_captured, hoặc trỏ biến môi trường
LOLV2_DATA tới thư mục Real_captured.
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

MODES = ("contest",)


def default_data() -> str:
    return os.environ.get("LOLV2_DATA", str(ROOT / "data" / "Real_captured"))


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
    ap.add_argument("--ckpt", default="checkpoints/run_best_v2.pt")
    ap.add_argument("--data", default=default_data(),
                    help="Thu muc Real_captured (mac dinh: LOLV2_DATA hoac data/Real_captured)")
    ap.add_argument("--out", default="results/v2")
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
    print("Checkpoint epoch %s val_loss %.4f" % (meta["epoch"], meta["val_loss"]))

    preds, gts = [], []
    t0 = time.time()
    for i, (lp, npth) in enumerate(pairs, 1):
        low = imread_rgb(lp)
        gt = imread_rgb(npth).astype(np.float32) / 255.0
        preds.append(enhance(model, low))
        gts.append(gt)
        if i % 10 == 0:
            print("  model %d/%d (%.0fs)" % (i, len(pairs), time.time() - t0), flush=True)

    def score_all(p: PostParams):
        mets = []
        clips = []
        for pred, gt in zip(preds, gts):
            out = postprocess(pred, p)
            m = metrics_np(out)
            u8 = np.round(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)
            c = clip_ratio(u8)
            mets.append([m[0], m[1], m[2], m[3], psnr_np(out, gt), ssim_np(out, gt), c])
            clips.append(c)
        avg = np.mean(mets, axis=0)
        z = competition_z(dict(zip(["MLI", "CI", "E", "AG"], avg[:4])))["zbar"]
        return np.array([*avg, float(np.max(clips)), z])

    base = score_all(PostParams())
    print("Model-only: MLI %.4f CI %.4f E %.4f AG %.4f PSNR %.2f SSIM %.4f "
          "clip %.2f%% max %.2f%% zbar %.3f"
          % (base[0], base[1], base[2], base[3], base[4], base[5],
             base[6] * 100, base[7] * 100, base[8]))

    grid = dict(
        clahe_clip=[0.0, 2.0, 4.0],
        detail_gain=[1.0, 1.4, 1.8, 2.2],
        unsharp_amount=[0.0, 0.2, 0.4, 0.6],
        sat_gain=[1.0, 1.08],
    )
    combos = list(itertools.product(*grid.values()))
    print("Thu %d cau hinh..." % len(combos))

    rows = []
    t0 = time.time()
    for k, vals in enumerate(combos, 1):
        p = PostParams(**dict(zip(grid.keys(), vals)))
        m = score_all(p)
        rows.append(dict(
            clahe_clip=p.clahe_clip, detail_gain=p.detail_gain,
            unsharp_amount=p.unsharp_amount, sat_gain=p.sat_gain,
            MLI=m[0], CI=m[1], E=m[2], AG=m[3], PSNR=m[4], SSIM=m[5],
            clip=m[6], max_clip=m[7], zbar=m[8],
            dPSNR=m[4] - base[4], dSSIM=m[5] - base[5],
        ))
        if k % 12 == 0:
            print("  %d/%d (%.0fs)" % (k, len(combos), time.time() - t0), flush=True)

    df = pd.DataFrame(rows)
    gt_stats = np.mean([metrics_np(g) for g in gts], axis=0)
    print("Val GT: MLI %.4f CI %.4f E %.4f AG %.4f"
          % (gt_stats[0], gt_stats[1], gt_stats[2], gt_stats[3]))
    df.to_csv(out_dir / "postprocess_grid.csv", index=False)

    valid = df[(df.SSIM >= 0.65) & (df.PSNR >= 19.0) & (df["clip"] < 0.01)
               & (df.MLI >= 0.35) & (df.MLI <= 0.60)]
    rule = ("max AG voi bien an toan PSNR>=19, SSIM>=0.65, clip<1%, "
            "MLI 0.35..0.60 (san Test: 17/0.60)")
    if len(valid) == 0:
        raise SystemExit("Khong co cau hinh nao qua dieu kien")
    valid = valid.sort_values(["AG", "CI", "E"], ascending=False)

    cols = ["clahe_clip", "detail_gain", "unsharp_amount", "sat_gain",
            "MLI", "CI", "E", "AG", "PSNR", "SSIM", "clip", "max_clip", "zbar",
            "dPSNR", "dSSIM"]
    print("\n=== TOP 10 ===")
    print("Rule:", rule)
    print(valid.head(10)[cols].to_string(index=False,
                                         float_format=lambda x: f"{x:.4f}"))

    best = valid.iloc[0]
    params = PostParams(
        clahe_clip=float(best.clahe_clip), detail_gain=float(best.detail_gain),
        unsharp_amount=float(best.unsharp_amount), sat_gain=float(best.sat_gain),
    )
    print("Best: %s" % params.to_dict())
    print("Val: MLI %.4f (+%.1f%%) | CI %.4f (+%.1f%%) | E %.3f (+%.1f%%) | "
          "AG %.4f (+%.0f%%) | PSNR %.2f (%+.2f) | SSIM %.4f (%+.4f) | "
          "clip %.2f%% (max %.2f%%) | zbar %.3f"
          % (best.MLI, (best.MLI / base[0] - 1) * 100,
             best.CI, (best.CI / base[1] - 1) * 100,
             best.E, (best.E / base[2] - 1) * 100,
             best.AG, (best.AG / base[3] - 1) * 100,
             best.PSNR, best.dPSNR, best.SSIM, best.dSSIM,
             best["clip"] * 100, best["max_clip"] * 100, best["zbar"]))

    payload = {
        "selection_rule": rule,
        "params": params.to_dict(),
        "val_base": dict(zip(["MLI", "CI", "E", "AG", "PSNR", "SSIM", "clip"],
                             map(float, base))),
        "val_gt": dict(zip(["MLI", "CI", "E", "AG"], map(float, gt_stats))),
        "val_best": {c: float(best[c]) for c in
                     ["MLI", "CI", "E", "AG", "PSNR", "SSIM", "clip",
                      "max_clip", "zbar"]},
    }
    path = out_dir / "postprocess_contest.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Luu:", path)

    profiles = {
        "default": "contest",
        "note": ("Mot profile hau xu ly duy nhat: toi da AG/CI trong san chat "
                 "luong + bien an toan, dung cho ca GUI va CLI."),
        "profiles": {
            "contest": {
                "label": "Thi đấu",
                "description": ("Tăng chi tiết + tương phản cục bộ (CLAHE) để tối "
                                "đa AG/CI trong sàn chất lượng; ảnh sáng và sắc "
                                "hơn ảnh gốc."),
                "params": params.to_dict(),
            },
        },
    }
    path = out_dir / "profiles.json"
    path.write_text(json.dumps(profiles, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print("Luu:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
