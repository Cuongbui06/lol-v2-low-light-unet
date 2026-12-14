"""Đánh giá checkpoint trên 100 ảnh Test của LOL-v2 Real_captured.

Chạy:
    python scripts/evaluate_test.py --ckpt checkpoints/run_best_v2.pt

Kết quả ghi vào results/eval_<timestamp>/:
    metrics_test.json   - trung bình 4 chỉ số thi đấu + PSNR/SSIM
    per_image_test.csv  - từng ảnh
    compare_XX.png      - low | pred | GT
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lol_infer import enhance, imread_rgb  # noqa: E402
from src.lol_metrics import clip_ratio, competition_z, metrics_np, psnr_np, ssim_np  # noqa: E402
from src.lol_model import load_model  # noqa: E402
from src.postprocess import PostParams, postprocess  # noqa: E402

FLOOR = {"PSNR": 17.0, "SSIM": 0.60, "clip_max": 0.01, "MLI": (0.35, 0.60)}

BASELINES = {
    "AWF (moc de)": dict(MLI=0.332, CI=0.196, E=7.22, AG=0.105, zbar=1.448),
}


def key_of(name: str):
    m = re.findall(r"\d+", Path(name).stem)
    return m[-1] if m else None


def find_pairs(split_dir: Path):
    low_dir, normal_dir = split_dir / "Low", split_dir / "Normal"
    if not low_dir.is_dir() or not normal_dir.is_dir():
        raise SystemExit(f"Khong thay Low/Normal trong {split_dir}")
    norm = {key_of(f.name): f for f in sorted(normal_dir.iterdir()) if key_of(f.name)}
    pairs = []
    for f in sorted(low_dir.iterdir()):
        k = key_of(f.name)
        if k and k in norm:
            pairs.append((f, norm[k]))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=os.environ.get(
        "LOLV2_DATA", str(ROOT / "data" / "Real_captured")))
    ap.add_argument("--split", default="Test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0, help="Chỉ chạy N ảnh đầu (debug)")
    ap.add_argument("--samples", type=int, default=6, help="Số ảnh so sánh lưu ra")
    ap.add_argument("--post", action="store_true", help="Bật hậu xử lý Lớp 2")
    ap.add_argument("--params", default="results/v2/postprocess_contest.json")
    args = ap.parse_args()

    post_params = None
    if args.post:
        pf = Path(args.params)
        if not pf.exists():
            raise SystemExit(f"Khong thay {pf}. Chay tune_postprocess.py truoc.")
        post_params = PostParams(**json.loads(pf.read_text(encoding="utf-8"))["params"])
        print(f"Post-process: {post_params.to_dict()}")

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("Khong co CUDA, chuyen sang CPU")
        device = "cpu"

    pairs = find_pairs(Path(args.data) / args.split)
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        raise SystemExit("Khong ghep duoc cap anh nao")
    print(f"Thiet bi: {device} | so cap anh: {len(pairs)}")

    model, meta = load_model(args.ckpt, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Checkpoint: epoch {meta['epoch']} | val_loss {meta['val_loss']:.4f} "
          f"| base {meta['base']} | {n_params/1e6:.2f}M tham so")

    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else ROOT / "results" / f"eval_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    t0 = time.time()
    for i, (lp, npth) in enumerate(pairs, 1):
        low = imread_rgb(lp)
        gt = imread_rgb(npth).astype(np.float32) / 255.0

        pred = enhance(model, low, device=device)
        if post_params is not None:
            pred = postprocess(pred, post_params)
        pred_u8 = np.round(pred * 255).astype(np.uint8)

        m = metrics_np(pred)
        m_in = metrics_np(low.astype(np.float32) / 255.0)
        psnr = psnr_np(pred, gt)
        ssim = ssim_np(pred, gt)

        rows.append(
            dict(
                image=lp.name,
                MLI=m[0], CI=m[1], E=m[2], AG=m[3],
                PSNR=psnr, SSIM=ssim, clip_ratio=clip_ratio(pred_u8),
                MLI_in=m_in[0], CI_in=m_in[1], E_in=m_in[2], AG_in=m_in[3],
            )
        )

        if i == 1 or i % 10 == 0 or i == len(pairs):
            el = time.time() - t0
            eta = el / i * (len(pairs) - i)
            print(f"  [{i:3d}/{len(pairs)}] {el:6.1f}s  con ~{eta:5.1f}s  "
                  f"MLI={m[0]:.3f} AG={m[3]:.4f} PSNR={psnr:5.2f} SSIM={ssim:.3f}", flush=True)

        if i <= args.samples:
            vis = np.hstack([low, pred_u8, np.round(gt * 255).astype(np.uint8)])
            cv2.imwrite(str(out_dir / f"compare_{i-1:02d}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    df = pd.DataFrame(rows)
    summary = {
        "MLI": float(df.MLI.mean()),
        "CI": float(df.CI.mean()),
        "E": float(df.E.mean()),
        "AG": float(df.AG.mean()),
        "PSNR": float(df.PSNR.mean()),
        "SSIM": float(df.SSIM.mean()),
        "clip": float(df["clip_ratio"].mean()),
        "n": int(len(df)),
        "ckpt_epoch": meta["epoch"],
        "ckpt_val_loss": meta["val_loss"],
        "ckpt": str(Path(args.ckpt)),
        "split": args.split,
        "post": post_params.to_dict() if post_params else None,
    }
    (out_dir / "metrics_test.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    df.to_csv(out_dir / "per_image_test.csv", index=False, encoding="utf-8")

    print("\n=== KET QUA TREN TEST ===")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}, indent=2))
    print(f"\nAnh so sanh + file: {out_dir}")

    print("\n=== SO VOI MOC ===")
    print(f"{'':14s} {'MLI':>7s} {'CI':>7s} {'E':>7s} {'AG':>7s} {'PSNR':>7s} {'SSIM':>6s} {'zbar':>6s}")
    for name, b in BASELINES.items():
        print(f"{name:14s} {b.get('MLI', float('nan')):7.4f} {b.get('CI', float('nan')):7.4f} "
              f"{b.get('E', float('nan')):7.4f} {b.get('AG', float('nan')):7.4f} "
              f"{b.get('PSNR', float('nan')):7.2f} {b.get('SSIM', float('nan')):6.3f} "
              f"{b.get('zbar', float('nan')):6.3f}")
    z = competition_z(summary)
    print(f"{'BAN':14s} {summary['MLI']:7.4f} {summary['CI']:7.4f} {summary['E']:7.4f} "
          f"{summary['AG']:7.4f} {summary['PSNR']:7.2f} {summary['SSIM']:6.3f} "
          f"{z['zbar']:6.3f}")

    ok = (
        summary["PSNR"] >= FLOOR["PSNR"]
        and summary["SSIM"] >= FLOOR["SSIM"]
        and summary["clip"] < FLOOR["clip_max"]
        and FLOOR["MLI"][0] <= summary["MLI"] <= FLOOR["MLI"][1]
    )
    print("\n=== SAN CHAT LUONG TOI THIEU ===")
    print(f"PSNR >= {FLOOR['PSNR']}: {summary['PSNR']:.2f} -> "
          f"{'PASS' if summary['PSNR'] >= FLOOR['PSNR'] else 'FAIL'}")
    print(f"SSIM >= {FLOOR['SSIM']}: {summary['SSIM']:.3f} -> "
          f"{'PASS' if summary['SSIM'] >= FLOOR['SSIM'] else 'FAIL'}")
    print(f"clip < {FLOOR['clip_max']*100:.0f}%: {summary['clip']*100:.2f}% -> "
          f"{'PASS' if summary['clip'] < FLOOR['clip_max'] else 'FAIL'}")
    print(f"MLI trong {FLOOR['MLI']}: {summary['MLI']:.3f} -> "
          f"{'PASS' if FLOOR['MLI'][0] <= summary['MLI'] <= FLOOR['MLI'][1] else 'FAIL'}")
    print(f"\nTONG: {'DAT' if ok else 'CHUA DAT'}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
