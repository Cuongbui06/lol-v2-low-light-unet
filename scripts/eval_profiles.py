"""Đánh giá model-only và profile hậu xử lý trên cùng một lượt chạy Test.

Mục đích: đo đóng góp của Lớp 2 so với UNet thuần, đồng thời kiểm tra sàn
chất lượng (PSNR >= 17, SSIM >= 0.60, clip < 1%) và tính zbar theo công thức đề.

Chạy:
    python scripts/eval_profiles.py --ckpt checkpoints/run_best_v2.pt

Đọc profile từ results/v2/profiles.json, ghi kết quả vào
results/v2/profiles_eval/:
    metrics_profiles.json   - trung bình từng cấu hình
    per_image_<name>.csv    - từng ảnh
    compare_XX.png          - low | model | profile | GT
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lol_infer import enhance, imread_rgb  # noqa: E402
from src.lol_metrics import clip_ratio, competition_z, metrics_np, psnr_np, ssim_np  # noqa: E402
from src.lol_model import load_model  # noqa: E402
from src.postprocess import PostParams, postprocess  # noqa: E402

FLOOR = {"PSNR": 17.0, "SSIM": 0.60, "clip_max": 0.01, "MLI": (0.35, 0.60)}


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


def summarize(df: pd.DataFrame) -> dict:
    s = {
        "MLI": float(df.MLI.mean()),
        "CI": float(df.CI.mean()),
        "E": float(df.E.mean()),
        "AG": float(df.AG.mean()),
        "PSNR": float(df.PSNR.mean()),
        "SSIM": float(df.SSIM.mean()),
        "clip": float(df["clip_ratio"].mean()),
        "max_clip": float(df["clip_ratio"].max()),
        "clip_over_1pct": int((df["clip_ratio"] >= 0.01).sum()),
        "n": int(len(df)),
    }
    s.update(competition_z(s))
    return s


def floor_ok(s: dict) -> bool:
    return (
        s["PSNR"] >= FLOOR["PSNR"]
        and s["SSIM"] >= FLOOR["SSIM"]
        and s["clip"] < FLOOR["clip_max"]
        and FLOOR["MLI"][0] <= s["MLI"] <= FLOOR["MLI"][1]
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/run_best_v2.pt")
    ap.add_argument("--data", default=os.environ.get(
        "LOLV2_DATA", str(ROOT / "data" / "Real_captured")))
    ap.add_argument("--split", default="Test")
    ap.add_argument("--profiles", default="results/v2/profiles.json")
    ap.add_argument("--out", default="results/v2/profiles_eval")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()

    raw = json.loads(Path(args.profiles).read_text(encoding="utf-8"))
    profiles = raw["profiles"]
    params = {k: PostParams(**v["params"]) for k, v in profiles.items()}
    order = ["model", *profiles.keys()]

    device = args.device
    pairs = find_pairs(Path(args.data) / args.split)
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        raise SystemExit("Khong ghep duoc cap anh nao")
    print(f"Device: {device} | pairs: {len(pairs)} | profiles: {', '.join(order)}")

    model, meta = load_model(args.ckpt, device=device)
    print(f"Checkpoint: epoch {meta['epoch']} | val_loss {meta['val_loss']:.4f}")

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = {name: [] for name in order}
    t0 = time.time()
    for i, (lp, npth) in enumerate(pairs, 1):
        low = imread_rgb(lp)
        gt = imread_rgb(npth).astype(np.float32) / 255.0
        pred = enhance(model, low, device=device)

        variants = {"model": pred}
        for name, p in params.items():
            variants[name] = postprocess(pred, p)

        for name, out in variants.items():
            u8 = np.round(out * 255).astype(np.uint8)
            m = metrics_np(out)
            rows[name].append(
                dict(
                    image=lp.name,
                    MLI=m[0], CI=m[1], E=m[2], AG=m[3],
                    PSNR=psnr_np(out, gt), SSIM=ssim_np(out, gt),
                    clip_ratio=clip_ratio(u8),
                )
            )

        if i <= args.samples:
            vis = [low, np.round(pred * 255).astype(np.uint8)]
            vis += [np.round(variants[n] * 255).astype(np.uint8) for n in profiles]
            vis.append(np.round(gt * 255).astype(np.uint8))
            sheet = np.hstack(vis)
            cv2.imwrite(str(out_dir / f"compare_{i-1:02d}.png"),
                        cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

        if i == 1 or i % 10 == 0 or i == len(pairs):
            el = time.time() - t0
            eta = el / i * (len(pairs) - i)
            print(f"  [{i:3d}/{len(pairs)}] {el:6.1f}s con ~{eta:5.1f}s", flush=True)

    summary = {"ckpt": str(Path(args.ckpt)), "split": args.split,
               "n": len(pairs), "profiles": {}}
    for name in order:
        df = pd.DataFrame(rows[name])
        df.to_csv(out_dir / f"per_image_{name}.csv", index=False, encoding="utf-8")
        s = summarize(df)
        s["label"] = profiles[name]["label"] if name in profiles else "Chi UNet"
        s["params"] = profiles[name]["params"] if name in profiles else None
        s["floor_pass"] = floor_ok(s)
        summary["profiles"][name] = s

    (out_dir / "metrics_profiles.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== KET QUA TEST ===")
    print(f"{'profile':10s} {'MLI':>7s} {'CI':>7s} {'E':>7s} {'AG':>7s} "
          f"{'PSNR':>7s} {'SSIM':>6s} {'clip%':>6s} {'max%':>6s} {'zbar':>6s}  floor")
    for name in order:
        s = summary["profiles"][name]
        print(f"{name:10s} {s['MLI']:7.4f} {s['CI']:7.4f} {s['E']:7.4f} {s['AG']:7.4f} "
              f"{s['PSNR']:7.2f} {s['SSIM']:6.3f} {s['clip']*100:6.2f} "
              f"{s['max_clip']*100:6.2f} {s['zbar']:6.3f}  "
              f"{'PASS' if s['floor_pass'] else 'FAIL'}")

    print(f"\nLuu: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
