"""Tìm tham số Lớp 2 (hậu xử lý) trên tập VALIDATION, không đụng vào Test.

Hai profile, hai quy tắc:

    contest  max AG  với  PSNR >= 19.0, SSIM >= 0.65, clip < 1%, MLI in [0.35, 0.60]
             (dùng cho bài thi: tối đa chỉ số đề chấm, chấp nhận ảnh gắt/halo)

    visual   max PSNR  với  AG in [AG_GT, 1.3*AG_GT], SSIM >= 0.78,
             clip < 0.2%, MLI in [0.35, 0.60]
             (dùng cho GUI/CLI mặc định: giữ ảnh tự nhiên, sắc ngang ảnh thật)

Sàn tuyệt đối của đề là PSNR >= 17, SSIM >= 0.60; profile contest giữ biên an
toàn cao hơn vì Test có domain shift (cấu hình chỉ vừa chạm sàn trên validation
đã rớt PSNR/SSIM trên Test).

Chạy:
    python scripts/tune_postprocess.py --ckpt checkpoints/run_best_v2.pt \
        --out results/v2

Ghi ra:
    results/v2/postprocess_grid.csv         - 96 cấu hình contest + chỉ số
    results/v2/postprocess_visual_grid.csv  - 128 cấu hình visual + chỉ số
    results/v2/postprocess_contest.json     - tham số contest + số liệu validation
    results/v2/postprocess_visual.json      - tham số visual + số liệu validation
    results/v2/profiles.json                - 2 profile cho GUI/CLI (mặc định visual)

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

CONTEST_RULE = ("max AG voi bien an toan PSNR>=19, SSIM>=0.65, clip<1%, "
                "MLI 0.35..0.60 (san Test: 17/0.60)")
VISUAL_RULE = ("max PSNR voi AG trong [AG_GT, 1.3*AG_GT], SSIM>=0.78, "
               "clip<0.2%, MLI 0.35..0.60 (giu anh tu nhien)")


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
    ap.add_argument("--profiles-only", action="store_true",
                    help="Chi in lai profiles.json tu 2 file json da co")
    ap.add_argument("--only", choices=["contest", "visual", "all"], default="all",
                    help="Chi quet mot nhom cau hinh")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.profiles_only:
        write_profiles(out_dir)
        return 0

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

    gt_stats = np.mean([metrics_np(g) for g in gts], axis=0)
    ag_gt = float(gt_stats[3])
    print("Val GT: MLI %.4f CI %.4f E %.4f AG %.4f"
          % (gt_stats[0], gt_stats[1], gt_stats[2], gt_stats[3]))

    def sweep(grid: dict, tag: str, csv_name: str):
        combos = list(itertools.product(*grid.values()))
        print("Thu %d cau hinh %s..." % (len(combos), tag))
        rows = []
        t0 = time.time()
        for k, vals in enumerate(combos, 1):
            p = PostParams(**dict(zip(grid.keys(), vals)))
            m = score_all(p)
            rows.append(dict(
                clahe_clip=p.clahe_clip, clahe_strength=p.clahe_strength,
                detail_gain=p.detail_gain, unsharp_amount=p.unsharp_amount,
                sat_gain=p.sat_gain, highlight_rolloff=p.highlight_rolloff,
                MLI=m[0], CI=m[1], E=m[2], AG=m[3], PSNR=m[4], SSIM=m[5],
                clip=m[6], max_clip=m[7], zbar=m[8],
                dPSNR=m[4] - base[4], dSSIM=m[5] - base[5],
            ))
            if k % 16 == 0:
                print("  %d/%d (%.0fs)" % (k, len(combos), time.time() - t0), flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / csv_name, index=False)
        return df

    payloads = {}

    if args.only in ("contest", "all"):
        contest_df = sweep(dict(
            clahe_clip=[0.0, 2.0, 4.0],
            detail_gain=[1.0, 1.4, 1.8, 2.2],
            unsharp_amount=[0.0, 0.2, 0.4, 0.6],
            sat_gain=[1.0, 1.08],
        ), "contest", "postprocess_grid.csv")

        valid = contest_df[(contest_df.SSIM >= 0.65) & (contest_df.PSNR >= 19.0)
                           & (contest_df["clip"] < 0.01)
                           & (contest_df.MLI >= 0.35) & (contest_df.MLI <= 0.60)]
        if len(valid) == 0:
            raise SystemExit("Khong co cau hinh contest nao qua dieu kien")
        valid = valid.sort_values(["AG", "CI", "E"], ascending=False)
        best_c = valid.iloc[0]
        print("\n=== TOP 5 contest ===")
        print("Rule:", CONTEST_RULE)
        cols = ["clahe_clip", "detail_gain", "unsharp_amount", "sat_gain",
                "MLI", "CI", "E", "AG", "PSNR", "SSIM", "clip", "max_clip", "zbar"]
        print(valid.head(5)[cols].to_string(index=False,
                                            float_format=lambda x: f"{x:.4f}"))
        params_c = PostParams(clahe_clip=float(best_c.clahe_clip),
                              detail_gain=float(best_c.detail_gain),
                              unsharp_amount=float(best_c.unsharp_amount),
                              sat_gain=float(best_c.sat_gain))
        payloads["contest"] = (params_c, best_c, CONTEST_RULE, "postprocess_contest.json")

    if args.only in ("visual", "all"):
        visual_df = sweep(dict(
            clahe_clip=[0.0, 1.0],
            detail_gain=[1.0, 1.15, 1.30],
            unsharp_amount=[0.0, 0.15, 0.25],
            sat_gain=[1.0, 1.08],
            highlight_rolloff=[1.0, 0.97],
        ), "visual", "postprocess_visual_grid.csv")

        ok = visual_filter(visual_df, ag_gt, 1.3)
        if len(ok) == 0:
            print("Khong cau hinh nao qua rule visual (AG 1.3x), noi long len 2.0x")
            ok = visual_filter(visual_df, ag_gt, 2.0)
        if len(ok) == 0:
            print("Van khong co: bo rang buoc AG, chi giu SSIM/clip/MLI")
            ok = visual_df[(visual_df.SSIM >= 0.78) & (visual_df["clip"] < 0.002)
                           & (visual_df.MLI >= 0.35) & (visual_df.MLI <= 0.60)]
        if len(ok) == 0:
            print("Van khong co: chi giu SSIM >= 0.75")
            ok = visual_df[visual_df.SSIM >= 0.75]
        if len(ok) == 0:
            raise SystemExit("Khong co cau hinh visual nao hop le")
        ok = ok.sort_values(["PSNR"], ascending=False)
        best_v = ok.iloc[0]
        print("\n=== TOP 5 visual ===")
        print("Rule:", VISUAL_RULE)
        cols_v = ["clahe_clip", "detail_gain", "unsharp_amount", "sat_gain",
                  "highlight_rolloff", "MLI", "CI", "AG", "PSNR", "SSIM",
                  "clip", "max_clip"]
        print(ok.head(5)[cols_v].to_string(index=False,
                                           float_format=lambda x: f"{x:.4f}"))
        params_v = PostParams(
            clahe_clip=float(best_v.clahe_clip),
            detail_gain=float(best_v.detail_gain),
            unsharp_amount=float(best_v.unsharp_amount),
            sat_gain=float(best_v.sat_gain),
            highlight_rolloff=float(best_v.highlight_rolloff))
        payloads["visual"] = (params_v, best_v, VISUAL_RULE, "postprocess_visual.json")

    for tag, (params, best, rule, fname) in payloads.items():
        print("\n[%s] %s" % (tag, params.to_dict()))
        print("[%s] Val: MLI %.4f | CI %.4f | E %.3f | AG %.4f | PSNR %.2f (%+.2f) | "
              "SSIM %.4f (%+.4f) | clip %.2f%% (max %.2f%%) | zbar %.3f"
              % (tag, best.MLI, best.CI, best.E, best.AG, best.PSNR, best.dPSNR,
                 best.SSIM, best.dSSIM, best["clip"] * 100, best["max_clip"] * 100,
                 best["zbar"]))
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
        path = out_dir / fname
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("[%s] Luu: %s" % (tag, path))

    try:
        write_profiles(out_dir)
    except FileNotFoundError as exc:
        print("Chua du 2 profile, bo qua profiles.json:", exc)
    return 0


def visual_filter(df: pd.DataFrame, ag_gt: float, ag_scale: float) -> pd.DataFrame:
    """Anh tu nhien: PSNR cao, AG quanh AG cua anh that, khong chay sang."""
    return df[(df.SSIM >= 0.78) & (df["clip"] < 0.002)
              & (df.MLI >= 0.35) & (df.MLI <= 0.60)
              & (df.AG >= ag_gt) & (df.AG <= ag_scale * ag_gt)]


def write_profiles(out_dir: Path) -> None:
    """Ghi profiles.json tu 2 file json da co."""
    contest = json.loads((out_dir / "postprocess_contest.json").read_text(encoding="utf-8"))
    visual = json.loads((out_dir / "postprocess_visual.json").read_text(encoding="utf-8"))
    profiles = {
        "default": "visual",
        "note": ("Hai profile cung mot checkpoint. 'visual' la mac dinh cho "
                 "GUI/CLI (giu anh tu nhien, PSNR/SSIM cao); 'contest' toi da "
                 "AG/CI/MLI cho bai thi, chap nhan halo va chay sang."),
        "profiles": {
            "visual": {
                "label": "Tự nhiên",
                "description": ("Giữ ảnh gần ảnh thật: CLAHE rất nhẹ, tăng chi tiết "
                                "vừa phải, không làm cháy vùng sáng. PSNR/SSIM cao."),
                "params": visual["params"],
            },
            "contest": {
                "label": "Thi đấu",
                "description": ("Tối đa AG/CI/MLI trong sàn chất lượng: CLAHE + "
                                "unsharp mạnh, ảnh sáng và sắc hơn nhưng có thể "
                                "halo và cháy vùng sáng."),
                "params": contest["params"],
            },
        },
    }
    path = out_dir / "profiles.json"
    path.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Luu:", path)


if __name__ == "__main__":
    raise SystemExit(main())
