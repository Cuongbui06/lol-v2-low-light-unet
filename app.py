"""GUI web cuc bo cho mo hinh tang sang LOL-v2.

Chay tu VS Code (Terminal) hoac double-click run_gui.bat:
    python app.py

Sau do mo http://127.0.0.1:7860  (tu dong mo neu khong co --no-browser)

Toan bo xu ly chay tren may, khong gui anh len Internet.
"""
from __future__ import annotations

import argparse
import base64
import json
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.lol_infer import enhance  # noqa: E402
from src.lol_metrics import metrics_np  # noqa: E402
from src.lol_model import load_model  # noqa: E402
from src.postprocess import PostParams, postprocess  # noqa: E402

APP_NAME = "LOL-v2 Low-Light Enhancer"
MAX_UPLOAD = 40 * 1024 * 1024      # 40 MB
WEB_DIR = ROOT / "web"
METRIC_NAMES = ("MLI", "CI", "E", "AG")


# --------------------------------------------------------------------------
# Trang thai dung chung
# --------------------------------------------------------------------------
class AppState:
    def __init__(
        self,
        ckpt: Path,
        params: Path | None,
        profiles_path: Path | None,
        device: str,
    ) -> None:
        self.device = device
        self.lock = threading.Lock()
        t0 = time.perf_counter()
        self.model, self.meta = load_model(ckpt, device=device)
        self.load_ms = (time.perf_counter() - t0) * 1000

        self.profiles: dict[str, dict] = {}
        self.default_profile = ""
        self.params = PostParams()
        self.params_path = ""

        if profiles_path and profiles_path.exists():
            raw = json.loads(profiles_path.read_text(encoding="utf-8"))
            for key, item in raw.get("profiles", {}).items():
                self.profiles[key] = {
                    "label": item.get("label", key),
                    "description": item.get("description", ""),
                    "params": PostParams(**item["params"]),
                }
            if self.profiles:
                self.default_profile = raw.get("default") or next(iter(self.profiles))
                if self.default_profile not in self.profiles:
                    self.default_profile = next(iter(self.profiles))
                self.params = self.profiles[self.default_profile]["params"]
                self.params_path = str(profiles_path)

        if not self.profiles and params and params.exists():
            raw = json.loads(params.read_text(encoding="utf-8"))
            self.params = PostParams(**raw["params"])
            self.params_path = str(params)
            self.profiles["custom"] = {
                "label": "Tùy chỉnh",
                "description": "",
                "params": self.params,
            }
            self.default_profile = "custom"

        if not self.profiles:
            self.profiles["default"] = {
                "label": "Mặc định",
                "description": "",
                "params": self.params,
            }
            self.default_profile = "default"

        self.ckpt = str(ckpt)
        self.params_n = sum(p.numel() for p in self.model.parameters())
        self.default_post = True

    def info(self) -> dict:
        return {
            "app": APP_NAME,
            "checkpoint": self.ckpt,
            "epoch": self.meta["epoch"],
            "val_loss": self.meta["val_loss"],
            "params": self.params_n,
            "device": self.device,
            "load_ms": round(self.load_ms, 1),
            "post_params": self.params.to_dict(),
            "post_params_file": self.params_path,
            "default_post": self.default_post,
            "profiles": [
                {"id": k, "label": v["label"], "description": v["description"]}
                for k, v in self.profiles.items()
            ],
            "default_profile": self.default_profile,
        }


STATE: AppState | None = None


# --------------------------------------------------------------------------
# Anh: decode / encode
# --------------------------------------------------------------------------
def decode_image(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Không đọc được file này. Hãy chọn ảnh JPG/PNG/BMP/WEBP/TIFF.")
    if bgr.shape[0] < 8 or bgr.shape[1] < 8:
        raise ValueError("Ảnh quá nhỏ (cần ít nhất 8×8 pixel).")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode_image(img: np.ndarray, fmt: str, quality: int) -> tuple[str, str]:
    u8 = np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    if fmt == "jpg":
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        mime = "image/jpeg"
    else:
        ok, buf = cv2.imencode(".png", bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 2])
        mime = "image/png"
    if not ok:
        raise RuntimeError("Không mã hoá được ảnh kết quả.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}", mime


def metrics_dict(img: np.ndarray) -> dict:
    m = metrics_np(img)
    return {k: round(float(v), 4) for k, v in zip(METRIC_NAMES, m)}


# --------------------------------------------------------------------------
# HTTP handler
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "LOLv2GUI/1.0"
    protocol_version = "HTTP/1.1"

    # ---------- helpers ----------
    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, msg: str, status: int = 400) -> None:
        self._json({"ok": False, "error": msg}, status=status)

    def log_message(self, fmt: str, *args) -> None:  # bo log mac dinh cho gon
        if args and str(args[0]).startswith("4"):
            sys.stderr.write("[warn] %s\n" % (fmt % args))

    def handle_one_request(self) -> None:
        """Bo qua loi client tu dong ngat ket noi (trinh duyet dong tab)."""
        try:
            super().handle_one_request()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            self.close_connection = True

    # ---------- routes ----------
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            try:
                html = (WEB_DIR / "index.html").read_bytes()
            except OSError:
                self._error("Không tìm thấy web/index.html", 500)
                return
            self._send(200, html, "text/html; charset=utf-8")
        elif path == "/api/info":
            assert STATE is not None
            self._json({"ok": True, **STATE.info()})
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._error("Không tồn tại: " + path, 404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/enhance":
            self._error("Không tồn tại: " + parsed.path, 404)
            return

        q = parse_qs(parsed.query)
        use_post = q.get("post", ["1"])[0] not in ("0", "false", "no")
        fmt = q.get("fmt", ["png"])[0].lower()
        if fmt not in ("png", "jpg"):
            fmt = "png"
        try:
            quality = max(60, min(100, int(q.get("q", ["95"])[0])))
        except ValueError:
            quality = 95

        assert STATE is not None
        profile_id = q.get("profile", [STATE.default_profile])[0] or STATE.default_profile
        profile = STATE.profiles.get(profile_id)
        if use_post and profile is None:
            self._error("Chế độ ảnh không hợp lệ: " + profile_id)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self._error("Không nhận được dữ liệu ảnh.")
            return
        if length > MAX_UPLOAD:
            self._error("Ảnh quá lớn (tối đa 40 MB).", 413)
            return

        data = self.rfile.read(length)
        assert STATE is not None

        try:
            t_start = time.perf_counter()
            src = decode_image(data)
            t_dec = time.perf_counter()

            with STATE.lock:
                out = enhance(STATE.model, src, device=STATE.device)
                t_model = time.perf_counter()
                if use_post:
                    out = postprocess(out, profile["params"])
                t_post = time.perf_counter()

                src_m = metrics_dict(src.astype(np.float32) / 255.0)
                out_m = metrics_dict(out)
                data_url, mime = encode_image(out, fmt, quality)
                t_enc = time.perf_counter()

            h, w = src.shape[:2]
            self._json({
                "ok": True,
                "image": data_url,
                "mime": mime,
                "width": int(w),
                "height": int(h),
                "post": bool(use_post),
                "profile": profile_id if use_post else "",
                "profile_label": profile["label"] if use_post else "",
                "input_metrics": src_m,
                "output_metrics": out_m,
                "ms": {
                    "decode": round((t_dec - t_start) * 1000, 1),
                    "model": round((t_model - t_dec) * 1000, 1),
                    "post": round((t_post - t_model) * 1000, 1),
                    "encode": round((t_enc - t_post) * 1000, 1),
                    "total": round((t_enc - t_start) * 1000, 1),
                },
            })
        except ValueError as exc:
            self._error(str(exc))
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write("[error] %s: %s\n" % (type(exc).__name__, exc))
            self._error("Lỗi khi xử lý ảnh: %s" % exc, 500)


# --------------------------------------------------------------------------
# Khoi dong
# --------------------------------------------------------------------------
def pick_port(host: str, want: int) -> int:
    for port in range(want, want + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit("Khong tim duoc cong trong (da thu %d-%d)." % (want, want + 19))


def main() -> int:
    global STATE

    ap = argparse.ArgumentParser(description=APP_NAME)
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "run_best_v2.pt"))
    ap.add_argument("--profiles", default=str(ROOT / "results" / "v2" / "profiles.json"),
                    help="File nhieu profile hau xu ly (mac dinh: profiles.json)")
    ap.add_argument("--params", default=str(ROOT / "results" / "v2" / "postprocess_contest.json"),
                    help="Fallback khi khong co --profiles")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-post", action="store_true", help="Tat hau xu ly Lop 2 mac dinh")
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[LOL-v2] CUDA khong kha dung, chuyen sang CPU.")
        device = "cpu"

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        print("[LOL-v2] KHONG TIM THAY checkpoint: %s" % ckpt)
        print("         Dat file run_best_v2.pt vao thu muc checkpoints/")
        return 1

    torch.set_grad_enabled(False)
    print("[LOL-v2] Dang nap checkpoint ...")
    STATE = AppState(ckpt, Path(args.params), Path(args.profiles), device)
    print("[LOL-v2] Model san sang: epoch %d | val_loss %.4f | %.2fM tham so | %s"
          % (STATE.meta["epoch"], STATE.meta["val_loss"], STATE.params_n / 1e6, device))
    STATE.default_post = not args.no_post
    print("[LOL-v2] Hau xu ly Lop 2: %s | profile mac dinh: %s"
          % ("BAT" if STATE.default_post else "TAT", STATE.default_profile))
    if len(STATE.profiles) > 1:
        print("[LOL-v2] Profiles: %s" % ", ".join(STATE.profiles.keys()))

    host = args.host
    port = pick_port(host, args.port)
    url = "http://%s:%d" % (host, port)

    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True

    print("[LOL-v2] GUI: %s" % url)
    print("[LOL-v2] Nhan Ctrl+C de dung.")

    if not args.no_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[LOL-v2] Da dung.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
