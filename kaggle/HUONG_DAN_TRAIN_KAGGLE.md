# Hướng dẫn train v3 trên Kaggle (GPU T4)

Tài liệu này hướng dẫn **từng bước** đưa pipeline train v3 lên Kaggle và lấy kết
quả về repo. Cấu hình mặc định của v3:

| Thành phần | Giá trị mặc định |
|---|---|
| Kiến trúc | UNet 4 tầng, `BASE=48` (**4.33M** tham số), **residual output**: `pred = clamp(x + out(y1), 0, 1)`, lớp `out` khởi tạo 0 |
| Dữ liệu | `Real_captured` 689 cặp Train (620 train / 69 val, seed 827) + 100 cặp Test; `Synthetic` 900 cặp Train + 100 cặp Test để **pretrain** |
| Pretrain | 8 epoch trên `Synthetic`, crop 256, batch 4, `lr=1e-4`, chọn best theo `PSNR + 10·SSIM` |
| Fine-tune | 40 epoch trên `Real_captured`, crop 256, batch 4, `lr=3e-5 → 1e-6` cosine, early stop patience 12 |
| Loss | `1.00·L1 + 0.25·(1−SSIM) + 0.08·VGG16_perceptual + 0.05·Sobel + 0.30·chroma + 0.20·AG + 0.06·MLI` — **không adversarial** |
| Chọn checkpoint | `score = PSNR + 10·SSIM` trên validation |
| Đánh giá Test | 100 ảnh; MLI, CI, E, AG, PSNR, SSIM, chroma, clip, z-score so với mốc AWF; LPIPS nếu có package `lpips` |
| AMP | **Tắt** (fp32; T4 + GroupNorm + fp16 từng gây NaN ở v2) |
| Seed | 827 |

> Vì `BASE=48` khác shape với checkpoint v2 (`BASE=32`), script **không** nạp
> được `run_best_v2.pt` để khởi tạo v3. Nguồn khởi tạo tốt nhất là pretrain
> `Synthetic`. Nếu bạn chủ động đặt `LOL_BASE=32` và `LOL_PRE_EPOCHS=0`, script
> sẽ nạp encoder/decoder v2 và để lớp `out` zero-init để bắt đầu residual.
>
> **Trạng thái run đã hoàn tất:** v3 đã train xong trên Kaggle T4 (pretrain
> `Synthetic` 8 epoch + fine-tune `Real_captured` 40 epoch, best epoch **31**).
> Checkpoint: `checkpoints/run_best_v3.pt`; số liệu: `results/v3/`.
> Kết quả Test 100 ảnh (model-only): PSNR **19.10**, SSIM **0.813**, AG
> **0.0227**, MLI **0.472**, clip **1.06%**, `z̄` **1.428**. v3 **chưa vượt v2**
> về PSNR/SSIM/clip nên repo vẫn lấy v2 làm mặc định; xem kết luận ở `README.md`
> mục 6 và `BAO_CAO_QUY_TRINH.md` mục 7.5.

---

## 1. Chuẩn bị dữ liệu trên máy của bạn

Cần 2 thư mục từ bộ LOL-v2 gốc (repo không phân phối dataset):

```
Real_captured/
  Train/Low/*.png      Train/Normal/*.png
  Test/Low/*.png       Test/Normal/*.png

Synthetic/
  Train/Low/*.png      Train/Normal/*.png
  Test/Low/*.png       Test/Normal/*.png
```

Trên máy bạn, chúng nằm ở:

- `E:\xử lý ảnh\LOL-v2\LOL-v2\Real_captured`
- `E:\xử lý ảnh\LOL-v2\LOL-v2\Synthetic`

Nén từng thư mục thành `.zip` để upload cho nhanh (có thể nén cả hai vào một
dataset, hoặc hai dataset riêng):

```powershell
Compress-Archive -Path "E:\xử lý ảnh\LOL-v2\LOL-v2\Real_captured" `
  -DestinationPath "$env:USERPROFILE\Desktop\Real_captured.zip"
Compress-Archive -Path "E:\xử lý ảnh\LOL-v2\LOL-v2\Synthetic" `
  -DestinationPath "$env:USERPROFILE\Desktop\Synthetic.zip"
```

> `Synthetic` là tuỳ chọn nhưng **rất nên có**: nếu thiếu, script in
> `Khong tim thay Synthetic -> bo qua pretrain` rồi khởi tạo ngẫu nhiên cho
> `BASE=48` (vì checkpoint v2 không khớp shape). Bạn cũng có thể tắt pretrain
> chủ động bằng `LOL_PRE_EPOCHS=0`.
>
> Không cần upload `run_best_v2.pt` cho cấu hình mặc định `BASE=48`.

---

## 2. Tạo Kaggle Dataset (private)

1. Đăng nhập <https://www.kaggle.com>, vào **Datasets → New Dataset**.
2. Kéo thả `Real_captured.zip` và `Synthetic.zip` (hoặc cả thư mục đã giải nén).
3. Đặt tên, ví dụ `lolv2-data-private`, chọn chế độ **Private** (khuyến nghị vì
   bản quyền dataset thuộc nhóm công bố LOL-v2).
4. Bấm **Create**. Kaggle sẽ tự giải nén `.zip`; sau khi xong, đường dẫn trong
   notebook có dạng:
   ```
   /kaggle/input/lolv2-data-private/Real_captured/Train/{Low,Normal}
   /kaggle/input/lolv2-data-private/Real_captured/Test/{Low,Normal}
   /kaggle/input/lolv2-data-private/Synthetic/Train/{Low,Normal}
   /kaggle/input/lolv2-data-private/Synthetic/Test/{Low,Normal}
   ```
   Script tự dò `Real_captured` và `Synthetic` trong `/kaggle/input` bằng
   `rglob`, nên tên thư mục con bên trong dataset không cần giống hệt ví dụ
   miễn là có cấu trúc `Train/{Low,Normal}` và `Test/{Low,Normal}`.

---

## 3. Import notebook lên Kaggle

1. Vào <https://www.kaggle.com/code> → **New Notebook** (hoặc **Create →
   Notebook**).
2. Trong menu **File → Import Notebook** (tuỳ giao diện Kaggle có thể là
   **File → Import**), chọn file:
   ```
   D:\Folder_OpenCode\kaggle\train_lolv2_v3.ipynb
   ```
   Notebook này chỉ có **1 ô code** (`train_v3.py` được nhúng nguyên văn cùng
   phần hướng dẫn ở đầu), nên không sợ chạy nhầm ô markdown.
3. Nếu muốn tự tạo notebook: **New Notebook** → xoá ô mặc định → dán toàn bộ nội
   dung `kaggle/train_lolv2_v3.ipynb` mở bằng editor vào 1 ô code.

---

## 4. Gắn dữ liệu (Add Input) và cấu hình Session

Ở thanh bên phải của notebook:

1. **Data → + Add Input** → tìm dataset `lolv2-data-private` ở mục *Your
   Datasets* → bấm **+** để gắn. Kiểm tra panel Data hiện ra
   `Real_captured/` và `Synthetic/`.
2. **Settings**:
   - **Accelerator**: chọn **GPU T4 x2** (hoặc GPU T4 nếu chỉ có lựa chọn đơn).
     Script tự dùng 1 GPU `cuda`; T4 16 GB là đủ cho batch 4, crop 256.
   - **Internet**: bật **On** để script tải weight `VGG16_Weights.IMAGENET1K_V1`
     (~528 MB) cho perceptual loss. Nếu để Off, xem mục 8.
   - **Persistence**: không bắt buộc.
3. (Không bắt buộc) **Language/Environment**: Python mặc định của Kaggle đã có
   `torch`, `torchvision`, `cv2`, `pandas`; không cần cài thêm gì để train.
   Package `lpips` chỉ dùng để **đo** thêm chỉ số ở cuối, xem mục 7.

---

## 5. (Khuyến nghị) Chạy smoke test trước khi train đủ

Smoke test dùng 16 ảnh train + 4 val + 4 Test của Real và 16 + 4 ảnh
Synthetic, 1 epoch pretrain + 2 epoch fine-tune, crop 128, batch 2 — chỉ để
kiểm tra đường dẫn, VGG, lưu file và đánh giá Test. Trên T4 thường vài phút.

Cách làm trong notebook Kaggle: **thêm một ô code mới ở trên cùng** (nút `+`
phía trên ô code) và dán:

```python
import os
os.environ["LOL_SMOKE"] = "1"
os.environ["LOL_PRE_EPOCHS"] = "1"
os.environ["LOL_EPOCHS"] = "2"
os.environ["LOL_CROP"] = "128"
os.environ["LOL_BATCH"] = "2"
```

Bấm **Run All** (hoặc chạy lần lượt ô trên rồi ô code chính). Khi cần train
thật, **xoá ô override này** (hoặc xoá các dòng `os.environ[...]`) rồi chạy
lại từ đầu.

Bạn cũng có thể smoke test ngay trên máy local (CPU, chậm hơn; không có
`torchvision`/`lpips` thì script tự báo bỏ qua perceptual/LPIPS):

```powershell
cd D:\Folder_OpenCode
$env:LOLV2_DATA = "E:\xử lý ảnh\LOL-v2\LOL-v2\Real_captured"
$env:LOL_SMOKE = "1"
$env:LOL_PRE_EPOCHS = "1"
$env:LOL_EPOCHS = "2"
$env:LOL_CROP = "128"
$env:LOL_BATCH = "2"
python kaggle\train_v3.py
```

Sau khi test, xoá các file sinh ra ở thư mục làm việc (`v3_*`, `metrics_test_v3.json`,
`per_image_test_v3.csv`) để khỏi lẫn với kết quả thật.

---

## 6. Train thật (Save Version → Save & Run All)

1. Đảm bảo không còn ô override smoke test; cấu hình mặc định sẽ chạy
   `BASE=48`, `BATCH=4`, `CROP=256`, `PRE_EPOCHS=8`, `EPOCHS=40`, `LR=3e-5`.
   Muốn đổi cấu hình, sửa trực tiếp các dòng trong phần `CONFIG` ở đầu ô code
   (hoặc thêm ô override `os.environ["LOL_..."]` phía trên):

   | Biến môi trường | Mặc định | Ý nghĩa |
   |---|---|---|
   | `LOL_BASE` | `48` | Số kênh tầng đầu UNet (4.33M tham số) |
   | `LOL_RESIDUAL` | `1` | `1` = residual output, `0` = sigmoid như v2 |
   | `LOL_PRE_EPOCHS` | `8` | Số epoch pretrain Synthetic (`0` = tắt) |
   | `LOL_PRE_LR` | `1e-4` | LR pretrain |
   | `LOL_EPOCHS` | `40` | Số epoch fine-tune Real_captured |
   | `LOL_LR` | `3e-5` | LR fine-tune (cosine về `1e-6`) |
   | `LOL_CROP` | `256` | Kích thước crop train |
   | `LOL_BATCH` | `4` | Batch fine-tune / pretrain (giảm `2` nếu OOM) |
   | `LOL_VGG` | `1` | `0` = bỏ perceptual VGG16 (chạy offline được) |
   | `LOL_LPIPS` | `1` | `0` = bỏ đo LPIPS ở cuối |
   | `LOL_SMOKE` | `0` | `1` = chạy subset nhỏ để test |
   | `LOLV2_DATA`, `LOLV2_SYNTHETIC` | tự dò | Chỉ cần đặt khi chạy local |

2. Bấm **Save Version** (góc trên bên phải) → chọn **Save & Run All (Commit)**
   → **Save**. Đây là cách Kaggle chạy notebook ở chế độ nền và **lưu output**
   vào tab Output; nếu chỉ bấm Run All tương tác rồi đóng tab, output có thể
   mất. Bản commit nên dùng GPU T4 và Internet đã bật ở Settings.
3. Chờ chạy. Script in tiến độ từng epoch, ví dụ:
   ```
   Pretrain Synthetic: .../Synthetic | train 900 | val 100 | epochs 8 | lr 0.0001 | batch 4
   pre ep  1/8 | tr 0.xxxx | va 0.xxxx | PSNR xx.xx SSIM 0.xxxx | score xx.xx | 420s
     -> luu v3_pretrained.pt
   Params: 4.33M | base=48 | residual=True | crop=256 | batch=4 | lr=3e-05 | epochs=40 | vgg=True | init=pretrain_synthetic
   ep   1/40 | tr 0.xxxx | va 0.xxxx | PSNR xx.xx SSIM 0.xxxx | score xx.xx | 150s
     -> luu best
   ```
   - `score = PSNR + 10·SSIM` trên 69 ảnh validation; checkpoint `v3_best.pt` chỉ
     được ghi khi score cao hơn best cũ.
   - Sau 12 epoch liên tiếp không cải thiện, script dừng sớm.
   - `v3_history.csv` và `v3_pre_history.csv` được ghi lại sau mỗi epoch.

**Thời gian dự kiến** (chưa đo trực tiếp trên T4 vì máy phát triển chỉ có CPU;
log `...s` ở mỗi epoch cho biết thời gian thực):

| Giai đoạn | Ước tính trên 1 GPU T4 |
|---|---|
| Pretrain 8 epoch × 900 cặp (crop 256, batch 4, có VGG16) + val 100 ảnh Synthetic | ~40–70 phút |
| Fine-tune 40 epoch × 620 cặp + val 69 ảnh Real mỗi epoch | ~1.5–2.5 giờ |
| Đánh giá Test 100 ảnh (có tile/pad16, LPIPS nếu có) | ~5–15 phút |
| **Tổng** | **~2.5–4 giờ** |

Kaggle cho khoảng 30 giờ GPU T4/tuần; nên chạy smoke trước để chắc chắn không
lỗi đường dẫn/Internet/OOM rồi mới commit bản đầy đủ. Nếu phiên bị ngắt giữa
chừng, mở lại bản commit và chạy lại (script **chưa có** cơ chế resume từ
`v3_last.pt`; `v3_last.pt` được lưu để bạn tự khôi phục nếu cần).

---

## 7. Đọc output trên Kaggle và tải về

Sau khi commit xong, mở tab **Output** (hoặc `/kaggle/working` trong
notebook). Các file chính:

| File | Nội dung |
|---|---|
| `v3_pretrained.pt` | Checkpoint tốt nhất sau pretrain Synthetic (có `base=48`, `residual=True`, `stage=pretrain_synthetic`) |
| `v3_pre_history.csv` | Lịch sử từng epoch pretrain: `train_loss, val_loss, val_psnr, val_ssim, score, MLI, CI, E, AG, lr` |
| `v3_best.pt` | Checkpoint v3 tốt nhất trên validation Real (chọn theo `PSNR + 10·SSIM`); đây là file dùng để suy luận/đánh giá |
| `v3_last.pt` | Checkpoint epoch cuối |
| `v3_history.csv` | Lịch sử từng epoch fine-tune (cùng các cột như trên) |
| `v3_config.json` | Toàn bộ cấu hình: `base`, `residual`, loss weights, `init`, `best_epoch`, `best_score`, số ảnh train/val |
| `metrics_test_v3.json` | Trung bình Test 100 ảnh: `MLI, CI, E, AG, PSNR, SSIM, chroma, gt_chroma, clip, max_clip, clip_over_1pct, LPIPS, zbar, n` |
| `per_image_test_v3.csv` | Chỉ số từng ảnh Test + `clip_ratio`, `LPIPS` |
| `v3_compare_00.png` … `v3_compare_05.png` | 6 ảnh Test đầu: `[Low | v3 | Normal]` ghép ngang |

- `LPIPS` là `null` nếu Kaggle chưa có package `lpips`. Muốn đo, thêm ô code
  phía trên trước khi chạy:
  ```python
  import subprocess, sys
  subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lpips"])
  ```
  (cần Internet; LPIPS chỉ để báo cáo, **không** dùng chọn checkpoint).
- Thư mục `data/` trong `/kaggle/working` chỉ là bản copy dataset để đọc nhanh;
  không cần tải về.
- Tải file về: tab **Output** → menu ba chấm của từng file → **Download**, hoặc
  nút **Download output** để tải cả gói. Nếu file `.pt` tải về bị trình duyệt
  lưu thành `.zip` (PyTorch lưu checkpoint dạng zip), chỉ cần đổi tên
  `v3_best.zip` → `v3_best.pt`, **không giải nén**.

---

## 8. Lỗi thường gặp và cách xử lý

| Hiện tượng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `Khong tim thay Real_captured/Train/{Low,Normal}` | Chưa Add Input, dataset chưa giải nén, hoặc thiếu `Train/Low` & `Train/Normal` | Add Input dataset; mở panel Data kiểm tra cây thư mục; đảm bảo đường dẫn có `Real_captured/Train/Low` và `Train/Normal` |
| `Khong tim thay Synthetic -> bo qua pretrain` | Không gắn dataset Synthetic hoặc sai cấu trúc | Gắn thêm dataset `Synthetic` có `Train/{Low,Normal}`; hoặc chấp nhận train từ đầu bằng `LOL_PRE_EPOCHS=0` (v2 checkpoint vẫn không khớp `BASE=48`) |
| `Khong nap duoc VGG16 (...)` rồi `bo perceptual loss` | Internet Off hoặc không import được `torchvision` | Settings → Internet **On**; hoặc đặt `LOL_VGG=0` để chạy không perceptual (kết quả sẽ kém hơn, vẫn train được) |
| `Bo qua LPIPS (ModuleNotFoundError: No module named 'lpips')` | Kaggle chưa cài `lpips` | Bỏ qua (chỉ mất chỉ số LPIPS), hoặc cài `pip install lpips` ở ô trên; **không** dùng LPIPS để chọn checkpoint nên không ảnh hưởng kết quả model |
| `Khong nap v3...: base 32 khac base 48` | Cố nạp checkpoint v2 vào kiến trúc `BASE=48` | Bỏ checkpoint v2 khỏi input; v3 `BASE=48` khởi tạo từ pretrain Synthetic (hoặc random nếu tắt pretrain). Nếu thật sự muốn fine-tune v2, đặt `LOL_BASE=32`, `LOL_PRE_EPOCHS=0` |
| `CUDA out of memory` | Batch 4 + crop 256 + VGG16 vượt VRAM (hiếm trên T4 16 GB) | Giảm `LOL_BATCH=2` (vẫn giữ `BASE=48`, ưu tiên giữ crop 256); nếu vẫn OOM giảm `LOL_CROP=192`; đóng session khác đang dùng GPU |
| `loss khong huu han, bo qua batch` vài lần | Batch lỗi số học | Script tự bỏ qua batch đó; AMP đã tắt, grad clip 1.0, `error_if_nonfinite=True`. Nếu lặp lại nhiều, kiểm tra ảnh hỏng/NaN trong dataset, giảm LR hoặc đặt `LOL_BASE=32` để thử |
| `NaN` ở val/loss | Thường do AMP fp16 + GroupNorm (lỗi cũ của v2) | Script đã tắt AMP (`AMP=False`); không bật lại fp16 trên T4 |
| Session dừng giữa chừng / mất output | Chỉ bấm Run All tương tác mà không Save Version, hoặc hết giờ GPU | Luôn dùng **Save Version → Save & Run All (Commit)** để chạy nền và lưu output; phiên T4 đủ cho ~2.5–4 giờ |
| `FileNotFoundError` ở `imread_u8` | File ảnh hỏng/thiếu cặp | Kiểm tra dataset; script ghép cặp ưu tiên trùng tên file, fallback số cuối tên |
| Tải `.pt` về thành `.zip` | PyTorch checkpoint là file zip | Đổi tên `.zip` → `.pt`, không giải nén |

---

## 9. Đưa kết quả v3 về repo và dùng thử

Sau khi tải `v3_best.pt` (và các file metrics nếu muốn lưu):

```powershell
cd D:\Folder_OpenCode

# 1. Đặt checkpoint vào repo
copy "$env:USERPROFILE\Downloads\v3_best.pt" checkpoints\run_best_v3.pt
New-Item -ItemType Directory -Force results\v3 | Out-Null
copy "$env:USERPROFILE\Downloads\metrics_test_v3.json" results\v3\metrics_test_v3.json

# 2. Kiểm tra loader nhận đúng base=48, residual=True
python -c "import sys; sys.path.insert(0,'.'); from src.lol_model import load_model; m,meta=load_model('checkpoints/run_best_v3.pt'); print(meta, sum(p.numel() for p in m.parameters()))"

# 3. Chạy thử đúng ảnh đã chẩn đoán
python predict.py --ckpt checkpoints\run_best_v3.pt `
  --input "E:\xử lý ảnh\LOL-v2\LOL-v2\Real_captured\Test\Low\low00691.png" `
  --output out_v3 --post

# 4. Đánh giá lại trên Test 100 ảnh + tune Lớp 2 riêng cho v3 trên validation
$env:LOLV2_DATA = "E:\xử lý ảnh\LOL-v2\LOL-v2\Real_captured"
python scripts\tune_postprocess_v3.py --ckpt checkpoints\run_best_v3.pt --out results\v3
python scripts\eval_profiles.py --ckpt checkpoints\run_best_v3.pt `
  --profiles results\v3\profiles.json --out results\v3\profiles_eval
```

`src/lol_model.py` đã đọc metadata `base` và `residual` trong checkpoint, nên
`predict.py`, `app.py`, các script đánh giá dùng được ngay checkpoint v3 mà
không cần sửa code. Hậu xử lý `visual`/`contest` của v3 được tune riêng bằng
`scripts/tune_postprocess_v3.py` và lưu ở `results/v3/profiles.json`; khi chạy
`predict.py`/`app.py` với checkpoint v3 phải trỏ thêm
`--profiles results\v3\profiles.json`, nếu không sẽ dùng nhầm tham số v2.

Kết quả run thực tế (đã ghi vào README/báo cáo): best epoch 31; Test model-only
PSNR 19.10 / SSIM 0.813 / chroma 7.94 / clip 1.06%; hai profile v3 đạt
19.14/0.813 và 18.52/0.735. v3 **không vượt v2** nên repo giữ v2 làm mặc định.

---

## 10. Phụ lục: train lại v2 (baseline)

Notebook v2 là `kaggle/train_lolv2.ipynb` (1 ô code, `train_kaggle.py`). Quy
trình Kaggle tương tự:

1. Add Input dataset chứa `Real_captured` (không cần `Synthetic`).
2. Settings → Accelerator **GPU T4**, Internet không bắt buộc.
3. Import `kaggle/train_lolv2.ipynb` → **Save Version → Save & Run All**.
4. Output: `run_best.pt`, `run_last.pt`, `run_history.csv`, `run_config.json`,
   `metrics_test.json`, `per_image_test.csv`, `compare_00..05.png`.

Thời gian v2 trên T4 khoảng 40–60 phút (120 epoch, crop 128, batch 8, 1.93M
tham số). Code nằm ở `kaggle/train_kaggle.py`; chi tiết cấu hình và loss xem
`BAO_CAO_QUY_TRINH.md`.
