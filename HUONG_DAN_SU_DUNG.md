# Hướng dẫn cài đặt & sử dụng — LOL-v2 Low-Light Enhancer

Tài liệu này dành cho **người chưa từng dùng project**: cài từ máy trống, chạy
giao diện kéo–thả, hiểu mô hình làm gì và đóng gói để giao cho người khác.

---

## 0. Tóm tắt nhanh (3 bước)

```powershell
# 1. Cài Python 3.10+ (tick "Add python.exe to PATH") rồi mở Terminal tại thư mục project
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# 2. Chạy giao diện
python app.py

# 3. Trình duyệt tự mở http://127.0.0.1:7860 -> kéo thả ảnh -> Tải ảnh về
```

Không cần GPU. Model 1.93M tham số, xử lý ~1 giây/ảnh 600×400 trên CPU.
Có **2 profile hậu xử lý** dùng chung một checkpoint: **Tự nhiên** (mặc định, giữ
ảnh giống ảnh thật, PSNR/SSIM cao) và **Thi đấu** (tối đa AG/CI/MLI cho bài thi,
ảnh sắc hơn nhưng có thể halo). Tắt công tắc **Lớp 2** để xem output UNet thuần.

---

## 1. Mô hình này làm gì?

**Input:** 1 ảnh bất kỳ (JPG, PNG, BMP, WEBP, TIFF) — thường là ảnh chụp thiếu sáng.
**Output:** 1 ảnh **cùng kích thước**, đã được tăng sáng, tăng tương phản và làm rõ chi tiết.

```
Ảnh tối  ──►  UNet (học từ 620 cặp ảnh thật)  ──►  Hậu xử lý Lớp 2  ──►  Ảnh sáng
```

Đây **không phải** bộ lọc "tăng brightness" đơn giản:

- Model được **học có giám sát** từ 620 cặp `Low → Normal` của bộ LOL-v2
  `Real_captured` (ảnh chụp thật trong nhà, thiếu sáng).
- Model học ánh xạ **pixel-level** (L1 + SSIM) **và** học cả 4 thống kê mà đề
  chấm điểm (MLI, CI, E, AG) — nhờ vậy ảnh ra không chỉ "sáng hơn" mà còn đúng
  độ tương phản, độ chi tiết, độ sắc nét của ảnh thật.
- Lớp 2 là thuật toán cổ điển (CLAHE, guided filter, unsharp, saturation) chạy
  sau model để trả lại độ nét tự nhiên mà mạng nơ-ron làm mất.

**Model KHÔNG làm gì:** không nhận diện vật thể, không xoá nhiễu mạnh, không
phục hồi ảnh mờ do rung tay, không đổi kích thước ảnh.

---

## 2. Yêu cầu máy

| Thành phần | Tối thiểu | Ghi chú |
|---|---|---|
| Hệ điều hành | Windows 10/11 64-bit | macOS/Linux cũng chạy, lệnh tương tự |
| Python | 3.10 trở lên | Đã test với 3.14 |
| RAM | 8 GB | Model chỉ ~8 MB khi load |
| Ổ đĩa | ~1.5 GB | Chủ yếu là PyTorch (~250 MB) |
| GPU | Không cần | CPU xử lý ~0.5–1.5 s/ảnh 600×400 |
| Internet | Chỉ cần khi cài | Sau khi cài, chạy hoàn toàn offline |

---

## 3. Cài đặt từ đầu

### 3.1. Cài Python

1. Tải tại <https://www.python.org/downloads/> (bản 3.10–3.14).
2. Khi cài, **tick ô "Add python.exe to PATH"** ở màn hình đầu tiên.
3. Mở PowerShell/Terminal, kiểm tra:

```powershell
python --version
```

Nếu báo `python is not recognized`, cài lại và tick đúng ô PATH.

### 3.2. Lấy mã nguồn

Giải nén thư mục project (hoặc `git clone`) rồi mở Terminal **tại thư mục đó**:

```powershell
cd duong_dan\den\project
```

Trong thư mục phải thấy `app.py`, `predict.py`, `requirements.txt`, `checkpoints\`.

### 3.3. (Khuyến nghị) Tạo môi trường ảo

Giúp không làm bẩn Python hệ thống:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn script, chạy một lần:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 3.4. Cài thư viện

```powershell
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

> Bản `torch` CPU nhẹ hơn nhiều so với bản CUDA. Nếu máy có NVIDIA và muốn
> nhanh hơn: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
> rồi chạy `python app.py --device cuda`.

### 3.5. Kiểm tra môi trường

```powershell
python -c "import torch, cv2, numpy; print(torch.__version__, cv2.__version__)"
python -c "import sys; sys.path.insert(0,'.'); from src.lol_model import load_model; m,_=load_model('checkpoints/run_best_v2.pt'); print('OK', sum(p.numel() for p in m.parameters()))"
```

Kết quả mong đợi: `OK 1927075`.

---

## 4. Chạy giao diện kéo–thả

### 4.1. Trong Visual Studio Code (khuyến nghị)

1. **File → Open Folder…** → chọn thư mục project.
2. Cài extension **Python** (Microsoft) nếu chưa có.
3. `Ctrl+Shift+P` → **Python: Select Interpreter** → chọn `.venv` (hoặc Python hệ thống).
4. Chạy bằng một trong ba cách:

| Cách | Thao tác |
|---|---|
| Debug | Nhấn **F5**, chọn cấu hình **"GUI keo-tha (web)"** |
| Task | **Ctrl+Shift+B** (task "Chay GUI (web)") |
| Terminal | `python app.py` |

Trình duyệt tự mở `http://127.0.0.1:7860`. Console trong VS Code hiện:

```
[LOL-v2] Model san sang: epoch 101 | val_loss 0.1380 | 1.93M tham so | cpu
[LOL-v2] GUI: http://127.0.0.1:7860
```

Dừng server: bấm nút Stop (ô vuông đỏ) trong VS Code hoặc `Ctrl+C`.

> Muốn xem giao diện **ngay trong VS Code** (không mở Chrome): `Ctrl+Shift+P` →
> **Simple Browser: Show** → nhập `http://127.0.0.1:7860`. Cách này tiện khi
> bạn vừa sửa code vừa xem kết quả.

> Cấu hình F5 nằm trong `.vscode/launch.json`; task nằm trong `.vscode/tasks.json`
> nên mở đúng thư mục project là dùng được ngay.

### 4.2. Không dùng VS Code

Nhấp đôi **`run_gui.bat`** — script tự kiểm tra Python, chạy server và mở trình duyệt.

Hoặc mở Command Prompt:

```powershell
python app.py
```

### 4.3. Cách dùng giao diện

1. **Kéo & thả** ảnh vào ô nét đứt (hoặc bấm để chọn file, hoặc `Ctrl+V` để dán ảnh).
2. Ô cạnh công tắc Lớp 2 chọn **Tự nhiên** (mặc định) hoặc **Thi đấu**.
3. Chờ ~1 giây. Kết quả hiện dạng **so sánh trước/sau**.
4. **Kéo thanh trắng** qua lại để xem chi tiết hai bên.
5. Bảng bên dưới hiển thị 4 chỉ số no-reference trước/sau và % thay đổi.
6. Nhấn **Tải ảnh về** để lưu (`<tên_gốc>_enhanced.png`).

Các nút khác:

| Nút | Chức năng |
|---|---|
| **Chọn profile** | **Tự nhiên** (mặc định): tăng chi tiết nhẹ, nén vùng sáng, giống ảnh thật nhất; **Thi đấu**: CLAHE + unsharp mạnh để tối đa AG/CI/MLI, có thể halo và cháy vùng sáng |
| **Hậu xử lý Lớp 2** | Bật/tắt bước cổ điển sau model. Bật (mặc định) cho ảnh sắc nét hơn; tắt để xem output "thuần AI" |
| **PNG (nét) / JPEG (nhẹ)** | Định dạng file tải về. PNG giữ nguyên chất lượng, JPEG nhẹ hơn |
| **Xử lý lại** | Chạy lại ảnh hiện tại với tuỳ chọn mới |
| **Ảnh khác** | Quay về màn hình kéo–thả |

Ảnh **không** được gửi lên Internet: server chỉ lắng nghe `127.0.0.1` (máy cục bộ).

### 4.4. Tuỳ chọn dòng lệnh của GUI

```powershell
python app.py --port 8000            # đổi cổng
python app.py --no-browser           # không tự mở trình duyệt
python app.py --device cuda          # dùng GPU nếu có
python app.py --ckpt checkpoints\run_best_v2.pt
python app.py --profiles results\v2\profiles.json
python app.py --no-post              # mặc định tắt Lớp 2
```

Nếu cổng bận, app tự thử các cổng tiếp theo và in URL thật ra console.

---

## 5. Chạy bằng dòng lệnh (không cần giao diện)

**1 ảnh:**

```powershell
python predict.py --ckpt "checkpoints\run_best_v2.pt" `
  --input "duong_dan\anh_toi.jpg" --output "out" --post
```

**Cả thư mục (dùng ảnh mẫu trong repo):**

```powershell
python predict.py --input samples\low --output out --post
```

Kết quả: `out\<tên>_enhanced.png`. `--ckpt` mặc định là
`checkpoints\run_best_v2.pt` nên có thể bỏ qua. Bỏ `--post` để chỉ dùng UNet.

**Dùng thử checkpoint v3 (thử nghiệm, không phải mặc định):**

```powershell
python predict.py --ckpt "checkpoints\run_best_v3.pt" `
  --profiles "results\v3\profiles.json" `
  --input "duong_dan\anh_toi.jpg" --output "out_v3" --post
```

Profile v3 dùng đúng tên `visual` / `contest` nhưng tham số khác v2; checkpoint
v3 **không** nạp được vào kiến trúc v2 (`BASE=48` vs `BASE=32`).

---

## 6. Đánh giá lại mô hình (tuỳ chọn — cần dataset)

Chỉ chạy khi có bộ `Real_captured` (Test gồm 100 cặp ảnh). Đặt dataset ở
`data\Real_captured` hoặc trỏ biến môi trường:

```powershell
$env:LOLV2_DATA = "D:\datasets\LOL-v2\Real_captured"
```

```powershell
# đánh giá UNet thuần + profile trong một lượt (khuyến nghị)
python scripts\eval_profiles.py --ckpt checkpoints\run_best_v2.pt
# -> results\v2\profiles_eval\metrics_profiles.json + compare_*.png

# hoặc đánh giá 1 cấu hình, in luôn zbar so với AWF
python scripts\evaluate_test.py --ckpt checkpoints\run_best_v2.pt --post
```

`--data "ổ:\đường_dẫn\Real_captured"` dùng khi dataset để chỗ khác.

---

## 7. Mô hình thực sự làm gì — giải thích thuật toán

### 7.1. Bài toán

Ảnh thiếu sáng bị: (a) tối, thiếu chi tiết vùng tối; (b) tương phản thấp;
(c) màu nhạt; (d) nhiễu hạt. Mục tiêu là học ánh xạ

```
I_low  ──f(·)──►  I_normal     (f học từ 620 cặp ảnh chụp thật)
```

### 7.2. Kiến trúc: UNet 4 tầng (1.93M tham số)

```
Input 3×H×W
  │
  ├─ Encoder 1: 3  → 32    (H×W)        ┐
  ├─ Encoder 2: 32 → 64    (H/2×W/2)    │  giảm dần kích thước,
  ├─ Encoder 3: 64 → 128   (H/4×W/4)    │  tăng số kênh
  ├─ Encoder 4: 128→ 256   (H/8×W/8)    ┘
  │
  ├─ Decoder 3: 256+128 → 128  (upsample + skip)
  ├─ Decoder 2: 128+64  → 64
  ├─ Decoder 1: 64+32   → 32
  └─ Conv 1×1  → 3  → sigmoid  → ảnh [0,1]
```

**Vì sao UNet?**
- Nhánh xuống (encoder) "hiểu" ngữ cảnh: vùng nào là tường, cửa, bàn…
- Nhánh lên (decoder) tái tạo ảnh.
- **Skip connection** nối tầng xuống với tầng lên cùng kích thước → chuyển
  thẳng chi tiết sắc nét, tránh việc ảnh bị mờ khi đi qua "nút thắt" H/8.

Mỗi khối `DoubleConv` = `Conv3×3 → GroupNorm → SiLU → Conv3×3 → GroupNorm → SiLU`.
Xuống mẫu bằng `MaxPool2d(2)`, lên mẫu bằng `ConvTranspose2d(2,2)` (học được phép
nội suy, tốt hơn `Upsample` cố định). Dùng **GroupNorm** thay BatchNorm vì batch
nhỏ (8) và ảnh 600×400; SiLU mượt hơn ReLU.

### 7.3. Hàm loss — dạy model 2 thứ cùng lúc

```python
loss = 1.00 * L1(pred, gt)                 # đúng từng pixel
     + 0.30 * (1 - SSIM(pred, gt))         # đúng cấu trúc/độ tương phản cục bộ
     + 0.05 * |MLI_pred - MLI_gt|          # đúng độ sáng trung bình
     + 0.05 * |CI_pred  - CI_gt|           # đúng độ tương phản toàn cục
     + 0.05 * |E_pred   - E_gt|            # đúng lượng thông tin (entropy)
     + 0.15 * |AG_pred  - AG_gt|           # đúng độ sắc nét
```

- **L1** kéo pixel về đúng màu, ít bị halo hơn L2.
- **SSIM** giữ cấu trúc (mép, vân) — nếu chỉ dùng L1, ảnh sẽ mờ.
- **4 anchor** (MLI, CI, E, AG) là 4 chỉ số đề chấm. Chúng **khả vi** nhờ
  histogram mềm (soft histogram, 64 bins, stride 4) và Sobel cho AG. Nhờ vậy
  model không chỉ "chép ảnh" mà còn tối ưu đúng thứ sẽ được chấm.
- Anchor có trọng số 0.05–0.15, nhỏ hơn L1/SSIM, để không "bịa độ nét" để đẹp
  điểm. Tuy nhiên L1 vẫn chiếm 1.00 nên model có xu hướng làm mượt — đây là
  lý do cần Lớp 2. v3 đã thử perceptual VGG16 + Sobel + chroma/MLI nhưng kết
  quả Test lại thấp hơn v2 (xem mục 11).

### 7.4. Lớp 2 — hậu xử lý cổ điển

UNet train bằng L1/SSIM có xu hướng **làm mượt**, nên AG (độ sắc nét) thấp hơn
ảnh thật. Lớp 2 bù lại bằng 4 bước, tất cả trên kênh sáng L (không đụng màu):

| Bước | Kỹ thuật | Tác dụng |
|---|---|---|
| 1 | **CLAHE** (tuỳ chọn) | Cân bằng tương phản cục bộ ở vùng tối |
| 2 | **Guided filter** tách base/detail, nhân `detail_gain` | Trả lại chi tiết bị mất mà không tạo halo |
| 3 | **Unsharp mask** | Làm nét nhẹ |
| 4 | **Saturation** (HLS) | Bù màu bị nhạt do L1 |

Hai profile được chọn trên **validation (69 ảnh)**, hai quy tắc khác nhau:

| Profile | Quy tắc | CLAHE | detail | unsharp | sat | Val PSNR | Val SSIM | Val AG | Val clip |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tự nhiên** (mặc định) | max PSNR với `AG ∈ [AG_GT, 1.3·AG_GT]`, `SSIM ≥ 0.78`, `clip < 0.2%` | 1.0 | 1.15 | 0.25 | 1.08 | 21.26 | 0.798 | 0.0213 | 0.04% |
| Thi đấu | max AG với `PSNR ≥ 19`, `SSIM ≥ 0.65`, `clip < 1%`, `MLI ∈ [0.35, 0.60]` | 2.0 | 1.80 | 0.60 | 1.08 | 19.63 | 0.671 | 0.0368 | 0.68% |

- Sàn tuyệt đối của đề là `PSNR ≥ 17`, `SSIM ≥ 0.60`; profile Thi đấu giữ
  **biên an toàn** cao hơn vì Test có domain shift.
- **Tự nhiên** ra đời vì Thi đấu tối ưu chỉ số chứ không tối ưu cảm nhận: CLAHE +
  unsharp 0.6 làm cháy vùng sáng và tạo quầng. Tự nhiên chỉ tăng chi tiết nhẹ
  (detail 1.15, unsharp 0.25) nên ảnh giống ảnh thật hơn nhiều.
- Trên Test: Tự nhiên đạt PSNR **19.53**, SSIM **0.795**, AG **0.0323**, clip
  **0.07%**; Thi đấu đạt PSNR 17.51, SSIM 0.643, AG 0.0567, clip 0.87%.
- Ứng viên `detail=2.2` có val AG cao hơn (0.0420) nhưng **clip val 1.21% >
  1%** nên bị loại khỏi profile Thi đấu.
- **Vì sao không đua AG 0.105 của AWF?** Trong 96 cấu hình contest không có điểm
  nào AG ≥ 0.05 mà vẫn `SSIM ≥ 0.60` và `clip < 1%`; AWF có AG = 4× GT Test, đạt
  được nhờ làm nét quá mức. v3 thêm perceptual VGG16 + Sobel + chroma/MLI nhưng
  AG model-only chỉ 0.0227 (gần v2 0.0215) và chroma còn thấp hơn, nên hướng
  “train lại với loss mạnh hơn” chưa giải quyết được vấn đề.

### 7.5. Quá trình train

| Thành phần | Giá trị |
|---|---|
| Dữ liệu | 689 cặp Train, chia 620 train / 69 validation (seed 827); 100 cặp Test giữ riêng |
| Ảnh | 600×400, crop ngẫu nhiên 128×128 khi train |
| Batch | 8 |
| Optimizer | AdamW, `lr=1e-4`, `weight_decay=1e-4` |
| Scheduler | Cosine annealing về `1e-6` |
| Epoch | 120 (early stop patience 30) |
| AMP | **Tắt** — fp16 + GroupNorm trên T4 gây gradient `inf`/`NaN` |
| Kết quả | best epoch **101**, `val_loss = 0.1380` |

Sự cố đáng chú ý: run đầu bật AMP, từ epoch 25 val_loss đứng yên rồi epoch 52
loss thành `NaN` — model hỏng. Sau khi tắt AMP, hạ LR và thêm guard
`clip_grad_norm_(error_if_nonfinite=True)`, lần train lại chạy đủ 120 epoch và
PSNR tăng ~1 dB.

### 7.6. Bốn chỉ số chấm điểm

Với `gray = 0.299R + 0.587G + 0.114B` (ảnh trong [0,1]):

| Chỉ số | Công thức | Ý nghĩa | Ảnh sáng hơn thì |
|---|---|---|---|
| **MLI** | `mean(gray)` | Độ sáng trung bình | tăng |
| **CI** | `std(gray)` | Độ tương phản | tăng (đến mức hợp lý) |
| **E** | `-Σ p·log₂p` (256 bins) | Entropy — lượng thông tin/chi tiết | tăng |
| **AG** | `mean(√((dx²+dy²)/2))` | Average Gradient — độ sắc nét | tăng |

PSNR/SSIM chỉ dùng **kiểm soát chất lượng** (cần ảnh gốc), không phải chỉ số
chấm của đề.

### 7.7. Kết quả trên Test (100 ảnh)

| Phương pháp | MLI | CI | E | AG | PSNR | SSIM | clip |
|---|---:|---:|---:|---:|---:|---:|---:|
| AWF (mốc sàn của đề) | 0.332 | 0.196 | 7.22 | 0.105 | – | – | – |
| UNet thuần (model-only) | 0.4200 | 0.1611 | 7.0809 | 0.0215 | 20.54 | 0.829 | 0.01% |
| **Tự nhiên (mặc định)** | 0.4328 | 0.1734 | 7.2503 | 0.0323 | 19.53 | 0.795 | 0.07% |
| **Thi đấu** | **0.4426** | **0.1976** | **7.5081** | **0.0567** | 17.51 | 0.643 | 0.87% |
| Ảnh Normal (GT) của Test | 0.3706 | 0.1451 | 6.8867 | 0.0266 | – | – | – |

- **Tự nhiên** (mặc định): so với UNet thuần, AG +50% (0.0215 → 0.0323; GT
  0.0266) nhưng PSNR chỉ giảm 1.0 dB (20.54 → 19.53) và SSIM 0.829 → 0.795.
  Clip 0.07%, **không ảnh nào vượt 1%**.
- **Thi đấu**: AG 0.0215 → **0.0567** (+163%), CI 0.1611 → **0.1976** (+23%),
  E +6%, MLI +5.4%; đổi lại PSNR 17.51 / SSIM 0.643 / clip 0.87%.
- Cả hai vẫn qua sàn `PSNR ≥ 17`, `SSIM ≥ 0.60`, `clip < 1%`,
  `MLI ∈ [0.35, 0.60]`. `clip` là tỉ lệ pixel kẹp trung bình trên 100 ảnh.
- **3/4 chỉ số vượt AWF**: MLI +33%, CI +0.8%, E +4.0%; AG còn thấp hơn
  (0.0567 vs 0.105) vì AWF có AG = 4× GT Test.
- **Caveat từng ảnh**: với Thi đấu, 40/100 ảnh clip ≥1% (max 3.10%), 34/100 ảnh
  PSNR < 17, 29/100 ảnh SSIM < 0.60. Sàn chỉ đúng theo trung bình 100 ảnh.
  Tự nhiên không gặp các vấn đề này.

Ảnh so sánh và số từng ảnh nằm trong `results/v2/profiles_eval/`.

**v3 (đã train, thử nghiệm):** checkpoint `checkpoints/run_best_v3.pt`, profile
riêng `results/v3/profiles.json`, kết quả `results/v3/profiles_eval/`:

| Cấu hình v3 | MLI | CI | E | AG | PSNR | SSIM | chroma | clip TB | ảnh clip ≥1% | `z̄` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UNet v3 | 0.4721 | 0.1741 | 7.195 | 0.0227 | 19.10 | 0.813 | 7.94 | 1.06% | 23/100 | 1.428 |
| Tự nhiên v3 | 0.4712 | 0.1733 | 7.187 | 0.0227 | 19.14 | 0.813 | 8.55 | 0.10% | 0/100 | 1.413 |
| Thi đấu v3 | 0.4709 | 0.1868 | 7.344 | 0.0415 | 18.52 | 0.735 | 8.56 | 0.25% | 1/100 | 1.749 |

v3 **không vượt v2** ở PSNR/SSIM/chroma và clip model-only cao hơn, nên v2 vẫn
là bản phát hành. Chi tiết kết luận: `BAO_CAO_QUY_TRINH.md` mục 7.5.

**Về z-score:** đề chấm `z = (metric − μ)/σ` rồi lấy trung bình. Bảng 1
trang 4 của đề có mean ± SD của 5 baseline (AWF, AGCWD, SDD, CLAHE, RRM);
lấy mean và population SD của 5 dòng này được μ/σ chuẩn. Kiểm chứng: áp cho
AWF ra `z̄ = 1.4477`, khớp mốc 1.4479 in trong đề. Kết quả Test:

| Cấu hình | z_MLI | z_CI | z_E | z_AG | z̄ |
|---|---:|---:|---:|---:|---:|
| UNet thuần | 3.583 | 0.271 | 1.216 | −1.147 | 0.981 |
| Tự nhiên (mặc định) | 3.859 | 0.543 | 1.727 | −0.816 | 1.328 |
| **Thi đấu** | **4.069** | **1.074** | **2.509** | **−0.064** | **1.897** |
| AWF (mốc) | 1.683 | 1.046 | 1.632 | 1.430 | 1.448 |
| GT Test (tham chiếu) | 2.521 | −0.078 | 0.616 | −0.991 | 0.517 |

Chỉ profile **Thi đấu vượt mốc AWF** về `z̄` (1.897 > 1.448); profile **Tự nhiên**
đạt 1.328, **thấp hơn AWF**, đổi lại có PSNR/SSIM cao hơn nhiều và 0/100 ảnh
clip ≥ 1%. `z_AG` vẫn âm, nhưng MLI/CI/E bù lại; đây là tối ưu đúng công thức đề.
Xem cách tính và caveat làm tròn ở `README.md` mục 5.

### 7.8. Đối chiếu với phản biện

| Phản biện | Đã xử lý |
|---|---|
| **1. Chỉ số thấp do tự giới hạn** | Grid trên validation sinh 2 profile: **Thi đấu** (tối đa AG trong sàn + biên an toàn) AG +163%, CI +23% so với UNet thuần; **Tự nhiên** (mặc định) giữ PSNR 19.53 / SSIM 0.795 |
| **2. L1 làm mượt/nhạt màu** | Lớp 2 + `sat_gain`; model-only vẫn thấp (AG 0.0215). v3 (`BASE=48`, residual, pretrain Synthetic, perceptual VGG16 + Sobel + chroma/MLI) **đã train xong** nhưng không cải thiện chroma trung bình (7.94 vs v2 8.89) và PSNR thấp hơn; checkpoint phát hành vẫn là v2 |
| **3. Domain shift** | Chốt tham số trên validation với biên an toàn, không tối ưu quá sát sàn; ghi rõ profile sáng hơn GT Test |
| **4. AMP NaN** | Đã tắt AMP; fp32 không phải bottleneck với 1.93M; T4 không hỗ trợ bf16 |
| **5. Thiếu tiling/attention/SOTA** | Tiling cho ảnh >3200 px; attention/perceptual/GAN/SOTA ghi ở hướng phát triển |

---

## 8. Cấu trúc thư mục

```
app.py                  GUI web cục bộ (server + API)
web\index.html          giao diện kéo–thả (HTML/CSS/JS, không cần build)
run_gui.bat             chạy GUI bằng 1 cú nhấp đôi
predict.py              CLI tăng sáng 1 ảnh / cả thư mục
requirements.txt
README.md               tóm tắt kết quả & hướng dẫn nhanh
BAO_CAO_QUY_TRINH.md    báo cáo quy trình, mô hình và kết quả v2
HUONG_DAN_SU_DUNG.md    tài liệu này
LICENSE                 giấy phép MIT
.vscode\
  launch.json           F5 -> chạy GUI
  tasks.json            Ctrl+Shift+B -> chạy GUI
checkpoints\
  run_best_v2.pt        checkpoint chốt (epoch 101, 7.4 MB)
  run_best_v3.pt        checkpoint v3 thử nghiệm (epoch 31, BASE=48, 17 MB)
samples\
  low\                  3 ảnh mẫu thiếu sáng
  normal\               3 ảnh tham chiếu cùng cảnh
src\
  lol_model.py          định nghĩa UNet (khớp checkpoint)
  lol_infer.py          đọc ảnh Unicode-safe, pad16, tile ảnh >3200 px
  lol_metrics.py        MLI, CI, E, AG, PSNR, SSIM, z-score
  postprocess.py        Lớp 2: CLAHE + guided filter + unsharp + saturation
scripts\
  evaluate_test.py      đánh giá trên Test, in bảng so với AWF
  eval_profiles.py      đánh giá UNet thuần + profile trên cùng lượt Test
  tune_postprocess.py   grid 96 cấu hình trên Validation (v2)
  tune_postprocess_v3.py  grid riêng cho v3 (rolloff + detail + contest)
  dataset_stats.py      thống kê 4 chỉ số ảnh gốc
results\
  v2\profiles.json           2 profile L2 cho GUI/CLI (mặc định Tự nhiên)
  v2\postprocess_visual.json  tham số + số liệu validation của Tự nhiên
  v2\postprocess_contest.json tham số + số liệu validation của Thi đấu
  v2\postprocess_grid.csv    96 cấu hình contest + chỉ số
  v2\postprocess_visual_grid.csv  72 cấu hình visual + chỉ số
  v2\profiles_eval\          Test 100 ảnh + ảnh so sánh
  v2\rejected_candidates.json  ứng viên bị loại (clip/Test floor)
  v3\profiles.json           2 profile riêng cho checkpoint v3 (thử nghiệm)
  v3\profiles_eval\          Test 100 ảnh của v3 (model + 2 profile)
  v3\metrics_test_v3.json    số liệu Test model-only xuất từ Kaggle
  v3\v3_history.csv          lịch sử fine-tune 40 epoch
  v3\v3_compare_*.png        6 ảnh so sánh Low | v3 | Normal
kaggle\
  train_kaggle.py       train v2 (L1 + SSIM + anchor)
  train_v3.py           train v3 (BASE=48, residual, pretrain Synthetic,
                        perceptual VGG16 + Sobel + chroma + AG + MLI)
  make_notebook.py      sinh notebook 1 cell từ script trong kaggle/
  train_lolv2.ipynb     notebook train v2 trên Kaggle
  train_lolv2_v3.ipynb  notebook train v3 trên Kaggle
  HUONG_DAN_TRAIN_KAGGLE.md  hướng dẫn train v3/v2 trên Kaggle từng bước
```

---

## 9. Đóng gói để giao cho người khác

### 9.1. Gói tối thiểu (chỉ cần chạy GUI)

Cần **đúng** các mục sau:

```
app.py
web\
run_gui.bat
predict.py
requirements.txt
src\
checkpoints\run_best_v2.pt
results\v2\profiles.json
```

Nén thành `.zip` (chuột phải → Send to → Compressed folder). Dung lượng ~50 KB
+ 7.4 MB checkpoint.

Người nhận làm theo mục 3 và 4 của tài liệu này là chạy được.

### 9.2. Gói đầy đủ (kèm báo cáo, kết quả, notebook)

Thêm `README.md`, `HUONG_DAN_SU_DUNG.md`, `scripts\`, `kaggle\`, `results\`.
**Không** kèm dataset (nặng ~800 MB) — ghi link tải riêng.

Trước khi nén, xoá rác:

```powershell
Remove-Item -Recurse -Force .venv, __pycache__, src\__pycache__ -ErrorAction SilentlyContinue
```

### 9.3. Cài offline (máy không có Internet)

Trên máy **có** mạng, cùng phiên bản Python:

```powershell
python -m pip download -r requirements.txt -d wheels --only-binary=:all:
python -m pip download torch --index-url https://download.pytorch.org/whl/cpu -d wheels
```

Chép cả thư mục `wheels\` sang máy đích rồi:

```powershell
python -m pip install --no-index --find-links wheels -r requirements.txt
python -m pip install --no-index --find-links wheels torch
```

### 9.4. (Tuỳ chọn) Đóng gói thành `.exe`

Chỉ nên làm nếu người nhận **không** cài được Python:

```powershell
python -m pip install pyinstaller
pyinstaller --noconfirm --windowed --name LOLv2Enhancer --add-data "web;web" --add-data "checkpoints;checkpoints" --add-data "results;results" app.py
```

Lưu ý:

- File `.exe` sẽ nặng **1.5–2.5 GB** vì phải nhúng PyTorch.
- Build mất 10–20 phút, dễ bị antivirus cảnh báo.
- Cách này **không** mở trình duyệt tự động nếu thiếu `--add-data`.
- Khuyến nghị: giao kèm Python + `run_gui.bat` nhẹ và ổn định hơn nhiều.

### 9.5. Checklist trước khi bàn giao

- [ ] Máy sạch chạy được `python app.py` và kéo thả 1 ảnh ra kết quả
- [ ] `run_gui.bat` mở đúng trình duyệt
- [ ] `checkpoints\run_best_v2.pt` mở được (không phải file `.zip` hỏng)
- [ ] README + tài liệu này có trong gói
- [ ] Đã xoá `.venv`, `__pycache__`, ảnh test cá nhân
- [ ] Ghi rõ trong mail: phiên bản Python đã test, lệnh chạy, thời gian xử lý

---

## 10. Lỗi thường gặp

| Lỗi | Nguyên nhân | Cách xử lý |
|---|---|---|
| `python is not recognized` | Chưa thêm Python vào PATH | Cài lại, tick "Add python.exe to PATH", hoặc dùng `py` thay `python` |
| `No module named torch` | Chưa cài thư viện | Chạy lại mục 3.4, kiểm tra đúng môi trường/venv |
| `No module named cv2` | Thiếu opencv | `python -m pip install opencv-python` |
| `KHONG TIM THAY checkpoint` | Sai đường dẫn | Đặt `run_best_v2.pt` trong `checkpoints\` hoặc truyền `--ckpt` |
| File `.pt` tải từ Kaggle là `.zip` | PyTorch lưu dạng zip | **Không giải nén** — chỉ đổi tên `run_best.zip` → `run_best_v2.pt` |
| Trình duyệt không tự mở | Bị chặn popup | Mở tay `http://127.0.0.1:7860` |
| `Address already in use` | Cổng bận | App tự đổi cổng; hoặc `--port 8000` |
| Windows Defender hỏi khi chạy `.bat` | File tải từ Internet | More info → Run anyway |
| `Chế độ ảnh không hợp lệ` | Thiếu `profiles.json` hoặc sai `--profile` | Kiểm tra `results\v2\profiles.json`; 2 profile hợp lệ là `visual` (mặc định) và `contest` |
| Không thấy ô chọn profile | Không tìm thấy `profiles.json` | Copy file vào `results\v2\`, hoặc chạy với `--params` |
| Ảnh ra quá sáng | Profile cố ý sáng hơn GT; hoặc domain shift | Tắt **Lớp 2**, hoặc chỉnh `clahe_strength` trong `profiles.json` |
| Xử lý chậm 3–5 s | Ảnh lớn / CPU yếu | Bình thường; có thể `--device cuda` nếu có GPU |
| Ảnh >3200 px chậm ~90 s | Tiling fallback (4000×3000) | Bình thường; resize bớt nếu không cần giữ độ phân giải |
| Vệt nối/tông lệch nhẹ ở ảnh rất lớn | GroupNorm khác nhau giữa tile | Dùng ảnh ≤3200 px, hoặc chấp nhận fallback |
| Lỗi font tiếng Việt trong console | Console dùng cp1252 | Không ảnh hưởng kết quả; xem log trong VS Code (UTF-8) |

---

## 11. Giới hạn đã biết

1. **Domain shift:** GT của Test tối hơn Train (MLI 0.371 vs 0.447). Model học
   theo Train nên ảnh ra sáng hơn GT Test (MLI 0.433–0.443) vì đề thưởng MLI cao.
2. **AG vẫn thấp hơn AWF** (0.0567 vs 0.105). AWF có AG = 4× GT Test; trong
   grid contest 96 cấu hình, ứng viên AG 0.0420 (val) bị loại vì clip 1.21% >
   1%; profile hợp lệ cao nhất có AG val 0.0368 (Test 0.0567). v3 thêm
   perceptual loss nhưng AG model-only chỉ 0.0227, không cải thiện.
3. **Model-only AG thấp** (0.0215 < GT 0.0266): L1 loss làm mượt; Lớp 2 bù lại.
4. **Chất lượng thị giác còn trung bình**: kể cả profile Tự nhiên, ảnh vẫn mượt
   hơn ảnh Normal (PSNR 19.53, SSIM 0.795). Đây là hạn chế của UNet 1.93M +
   loss L1, không phải của hậu xử lý. v3 (4.33M + perceptual) không khắc phục
   được: PSNR 19.10, SSIM 0.813, chroma 7.94 (v2: 8.89).
4b. **`z̄` của profile Tự nhiên (1.328) thấp hơn mốc AWF (1.448)**; chỉ profile
   Thi đấu (1.897) vượt mốc AWF, đổi lại ảnh gắt, halo và nhiều ảnh clip ≥ 1%.
5. **Tiling chỉ là fallback** cho ảnh >3200 px; 4000×3000 mất ~90 s CPU và có
   thể lệch tông nhẹ do GroupNorm. Ảnh rất lớn nên resize.
6. **Không xử lý nhiễu mạnh:** ảnh ISO cao sẽ còn hạt.
7. **Kiến trúc thuần UNet:** chưa có attention. v3 (`BASE=48`, residual,
   pretrain Synthetic, perceptual VGG16 + Sobel + chroma/MLI) **đã train
   xong** nhưng Test thấp hơn v2 và clip cao hơn; checkpoint phát hành vẫn là
   v2. v3 chỉ dùng khi chỉ định rõ `--ckpt checkpoints\run_best_v3.pt
   --profiles results\v3\profiles.json`.
8. **Chưa so sánh với SOTA** (Retinexformer, KinD++) — chỉ đối chiếu với mốc
   sàn AWF của đề.
9. **Sàn chỉ đúng theo trung bình (profile Thi đấu):** 40/100 ảnh clip ≥1%
   (max 3.10%), 34/100 ảnh PSNR < 17, 29/100 ảnh SSIM < 0.60. Nếu chấm từng ảnh,
   dùng profile Tự nhiên (0/100 ảnh clip ≥1%).
10. **v2 chỉ train trên Real_captured**, chưa dùng bộ Synthetic (900 ảnh
    384×384); v3 có pretrain Synthetic 8 epoch nhưng vẫn chưa vượt v2.

---

*Tài liệu đi kèm project LOL-v2 Low-Light Enhancement — UNet + hậu xử lý Lớp 2.*
