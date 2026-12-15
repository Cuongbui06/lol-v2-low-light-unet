# Báo cáo quy trình, mô hình và kết quả

**Đề tài:** Tăng sáng ảnh thiếu sáng trên bộ **LOL-v2 `Real_captured`** bằng
**UNet học có giám sát + hậu xử lý cổ điển** (LOL-v2 Low-Light Enhancer).

**Phạm vi tài liệu:** mô tả cách làm, mô hình đang phát hành, kết quả đã đo trên
100 ảnh Test và 69 ảnh validation, cùng trạng thái pipeline v3. Mọi số liệu kết
quả trong tài liệu này là của **mô hình v2 đang phát hành** trừ khi ghi rõ khác.
Pipeline **v3** (`BASE=48`, residual, perceptual loss) **đã train xong** trên
Kaggle; kết quả Test 100 ảnh được ghi ở mục 7.5 nhưng **không vượt v2**, nên
không được dùng làm mặc định.

**Nguyên tắc báo cáo:** chỉ đối chiếu với **mốc AWF của đề** (`z̄ = 1.448`) và
sàn chất lượng PSNR/SSIM/clip; **không** so sánh hay tuyên bố vượt các phương
pháp SOTA (Antigravity, KinD, Retinexformer…). Hạn chế được nêu thẳng.

---

## 1. Tóm tắt nhanh

- **Hệ thống 2 lớp:**
  1. **UNet 4 tầng** (`BASE=32`, 1.93M tham số) học ánh xạ Low → Normal trên 620
     cặp ảnh Train, chọn checkpoint epoch 101 theo validation.
  2. **Hậu xử lý cổ điển (Lớp 2)** gồm CLAHE nhẹ, guided filter, unsharp mask,
     saturation trên kênh sáng L; có **2 profile** `visual` (mặc định GUI/CLI) và
     `contest` (cho bài thi).
- **Sản phẩm:** GUI kéo–thả offline `http://127.0.0.1:7860`, CLI `predict.py`,
  checkpoint `checkpoints/run_best_v2.pt`, số liệu tái lập trong `results/v2/`.
- **Kết quả Test 100 ảnh (mô hình v2 + Lớp 2):**

  | Profile | MLI | CI | E | AG | PSNR | SSIM | clip TB | `z̄` vs AWF |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Tự nhiên (mặc định) | 0.4328 | 0.1734 | 7.250 | 0.0323 | 19.53 | 0.795 | 0.07% | 1.328 |
  | Thi đấu | 0.4426 | 0.1976 | 7.508 | 0.0567 | 17.51 | 0.643 | 0.87% | **1.897** |
  | AWF (mốc đề) | 0.332 | 0.196 | 7.22 | 0.105 | – | – | – | 1.448 |
  | Ảnh Normal (GT Test) | 0.3706 | 0.1451 | 6.887 | 0.0266 | – | – | – | 0.517 |

- **Diễn giải trung thực:** profile **Thi đấu** vượt mốc AWF về `z̄`
  (1.897 > 1.448) nhưng ảnh gắt, 40/100 ảnh clip ≥ 1%, PSNR/SSIM thấp. Profile
  **Tự nhiên** giữ ảnh sạch hơn (PSNR 19.53, SSIM 0.795, 0/100 ảnh clip ≥ 1%)
  nhưng `z̄ = 1.328` **thấp hơn** mốc AWF 1.448. Cả hai qua sàn trung bình
  PSNR ≥ 17, SSIM ≥ 0.60, clip < 1%.
- **Hạn chế chính:** UNet 1.93M train bằng L1 hội tụ về ảnh trung bình → bạc
  màu, mất texture, vùng tối còn mờ; trên ảnh `low00691.png` chroma 8.25 so
  với GT 12.56, AG 0.0157 so với GT 0.0195, MLI 0.5516 so với GT 0.4390. Đây là
  lý do có v3 (đã train; kết quả ở mục 7.5).

---

## 2. Quy trình tổng thể

```
Dữ liệu LOL-v2 Real_captured (689 Train + 100 Test, 600×400)
        │
        ├── Chia Train theo seed 827: 620 train / 69 validation (cố định)
        │
        ├── [v2, đã train] UNet 1.93M, crop 128, batch 8, 120 epoch
        │       loss = L1 + SSIM + anchor MLI/CI/E/AG
        │       chọn best theo val_loss → checkpoints/run_best_v2.pt
        │
        ├── [Lớp 2, đã tune] grid trên validation (69 ảnh)
        │       96 cấu hình contest + 72 cấu hình visual
        │       → results/v2/profiles.json (mặc định visual)
        │
        ├── [Đánh giá, đã chạy] Test 100 ảnh
        │       model-only + visual + contest; PSNR/SSIM/clip/z-score vs AWF
        │       → results/v2/profiles_eval/
        │
        └── [v3, đã train xong – thử nghiệm, không phải mặc định]
                BASE=48 (4.33M), residual output, pretrain Synthetic 8 epoch,
                fine-tune 40 epoch; perceptual VGG16 + Sobel + chroma + AG + MLI
                → best epoch 31, checkpoints/run_best_v3.pt + results/v3/
                → kết quả Test thấp hơn v2 (mục 7.5)
```

Điểm cần nhấn: validation và Test tách biệt; tham số Lớp 2 chốt trên validation
và chỉ chạy kiểm chứng trên Test (có caveat ở mục 9). Test không dùng để train
hay chọn trọng số mạng.

---

## 3. Dữ liệu

### 3.1. Nguồn và cấu trúc

| Hạng mục | Giá trị |
|---|---|
| Bộ dữ liệu | **LOL-v2 `Real_captured`** (bài báo *Low-Light Image Enhancement with Wavelet-based Diffusion Models*) |
| Train | 689 cặp Low/Normal, ảnh 600×400 |
| Test | 100 cặp Low/Normal, ảnh 600×400 (giữ riêng, chỉ dùng đánh giá) |
| Ghép cặp | theo số trong tên file: `low00690.png` ↔ `normal00690.png`; cũng ưu tiên trùng tên file trong script v3 |
| Chia tập v2 | **620 train / 69 validation**, seed **827**, cố định |
| Augment v2 | random crop 128×128 + lật ngang |
| Sửa lỗi AMP | tắt fp16 vì gây NaN trên GPU T4 (mục 5.2) |
| Quyền phân phối | Dataset thuộc tác giả LOL-v2; repo **không kèm** dataset, chỉ kèm 3 cặp ảnh mẫu trong `samples/` để demo |

Thư mục dữ liệu gốc cần có:

```
Real_captured/
  Train/Low/     Train/Normal/
  Test/Low/      Test/Normal/
Synthetic/                       # dùng cho pretrain v3
  Train/Low/     Train/Normal/
  Test/Low/      Test/Normal/
```

Script v2/v3 tự tìm `Real_captured` trong `/kaggle/input`, biến môi trường
`LOLV2_DATA`, hoặc `data/Real_captured`. Người dùng có thể đặt:
`$env:LOLV2_DATA = "E:\xử lý ảnh\LOL-v2\LOL-v2\Real_captured"`.

### 3.2. Điểm đặc biệt của dữ liệu đã phát hiện

- **Test/Normal có 43 ảnh Normal khác nhau cho 100 ảnh Low** (43 nhóm trùng byte);
  **Train/Normal có 61 nhóm**. Đây là đặc tính của bản phát hành LOL-v2, không
  phải lỗi ghép cặp của repo. Vì vậy ảnh mẫu `low00691` bị trùng GT byte với
  `00690` nên đã thay bằng cặp `00696` trong `samples/`, `docs/demo.jpg` và
  `docs/profiles.jpg`.
- **Domain shift Train ↔ Test:** GT Test tối hơn và sắc nét hơn GT Train (MLI
  trung bình 0.371 vs 0.447; AG 0.027 vs 0.019). Vì vậy cấu hình chỉ vừa qua sàn
  trên validation có thể rớt PSNR/SSIM khi sang Test; Lớp 2 được chọn với biên
  an toàn.
- **Ảnh mẫu trong repo:** 3 cặp `low00690`, `low00692`, `low00696` cùng GT tương
  ứng ở `samples/normal/`, kèm `samples/README.md` ghi rõ bản quyền và mục đích
  minh hoạ.

---

## 4. Mô hình sử dụng

### 4.1. Kiến trúc UNet v2 (đang phát hành)

| Thành phần | Chi tiết |
|---|---|
| Kiểu | UNet 4 tầng encoder–decoder, skip connection |
| Kênh theo tầng | `3 → 32 → 64 → 128 → 256` (encoder); decoder `256 → 128 → 64 → 32` |
| Khối tích chập | `DoubleConv`: `Conv3×3(padding=1, bias=False) → GroupNorm(g=min(8, C)) → SiLU` lặp 2 lần |
| Xuống mẫu | `MaxPool2d(2)` |
| Lên mẫu | `ConvTranspose2d(2, 2)` (học được) + nối skip cùng kích thước |
| Đầu ra | `Conv1×1(32 → 3)` → `Sigmoid` → RGB trong `[0, 1]` |
| Tham số | **1,927,075** (~1.93M); file checkpoint ~7.4 MB |
| Đầu vào | ảnh RGB chuẩn hoá `/255`, tensor `3×H×W`; khi suy luận pad reflect lên bội 16 rồi cắt về kích thước gốc, clamp `[0,1]` |
| Suy luận ảnh lớn | ảnh ≤ 3200 px chạy 1 lượt; ảnh > 3200 px dùng tiling fallback 1536/192 trong `src/lol_infer.py` |
| Đọc ghi ảnh | Unicode-safe cho Windows: `np.fromfile` + `cv2.imdecode` trong `src/lol_infer.py` |
| Checkpoint | `checkpoints/run_best_v2.pt`: epoch 101, `val_loss=0.1380`, `base=32`, `residual=False` |

**Vì sao chọn UNet nhỏ?** Train nhanh trên Kaggle T4 (40–60 phút), chạy CPU
~0.5–1.5 s/ảnh 600×400, đủ để học ánh xạ Low→Normal có giám sát. Giới hạn của
`BASE=32` là nút thắt H/8 chỉ có 256 kênh, dễ mất texture/màu ở vùng tối.

### 4.2. Kiến trúc v3 (`BASE=48`, residual) — đã train, thử nghiệm

Code trong `kaggle/train_v3.py` và notebook `kaggle/train_lolv2_v3.ipynb` (kèm
hướng dẫn chạy chi tiết ở `kaggle/HUONG_DAN_TRAIN_KAGGLE.md`). Run thực tế:
pretrain `Synthetic` 8 epoch (best epoch 8) + fine-tune `Real_captured` 40
epoch, **best epoch 31**, checkpoint `checkpoints/run_best_v3.pt` (4.33M tham
số). Kết quả Test ở mục 7.5: **thấp hơn v2**, nên v3 không phải mặc định.

| Thành phần | v2 (đang dùng) | v3 (đã train, thử nghiệm) |
|---|---|---|
| `BASE` / params | 32 → 1.93M | **48 → 4.33M** |
| Đầu ra | `sigmoid(out(y1))` | **Residual**: `clamp(x + out(y1), 0, 1)`; lớp `out` zero-init để khởi đầu đúng bằng ảnh gốc |
| Khởi tạo | train từ đầu, crop 128, batch 8 | **Pretrain `Synthetic`** 8 epoch (900 cặp 384×384) → fine-tune `Real_captured` 40 epoch, crop 256, batch 4 |
| Loss | L1 + SSIM + anchor MLI/CI/E/AG | L1 + SSIM + **VGG16 perceptual** + Sobel + **chroma** + AG + **MLI**; **không adversarial** |
| Optimizer / LR | AdamW `1e-4 → 1e-6` cosine | AdamW `3e-5 → 1e-6` cosine (pretrain `1e-4 → 1e-5` cosine) |
| AMP | Tắt (fp16 + GroupNorm gây NaN trên T4) | Tắt |
| Chọn best | `val_loss` | `PSNR + 10·SSIM` trên validation |
| Đánh giá thêm | PSNR/SSIM/clip/z-score | Thêm LPIPS (nếu có `lpips`), chroma, clip |
| Tương thích loader | `src/lol_model.py` đọc `base=32, residual=False` | Loader đã hỗ trợ metadata `base=48, residual=True`; v2 checkpoint `BASE=32` **không** khớp shape `BASE=48` nên v3 không nạp v2 để khởi tạo |

**Lý do chọn các thay đổi này (ưu tiên “ít mất thông tin”):**
- `BASE=48`: bottleneck rộng hơn 1.5× → giữ nhiều texture/màu ở vùng tối hơn,
  đổi lại chậm hơn và cần batch nhỏ (4) để vừa T4.
- **Residual output**: thay vì để mạng vẽ lại toàn bộ ảnh (dễ mất cấu trúc),
  mạng học phần chênh `delta` cộng vào ảnh gốc; zero-init `out` làm điểm xuất
  phát là ảnh gốc nguyên vẹn.
- **Pretrain Synthetic**: thêm 900 cặp 384×384 trước khi fine-tune 620 cặp thật
  để học cấu trúc chung, giảm overfit; Synthetic `Test` 100 cặp dùng chọn
  checkpoint pretrain, không liên quan Test Real.
- **Không adversarial**: GAN tạo texture *trông thật* nhưng có thể bịa chi tiết
  không có trong ảnh gốc, thường làm giảm PSNR/SSIM; không phù hợp mục tiêu bảo
  toàn thông tin.
- **Tăng chroma (0.15 → 0.30) và MLI anchor (0.03 → 0.06)**: nhắm trực tiếp
  lỗi bạc màu và quá sáng đã đo trên ảnh thực (mục 7.5).

### 4.3. Hàm mất mát

**v2 (đã train)** — trong `kaggle/train_kaggle.py`:

```
L_v2 = 1.00 · L1(pred, gt)
     + 0.30 · (1 − SSIM(pred, gt))
     + 0.05 · |MLI_pred − MLI_gt|
     + 0.05 · |CI_pred  − CI_gt |
     + 0.05 · |E_pred   − E_gt  |
     + 0.15 · |AG_pred  − AG_gt |
```

- **L1** ổn định, giữ độ sáng/màu trung bình, ít halo hơn L2; **SSIM** giữ cấu
  trúc cục bộ.
- **4 anchor** là 4 chỉ số no-reference của đề: `MLI`/`CI` là mean/std ảnh xám;
  `E` tính bằng **histogram mềm** (tam giác, 64 bin, stride 4) để khả vi; `AG`
  bằng sai phân hữu hạn. Trọng số nhỏ hơn L1 để không “bịa nét” để đẹp điểm.
- **Hệ quả đã quan sát:** L1 chiếm 1.00 → model hội tụ về ảnh trung bình, làm
  mượt và nhạt màu; Lớp 2 chỉ bù được độ nét/màu bề mặt, không khôi phục thông
  tin đã mất.

**v3 (đã train, thử nghiệm)** — trong `kaggle/train_v3.py`:

```
L_v3 = 1.00 · L1(pred, gt)
     + 0.25 · (1 − SSIM(pred, gt))
     + 0.08 · Perceptual_VGG16_L1(pred, gt)     # relu1_2, relu2_2, relu3_3, relu4_3
     + 0.05 · Sobel_L1(pred, gt)                # cạnh/biên độ gradient
     + 0.30 · Chroma_L1(pred, gt)               # (R−Y, B−Y) xấp xỉ Cb/Cr
     + 0.20 · |AG_pred  − AG_gt |
     + 0.06 · |MLI_pred − MLI_gt|
     + 0.00 · Adversarial
```

Perceptual dùng VGG16 pretrained ImageNet, đóng băng toàn bộ trọng số, chỉ lấy
feature ở 4 tầng; nếu không có Internet/torchvision thì script tự bỏ qua
perceptual và in cảnh báo (vẫn train được nhưng chất lượng kỳ vọng thấp hơn).
LPIPS chỉ đo ở cuối trên Test để báo cáo, **không** dùng chọn checkpoint.

### 4.4. Lớp 2 — hậu xử lý cổ điển

Thực hiện tuần tự trên ảnh float `[0,1]` (`src/postprocess.py`):

| Bước | Kỹ thuật | Vai trò |
|---|---|---|
| 1 | **CLAHE** trên kênh L (LAB), trộn với L gốc theo `clahe_strength` | tăng tương phản cục bộ ở vùng tối |
| 2 | **Guided filter** tách base/detail, cộng `detail_gain · (L − guided(L))` | trả chi tiết bị L1 làm mượt, ít halo |
| 3 | **Unsharp mask** `L + k·(L − Gaussian(L))` | làm nét nhẹ |
| 4 | **Saturation** (HLS) | bù màu nhạt do L1 |

Tham số 2 profile (`results/v2/profiles.json`, mặc định `visual`):

| Tham số | Tự nhiên (`visual`, mặc định) | Thi đấu (`contest`) |
|---|---:|---:|
| `clahe_clip` | 1.0 | 2.0 |
| `clahe_tile` | 8 | 8 |
| `clahe_strength` | 0.5 | 0.5 |
| `detail_gain` | 1.15 | 1.80 |
| `gf_radius` / `gf_eps` | 4 / 0.01 | 4 / 0.01 |
| `detail_thresh` | 0.0 | 0.0 |
| `unsharp_amount` | 0.25 | 0.60 |
| `unsharp_sigma` | 1.0 | 1.0 |
| `highlight_rolloff` | 1.0 | 1.0 |
| `sat_gain` | 1.08 | 1.08 |
| `target_mli` | 0.0 | 0.0 |

**Quy tắc chọn profile trên validation (69 ảnh):**
- `visual`: max PSNR với `AG ∈ [AG_GT, 1.3·AG_GT]`, `SSIM ≥ 0.78`,
  `clip < 0.2%`, `MLI ∈ [0.35, 0.60]`.
- `contest`: max AG với `PSNR ≥ 19`, `SSIM ≥ 0.65`, `clip < 1%`,
  `MLI ∈ [0.35, 0.60]`.
- Sàn tuyệt đối của đề dùng kiểm tra cuối: `PSNR ≥ 17`, `SSIM ≥ 0.60`,
  `clip < 1%`, `MLI ∈ [0.35, 0.60]`.
- `visual` là mặc định GUI/CLI vì tối ưu cảm nhận gần ảnh thật; `contest` chỉ
  dùng khi nộp bài, ưu tiên chỉ số no-reference đề chấm.

---

## 5. Quy trình huấn luyện

### 5.1. Huấn luyện v2 (đã hoàn thành)

| Tham số | Giá trị |
|---|---|
| Dữ liệu | 620 train / 69 validation từ 689 cặp `Real_captured` (seed 827) |
| Crop / batch | 128×128 / 8 |
| Optimizer | AdamW, `lr=1e-4`, `weight_decay=1e-4` |
| Scheduler | Cosine annealing `1e-4 → 1e-6` |
| Epoch | 120, early stop patience 30 |
| Gradient clip | 1.0, `error_if_nonfinite=True` |
| AMP | **Tắt** (fp32) |
| Seed | 827 |
| Kết quả | best epoch **101**, `val_loss = 0.1380`, 1.93M tham số |
| Thời gian | ~40–60 phút trên 1 GPU Kaggle T4 (công bố theo log run) |
| File train | `kaggle/train_kaggle.py`, `kaggle/train_lolv2.ipynb` |

### 5.2. Sự cố NaN do AMP fp16 (v2)

Run đầu dùng AMP fp16 + GroupNorm trên T4: từ epoch 25 val_loss đứng yên tuyệt
đối, sau đó `train_loss=nan` và model hỏng. Cách xử lý đã áp dụng:

- Tắt AMP (fp32); T4 không hỗ trợ bf16 nên không đổi sang bf16.
- Hạ LR `2e-4 → 1e-4`.
- Bỏ qua batch nếu loss/grad không hữu hạn (`torch.isfinite(loss)`).
- `clip_grad_norm_` với `error_if_nonfinite=True`, bọc `try/except RuntimeError`.

Kết quả: chạy đủ **120/120 epoch**, best epoch **101**, `val_loss 0.1380`.
Với 1.93M tham số và crop 128, fp32 không phải nút cổ chai trên T4. Nguyên tắc
này được giữ nguyên cho v3 (`AMP=False`, clip 1.0).

### 5.3. Quy trình v3 (đã chạy trên Kaggle)

Thứ tự thực thi trong `kaggle/train_v3.py` / notebook `train_lolv2_v3.ipynb`:

1. Dò `Real_captured` (và `Synthetic`), copy bản ngắn sang `/kaggle/working/data`
   để đọc nhanh; chia 620/69 cùng seed 827.
2. Khởi tạo `UNet(base=48, residual=True)`, `out` zero-init.
3. Nếu có `Synthetic`: pretrain 8 epoch trên 900 cặp Synthetic Train, đánh giá
   100 cặp Synthetic Test, lưu `v3_pretrained.pt` theo `PSNR + 10·SSIM`.
4. Nạp checkpoint pretrain tốt nhất, fine-tune 40 epoch trên 620 cặp Real Train,
   đánh giá 69 ảnh validation mỗi epoch, lưu `v3_best.pt`/`v3_last.pt`/CSV.
5. Đánh giá Test 100 ảnh bằng checkpoint tốt nhất, đo thêm chroma, clip, LPIPS
   (nếu có), z-score và lưu 6 ảnh ghép `[Low | v3 | Normal]`.

Hướng dẫn từng bước trên Kaggle (tạo dataset private, Add Input, GPU T4, bật
Internet cho VGG16, Import notebook, Save Version → Save & Run All, thời gian dự
kiến, tải output, xử lý lỗi OOM/NaN/thiếu VGG) nằm ở
[`kaggle/HUONG_DAN_TRAIN_KAGGLE.md`](kaggle/HUONG_DAN_TRAIN_KAGGLE.md). Ước
tính thời gian v3 trên 1 T4: pretrain ~40–70 phút + fine-tune ~1.5–2.5 giờ +
Test ~5–15 phút ≈ **2.5–4 giờ** (chưa đo trực tiếp trên T4; log `...s` mỗi epoch
cho thời gian thực).

**Trạng thái đã kiểm chứng:** smoke test local (`LOL_SMOKE=1`,
`LOL_PRE_EPOCHS=1`, `LOL_EPOCHS=2`, `LOL_CROP=128`, `LOL_BATCH=2`) chạy hết
nhánh pretrain → fine-tune → lưu checkpoint/config/history → Test, in
`Params: 4.33M | base=48 | residual=True`. Run Kaggle thật sau đó chạy đủ cấu
hình mặc định: pretrain best epoch 8, fine-tune best epoch 31, `v3_best.pt` +
metrics/history/compare; kết quả ở mục 7.5.

---

## 6. Chỉ số đánh giá

### 6.1. Bốn chỉ số no-reference của đề

Ảnh xám `gray = 0.299R + 0.587G + 0.114B ∈ [0,1]`:

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| **MLI** | `mean(gray)` | độ sáng trung bình |
| **CI** | `std(gray)` | tương phản toàn cục |
| **E** | `−Σ p·log2(p)`, histogram 256 bin | entropy / lượng thông tin |
| **AG** | `mean(√((dx²+dy²)/2))` | độ sắc nét trung bình |

### 6.2. Chỉ số chất lượng có tham chiếu và các chỉ số phụ

- **PSNR** so với Normal GT; **SSIM** cửa sổ Gaussian 11×11, σ=1.5, chuẩn hoá
  `[0,1]`, lấy trung bình theo kênh.
- **clip** = tỉ lệ pixel đầu ra bị kẹp ở 0 hoặc 255 (`clip_ratio`); báo cáo
  trung bình 100 ảnh, max từng ảnh và số ảnh có clip ≥ 1%.
- **z-score** so với mốc AWF: `z_m = (m − μ_m)/σ_m`, `z̄ = mean(z_MLI, z_CI, z_E,
  z_AG)`. μ, σ lấy từ 5 baseline trong đề (mean và population SD `ddof=0`):

  | Chỉ số | μ | σ |
  |---|---:|---:|
  | MLI | 0.253460 | 0.046478 |
  | CI | 0.148700 | 0.045524 |
  | E | 6.679200 | 0.330390 |
  | AG | 0.058780 | 0.032467 |

  Kiểm chứng: áp công thức cho AWF (`0.3317 / 0.1963 / 7.2184 / 0.1052`) ra
  `z̄ = 1.4477`, khớp mốc **1.4479** in trong đề (sai khác do bảng làm tròn).
- **Chroma** (chỉ dùng chẩn đoán/v3): khoảng cách trung bình kênh a,b trong
  LAB tới 128 (`sqrt((a−128)²+(b−128)²)`), đo độ “có màu”.
- **LPIPS** (dự kiến báo cáo v3): package `lpips`, `net=vgg`, không dùng chọn
  checkpoint. Run Kaggle v3 không cài `lpips` nên trường này là `null`; không
  dùng trong kết luận.

---

## 7. Kết quả mô hình v2

### 7.1. Test 100 ảnh `Real_captured`

Nguồn: `results/v2/profiles_eval/metrics_profiles.json`, `per_image_*.csv`,
ảnh so sánh `compare_00..03.png`.

| Cấu hình | MLI | CI | E | AG | PSNR | SSIM | clip TB | clip max | ảnh clip ≥1% | `z̄` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UNet thuần (không Lớp 2) | 0.4200 | 0.1611 | 7.081 | 0.0215 | 20.54 | 0.829 | 0.01% | 0.14% | 0/100 | 0.981 |
| **Tự nhiên (`visual`, mặc định)** | 0.4328 | 0.1734 | 7.250 | 0.0323 | **19.53** | **0.795** | **0.07%** | 0.46% | **0/100** | 1.328 |
| **Thi đấu (`contest`)** | **0.4426** | **0.1976** | **7.508** | **0.0567** | 17.51 | 0.643 | 0.87% | 3.10% | 40/100 | **1.897** |
| AWF (mốc đề) | 0.332 | 0.196 | 7.22 | 0.105 | – | – | – | – | – | 1.448 |
| Ảnh Normal (GT Test) | 0.3706 | 0.1451 | 6.887 | 0.0266 | – | – | – | – | – | 0.517 |

- **UNet thuần** là mốc ablation (tắt công tắc Lớp 2): PSNR 20.54 / SSIM 0.829
  cao nhất, nhưng AG 0.0215 thấp hơn GT 0.0266, ảnh trông mượt.
- **Tự nhiên** so với UNet thuần: AG +50% (0.0215 → 0.0323, vượt GT 0.0266),
  PSNR −1.0 dB, SSIM −0.034, clip 0.07% và 0/100 ảnh clip ≥ 1%.
- **Thi đấu** so với UNet thuần: AG +163%, CI +23%, E +6%, đổi lại PSNR −3.0
  dB, SSIM −0.19; 40/100 ảnh clip ≥ 1% (max 3.10%), 34/100 ảnh PSNR < 17,
  29/100 ảnh SSIM < 0.60. Sàn chỉ đúng theo trung bình 100 ảnh.
- **So với AWF:** Thi đấu vượt `z̄` (1.897 > 1.448) nhờ MLI/CI/E cao và AG
  thấp hơn AWF (0.0567 vs 0.105) nhưng vẫn đủ; Tự nhiên `z̄` 1.328 **thấp hơn**
  AWF, đổi lại PSNR/SSIM/clip tốt hơn nhiều và ảnh không bị halo/cháy sáng.

### 7.2. Thành phần z-score

| Cấu hình | z_MLI | z_CI | z_E | z_AG | `z̄` |
|---|---:|---:|---:|---:|---:|
| UNet thuần | 3.583 | 0.271 | 1.216 | −1.147 | 0.981 |
| Tự nhiên | 3.859 | 0.543 | 1.727 | −0.816 | 1.328 |
| **Thi đấu** | **4.069** | **1.074** | **2.509** | **−0.064** | **1.897** |
| AWF (mốc) | 1.683 | 1.046 | 1.632 | 1.430 | 1.448 |
| GT Test | 2.521 | −0.078 | 0.616 | −0.991 | 0.517 |

`z_AG` vẫn âm nhẹ vì AG thô thấp hơn AWF; `z_MLI`, `z_CI`, `z_E` bù lại. Đây
là tối ưu đúng công thức đề, không phải sửa chỉ số.

### 7.3. Validation 69 ảnh (chọn profile)

| Cấu hình | MLI | CI | E | AG | PSNR | SSIM | clip | max clip | `z̄` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UNet thuần (tham chiếu) | – | – | – | 0.0147 | 21.84 | 0.8241 | – | – | – |
| **Tự nhiên** (`postprocess_visual.json`) | 0.4460 | 0.1918 | 7.2859 | 0.0213 | 21.26 | 0.798 | 0.04% | 0.41% | 1.443 |
| **Thi đấu** (`postprocess_contest.json`) | 0.4528 | 0.2060 | 7.4762 | 0.0368 | 19.63 | 0.671 | 0.68% | 2.60% | 1.820 |

- GT validation có AG 0.0204 / MLI 0.4448 (tham chiếu khi đặt ràng buộc AG).
- Grid tune: **96 cấu hình contest** (`postprocess_grid.csv`) + **72 cấu hình
  visual** (`postprocess_visual_grid.csv`); ứng viên bị loại ghi ở
  `rejected_candidates.json` (ví dụ `detail_gain=2.2` có val AG 0.0420 nhưng
  clip 1.21% > 1% nên loại).

### 7.4. Ảnh so sánh và chẩn đoán ảnh `low00691.png`

Ảnh người dùng thử: `E:\xử lý ảnh\LOL-v2\LOL-v2\Real_captured\Test\Low\low00691.png`.
Đo read-only (PSNR/SSIM so với Normal; `chroma` LAB):

| | MLI | CI | E | AG | PSNR | SSIM | chroma |
|---|---:|---:|---:|---:|---:|---:|---:|
| Low gốc | 0.0576 | 0.0505 | 4.955 | 0.0090 | 8.09 | 0.156 | 2.85 |
| UNet thuần (v2) | 0.5516 | 0.1500 | 6.994 | 0.0157 | 17.96 | 0.815 | 8.25 |
| Tự nhiên (v2) | 0.5526 | 0.1620 | 7.162 | 0.0237 | 17.64 | 0.779 | 8.90 |
| Thi đấu (v2) | 0.5482 | 0.1797 | 7.393 | 0.0429 | 17.02 | 0.626 | 8.89 |
| **Normal (GT)** | **0.4390** | **0.1504** | **7.055** | **0.0195** | – | – | **12.56** |

Kết luận chẩn đoán:
- Model **bạc màu** (chroma 8.25 so với GT 12.56, ~66% màu thật), **mất chi
  tiết** (AG 0.0157 so với GT 0.0195) và **quá sáng** (MLI 0.5516 so với GT
  0.4390). Cảm giác “không bằng Normal” chủ yếu đến từ artifact/đốm ở vùng tối
  bị khuếch đại + màu nhạt + thiếu texture.
- Lớp 2 hiện tại: `visual` tăng AG 0.0157 → 0.0237, chroma 8.25 → 8.90 nhưng
  MLI còn cao hơn và PSNR giảm nhẹ; `contest` kéo AG lên 0.0429 (gắt), chroma
  vẫn 8.89, PSNR 17.02, SSIM 0.626. **Không có cấu hình hậu xử lý nào khôi phục
  được màu/chi tiết mà UNet đã làm mất.**
- Trên cùng ảnh `low00691`, v3 model-only đo được MLI 0.5123, CI 0.1662, E
  7.2090, AG 0.0168, PSNR **21.29**, SSIM **0.832**, chroma **8.73**: PSNR/SSIM
  cao hơn v2, chroma nhích hơn (8.73 vs 8.25) nhưng vẫn xa GT 12.56. Đây là
  quan sát một ảnh, không thay thế trung bình 100 ảnh ở mục 7.5.
- Đã thử hướng chỉnh màu affine RGB hậu kỳ: tăng 0.08 dB PSNR trên validation
  nhưng **giảm** trên Test (20.54 → 20.41) nên bị loại.
- Vì vậy v3 nhắm trực tiếp vào màu (chroma loss 0.30), texture (perceptual
  VGG16 + Sobel), độ sáng (MLI anchor 0.06), cấu trúc (residual output) và
  dung lượng biểu diễn (`BASE=48`). Kết quả đo lại ở mục 7.5 cho thấy hướng
  này **chưa đạt mục tiêu**: chroma trung bình còn thấp hơn v2 và PSNR giảm.

### 7.5. Kết quả v3 (đã train, thử nghiệm — không phải mặc định)

v3 train xong trên Kaggle T4: pretrain `Synthetic` 8 epoch (best epoch 8) rồi
fine-tune `Real_captured` 40 epoch, **best epoch 31** theo `PSNR + 10·SSIM` trên
69 ảnh validation. Checkpoint: `checkpoints/run_best_v3.pt` (4.33M tham số).
Số liệu Test 100 ảnh (model-only, tái lập local từ checkpoint Kaggle):

| Chỉ số | v2 (đang phát hành) | v3 (thử nghiệm) |
|---|---:|---:|
| MLI | 0.4200 | 0.4721 |
| CI | 0.1611 | 0.1741 |
| E | 7.081 | 7.195 |
| AG | 0.0215 | 0.0227 |
| PSNR | **20.54** | 19.10 |
| SSIM | **0.829** | 0.813 |
| chroma (LAB, GT 9.55) | **8.89** | 7.94 |
| clip TB / max | **0.01% / 0.14%** | 1.06% / 11.08% |
| số ảnh clip ≥1% | **0/100** | 23/100 |
| `z̄` (mốc AWF 1.448) | 0.981 | 1.428 |

v3 có `z̄` gần mốc AWF hơn v2 nhưng **không phải cải thiện chất lượng thật**:
PSNR thấp hơn 1.44 dB, SSIM thấp hơn 0.016, chroma thấp hơn (7.94 vs 8.89) và
clip cao hơn 100 lần. So từng ảnh, v3 chỉ thắng PSNR trên 25/100 ảnh (median
−2.22 dB). Nguyên nhân chính: v3 sáng hơn GT (MLI 0.472 vs 0.420) và bị bão hoà
ở vùng sáng — trên validation có 7/69 ảnh clip ≥1%, cá biệt `low00503.png`
clip 16.7%; hậu xử lý không phục hồi được pixel đã cháy.

Lớp 2 cho v3 được tune riêng trên validation (`scripts/tune_postprocess_v3.py`,
không dùng Test để chọn), kết quả Test chính thức ở
`results/v3/profiles_eval/metrics_profiles.json`. Nếu áp nguyên tham số v2 lên
v3 (ablation `profiles_eval_v2params/`) thì visual chỉ đạt 18.25/0.769 và
contest 16.60/0.583 — **contest fail sàn PSNR/SSIM**, nên phải tune lại:

| Profile v3 | MLI | CI | E | AG | PSNR | SSIM | chroma | clip TB / max | ảnh clip ≥1% | `z̄` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tự nhiên | 0.4712 | 0.1733 | 7.187 | 0.0227 | 19.14 | 0.813 | 8.55 | 0.10% / 0.47% | 0/100 | 1.413 |
| Thi đấu | 0.4709 | 0.1868 | 7.344 | 0.0415 | 18.52 | 0.735 | 8.56 | 0.25% / 1.51% | 1/100 | 1.749 |

So với profile v2 tương ứng: Tự nhiên v3 thấp hơn PSNR 0.39 dB, SSIM cao hơn
0.018, chroma thấp hơn 1.04, `z̄` cao hơn 0.085; Thi đấu v3 thấp hơn AG (0.0415
vs 0.0567), PSNR cao hơn 1.01 dB, SSIM cao hơn 0.092, clip thấp hơn nhiều
(0.25% vs 0.87%) và `z̄` thấp hơn 0.148. Tóm lại v3 **không thay thế** v2 ở
profile nào; repo giữ v2 làm mặc định, v3 chỉ để tham khảo/tái lập.

Lưu ý trung thực: tham số Lớp 2 của v3 vẫn được chọn trên validation, nhưng
tiêu chí `clip < 0.5%` là trung bình 69 ảnh; 7 ảnh validation vẫn clip ≥1%
(do model bão hoà, không phải do hậu xử lý). Vì vậy không nên trích "v3 sạch
clip" như một kết luận chung. Sau khi chốt tham số trên validation, hai profile
được chạy **một lần** trên Test để lấy số liệu báo cáo (không quay lại chỉnh
tham số theo Test).

---

## 8. Cách dùng và tái lập nhanh

```powershell
# Cài đặt (CPU cũng chạy)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# GUI kéo–thả offline (mặc định profile Tự nhiên)
python app.py

# CLI 1 ảnh hoặc cả thư mục
python predict.py --ckpt checkpoints\run_best_v2.pt --input samples\low --output out --post
python predict.py --ckpt checkpoints\run_best_v2.pt --input "đường_dẫn\ảnh.jpg" --output out --post
python predict.py --ckpt checkpoints\run_best_v2.pt --input "đường_dẫn\ảnh.jpg" --output out --post --profile contest

# Đánh giá Test 100 ảnh (cần dataset), ghi results/v2/profiles_eval/
$env:LOLV2_DATA = "E:\xử lý ảnh\LOL-v2\LOL-v2\Real_captured"
python scripts\eval_profiles.py --ckpt checkpoints\run_best_v2.pt
python scripts\evaluate_test.py --ckpt checkpoints\run_best_v2.pt --post
python scripts\tune_postprocess.py --ckpt checkpoints\run_best_v2.pt --out results\v2 --only visual
```

- `src/lol_model.py` load checkpoint theo metadata `base` và `residual` nên cùng
  một loader dùng được cho v2 (`base=32, residual=False`) và cho v3 sau này
  (`base=48, residual=True`).
- Chi tiết sử dụng GUI/CLI, xử lý lỗi và đóng gói: xem
  [`HUONG_DAN_SU_DUNG.md`](HUONG_DAN_SU_DUNG.md).
- Hướng dẫn train v3 trên Kaggle từng bước:
  [`kaggle/HUONG_DAN_TRAIN_KAGGLE.md`](kaggle/HUONG_DAN_TRAIN_KAGGLE.md).

---

## 9. Hạn chế và điều chưa làm (trung thực)

1. **Chất lượng thị giác còn trung bình:** UNet 1.93M train bằng L1 hội tụ về
   ảnh trung bình — texture bị mượt, màu nhạt, vùng tối còn “sương mù”. Ngay cả
   profile Tự nhiên chỉ đạt Test PSNR 19.53 / SSIM 0.795. Đây là hạn chế của
   kiến trúc + loss v2, không phải của hậu xử lý.
2. **v3 chưa vượt v2:** v3 đã train xong (best epoch 31) nhưng Test model-only
   chỉ đạt PSNR 19.10 / SSIM 0.813 / chroma 7.94, thấp hơn v2 (20.54 / 0.829 /
   8.89) và clip cao hơn (1.06% vs 0.01%). Checkpoint phát hành vẫn là v2
   (`run_best_v2.pt`); v3 chỉ để tham khảo trong `results/v3/`.
3. **`visual` thấp hơn mốc AWF về `z̄`** (1.328 vs 1.448); chỉ `contest` vượt
   (1.897). Đổi lại `contest` có halo, PSNR 17.51, SSIM 0.643, 40/100 ảnh clip
   ≥1% (max 3.10%), 34/100 ảnh PSNR < 17, 29/100 ảnh SSIM < 0.60 — sàn chỉ đúng
   theo trung bình.
4. **AG thô vẫn thấp hơn AWF** (0.0567 vs 0.105) vì AWF có AG = 4× GT Test; đẩy
   mạnh hơn bằng unsharp làm clip/SSIM xấu đi.
5. **Domain shift:** GT Test tối hơn và sắc hơn Train; model học theo Train nên
   ảnh ra sáng hơn GT Test. Không thể vừa khớp GT Test vừa tối đa z-score.
6. **No-reference dễ bị đánh lừa:** AG cao chưa chắc ảnh đẹp; `contest` có thể
   có halo nhẹ ở vùng tường phẳng và cháy vùng sáng. Luôn xem ảnh so sánh kèm
   PSNR/SSIM/clip.
7. **Không xử lý nhiễu mạnh:** ảnh ISO cao vẫn còn hạt; model chưa có nhánh
   denoise riêng. Trên ảnh `low00691`, màu/texture kém GT rõ rệt (chroma 8.25
   vs 12.56, AG 0.0157 vs 0.0195).
8. **Tiling chỉ là fallback** cho ảnh > 3200 px (tile 1536/192): ảnh 4000×3000
   mất ~90 s CPU và có thể lệch tông nhẹ do GroupNorm; nên resize ảnh rất lớn.
9. **Test không hoàn toàn mù:** tham số Lớp 2 chốt trên validation, nhưng trong
   quá trình phát triển có 2 cấu hình ứng viên từng được chạy kiểm chứng trên
   Test (không dùng chọn tham số cuối). Muốn đánh giá sạch tuyệt đối cần bộ Test
   riêng chưa từng xem.
10. **Chưa dùng Synthetic cho v2 và chưa so sánh SOTA:** mới đối chiếu mốc AWF
    của đề; chưa so Antigravity/KinD/Retinexformer vì ngoài phạm vi tài liệu
    này và chưa chạy trên cùng split.
11. **Dataset gốc có ảnh Normal trùng byte** (Test 43 nhóm, Train 61 nhóm) và
    không được phân phối lại trong repo.

---

## 10. Kế hoạch tiếp theo

1. **Chạy v3 trên Kaggle** theo `kaggle/HUONG_DAN_TRAIN_KAGGLE.md`: smoke test
   trước, sau đó commit đầy đủ (`BASE=48`, pretrain Synthetic 8 epoch, fine-tune
   40 epoch, bật Internet cho VGG16, cài `lpips` nếu muốn có chỉ số LPIPS).
2. **Tải kết quả về** (`v3_best.pt`, `v3_history.csv`, `metrics_test_v3.json`,
   `per_image_test_v3.csv`, ảnh `v3_compare_*.png`) vào `checkpoints/` và
   `results/v3/`.
3. **Đánh giá công bằng trên Test 100 ảnh**: so model-only v3 với v2 (PSNR,
   SSIM, AG, chroma, clip, z-score) và kiểm tra riêng ảnh `low00691.png`; kiểm
   tra không có ảnh bị cháy/NaN/artifact bất thường.
4. **Tune lại Lớp 2 cho v3** trên validation (nếu model-only v3 đã đủ tốt, Lớp 2
   có thể nhẹ hơn v2); chỉ dùng Test để báo cáo, không dùng chọn tham số.
5. **Cập nhật tài liệu bằng số thật** (`README.md`, `HUONG_DAN_SU_DUNG.md`,
   `BAO_CAO_QUY_TRINH.md`): bổ sung bảng v3, ghi rõ nếu v3 chưa vượt v2 hoặc
   chưa đạt mục tiêu; giữ v2 làm fallback cho tới khi v3 được chứng minh tốt
   hơn.
6. Sau v3 (tuỳ thời gian): thử attention ở bottleneck (CBAM/SE), cân nhắc
   adversarial loss trọng số rất nhỏ chỉ khi ưu tiên “trông thật” hơn bảo toàn
   thông tin, hoặc ensemble nhiều seed.

---

## 11. Nguồn, giấy phép và trích dẫn

- **Dataset LOL-v2** (`Real_captured`, `Synthetic`) thuộc nhóm tác giả công bố
  bộ dữ liệu LOL-v2; repo không phân phối lại dataset, chỉ kèm 3 cặp ảnh mẫu để
  minh hoạ/demo (`samples/README.md`).
- **Code trong repo:** giấy phép **MIT** (`LICENSE`).
- Nếu dùng lại kết quả/code, ghi nguồn repo `Cuongbui06/lol-v2-low-light-unet`
  và dẫn lại bài báo LOL-v2 gốc.
- Các file số liệu chính: `results/v2/profiles.json`,
  `results/v2/postprocess_visual.json`, `results/v2/postprocess_contest.json`,
  `results/v2/profiles_eval/metrics_profiles.json`,
  `results/v2/profiles_eval/per_image_{model,visual,contest}.csv`,
  `results/v2/postprocess_grid.csv`, `results/v2/postprocess_visual_grid.csv`.

*Tài liệu liên quan: [`README.md`](README.md) ·
[`HUONG_DAN_SU_DUNG.md`](HUONG_DAN_SU_DUNG.md) ·
[`kaggle/HUONG_DAN_TRAIN_KAGGLE.md`](kaggle/HUONG_DAN_TRAIN_KAGGLE.md).*
