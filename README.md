# LOL-v2 Low-Light Enhancement — UNet + Hậu xử lý

Tăng sáng ảnh thiếu sáng bằng **UNet học có giám sát** (1.93M tham số) cộng
**hậu xử lý cổ điển**, kèm giao diện kéo–thả chạy offline. Kết quả được đo trên
100 ảnh Test của bộ **LOL-v2 `Real_captured`** bằng 4 chỉ số no-reference của
đề (MLI, CI, E, AG) và đối chiếu với **mốc sàn AWF**.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Tài liệu chi tiết:

- Báo cáo quy trình, mô hình và kết quả: [`BAO_CAO_QUY_TRINH.md`](BAO_CAO_QUY_TRINH.md)
- Hướng dẫn sử dụng & cài đặt: [`HUONG_DAN_SU_DUNG.md`](HUONG_DAN_SU_DUNG.md)
- Hướng dẫn train v3 (`BASE=48`) trên Kaggle: [`kaggle/HUONG_DAN_TRAIN_KAGGLE.md`](kaggle/HUONG_DAN_TRAIN_KAGGLE.md)

![So sánh trước và sau](docs/demo.jpg)

*Hai cặp ảnh mẫu trong `samples/`. Trái → phải: ảnh Low gốc, kết quả với
profile mặc định **Tự nhiên**, ảnh Normal tham chiếu.*

## Giao diện

![Giao diện kéo–thả](docs/screenshot.jpg)

Kéo & thả ảnh, so sánh trước/sau bằng thanh trượt, xem 4 chỉ số ngay trên màn
hình và tải ảnh về. Toàn bộ chạy cục bộ tại `127.0.0.1`, ảnh không rời máy.

## Kết quả nhanh

Cùng một checkpoint, hai profile:

| Profile | MLI | CI | E | AG | PSNR | SSIM | clip | `z̄` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tự nhiên (mặc định)** | 0.4328 | 0.1734 | 7.250 | 0.0323 | **19.53** | **0.795** | **0.07%** | 1.328 |
| Thi đấu | 0.4426 | 0.1976 | 7.508 | 0.0567 | 17.51 | 0.643 | 0.87% | **1.897** |
| UNet thuần (không Lớp 2) | 0.4200 | 0.1611 | 7.081 | 0.0215 | 20.54 | 0.829 | 0.01% | 0.981 |
| AWF (mốc sàn của đề) | 0.332 | 0.196 | 7.22 | 0.105 | – | – | – | 1.448 |
| Ảnh Normal (GT Test) | 0.3706 | 0.1451 | 6.887 | 0.0266 | – | – | – | 0.517 |

- **Tự nhiên** là bản mặc định: AG 0.0323 (GT là 0.0266), PSNR 19.53, SSIM 0.795,
  clip 0.07% — sắc hơn UNet thuần nhưng không halo, không cháy vùng sáng.
- **Thi đấu** tối đa chỉ số đề: `z̄ = 1.897`, vượt mốc AWF `1.448`. Đổi lại ảnh
  gắt hơn: PSNR 17.51, SSIM 0.643, 40/100 ảnh clip ≥1% (max 3.10%).
- Cả hai đều qua sàn trung bình `PSNR ≥ 17`, `SSIM ≥ 0.60`, `clip < 1%`.

Ngoài ra repo có checkpoint **v3** (`BASE=48`, 4.33M) đã train xong trên Kaggle.
v3 **không vượt v2** về PSNR/SSIM/chroma/clip nên **không phải mặc định**; số
liệu và kết luận ở mục 6.

## Chạy thử trong 60 giây

```powershell
# 1. Cài đặt (Windows/Linux/macOS, chỉ cần CPU)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# 2. Tăng sáng 3 ảnh mẫu có sẵn trong repo
python predict.py --input samples/low --output out --post

# 3. Hoặc mở giao diện kéo–thả
python app.py
```

`predict.py` ghi `out/<tên>_enhanced.png`. GUI tự mở
<http://127.0.0.1:7860>, kéo ảnh vào là chạy, không gửi ảnh lên Internet.
Ảnh mẫu nằm ở [`samples/`](samples), ảnh gốc để đối chiếu ở `samples/normal`.

Muốn chạy trên GPU: thêm `--device cuda` (nếu có CUDA).

---

## 1. Bài toán và cách tiếp cận

Cho một ảnh chụp thiếu sáng, trả về ảnh sáng hơn, giữ màu và cấu trúc. Hệ thống
gồm hai lớp độc lập:

```
                 ┌──────────────────────────────────────────────┐
 Low 600×400×3   │  UNet 4 tầng (base 32, GroupNorm + SiLU)     │   RGB [0,1]
 ───────────────►│  encoder 3→32→64→128→256                     │───────────┐
                 │  decoder 256→128→64→32 → conv1x1 → sigmoid   │           │
                 └──────────────────────────────────────────────┘           │
                                                                              ▼
                 ┌──────────────────────────────────────────────┐   ┌───────────────┐
                 │  Lớp 2: hậu xử lý cổ điển                   │   │  Đánh giá     │
                 │  CLAHE(L) → guided detail → unsharp(L)       │──►│  MLI CI E AG  │
                 │  → saturation                                │   │  PSNR SSIM    │
                 └──────────────────────────────────────────────┘   └───────────────┘
```

1. **Lớp 1 — UNet học có giám sát**: học ánh xạ Low → Normal từ 620 cặp ảnh.
2. **Lớp 2 — hậu xử lý cổ điển**: trả lại chi tiết bị L1 làm mượt và tăng tương
   phản cục bộ. Có thể tắt bằng cách bỏ cờ `--post` để làm ablation.

## 2. Dữ liệu

| Hạng mục | Giá trị |
|---|---|
| Bộ | LOL-v2 `Real_captured` (bài báo *Low-Light Image Enhancement with Wavelet-based Diffusion Models*) |
| Kích thước | 689 cặp Train + 100 cặp Test, 600×400 |
| Ghép cặp | theo số trong tên file: `low00690.png` ↔ `normal00690.png` |
| Chia tập | 620 train / 69 validation, seed **827**, cố định |
| Augment | random crop 128×128 + lật ngang |

Repo **không kèm dataset**. Tải bộ gốc rồi đặt ở `data/Real_captured/`
(có `Train/{Low,Normal}` và `Test/{Low,Normal}`), hoặc trỏ biến môi trường:

```powershell
$env:LOLV2_DATA = "D:\datasets\LOL-v2\Real_captured"
```

Chỉ 3 cặp ảnh mẫu trong `samples/` được kèm để chạy thử ngay; bản quyền ảnh
thuộc tác giả bộ dữ liệu (xem [`samples/README.md`](samples/README.md)).

## 3. Mô hình

- **UNet 4 tầng**, kênh `32 → 64 → 128 → 256`, **1.93M tham số**
  (đổi `BASE=48/64` để được 4.3M/7.8M).
- Mỗi tầng: `[Conv3×3 → GroupNorm → SiLU] × 2`.
  - `GroupNorm` (8 nhóm) thay BatchNorm: ổn định với batch nhỏ (8) và ảnh nhỏ.
  - `SiLU` mượt hơn ReLU, hợp với bài toán tái tạo ảnh.
- Encoder `MaxPool2d(2)`, decoder `ConvTranspose2d` + skip connection.
- Đầu ra `Conv1×1 → Sigmoid` → RGB trong `[0,1]`.

### Hàm mất mát

```
L = 1.00 · L1
  + 0.30 · (1 − SSIM)
  + 0.05 · |MLI_pred − MLI_gt|
  + 0.05 · |CI_pred  − CI_gt |
  + 0.05 · |E_pred   − E_gt  |
  + 0.15 · |AG_pred  − AG_gt |
```

- **L1** giữ màu và độ sáng trung thực; **SSIM** giữ cấu trúc.
- **4 anchor** kéo thống kê đầu ra về ảnh thật thay vì chỉ khớp pixel:
  `E` bằng histogram mềm (kernel tam giác, 64 bin, stride 4) để khả vi,
  `AG` bằng sai phân hữu hạn, `MLI/CI` bằng mean/std ảnh xám.
- `AG` có trọng số cao nhất (0.15) vì model regression thường làm mượt và đây
  là chỉ số yếu nhất của phương pháp tham chiếu.

### Huấn luyện

| Tham số | Giá trị |
|---|---|
| Optimizer | AdamW, `lr=1e-4`, `weight_decay=1e-4` |
| Scheduler | Cosine annealing `1e-4 → 1e-6` |
| Batch / crop | 8 / 128×128 |
| Epochs | 120, early stop patience 30 |
| Gradient clip | 1.0, `error_if_nonfinite=True` |
| AMP | **Tắt** (xem mục 8) |
| Seed | 827 |
| Kết quả | best epoch **101**, `val_loss 0.1380` |

Train trên Kaggle GPU T4 khoảng 40–60 phút. Script và notebook nằm trong
[`kaggle/`](kaggle).

## 4. Hậu xử lý (Lớp 2)

Tất cả trên ảnh float `[0,1]`, theo thứ tự:

1. **CLAHE trên kênh L (LAB)** — tăng tương phản cục bộ, trộn với L gốc theo
   `clahe_strength` (0.5 cho cả hai profile).
2. **Guided filter tách base/detail** — `detail = L − guided(L)`, nhân
   `detail_gain` rồi cộng lại; guided filter giữ cạnh nên ít halo.
3. **Unsharp mask** — `L + k·(L − Gaussian(L))`.
4. **Saturation (HLS)** — `sat_gain` bù màu bị nhạt do L1.

Hai profile, cùng chọn trên **validation** (69 ảnh, 689 ảnh Train tách 10%):

| Profile | Quy tắc | clahe | detail | unsharp | sat | Val PSNR | Val SSIM | Val AG | Val clip |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tự nhiên** | max PSNR với `AG ∈ [AG_GT, 1.3·AG_GT]`, `SSIM ≥ 0.78`, `clip < 0.2%` | 1.0 | 1.15 | 0.25 | 1.08 | 21.26 | 0.798 | 0.0213 | 0.04% |
| Thi đấu | max AG với `PSNR ≥ 19`, `SSIM ≥ 0.65`, `clip < 1%`, `MLI ∈ [0.35, 0.60]` | 2.0 | 1.80 | 0.60 | 1.08 | 19.63 | 0.671 | 0.0368 | 0.68% |

Sàn tuyệt đối của đề là `PSNR ≥ 17`, `SSIM ≥ 0.60`; profile Thi đấu giữ biên cao
hơn vì Test có domain shift — cấu hình chỉ vừa chạm sàn trên validation đã rớt
PSNR/SSIM trên Test.

**Vì sao cần profile Tự nhiên?** Profile Thi đấu tối ưu 4 chỉ số no-reference của
đề chứ không tối ưu cảm nhận: CLAHE + unsharp 0.6 làm cháy vùng sáng và tạo
quầng, PSNR tụt 3 dB. Đo trên Test: 40/100 ảnh bị clip ≥1%. Vì vậy GUI/CLI mặc
định dùng profile Tự nhiên, còn Thi đấu chỉ dùng khi nộp bài.

![So sánh hai profile](docs/profiles.jpg)

*Hai hàng là hai ảnh mẫu. Trái → phải: ảnh Low, UNet thuần, profile Tự nhiên,
profile Thi đấu, ảnh Normal tham chiếu.*

Toàn bộ grid và số liệu validation nằm trong [`results/v2/`](results/v2); tái lập
bằng `python scripts/tune_postprocess.py` (96 cấu hình contest + 72 cấu hình
visual).

## 5. Chỉ số và cách tính điểm

Ảnh xám `gray = 0.299R + 0.587G + 0.114B` trong `[0,1]`:

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| **MLI** | `mean(gray)` | độ sáng trung bình |
| **CI** | `std(gray)` | tương phản toàn cục |
| **E** | `−Σ p·log2(p)`, 256 bin | entropy / lượng thông tin |
| **AG** | `mean(√((dx²+dy²)/2))` | độ sắc nét trung bình |

PSNR/SSIM chỉ dùng làm **sàn chất lượng nội bộ**, không phải chỉ số thi đấu.

### z-score so với mốc AWF

Đề chấm `z_m = (m − μ_m) / σ_m` rồi lấy trung bình 4 chỉ số. μ, σ lấy từ bảng
5 baseline (AWF, AGCWD, SDD, CLAHE, RRM) trong đề — mean và population SD
(`ddof=0`):

| Chỉ số | μ | σ |
|---|---:|---:|
| MLI | 0.253460 | 0.046478 |
| CI | 0.148700 | 0.045524 |
| E | 6.679200 | 0.330390 |
| AG | 0.058780 | 0.032467 |

Kiểm chứng: áp công thức cho AWF (`0.3317 / 0.1963 / 7.2184 / 0.1052`) được
`z̄ = 1.4477`, khớp mốc **1.4479** in trong đề (sai khác do bảng làm tròn).

| Cấu hình | z_MLI | z_CI | z_E | z_AG | `z̄` |
|---|---:|---:|---:|---:|---:|
| UNet thuần (không Lớp 2) | 3.583 | 0.271 | 1.216 | −1.147 | 0.981 |
| Tự nhiên (mặc định) | 3.859 | 0.543 | 1.727 | −0.816 | 1.328 |
| **Thi đấu** | **4.069** | **1.074** | **2.509** | **−0.064** | **1.897** |
| AWF (mốc) | 1.683 | 1.046 | 1.632 | 1.430 | 1.448 |
| GT Test (tham chiếu) | 2.521 | −0.078 | 0.616 | −0.991 | 0.517 |

`z_AG` vẫn âm nhẹ vì AG thô thấp hơn AWF; `z_MLI`, `z_CI`, `z_E` bù lại.
Đây là tối ưu đúng công thức đề, không phải chỉnh chỉ số: cả 4 chỉ số đo trên
ảnh thật và ảnh vẫn qua sàn PSNR/SSIM/clip.

Profile Tự nhiên đạt `z̄ = 1.328` — thấp hơn Thi đấu vì AG thấp hơn và **thấp
hơn mốc AWF `1.448`**; đổi lại giữ được PSNR/SSIM cao hơn nhiều và ảnh sạch
halo/cháy sáng hơn.

## 6. Kết quả chi tiết (Test 100 ảnh)

| Cấu hình | MLI | CI | E | AG | PSNR | SSIM | clip TB | clip max | ảnh clip ≥1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UNet thuần | 0.4200 | 0.1611 | 7.081 | 0.0215 | 20.54 | 0.829 | 0.01% | 0.14% | 0/100 |
| **Tự nhiên (mặc định)** | 0.4328 | 0.1734 | 7.250 | 0.0323 | 19.53 | 0.795 | 0.07% | 0.46% | 0/100 |
| **Thi đấu** | **0.4426** | **0.1976** | **7.508** | **0.0567** | 17.51 | 0.643 | 0.87% | 3.10% | 40/100 |

- **Tự nhiên**: so với UNet thuần, AG +50% (0.0215 → 0.0323, GT 0.0266), PSNR
  −1.0 dB, SSIM −0.034, clip 0.07% và **không ảnh nào vượt 1%**.
- **Thi đấu**: AG +163%, CI +23%, E +6%, đổi lại PSNR −3.0 dB, SSIM −0.19.
- **Caveat clip từng ảnh**: sàn `clip < 1%` là trung bình 100 ảnh. Thi đấu có
  40/100 ảnh clip ≥1% (max 3.10%); nếu chấm theo từng ảnh thì không đạt. Tự
  nhiên không gặp vấn đề này.
- **Caveat sàn từng ảnh**: với Thi đấu, 34/100 ảnh có PSNR < 17 và 29/100 ảnh
  có SSIM < 0.60, dù trung bình qua sàn. Đây là đánh đổi có chủ đích để tối đa
  điểm thi.

**v3 (đã train, thử nghiệm):**

| Cấu hình v3 | MLI | CI | E | AG | PSNR | SSIM | chroma | clip TB | clip max | ảnh clip ≥1% | `z̄` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UNet v3 | 0.4721 | 0.1741 | 7.195 | 0.0227 | 19.10 | 0.813 | 7.94 | 1.06% | 11.08% | 23/100 | 1.428 |
| Tự nhiên v3 | 0.4712 | 0.1733 | 7.187 | 0.0227 | 19.14 | 0.813 | 8.55 | 0.10% | 0.47% | 0/100 | 1.413 |
| Thi đấu v3 | 0.4709 | 0.1868 | 7.344 | 0.0415 | 18.52 | 0.735 | 8.56 | 0.25% | 1.51% | 1/100 | 1.749 |

v3 có 4.33M tham số + perceptual loss nhưng **không vượt v2**: PSNR/SSIM thấp
hơn, chroma trung bình thấp hơn (7.94–8.56 vs 8.89–9.59), clip model-only cao
hơn (23/100 ảnh ≥1%). v3 chỉ thắng PSNR trên 25/100 ảnh. Vì vậy v2 vẫn là
checkpoint mặc định; v3 chỉ dùng khi chỉ định rõ checkpoint + profile v3.

### Chất lượng thị giác — hạn chế thật

Điểm `z̄` cao **không** đồng nghĩa ảnh đẹp. UNet 1.93M train bằng L1 có xu
hướng hội tụ về ảnh trung bình: mất texture, màu nhạt, vùng tối còn "sương mù".
Đo trên Test, profile Tự nhiên vẫn chỉ đạt PSNR 19.5 / SSIM 0.795, và crop zoom
cho thấy bề mặt tường/đồ vật kém chi tiết hơn ảnh Normal. Trên ảnh
`Test/Low/low00691.png`, model-only có chroma 8.25 (GT 12.56), AG 0.0157 (GT
0.0195) và MLI 0.5516 (GT 0.4390) — tức còn bạc màu, thiếu chi tiết và quá sáng.
Đây là lý do có pipeline **v3** (`BASE=48`, residual output, pretrain
Synthetic, perceptual VGG16 + chroma). v3 **đã train xong**, nhưng kết quả đo
lại cho thấy **không cải thiện chroma trung bình** và PSNR/SSIM còn thấp hơn
v2; xem bảng và kết luận ở mục 6. Chẩn đoán đầy đủ ở
[`BAO_CAO_QUY_TRINH.md`](BAO_CAO_QUY_TRINH.md) mục 7.4–7.5.

### Vì sao không đua AG 0.105 của AWF?

AWF có AG = **4× GT Test** (0.105 vs 0.0266): tăng AG bằng unsharp/CLAHE rất dễ,
nhưng đẩy mạnh thì SSIM và clip xấu đi. Trong 96 cấu hình trên validation,
không có điểm nào vừa `AG ≥ 0.05` vừa qua sàn; ứng viên mạnh nhất
(`detail_gain=2.2`) có AG 0.0420 nhưng clip 1.21% > 1% nên bị loại. Muốn AG
cao hơn nữa mà vẫn giữ chất lượng phải **train lại model** với loss
AG/high-frequency mạnh hơn, không phải thêm unsharp.

## 7. Tái lập

```powershell
# Đánh giá model-only + profile trên Test (ghi results/v2/profiles_eval/)
python scripts/eval_profiles.py --ckpt checkpoints/run_best_v2.pt

# Tune lại hậu xử lý trên validation (96 cấu hình contest + 72 cấu hình visual)
python scripts/tune_postprocess.py --ckpt checkpoints/run_best_v2.pt --out results/v2
# chỉ chạy lại profile Tự nhiên:
python scripts/tune_postprocess.py --ckpt checkpoints/run_best_v2.pt --out results/v2 --only visual

# Đánh giá một cấu hình đơn lẻ + in zbar so với AWF
python scripts/evaluate_test.py --ckpt checkpoints/run_best_v2.pt --post

# Thống kê 4 chỉ số trên ảnh gốc
python scripts/dataset_stats.py
```

Cần dataset cho các lệnh trên (`data/Real_captured` hoặc `LOLV2_DATA`).
Kết quả đã chạy sẵn nằm trong [`results/v2/profiles_eval/`](results/v2/profiles_eval).

### Train lại

1. Upload [`kaggle/train_lolv2.ipynb`](kaggle/train_lolv2.ipynb) lên Kaggle
   (File → Import notebook).
2. **Add Data** → dataset chứa `Real_captured`.
3. **Settings → Accelerator → GPU T4 x2**.
4. **Save Version → Save & Run All (Commit)**.

Notebook tự nạp dữ liệu → train 120 epoch → lưu checkpoint/lịch sử → đánh giá
Test một lần. Cấu hình ở đầu cell: `BASE`, `EPOCHS`, `SMOKE`.

**v3 (đã train, thử nghiệm — không phải mặc định):** dùng
[`kaggle/train_lolv2_v3.ipynb`](kaggle/train_lolv2_v3.ipynb). Cấu hình chốt:
`BASE=48` (4.33M tham số), **residual output**
`pred = clamp(x + out(y1), 0, 1)`, pretrain `Synthetic` 8 epoch rồi fine-tune
`Real_captured` 40 epoch (crop 256, batch 4, lr `3e-5 → 1e-6`),
loss = L1 1.0 + SSIM 0.25 + perceptual VGG16 0.08 + Sobel 0.05 + chroma 0.30 +
AG 0.20 + MLI 0.06, **không adversarial**. Chọn checkpoint theo
`PSNR + 10·SSIM`; đánh giá thêm LPIPS nếu có package `lpips`.

Kết quả run thực tế: best epoch **31**, checkpoint `checkpoints/run_best_v3.pt`,
Test model-only PSNR **19.10** / SSIM **0.813** / clip **1.06%** / `z̄` **1.428**
— thấp hơn v2 về PSNR/SSIM/clip; xem mục 6.

Vì `BASE=48` khác shape checkpoint v2 (`BASE=32`), script không nạp
`run_best_v2.pt`; Add Input cần `Real_captured` và `Synthetic` (Low/Normal), bật
Internet cho VGG16. Hướng dẫn từng bước, thời gian dự kiến, danh sách output và
lỗi thường gặp: [`kaggle/HUONG_DAN_TRAIN_KAGGLE.md`](kaggle/HUONG_DAN_TRAIN_KAGGLE.md).

> File `.pt` tải từ Kaggle có thể bị lưu thành `.zip` (PyTorch lưu dạng zip).
> Không cần giải nén — chỉ đổi tên `run_best.zip` → `run_best.pt`.

## 8. Sự cố đã gặp: NaN do AMP fp16

Run đầu tiên có dấu hiệu bất thường trong `run_history.csv`: từ epoch 25 val_loss
đứng yên tuyệt đối, rồi `train_loss = nan` và model hỏng. Nguyên nhân là
**AMP fp16 + GroupNorm trên T4**. Bản train mới đã:

- tắt AMP (fp32), hạ LR `2e-4 → 1e-4`,
- bỏ qua batch nếu loss/grad không hữu hạn,
- `clip_grad_norm_` với `error_if_nonfinite=True`.

Kết quả: chạy đủ **120/120 epoch**, best epoch **101**, `val_loss 0.1380`
(giảm 17% so với bản lỗi). Với 1.93M tham số và crop 128, fp32 không phải nút
cổ chai. T4 không hỗ trợ bf16; A100/L4 có thể dùng bf16.

## 9. Cấu trúc repo

```
checkpoints/run_best_v2.pt   checkpoint chốt (epoch 101, 7.4 MB)
checkpoints/run_best_v3.pt   checkpoint v3 thử nghiệm (epoch 31, 4.33M, 17 MB)
app.py                       GUI web cục bộ (HTTP server + REST API)
predict.py                   CLI tăng sáng 1 ảnh / cả thư mục
run_gui.bat                  chạy GUI bằng 1 cú nhấp đôi
web/index.html               giao diện kéo–thả (HTML/CSS/JS thuần)
samples/                     3 cặp ảnh mẫu Low/Normal để chạy thử
src/
  lol_model.py               UNet + DoubleConv (khớp checkpoint)
  lol_metrics.py             4 chỉ số đề + PSNR/SSIM + z-score
  lol_infer.py               đọc ảnh Unicode-safe, pad16, tile ảnh lớn
  postprocess.py             Lớp 2: CLAHE + guided filter + unsharp + saturation
scripts/
  tune_postprocess.py        grid validation (96 contest + 72 visual), chọn 2 profile v2
  tune_postprocess_v3.py     grid riêng cho v3 (rolloff + detail + contest)
  eval_profiles.py           đánh giá model-only + profile trên Test
  evaluate_test.py           đánh giá 1 cấu hình, in bảng so với AWF
  dataset_stats.py           thống kê ảnh gốc (mốc tham chiếu)
results/v2/
  profiles.json              2 profile cho GUI/CLI (mặc định Tự nhiên)
  postprocess_visual.json    tham số + số liệu validation của profile Tự nhiên
  postprocess_contest.json   tham số + số liệu validation của profile Thi đấu
  postprocess_grid.csv       96 cấu hình contest + chỉ số
  postprocess_visual_grid.csv 72 cấu hình visual + chỉ số
  profiles_eval/             kết quả Test + ảnh so sánh
  rejected_candidates.json   ứng viên bị loại và lý do
results/v3/
  profiles.json              2 profile riêng cho v3 (thử nghiệm)
  profiles_eval/             Test 100 ảnh của v3 (model + 2 profile)
  metrics_test_v3.json       số liệu Test model-only xuất từ Kaggle
  v3_history.csv             lịch sử fine-tune 40 epoch
  v3_compare_*.png           6 ảnh so sánh Low | v3 | Normal
  profiles_eval_v2params/    ablation: áp profile v2 lên v3 (không dùng)
kaggle/
  train_kaggle.py            train v2 (L1 + SSIM + anchor)
  train_v3.py                train v3 (BASE=48, residual, pretrain Synthetic,
                             perceptual VGG + gradient + chroma + AG + MLI)
  make_notebook.py           sinh notebook 1 cell từ script trong kaggle/
  train_lolv2.ipynb          notebook v2
  train_lolv2_v3.ipynb       notebook v3
  HUONG_DAN_TRAIN_KAGGLE.md  hướng dẫn train v3/v2 trên Kaggle từng bước
BAO_CAO_QUY_TRINH.md         báo cáo quy trình, mô hình và kết quả v2
HUONG_DAN_SU_DUNG.md         hướng dẫn cài đặt, sử dụng, đóng gói
```

## 10. Hạn chế

1. **AG thô thấp hơn AWF** (0.0567 vs 0.105) → `z_AG` vẫn âm nhẹ. Nếu ban tổ
   chức đổi trọng số thiên về AG, đây là bất lợi.
2. **Chất lượng thị giác còn trung bình**: model 1.93M train bằng L1 hội tụ về
   ảnh "trung bình" — texture bị mượt, màu nhạt, vùng tối còn sương mù. Ngay cả
   profile Tự nhiên cũng chỉ đạt PSNR 19.5 / SSIM 0.795 trên Test. Đây là hạn
   chế của kiến trúc + loss, không phải của hậu xử lý.
3. **Model-only AG thấp** (0.0215 < GT 0.0266): L1 loss làm mượt; phụ thuộc
   Lớp 2 để có độ nét.
4. **Domain shift**: GT Test tối hơn Train (MLI 0.371 vs 0.447) và sắc hơn
   (AG 0.027 vs 0.019). Không thể vừa khớp GT Test vừa tối đa z-score.
5. **Sàn chỉ đúng theo trung bình (profile Thi đấu)**: 40/100 ảnh clip ≥1%,
   34/100 ảnh PSNR < 17, 29/100 ảnh SSIM < 0.60. Nếu chấm từng ảnh, dùng profile
   Tự nhiên (0/100 ảnh clip ≥1%) hoặc giảm thêm tham số.
6. **No-reference dễ bị đánh lừa**: AG cao chưa chắc ảnh đẹp; Thi đấu có thể có
   halo nhẹ ở vùng tường phẳng và cháy vùng sáng. Luôn xem ảnh so sánh kèm
   PSNR/SSIM.
7. **Tiling chỉ là fallback** cho ảnh >3200 px (tile 1536/192). Ảnh 4000×3000
   mất ~90 s CPU và có thể lệch tông nhẹ do GroupNorm.
8. **Kiến trúc thuần UNet**: chưa có attention hay adversarial loss; texture
   phức tạp ở vùng tối sâu còn hạn chế. Pipeline v3 (`BASE=48`, residual,
   pretrain Synthetic, perceptual loss, không GAN) **đã train xong** nhưng
   không vượt v2 (PSNR 19.10 vs 20.54; chroma 7.94 vs 8.89), nên chỉ là
   checkpoint thử nghiệm.
9. **Chưa so sánh SOTA** (Retinexformer, KinD++, ...) trên cùng split.
10. **Test không hoàn toàn mù**: tham số chốt trên validation, nhưng trong quá
    trình phát triển có 2 cấu hình ứng viên từng được chạy kiểm chứng trên Test
    (không dùng để chọn tham số cuối). Muốn đánh giá sạch tuyệt đối cần một bộ
    Test riêng chưa từng xem.

## 11. Hướng phát triển

- **v3 (đã train, thử nghiệm)**: `kaggle/train_v3.py` dùng `BASE=48`
  (4.33M), residual output, pretrain `Synthetic` 8 epoch rồi fine-tune
  `Real_captured` 40 epoch, crop 256, batch 4; loss = L1 1.0 + SSIM 0.25 +
  **perceptual VGG16 0.08** + Sobel 0.05 + **chroma 0.30** + AG 0.20 + **MLI
  0.06**, không adversarial; chọn checkpoint theo `PSNR + 10·SSIM`. Kết quả:
  Test PSNR 19.10, SSIM 0.813 (thấp hơn v2 20.54/0.829); xem mục 6. Hướng dẫn
  chạy: [`kaggle/HUONG_DAN_TRAIN_KAGGLE.md`](kaggle/HUONG_DAN_TRAIN_KAGGLE.md).
- **Attention ở bottleneck** (CBAM/SE).
- **Adversarial loss** (PatchGAN, trọng số rất nhỏ) chỉ cân nhắc nếu ưu tiên
  “trông thật” hơn bảo toàn thông tin — GAN có thể bịa texture.
- **Test-time adaptation**: chỉnh gamma/CLAHE theo thống kê từng ảnh.
- **Ensemble** nhiều seed / nhiều mức base.

## 12. Giấy phép và ghi nguồn

- Code trong repo: **MIT** — xem [`LICENSE`](LICENSE).
- Dataset LOL-v2 thuộc tác giả công bố bộ dữ liệu; repo không phân phối lại
  dataset, chỉ kèm 3 cặp ảnh mẫu để chạy thử.
- Nếu dùng kết quả này, ghi nguồn repo và dẫn lại bài báo LOL-v2 gốc.

Câu hỏi thường gặp, hướng dẫn đóng gói và xử lý lỗi:
[`HUONG_DAN_SU_DUNG.md`](HUONG_DAN_SU_DUNG.md).
