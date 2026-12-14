# LOL-v2 Low-Light Enhancement — UNet + Hậu xử lý

Tăng sáng ảnh thiếu sáng bằng **UNet học có giám sát** (1.93M tham số) cộng
**hậu xử lý cổ điển**, kèm giao diện kéo–thả chạy offline. Kết quả được đo trên
100 ảnh Test của bộ **LOL-v2 `Real_captured`** bằng 4 chỉ số no-reference của
đề (MLI, CI, E, AG) và đối chiếu với **mốc sàn AWF**.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

![So sánh trước và sau](docs/demo.jpg)

*Trái → phải: ảnh Low gốc, kết quả UNet + hậu xử lý, ảnh Normal tham chiếu.*

## Giao diện

![Giao diện kéo–thả](docs/screenshot.jpg)

Kéo & thả ảnh, so sánh trước/sau bằng thanh trượt, xem 4 chỉ số ngay trên màn
hình và tải ảnh về. Toàn bộ chạy cục bộ tại `127.0.0.1`, ảnh không rời máy.

## Kết quả nhanh

Cùng một checkpoint, profile **Thi đấu** (mặc định):

| Phương pháp | MLI | CI | E | AG | PSNR | SSIM | clip | `z̄` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **UNet + hậu xử lý** | **0.4426** | **0.1976** | **7.508** | 0.0567 | 17.51 | 0.643 | 0.87% | **1.897** |
| AWF (mốc sàn của đề) | 0.332 | 0.196 | 7.22 | **0.105** | – | – | – | 1.448 |
| Ảnh Normal (GT Test) | 0.3706 | 0.1451 | 6.887 | 0.0266 | – | – | – | 0.517 |

- **3/4 chỉ số cao hơn AWF**: MLI +33%, CI +0.8%, E +4.0%.
- **AG còn thấp hơn AWF** (0.0567 vs 0.105) — đây là hạn chế thật, không che.
- Theo đúng công thức z-score của đề, `z̄ = 1.897` so với mốc AWF `1.448`.
- Vẫn qua sàn chất lượng: `PSNR ≥ 17`, `SSIM ≥ 0.60`, `clip < 1%`.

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
   `clahe_strength=0.5`.
2. **Guided filter tách base/detail** — `detail = L − guided(L)`, nhân
   `detail_gain=1.8` rồi cộng lại; guided filter giữ cạnh nên ít halo.
3. **Unsharp mask** — `L + 0.6·(L − Gaussian(L))`.
4. **Saturation (HLS)** — `sat_gain=1.08` bù màu bị nhạt do L1.

Tham số được chọn trên **validation** bằng grid 96 cấu hình, quy tắc:

> tối đa `AG` với `PSNR ≥ 19.0`, `SSIM ≥ 0.65`, `clip < 1%`, `MLI ∈ [0.35, 0.60]`

Sàn tuyệt đối của đề là `PSNR ≥ 17`, `SSIM ≥ 0.60`; giữ biên cao hơn vì Test
có domain shift — cấu hình chỉ vừa chạm sàn trên validation đã rớt PSNR/SSIM
trên Test. Cấu hình chốt:

```json
{"clahe_clip": 2.0, "detail_gain": 1.8, "unsharp_amount": 0.6, "sat_gain": 1.08}
```

Toàn bộ grid và số liệu validation nằm trong
[`results/v2/`](results/v2); tái lập bằng
`python scripts/tune_postprocess.py`.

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
| **UNet + hậu xử lý** | **4.069** | **1.074** | **2.509** | **−0.064** | **1.897** |
| AWF (mốc) | 1.683 | 1.046 | 1.632 | 1.430 | 1.448 |
| GT Test (tham chiếu) | 2.521 | −0.078 | 0.616 | −0.991 | 0.517 |

`z_AG` vẫn âm nhẹ vì AG thô thấp hơn AWF; `z_MLI`, `z_CI`, `z_E` bù lại.
Đây là tối ưu đúng công thức đề, không phải chỉnh chỉ số: cả 4 chỉ số đo trên
ảnh thật và ảnh vẫn qua sàn PSNR/SSIM/clip.

## 6. Kết quả chi tiết (Test 100 ảnh)

| Cấu hình | MLI | CI | E | AG | PSNR | SSIM | clip TB | clip max | ảnh clip ≥1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UNet thuần | 0.4200 | 0.1611 | 7.081 | 0.0215 | 20.54 | 0.829 | 0.01% | 0.14% | 0/100 |
| **UNet + hậu xử lý** | **0.4426** | **0.1976** | **7.508** | **0.0567** | **17.51** | **0.643** | **0.87%** | **3.10%** | **40/100** |

- Hậu xử lý tăng AG **+163%** (0.0215 → 0.0567), CI **+23%**, E **+6%**,
  đổi lại PSNR −3.0 dB và SSIM −0.19, nhưng vẫn qua sàn trung bình.
- **Caveat clip từng ảnh**: sàn `clip < 1%` là trung bình 100 ảnh. Profile này
  có 40/100 ảnh clip ≥1% và max 3.10%; nếu chấm theo từng ảnh thì không đạt.
  Báo cáo ghi rõ thay vì chỉ show số trung bình.
- **Caveat sàn từng ảnh**: 34/100 ảnh có PSNR < 17 và 29/100 ảnh có SSIM <
  0.60, dù trung bình qua sàn. Đây là đánh đổi có chủ đích để tối đa điểm thi.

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

# Tune lại hậu xử lý trên validation (96 cấu hình)
python scripts/tune_postprocess.py --ckpt checkpoints/run_best_v2.pt --out results/v2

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
  tune_postprocess.py        grid 96 cấu hình trên validation, chọn profile
  eval_profiles.py           đánh giá model-only + profile trên Test
  evaluate_test.py           đánh giá 1 cấu hình, in bảng so với AWF
  dataset_stats.py           thống kê ảnh gốc (mốc tham chiếu)
results/v2/
  profiles.json              profile duy nhất (Thi đấu) cho GUI/CLI
  postprocess_contest.json   tham số + số liệu validation
  postprocess_grid.csv       96 cấu hình + chỉ số
  profiles_eval/             kết quả Test + ảnh so sánh
  rejected_candidates.json   ứng viên bị loại và lý do
kaggle/                      script + notebook train 1 cell
HUONG_DAN_SU_DUNG.md         hướng dẫn cài đặt, sử dụng, đóng gói
```

## 10. Hạn chế

1. **AG thô thấp hơn AWF** (0.0567 vs 0.105) → `z_AG` vẫn âm nhẹ. Nếu ban tổ
   chức đổi trọng số thiên về AG, đây là bất lợi.
2. **Model-only AG thấp** (0.0215 < GT 0.0266): L1 loss làm mượt; phụ thuộc
   Lớp 2 để có độ nét.
3. **Domain shift**: GT Test tối hơn Train (MLI 0.371 vs 0.447) và sắc hơn
   (AG 0.027 vs 0.019). Không thể vừa khớp GT Test vừa tối đa z-score.
4. **Sàn chỉ đúng theo trung bình**: 40/100 ảnh clip ≥1%, 34/100 ảnh PSNR < 17,
   29/100 ảnh SSIM < 0.60. Nếu chấm từng ảnh, cần profile bảo thủ hơn.
5. **No-reference dễ bị đánh lừa**: AG cao chưa chắc ảnh đẹp; có thể có halo
   nhẹ ở vùng tường phẳng. Luôn xem ảnh so sánh kèm PSNR/SSIM.
6. **Tiling chỉ là fallback** cho ảnh >3200 px (tile 1536/192). Ảnh 4000×3000
   mất ~90 s CPU và có thể lệch tông nhẹ do GroupNorm.
7. **Kiến trúc thuần UNet**: chưa có attention, perceptual loss (VGG) hay
   adversarial loss; texture phức tạp ở vùng tối sâu còn hạn chế.
8. **Chưa so sánh SOTA** (Retinexformer, KinD++, ...) trên cùng split.
9. **Test không hoàn toàn mù**: tham số chốt trên validation, nhưng trong quá
   trình phát triển có 2 cấu hình ứng viên từng được chạy kiểm chứng trên Test
   (không dùng để chọn tham số cuối). Muốn đánh giá sạch tuyệt đối cần một bộ
   Test riêng chưa từng xem.

## 11. Hướng phát triển

- **v3: rebalance loss** — fine-tune từ checkpoint v2 (30–40 epoch, lr 3e-5)
  với `L1 0.6`, `AG anchor 0.35`, `CI anchor 0.15`, thêm high-frequency loss
  (Sobel/Laplacian) 0.1 và có thể VGG perceptual 0.05. Mục tiêu model-only
  AG ≥ 0.030, PSNR ≥ 18.5, SSIM ≥ 0.70.
- **Attention ở bottleneck** (CBAM/SE) hoặc `BASE=48/64`.
- **Adversarial/perceptual loss** để tái tạo texture thật.
- **Test-time adaptation**: chỉnh gamma/CLAHE theo thống kê từng ảnh.
- **Ensemble** nhiều seed / nhiều mức base.
- **Synthetic pretrain** (900 cặp 384×384) rồi fine-tune Real_captured.

## 12. Giấy phép và ghi nguồn

- Code trong repo: **MIT** — xem [`LICENSE`](LICENSE).
- Dataset LOL-v2 thuộc tác giả công bố bộ dữ liệu; repo không phân phối lại
  dataset, chỉ kèm 3 cặp ảnh mẫu để chạy thử.
- Nếu dùng kết quả này, ghi nguồn repo và dẫn lại bài báo LOL-v2 gốc.

Câu hỏi thường gặp, hướng dẫn đóng gói và xử lý lỗi:
[`HUONG_DAN_SU_DUNG.md`](HUONG_DAN_SU_DUNG.md).
