# Đề tài 02: Phân đoạn polyp nội soi trên Kvasir-SEG

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![WandB](https://img.shields.io/badge/Weights_&_Biases-kvasir--seg--polyp-gold.svg)](https://wandb.ai/daoviet-uet/kvasir-seg-polyp)

Nhóm 7, Trường Đại học Công nghệ, ĐHQGHN (UET-VNU).  
Mã nguồn: [https://github.com/daoviet2/Medical-Image-Segmentation](https://github.com/daoviet2/Medical-Image-Segmentation)

Dự án dùng chung một pipeline huấn luyện và đánh giá cho bài toán phân đoạn polyp nội soi mức điểm ảnh trên bộ dữ liệu Kvasir-SEG. Bộ ảnh gồm 1.000 mẫu, chia phân tầng cố định 800/100/100 theo diện tích polyp, đưa về độ phân giải $256 \times 256$ và chạy lặp trên 3 seed cố định (`42, 100, 2026`). Trong cùng điều kiện dữ liệu, nhóm so sánh hai mô hình CNN (`U-Net Scratch`, `U-Net ResNet34`), hai mô hình Transformer (`SegFormer-B2` và biến thể tự cài `SegFormer-B2-HR-Edge`), bốn hàm mất mát (`BCE+Dice`, `Soft Dice`, `Tversky`, `Focal`), tác động của Data Augmentation, tổ hợp Ensemble kèm TTA và mô hình SAM ViT-B zero-shot ở cả hai kịch bản hộp nhãn thật (`GT-box`) lẫn hộp dự đoán từ ResNet34 (`ResNet34 -> Box -> SAM`).

## 1. Kết quả chính trên tập Test (100 ảnh, 3 seed)

Tất cả mô hình được chấm ở $256 \times 256$ với ngưỡng $\tau = 0.5$. Các giá trị là trung bình $\pm$ độ lệch chuẩn mẫu (`ddof=1`) qua 3 seed (`42, 100, 2026`). Thời gian suy luận và VRAM đỉnh đo trên NVIDIA L4 (`bs=1`, FP32; riêng hàng Ensemble+TTA đo theo batch).

| Phương pháp | Seed | Params (M) | Test Dice | Test IoU | Precision | Recall | BF1 | HD95 (px) | L4 (ms / FPS) | VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net Scratch (`BCE+Dice`) | 3 | 31.04 | 0.8097 ± 0.0284 | 0.7258 ± 0.0312 | 0.8640 | 0.8141 | 0.5465 | 31.26 ± 1.89 | 6.97 / 143.5 | 246.4 |
| U-Net ResNet34 (`lr=1e-4`) | 3 | 24.44 | 0.8786 ± 0.0087 | 0.8152 ± 0.0112 | 0.8967 | 0.8965 | 0.6773 | 19.70 ± 1.75 | 6.24 / 160.2 | 127.9 |
| SegFormer-B2 (`lr=1e-4`) | 3 | 27.35 | 0.9093 ± 0.0026 | 0.8551 ± 0.0064 | 0.9452 | 0.9038 | 0.7289 | 13.66 ± 0.98 | 17.98 / 55.6 | 224.0 |
| `SegFormer-B2-HR-Edge` (`lr=1e-4`) | 3 | 27.46 | 0.9134 ± 0.0073 | 0.8600 ± 0.0094 | 0.9376 | 0.9173 | 0.7297 | 13.01 ± 0.85 | 18.49 / 54.1 | 224.5 |
| Ensemble Tuned + TTA (`w=0.8, τ=0.5`) | 3 | 51.79 | 0.9173 ± 0.0036 | 0.8657 ± 0.0075 | 0.9467 | 0.9142 | 0.7504 | 13.29 ± 1.61 | 23.41 (batch) / 42.7 | - |
| `ResNet34 -> Box -> SAM ViT-B` | 3 | 118.18 | 0.8187 ± 0.0077 | 0.7415 ± 0.0089 | - | - | - | - | - | - |
| SAM ViT-B + GT Box (`clean1px`, thượng cận) | 1 | 93.74 | 0.8886 (±0.150 ảnh) | 0.8217 (±0.168 ảnh) | - | - | - | - | - | - |

Một số kết quả rút ra từ bảng trên và các thực nghiệm phụ:

- Trong nhánh CNN, dùng encoder ResNet34 tiền huấn luyện ImageNet tăng Test Dice thêm 6.89 điểm phần trăm so với U-Net từ đầu (thắng ở 79/100 ảnh). Mức tăng lớn nhất rơi vào nhóm polyp nhỏ, từ 0.7266 lên 0.8417 (+11.51 đ.p).
- Khi đối chiếu hai họ kiến trúc, `SegFormer-B2` cao hơn `U-Net ResNet34` 3.06 đ.p Test Dice ($p = 2.19 \times 10^{-4}$), tăng Boundary F1 thêm 5.16 đ.p và giảm HD95 đi 6.27 px. Biến thể tự cài `SegFormer-B2-HR-Edge` chỉ thêm 0.115M tham số nhưng tăng Recall có ý nghĩa thống kê ($p = 0.0045$). Nếu kết hợp thêm ở bước suy luận, `Ensemble Tuned + TTA` cải thiện cả 6 thước đo ($p = 6 \times 10^{-6}$ với Dice).
- Trên tập Validation (3 seed), `BCE+SoftDice` cho điểm cao nhất ở cả U-Net ResNet34 (0.8778) và SegFormer-B2 (0.9061), nhỉnh hơn `Soft Dice`, `Tversky` và `Focal`. Bật Data Augmentation đồng bộ cho ảnh và mask giúp nhóm polyp nhỏ trên ResNet34 tăng từ 0.8489 lên 0.8809 (+3.20 đ.p).
- Khi quét ảnh gần trùng trên 1.000 mẫu bằng `pHash`, `dHash` và cosine embedding, có 66/100 ảnh Test gần trùng với Train ở ngưỡng rộng. Chấm lại riêng trên 34 ảnh Test sạch không làm đổi thứ hạng mô hình: `SegFormer-B2` giữ gần nguyên điểm (0.9093 còn 0.9089), `U-Net ResNet34` giảm từ 0.8786 xuống 0.8657 và `U-Net Scratch` giảm từ 0.8097 xuống 0.7758.
- Ở nhánh SAM zero-shot, thay hộp nhãn thật bằng hộp dự đoán từ ResNet34 khiến điểm tụt từ 0.8886 xuống 0.8187 (-6.99 đ.p, $p = 3.42 \times 10^{-8}$) và thấp hơn chính ResNet34 5.99 đ.p ($p = 7.53 \times 10^{-10}$, giảm ở 65/100 ảnh).

## 2. Thành viên và phân công công việc

| Thành viên | MSSV | Tỷ lệ | Phụ trách chính |
|---|---|---:|---|
| Đào Văn Việt | `24022489` | 34% | Xây dựng hạ tầng dùng chung gồm pipeline dữ liệu (`kvasir.py`, `transforms.py`), chia tập phân tầng 80/10/10 (`prepare_splits.py`), `Trainer`/`Evaluator` AMP và quản lý config, seed, WandB. Tự cài `U-Net Scratch` (`unet.py`) và wrapper `U-Net ResNet34` (`unet_resnet34.py`), tinh chỉnh siêu tham số CNN, chạy ablation Data Augmentation (12 lượt), nghiệm thu Test CNN (`aggregate_results.py`, `reproduce_cnn.py`) và xây dựng `ResNet34 -> Box -> SAM` (`evaluate_sam_pred_box.py`, `analyze_sam_pred_box.py`, `test_sam_pred_box.py`). |
| Trịnh Minh Đức | `24022298` | 33% | Cài đặt wrapper `SegFormer-B0/B2` và tự thiết kế biến thể `SegFormer-B2-HR-Edge` thêm nhánh chi tiết độ phân giải cao cùng giám sát biên phụ (`segformer.py`, `trainer.py`). Bổ sung 4 chỉ số lâm sàng `Precision`, `Recall`, `Boundary F1`, `HD95` (`metrics.py`, `evaluate.py`), đối sánh CNN với Transformer trên Val và Test (`compare_cnn_vs_transformer.py`), kiểm toán ảnh gần trùng (`check_near_duplicates.py`), cài đặt `Ensemble + TTA` (`evaluate_ensemble_tta.py`) và đo tốc độ, VRAM trên GPU (`benchmark_efficiency.py`). |
| Nguyễn Tiến Hưởng | `24022352` | 33% | Cài đặt `FocalLoss` và `TverskyLoss` (`losses.py`, `test_losses.py`), chạy và phân tích ablation 4 hàm mất mát trên cả U-Net ResNet34 và SegFormer-B2 (`analyze_loss_ablation.py`). Xây dựng pipeline đánh giá cận trên `SAM ViT-B` zero-shot với `GT-box clean1px` trên Val và Test (`evaluate_sam_gt_box.py`), đồng thời trực quan hóa và phân tích các ca thành công, thất bại (`visualize_sam_cases.py`). |

## 3. Cấu trúc thư mục

```text
├── configs/                                  # 25 file cấu hình YAML kế thừa từ base.yaml
│   ├── base.yaml                             # Thiết lập gốc (256×256, bs=8, 50 ep, AMP, logging)
│   ├── unet_scratch_bce_dice*.yaml           # U-Net Scratch (baseline, lr3e4, noaug)
│   ├── unet_resnet34_*.yaml                  # U-Net ResNet34 (4 loss, lr1e4/5e4, bs4/16, plateau/none, noaug)
│   ├── segformer_b0_*.yaml                   # SegFormer-B0 (bce_dice, focal, tversky)
│   ├── segformer_b2_*.yaml                   # SegFormer-B2 (4 loss, lr1e4, noaug)
│   └── segformer_b2_hr_edge_bce_dice.yaml    # Biến thể tự thiết kế SegFormer-B2-HR-Edge (aux_edge_weight=0.3)
├── splits/                                   # Phân chia phân tầng 80/10/10 cố định (seed=42)
│   ├── train.txt                             # 800 ảnh train
│   ├── val.txt                               # 100 ảnh validation
│   ├── test.txt                              # 100 ảnh test (khóa độc lập cho nghiệm thu cuối)
│   └── metadata.csv                          # Thông tin polyp_ratio, size_category, num_polyps
├── src/
│   ├── datasets/
│   │   ├── kvasir.py                         # KvasirSegDataset (khử nhiễu mask JPEG, return_bbox)
│   │   └── transforms.py                     # Albumentations đồng bộ ảnh–mask (INTER_LINEAR / INTER_NEAREST)
│   ├── models/
│   │   ├── __init__.py                       # MODEL_REGISTRY
│   │   ├── unet.py                           # U-Net 4 bậc cài từ đầu (31.04M, Kaiming init)
│   │   ├── unet_resnet34.py                  # Wrapper smp.Unet ResNet34 ImageNet (24.44M)
│   │   └── segformer.py                      # Wrapper SegFormer-B0/B2 & SegFormer-B2-HR-Edge (27.46M)
│   ├── losses/
│   │   ├── __init__.py                       # LOSS_REGISTRY
│   │   ├── bce_dice.py                       # SoftDiceLoss & BCEDiceLoss (ép float32)
│   │   └── losses.py                         # FocalLoss & TverskyLoss (ép float32)
│   ├── engine/
│   │   ├── trainer.py                        # Vòng lặp huấn luyện AMP, Warmup+Cosine, Aux Edge Loss, Early Stopping
│   │   └── evaluator.py                      # Đánh giá Macro Dice/IoU, 4 chỉ số lâm sàng, lưu per_image.csv
│   └── utils/
│       ├── checkpoint.py                     # Lưu/nạp best.pth, last.pth
│       ├── config.py                         # Kế thừa YAML (_base_) & ghi đè CLI (--override)
│       ├── logger.py                         # Ghi log CSV & đồng bộ Weights & Biases
│       ├── metrics.py                        # Dice, IoU, Precision, Recall, Boundary F1 (2px), HD95
│       ├── seed.py                           # Cố định seed toàn cục
│       └── vis.py                            # Trực quan hóa ảnh, mask GT, dự đoán & overlay
├── scripts/
│   ├── download_data.py                      # Tải bộ dữ liệu Kvasir-SEG
│   ├── prepare_splits.py                     # Tạo split phân tầng 800/100/100 và metadata.csv
│   ├── sanity_check_data.py                  # Kiểm tra dữ liệu, mask nhị phân và batch
│   ├── train.py                              # Script huấn luyện chung cho mọi mô hình & loss
│   ├── evaluate.py                           # Đánh giá checkpoint (hỗ trợ --clinical-metrics)
│   ├── aggregate_results.py                  # Tổng hợp kết quả nhiều seed từ outputs/results.csv
│   ├── sensitivity.py                        # Phân tích độ nhạy siêu tham số (one-at-a-time)
│   ├── analyze_small_polyps.py               # Phân tích riêng nhóm polyp nhỏ
│   ├── review_cnn_boundaries.py              # Dựng hình rà soát biên khó CNN
│   ├── reproduce_cnn.py                      # Tái lập đầy đủ bảng & biểu đồ nhánh CNN
│   ├── compare_cnn_vs_transformer.py         # Đối sánh CNN vs SegFormer-B2 / HR-Edge (Val/Test + Wilcoxon)
│   ├── benchmark_efficiency.py               # Đo độ trễ (ms/ảnh), FPS và VRAM đỉnh (FP32/FP16)
│   ├── check_near_duplicates.py              # Kiểm toán ảnh gần trùng (pHash/dHash/cosine) & độ nhạy tập sạch
│   ├── evaluate_ensemble_tta.py              # Đánh giá TTA 4 hướng và Ensemble có trọng số CNN+Transformer
│   ├── advanced_analysis.py                  # Phân tích bổ sung & xuất biểu đồ nâng cao
│   ├── generate_segformer_diagram.py         # Vẽ sơ đồ kiến trúc SegFormer
│   ├── analyze_loss_ablation.py              # Tổng hợp ablation 4 hàm loss & ca chênh lệch lớn nhất
│   ├── evaluate_sam_gt_box.py                # Đánh giá SAM ViT-B zero-shot với GT-box clean1px
│   ├── visualize_sam_cases.py                # Trực quan hóa ca thành công/thất bại của SAM GT-box
│   ├── evaluate_sam_pred_box.py              # Đánh giá nhánh tự động ResNet34 → Box → SAM (cô lập GT)
│   ├── analyze_sam_pred_box.py               # Kiểm định Wilcoxon/Bootstrap & phân loại 4 cơ chế lỗi SAM
│   └── test_*.py                             # Bộ kiểm thử đơn vị (8 file kiểm thử cho từng phân hệ)
├── notebooks/
│   ├── kaggle_setup.ipynb                    # Notebook huấn luyện CNN & chạy nhánh ResNet34→Box→SAM trên Kaggle
│   ├── colab_segformer.ipynb                 # Notebook huấn luyện & đánh giá SegFormer-B2 trên Colab
│   └── colab_segformer_hr_edge.ipynb         # Notebook huấn luyện SegFormer-B2-HR-Edge & Ensemble+TTA trên Colab
├── analysis/
│   └── cnn_boundary_notes.csv                # Ghi chú định tính các ca biên khó CNN
├── requirements.txt
└── README.md
```

## 4. Cài đặt môi trường và chuẩn bị dữ liệu

### 4.1. Tải mã nguồn và cài đặt môi trường Python

Clone kho mã nguồn về máy, sau đó tạo môi trường ảo:

```bash
git clone https://github.com/daoviet2/Medical-Image-Segmentation.git
cd Medical-Image-Segmentation

python -m venv venv

# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

Nếu chạy các thực nghiệm SAM ViT-B (`evaluate_sam_gt_box.py`, `evaluate_sam_pred_box.py`), cần cài thêm gói của Meta AI và tải checkpoint `sam_vit_b_01ec64.pth`:

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

### 4.2. Dữ liệu Kvasir-SEG và phép chia cố định

Dữ liệu lấy từ [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) (1.000 cặp ảnh và mask nội soi). Chạy hai lệnh sau để tải về và kiểm tra nhanh:

```bash
python scripts/download_data.py
python scripts/sanity_check_data.py
```

Danh sách chia tập cố định 800/100/100 nằm sẵn trong [`splits/`](splits/) và có thể dựng lại bằng `python scripts/prepare_splits.py` với `seed=42`:

| Tập | Tổng | Small (`< 5%`) | Medium (`5–20%`) | Large (`≥ 20%`) | Đơn polyp (`=1`) | Đa polyp (`>1`) |
|---|---:|---:|---:|---:|---:|---:|
| Train | 800 | 160 (20.0%) | 428 (53.5%) | 212 (26.5%) | 753 | 47 |
| Val | 100 | 20 (20.0%) | 53 (53.0%) | 27 (27.0%) | 97 | 3 |
| Test | 100 | 20 (20.0%) | 53 (53.0%) | 27 (27.0%) | 95 | 5 |

## 5. Quy chuẩn giao diện và thước đo đánh giá

### 5.1. Giao diện mô hình và hàm mất mát

Mọi mô hình đăng ký trong `MODEL_REGISTRY` (`unet_scratch`, `unet_resnet34`, `segformer_b0`, `segformer_b2`, `segformer_b2_hr_edge`) đều nhận tensor ảnh đã chuẩn hóa ImageNet `[B, 3, 256, 256]` và trả raw logits `[B, 1, 256, 256]`.

Mọi hàm mất mát trong `LOSS_REGISTRY` (`bce_dice`, `dice`, `focal`, `tversky`) nhận `(logits, targets)` và ép về `torch.float32` bên trong để tránh tràn số khi bật AMP `fp16`. Riêng `segformer_b2_hr_edge` được `Trainer` cộng thêm nhánh giám sát biên hình thái học `0.3 * BCEWithLogits(edge_pred, edge_gt)` trong lúc huấn luyện.

### 5.2. Thước đo và định dạng kết quả

Hai thước đo vùng chính là Sample-wise Macro Dice và Macro IoU, tính riêng trên từng ảnh $i$ ở $256 \times 256$ sau khi áp ngưỡng $\sigma(\text{logits}) \ge 0.5$ (gán `1.0` nếu cả dự đoán lẫn GT đều rỗng, `0.0` nếu chỉ một bên rỗng), rồi lấy trung bình toàn tập.

Ngoài ra, `src/utils/metrics.py` tính thêm 4 thước đo lâm sàng: `Precision` và `Recall` theo điểm ảnh; `Boundary F1 (BF1)` với biên trích bằng `binary_erosion` $3 \times 3$ và dung sai `2 pixel`; `HD95 (px)` là phân vị thứ 95 khoảng cách Euclid hai chiều giữa hai đường biên (các ca dự đoán rỗng được ghi `NaN` và đếm tách riêng).

Mỗi lượt chạy lưu hai loại tệp chuẩn:
- `outputs/results.csv`: bảng 20 cột tổng hợp từng run (`run_name`, `model`, `loss`, `seed`, `dice_mean`, `iou_mean`, `n_params`, `train_time_min`, `infer_ms_per_img`, `wandb_url`, `git_commit`, ...).
- `outputs/predictions/<run_name>_<split>_per_image.csv`: điểm số từng ảnh kèm `size_category`, `polyp_ratio`, `num_polyps`, cộng thêm 4 cột lâm sàng khi chạy với `--clinical-metrics`.

## 6. Hướng dẫn chạy và tái lập thực nghiệm

### 6.1. Huấn luyện các mô hình có giám sát (`train.py`)

```bash
# U-Net Scratch (Adam 1e-3, BCE+Dice)
python scripts/train.py --config configs/unet_scratch_bce_dice.yaml --seed 42

# U-Net ResNet34 Pretrained (cấu hình đã tinh chỉnh lr=1e-4)
python scripts/train.py --config configs/unet_resnet34_bce_dice_lr1e4.yaml --seed 42

# SegFormer-B2 (cấu hình đã tinh chỉnh lr=1e-4)
python scripts/train.py --config configs/segformer_b2_bce_dice_lr1e4.yaml --seed 42

# Biến thể tự thiết kế SegFormer-B2-HR-Edge (lr=1e-4, aux_edge_weight=0.3)
python scripts/train.py --config configs/segformer_b2_hr_edge_bce_dice.yaml --seed 42

# Ablation hàm mất mát (đổi config sang dice / focal / tversky)
python scripts/train.py --config configs/unet_resnet34_focal.yaml --seed 42
python scripts/train.py --config configs/segformer_b2_tversky.yaml --seed 42

# Ablation tắt Data Augmentation
python scripts/train.py --config configs/unet_resnet34_bce_dice_noaug.yaml --seed 42
```

> Lặp lại với `--seed 42`, `--seed 100`, `--seed 2026`. Thêm `--override logging.wandb_mode=online` để đẩy log lên Weights & Biases hoặc `--no-wandb` nếu chỉ chạy offline.

### 6.2. Đánh giá đơn mô hình và tái lập nhánh CNN

```bash
# Đánh giá checkpoint trên tập Test kèm 4 chỉ số lâm sàng (Precision, Recall, BF1, HD95)
python scripts/evaluate.py \
  --checkpoint outputs/checkpoints/segformer_b2_bce_dice_s42_256_lr1e4/best.pth \
  --split test \
  --clinical-metrics \
  --boundary-tol 2

# Tổng hợp kết quả nhiều seed từ outputs/results.csv
python scripts/aggregate_results.py

# Tái lập toàn bộ bảng tổng hợp, độ nhạy siêu tham số và biểu đồ CNN
python scripts/reproduce_cnn.py --source-dir outputs --output-dir outputs/reproduced_cnn_tables
```

### 6.3. Đối sánh CNN và Transformer, đo hiệu năng GPU, kiểm toán near-duplicate và Ensemble+TTA

```bash
# 1. Đối sánh CNN vs SegFormer-B2 / HR-Edge trên tập Test (gồm Wilcoxon & phân tầng)
python scripts/compare_cnn_vs_transformer.py \
  --split test \
  --seeds 42 100 2026 \
  --model-variants unet_resnet34=lr1e4 segformer_b2=lr1e4 \
  --output-dir outputs/report_tv2

# 2. Benchmark tốc độ (ms/ảnh, FPS) và VRAM đỉnh trên GPU (bao gồm HR-Edge & B0)
python scripts/benchmark_efficiency.py \
  --device cuda \
  --image_size 256 \
  --batch_sizes 1,8 \
  --precisions fp32,fp16 \
  --include-b0 \
  --include-refined \
  --output_csv outputs/report_tv2/efficiency_benchmark.csv

# 3. Kiểm toán ảnh gần trùng Train–Test (pHash, dHash, cosine) và độ nhạy trên 34 ảnh Test sạch
python scripts/check_near_duplicates.py \
  --data-root ./Kvasir-SEG \
  --split-dir ./splits \
  --use-embedding \
  --pred-dir outputs/predictions \
  --output-dir outputs/report_tv2

# 4. Tinh chỉnh trọng số trên Validation và nghiệm thu Ensemble CNN+Transformer + TTA 4 hướng trên Test
python scripts/evaluate_ensemble_tta.py \
  --seeds 42,100,2026 \
  --checkpoint-dir outputs/checkpoints \
  --resnet-variant lr1e4 \
  --segformer-model segformer_b2 \
  --segformer-variant lr1e4 \
  --tta-mode 4way \
  --tune-on-val \
  --eval-test
```

### 6.4. Thử nghiệm 4 hàm mất mát và SAM ViT-B GT-Box

```bash
# 1. Phân tích ablation 4 hàm mất mát & tìm các ca chênh lệch lớn nhất giữa các loss
python scripts/analyze_loss_ablation.py \
  --input-dir outputs/predictions \
  --output-dir outputs/week5_loss_ablation

# 2. Đánh giá thượng cận SAM ViT-B zero-shot với GT-box clean1px trên Test
python scripts/evaluate_sam_gt_box.py \
  --checkpoint outputs/checkpoints/sam_vit_b_01ec64.pth \
  --split test \
  --save-vis 6

# 3. Trực quan hóa các ca thành công / thất bại của SAM GT-box
python scripts/visualize_sam_cases.py \
  --checkpoint outputs/checkpoints/sam_vit_b_01ec64.pth \
  --split test
```

### 6.5. ResNet34 -> Box -> SAM ViT-B

Thí nghiệm này đo độ sụt giảm khi SAM nhận hộp trích từ mặt nạ dự đoán của U-Net ResNet34 thay cho hộp nhãn thật. Dữ liệu đầu vào bật `return_bbox=False` để cô lập hoàn toàn khỏi GT, dùng chung quy tắc `clean1px` và khóa cấu hình trên Validation trước khi chạy Test:

```bash
# 1. Đánh giá Validation để đối chiếu baseline và khóa giao thức (locked_protocol.json)
python scripts/evaluate_sam_pred_box.py \
  --resnet-checkpoints outputs/checkpoints/unet_resnet34/best_s42.pth \
  --sam-checkpoint outputs/checkpoints/sam_vit_b_01ec64.pth \
  --data-root ./Kvasir-SEG \
  --split val

# 2. Đánh giá Test đủ 3 seed (dùng chung image embedding của SAM)
python scripts/evaluate_sam_pred_box.py \
  --resnet-checkpoints \
    outputs/checkpoints/unet_resnet34/best_s42.pth \
    outputs/checkpoints/unet_resnet34/best_s100.pth \
    outputs/checkpoints/unet_resnet34/best_s2026.pth \
  --sam-checkpoint outputs/checkpoints/sam_vit_b_01ec64.pth \
  --data-root ./Kvasir-SEG \
  --split test

# 3. Tổng hợp 3 seed, kiểm định Wilcoxon/Bootstrap, phân loại 4 cơ chế lỗi và dựng hình 5 khung
python scripts/analyze_sam_pred_box.py --data-root ./Kvasir-SEG
```

## 7. Kiểm thử tự động

Chạy 8 script dưới đây để kiểm tra các hàm mất mát, mô hình, vòng lặp huấn luyện, bước tổng hợp số liệu và cơ chế cô lập nhãn thật của nhánh SAM:

```bash
python scripts/test_losses.py
python scripts/test_unet_resnet34.py
python scripts/test_segformer.py
python scripts/test_engine.py
python scripts/test_aggregate_results.py
python scripts/test_sensitivity.py
python scripts/test_compare_cnn_vs_transformer.py
python scripts/test_sam_pred_box.py --skip-smoke
```

## 8. Trọng số mô hình và notebook

Lịch sử huấn luyện và các checkpoint tốt nhất (`best.pth`) được lưu trên Weights & Biases tại [https://wandb.ai/daoviet-uet/kvasir-seg-polyp](https://wandb.ai/daoviet-uet/kvasir-seg-polyp) (team `daoviet-uet`, project `kvasir-seg-polyp`). Có thể tải trực tiếp qua giao diện web hoặc bằng đoạn mã sau:

```python
import wandb
run = wandb.init()
artifact = run.use_artifact("daoviet-uet/kvasir-seg-polyp/unet_scratch_bce_dice_s42_256_model:best", type="model")
artifact_dir = artifact.download(root="outputs/checkpoints/unet_scratch_bce_dice_s42_256")
```

Các notebook chạy sẵn:
- [`notebooks/kaggle_setup.ipynb`](notebooks/kaggle_setup.ipynb): huấn luyện nhánh CNN (U-Net Scratch, ResNet34, tinh chỉnh siêu tham số, ablation Augmentation) và chạy pipeline `ResNet34 -> Box -> SAM` trên Kaggle.
- [`notebooks/colab_segformer.ipynb`](notebooks/colab_segformer.ipynb): huấn luyện và đánh giá `SegFormer-B2` trên Google Colab.
- [`notebooks/colab_segformer_hr_edge.ipynb`](notebooks/colab_segformer_hr_edge.ipynb): huấn luyện `SegFormer-B2-HR-Edge`, đo benchmark L4, kiểm toán near-duplicate và chạy `Ensemble + TTA` trên Google Colab.
