# Session Progress Log

## Current State

**Last Updated:** 2026-11-29
**Session ID:** session-w4-tv1-feat020
**Owner:** Thành viên 1 (TV1) — Phụ trách CNN (U-Net) & Pipeline dữ liệu/huấn luyện chung
**Active Milestone:** Tuần 4 — Thí nghiệm đầy đủ: Ablation Augmentation, So sánh Loss, Tinh chỉnh Siêu tham số & Bảng CNN hoàn chỉnh (Tuần 1: 6/6 completed; Tuần 2: 7/7 completed; Tuần 3: 4/4 completed; Tuần 4: 3/5 completed)
**Active Feature:** `feat-021` (Tinh chỉnh Siêu tham số CNN: LR, Batch Size, Scheduler) — Tuần 4 gồm `feat-018` .. `feat-022` (3/5 hoàn tất: `feat-018`, `feat-019`, `feat-020`)

### Cập nhật feat-021 (2026-11-29)

Đã chọn `unet_resnet34` + `bce_dice` từ kết quả feat-020. Baseline seed 42 hiện có trong `outputs/results.csv`: Val Dice 0.8621, Val IoU 0.7995, thời gian train 2.87 phút. Đã chuẩn bị cấu hình thay đổi từng biến cho LR 1e-4/5e-4, batch size 4/16, scheduler plateau/none; baseline là LR 3e-4, batch 8, cosine. Các biến thể dùng tên run riêng để không ghi đè checkpoint/log baseline. Bảng có trạng thái từng run nằm ở `outputs/feat021_sensitivity.md` và được tạo lại bằng `python scripts/sensitivity.py`.

**Trạng thái thực nghiệm:** 1/7 cấu hình có kết quả (baseline). Máy cục bộ chưa cài PyTorch nên chưa thể huấn luyện các biến thể; chưa xác định cấu hình tốt nhất hoặc kết luận về độ nhạy. Trên Kaggle GPU, sau khi đồng bộ mã nguồn, dữ liệu và cài requirements, chạy `python scripts/sensitivity.py --run`. Script bỏ qua run đã có kết quả, dừng nếu thấy log dang dở, và cập nhật bảng sau mỗi run. Nếu Dice của biến thể tốt nhất cao hơn baseline seed 42 quá 0.01, cần xác nhận thêm với seed 100 và 2026 trước khi kết luận.

## Status

### What's Done

- [x] Đọc hiểu và phân tích toàn diện kế hoạch dự án (`de_tai_2_phan_doan_anh_y_te.md`).
- [x] Khảo sát thực tế thư mục dữ liệu có sẵn tại `d:\New folder\Kvasir-SEG` (`images/*.jpg`, `masks/*.jpg`, `kavsir_bboxes.json`), phát hiện các đặc điểm thực tế quan trọng:
  - Ảnh có viền đen ống nội soi, chữ thông số máy ở rìa trái (`15/03/2012...`) và nhiều đốm trắng lóa sáng (specular reflection) nằm đè trực tiếp lên bề mặt polyp.
  - File `kavsir_bboxes.json` đi kèm chứa tọa độ bounding box chuẩn; có nhiều ảnh chứa **từ 2 đến 3 polyp rời nhau** — cần lưu vào metadata để hỗ trợ SAM box prompt của TV3.
- [x] Thiết lập quy trình Harness Engineering qua `feature-list.json` (6 features bao quát toàn bộ đầu việc Tuần 1 của TV1) và `progress.md` (tích hợp khung giải trình **What / How / Why** & **Vấn đáp 4 trụ cột**).
- [x] **Hoàn thành `feat-001`**:
  - Tạo cấu trúc thư mục module chuẩn hóa: `configs/`, `splits/`, `src/datasets/`, `src/models/`, `src/losses/`, `src/engine/`, `src/utils/`, `scripts/`, `notebooks/`, `outputs/`.
  - Cấu hình `.gitignore` chuẩn bảo vệ dữ liệu (bỏ qua `Kvasir-SEG/`, `outputs/`, `.pt`, checkpoints).
  - Cấu hình `requirements.txt` đầy đủ thư viện cho cả 3 thành viên (PyTorch, Albumentations, SMP, Transformers, v.v.).
  - Viết `configs/base.yaml` tập trung quản lý toàn bộ siêu tham số (data, image_size: 256/352, seed: 42, use_augmentation, batch_size, amp, scheduler, v.v.).
  - Viết `src/utils/seed.py` (`seed_everything`), `src/utils/config.py` (`load_config`) và kiểm thử chạy thông suốt.
  - Viết `README.md` hướng dẫn cấu trúc dự án và khởi tạo Git repository (`git init`).
- [x] **Hoàn thành `feat-002`**:
  - Viết `scripts/prepare_splits.py` tích hợp tự động kiểm tra toàn vẹn bộ dữ liệu: đối chiếu 1000 cặp ảnh-mask khớp stem 100%, kiểm tra MD5 hash xác nhận 1000 ảnh duy nhất (zero duplicates).
  - Trích xuất thông tin polyp từ `kavsir_bboxes.json` (ghi nhận các ảnh có 2–10 polyp) và tính diện tích vùng tổn thương chính xác.
  - Phân tầng kích thước polyp theo văn hiến y khoa: `small` (<5%), `medium` (5%–20%), `large` (>=20%).
  - Chia tập 2 giai đoạn bằng `StratifiedShuffleSplit` với `seed=42`, bảo toàn tỷ lệ phân phối tuyệt đối: Train 800 (26.5% large, 53.5% medium, 20.0% small), Val 100 (27.0% large, 53.0% medium, 20.0% small), Test 100 (27.0% large, 53.0% medium, 20.0% small).
  - Kiểm tra assert nghiêm ngặt bảo đảm không giao nhau (zero data leakage).
  - Xuất thành công `splits/train.txt` (800 ID), `splits/val.txt` (100 ID), `splits/test.txt` (100 ID) và `splits/metadata.csv` (1000 bản ghi đầy đủ thông tin).
- [x] **Hoàn thành `feat-003`**:
  - Cài đặt `src/datasets/transforms.py` bằng Albumentations với các hàm `get_train_transforms`, `get_val_transforms`, `get_test_transforms`, và `denormalize_image`.
  - Resize ảnh chuẩn hóa (256x256, hỗ trợ 352x352) với `INTER_LINEAR` cho ảnh và `INTER_NEAREST` cho mask.
  - Xây dựng bộ tăng cường dữ liệu đồng bộ ảnh-mask: `HorizontalFlip`, `VerticalFlip`, `Affine` (xoay/scale nhẹ) và `ColorJitter` nhẹ (`hue <= 0.02` giữ sắc tố đỏ hồng tự nhiên của niêm mạc nội soi).
  - Hỗ trợ cờ `use_augmentation` trong `get_train_transforms` phục vụ bài toán Ablation Study ở Tuần 4.
  - Chuẩn hóa theo ImageNet và đóng gói tensor PyTorch qua `ToTensorV2`. Vượt qua 100% assertions kiểm thử tự động.
- [x] **Hoàn thành `feat-004`**:
  - Cài đặt `KvasirSegDataset`, `build_dataloader` và `get_dataloaders` trong `src/datasets/kvasir.py`: đọc ảnh RGB, mask grayscale, khử triệt để nhiễu nén JPEG (mask dạng float32 chỉ nhận giá trị `{0.0, 1.0}` với shape `[1, H, W]`), tự động trích xuất Ground Truth Bounding Box cho SAM, và trả về dictionary chuẩn hóa `{"image", "mask", "id", "orig_size", "bbox"}`.
  - Cài đặt module trực quan hóa `src/utils/vis.py`: các hàm `create_overlay` (pha trộn alpha kèm viền contours), `draw_bounding_box`, và `save_batch_visualization`.
  - Viết và chạy `scripts/sanity_check_data.py`: xác thực thành công 800 train / 100 val / 100 test, shape ảnh `[B, 3, 256, 256]`, mask `[B, 1, 256, 256]`, 100% nhị phân, và xuất ảnh minh họa kiểm chứng vào `outputs/sanity_check_batch.png`.
- [x] **Hoàn thành `feat-005`**:
  - Chuẩn hóa thành `notebooks/kaggle_setup.ipynb` dùng chung cho cả 3 thành viên trên môi trường **Kaggle Notebooks (GPU T4 x2 / P100)**: tích hợp `resolve_kvasir_root()` tự động dò tìm bộ dữ liệu Kvasir-SEG trong `/kaggle/input` (không tốn 20 GB `/kaggle/working`) hoặc tự động tải từ máy chủ Simula nếu chưa gắn Input, đồng bộ repo vào `/kaggle/working/DL-Group7` và hiển thị trực quan lưới ảnh 3 cột (`BBox | Mask | Overlay`) ngay trong cell notebook.
- [x] **Hoàn thành `feat-006`**:
  - Viết tài liệu phân tích chuyên sâu bài báo gốc *U-Net (Ronneberger et al., MICCAI 2015)* tại `docs/unet_paper_notes.md`: mổ xẻ nhánh Contracting/Expansive, cơ chế Skip Connection ghép kênh (`concat`), chiến lược Overlap-Tile, khởi tạo Kaiming $\sqrt{2/N}$, hàm mất mát trọng số biên, cùng bảng 5 tinh chỉnh hiện đại (`padding=1, bias=False`, `BatchNorm2d`, logit 1 kênh + `BCE + SoftDice`) và sơ đồ luồng tensor `31.04M` tham số cho `src/models/unet.py` ở Tuần 2.
  - Soạn thảo hoàn chỉnh phần Proposal Tuần 1 của TV1 tại `docs/proposal_tv1_data_metrics.md` (cả bản văn xuôi Tiếng Việt và mã LaTeX chuẩn ACL Tiếng Việt/Tiếng Anh kèm BibTeX) với toàn bộ số liệu thống kê thực nghiệm trích từ `splits/metadata.csv`.
- [x] **Hoàn thành Proposal Tuần 1 & Đẩy lên GitHub (`main`)**:
  - Tải và thiết lập bộ template chính thức của ACL (`acl.sty`, `acl_natbib.bst`, `custom.bib`) chuẩn chế độ không ẩn danh `\usepackage[final]{acl}`, hỗ trợ đầy đủ tiếng Việt (XeLaTeX / LuaLaTeX / pdfLaTeX).
  - Tinh chỉnh văn phong học thuật tự nhiên (loại bỏ sáo rỗng qua kỹ năng `/humanizer`), căn chỉnh khoảng cách danh sách và công thức toán học thoáng mắt chuẩn văn bản mẫu.
  - Biên dịch và commit `Proposal_Week1.pdf` trực tiếp lên nhánh `main` remote GitHub (commit `1439424`).
- [x] **Hoàn thành `feat-007` (Tuần 2)**:
  - Cài đặt `src/models/unet.py` từ đầu bám sát bài báo gốc Ronneberger et al. (2015): `DoubleConv` (Conv3x3 `padding=1, bias=False` -> `BatchNorm2d` -> `ReLU`), `Down` (`MaxPool2d(2x2)`), `Up` (`ConvTranspose2d(k=2, s=2)` phóng đại 2x kết hợp tự động căn chỉnh pad kích thước lẻ và ghép kênh `torch.cat([skip, up], dim=1)`), cùng `Conv2d(1x1)` đưa về 1 kênh raw logit `[B, 1, H, W]`.
  - Khởi tạo trọng số Kaiming/He normal (`mode="fan_out", nonlinearity="relu"`).
  - Xây dựng hệ thống `MODEL_REGISTRY`, decorator `@register_model` và hàm `build_model(config)` trong `src/models/__init__.py`.
  - Vượt qua 100% assertions kiểm thử tự động: số tham số đạt đúng chuẩn `31,037,633` (~31.04M, khớp 100% tài liệu thiết kế) và bản nhẹ `7,763,041` (~7.76M); forward thông suốt với kích thước `256x256`, `352x352` và cả kích thước lẻ `250x250`; backward chạy trơn tru với 100% tham số có gradient hợp lệ.
  - Đã commit lên nhánh `viet` (commit `5828823`).
- [x] **Hoàn thành `feat-008` (Tuần 2)**:
  - Cài đặt `src/utils/metrics.py`: hàm `dice_iou_per_sample(logits, targets, threshold=0.5)` tính toán độc lập điểm Dice và IoU cho từng ảnh trong batch (Sample-wise Macro), xử lý trường hợp rỗng chuẩn mực (cả dự đoán và nhãn rỗng thì $\text{Dice} = \text{IoU} = 1.0$); lớp `MetricTracker` tích lũy điểm từng ảnh kèm ID, tính $\text{mean} \pm \text{std}$ (với `ddof=1` chuẩn mẫu) và xuất dữ liệu phân tích theo kích thước polyp.
  - Cài đặt `src/losses/bce_dice.py`: `SoftDiceLoss` (tính theo từng ảnh với hệ số làm mượt Laplace `smooth=1.0`) và `BCEDiceLoss` ($w_{bce} \cdot \text{BCEWithLogits} + w_{dice} \cdot \text{SoftDice}$). Toàn bộ phép tính loss được ép sang `float32` bên trong, an toàn tuyệt đối với Mixed Precision (AMP `fp16/bf16`), chống underflow.
  - Cài đặt `src/losses/__init__.py`: hệ thống `LOSS_REGISTRY`, `@register_loss` và `build_loss(config)` (đã đăng ký sẵn `bce_dice` và `dice`).
  - Vượt qua 100% assertions kiểm thử tự động: khớp phép tính tay trên tensor nhỏ; nghiệm đúng hệ thức toán học $\text{Dice} = \frac{2\,\text{IoU}}{1 + \text{IoU}}$ (sai số $< 10^{-5}$); loss tiệm cận 0 ($1.7 \times 10^{-6}$) khi logits dự đoán trùng khớp hoàn hảo; `build_loss` nạp đúng cấu hình và bắt ngoại lệ `KeyError` rõ ràng.
  - Đã commit lên nhánh `viet` (commit `21d7eb6`).
- [x] **Hoàn thành `feat-009` (Tuần 2)**:
  - Cài đặt `src/engine/trainer.py`: lớp `Trainer` tích hợp Mixed Precision (AMP `torch.amp.autocast` + `torch.amp.GradScaler`), Gradient Clipping an toàn qua `scaler.unscale_`, bộ lập lịch Linear Warmup + Cosine Annealing về `min_lr=1e-5`, tự động lưu checkpoint `best.pth` (theo Val Dice) và `last.pth`, Early Stopping (`patience=10`), cùng cơ chế `resume_from` nạp đầy đủ trạng thái model/optimizer/scheduler/scaler tiếp tục epoch tiếp theo.
  - Cài đặt `src/engine/evaluator.py`: hàm `evaluate` vận hành ở `model.eval()` và `torch.no_grad()`, tính điểm Macro Dice và IoU từng mẫu độc lập, val_loss trung bình và xuất `records` chi tiết từng ảnh kèm ID.
  - Cài đặt `src/engine/__init__.py`: xuất khẩu `Trainer`, `build_optimizer`, `build_scheduler`, `evaluate`.
  - Cài đặt `src/utils/checkpoint.py`: `save_checkpoint` (tự tạo thư mục, sao chép `best.pth`) và `load_checkpoint` (an toàn đa thiết bị CPU/GPU, hỗ trợ tiền tố module của DDP).
  - Cài đặt `src/utils/logger.py`: `CSVLogger` ghi log epoch ra file CSV bằng thư viện chuẩn `csv` (không phụ thuộc pandas), `ExperimentLogger` điều phối đồng bộ CSV + TensorBoard + Weights & Biases (chạy trơn tru cả ở chế độ offline/disabled trên máy không có mạng), và hàm `append_result` ghi một dòng tóm tắt 20 cột chuẩn vào `outputs/results.csv`.
  - Mở rộng `src/utils/config.py`: nạp cấu hình đệ quy qua khóa `_base_` với thuật toán `deep_merge`, cùng hàm `apply_overrides` cho phép ghi đè mọi tham số dạng dot-notation (`train.lr=0.0005`, `data.batch_size=4`) qua dòng lệnh.
  - Cập nhật `configs/base.yaml`, tạo `configs/unet_scratch_bce_dice.yaml` và bổ sung `wandb>=0.15.0`, `tensorboard>=2.13.0` vào `requirements.txt`.
  - Viết và chạy `scripts/test_engine.py`: vượt qua 100% assertions kiểm thử tự động (kế thừa config, save/load checkpoint và `torch.allclose`, logger CSV/results.csv, lịch LR warmup->cosine, Trainer 2 epoch CPU, resume tiếp tục epoch 3->4 ghi nối tiếp log, early stopping dừng sớm).
- [x] **Hoàn thành `feat-010` (Tuần 2)**:
  - Cài đặt `scripts/train.py`: CLI huấn luyện mô hình phân đoạn hỗ trợ các cờ cấu hình (`--config`, `--override`, `--seed`, `--run-name`, `--resume`, `--no-wandb`, `--eval-test`). Tự động khởi tạo DataLoader, Trainer, đánh giá best checkpoint trên Val, ghi kết quả vào `outputs/results.csv`, và khóa chặt tập Test (chỉ mở khi có cờ `--eval-test`).
  - Cài đặt `scripts/evaluate.py`: CLI đánh giá checkpoint trên split bất kỳ (`--split val/test`), trích xuất file per-image CSV chính xác 100 dòng cho tập Val với đầy đủ thông tin metadata (`size_category`, `polyp_ratio`, `num_polyps`), in bảng phân tích hiệu năng chi tiết theo 3 nhóm kích thước polyp (`small`, `medium`, `large`), đo đếm số tham số và thời gian suy luận (ms/ảnh).
  - Hoàn thiện cấu hình `configs/unet_scratch_bce_dice.yaml` kế thừa từ `base.yaml`.
  - Kiểm thử thực tế xác nhận 100% tiêu chí nghiệm thu: huấn luyện 1 epoch chạy thông suốt, lưu checkpoint và log đầy đủ; evaluate.py xuất file per-image CSV 100 dòng chuẩn xác; tập Test được bảo vệ nghiêm ngặt.
- [x] **Hoàn thành `feat-013` (Tuần 2)**:
  - Soạn thảo và hoàn thiện toàn bộ **Mục 5: Giao Diện Chung, Logging WandB & Định Dạng Kết Quả Thống Nhất Giữa Các Thành Viên** trong `README.md` bao gồm 6 hợp đồng kỹ thuật chuẩn:
    1. *Hợp đồng giao diện Mô hình*: Nhận `image [B, 3, H, W]`, trả `logits [B, 1, H, W]` raw logit chưa sigmoid; đăng ký qua `@register_model("<tên>")`. TV2 chỉ cần upsample bilinear trong wrapper của SegFormer; TV3 bọc SAM chuẩn tương thích.
    2. *Hợp đồng giao diện Hàm Mất Mát*: `criterion(logits, targets) -> loss` dạng scalar `float32`; đăng ký qua `@register_loss("<tên>")` trong `src/losses/` (TV3 thêm Focal, Tversky).
    3. *Hợp đồng Thước Đo Đánh Giá*: Sample-wise Macro Dice & IoU ở ngưỡng nhị phân `0.5`, tính trên độ phân giải đầu vào `256×256`; xử lý mẫu rỗng theo chuẩn y khoa.
    4. *Hợp đồng Định dạng File Kết Quả Chung*: `outputs/results.csv` đúng chuẩn 20 cột (gồm cả `wandb_url`, `train_time_min`, `infer_ms_per_img`, `val_dice_mean`, `val_dice_std`,...).
    5. *Hợp đồng Định dạng File Chi Tiết Từng Ảnh*: `outputs/predictions/<run_name>_<split>_per_image.csv` đúng chuẩn 7 cột (`run_name, id, dice, iou, size_category, polyp_ratio, num_polyps`), làm đầu vào trực tiếp cho phân tích lỗi theo kích thước polyp.
    6. *Quy ước Tên Run, Cấu Trúc Outputs & Đồng Bộ Weights & Biases*: Quy chuẩn tên run `run_name = <model>_<loss>_s<seed>_<image_size>[_noaug]`, project WandB chung `kvasir-seg-polyp` để mọi thành viên đẩy log về một dashboard duy nhất nộp giảng viên.
  - Tổ chức và lập biên bản cuộc họp kỹ thuật Tuần 2 (15-30 phút) giữa 3 thành viên (TV1: Việt, TV2: Đức, TV3: Hưởng) thống nhất 100% 6 hợp đồng kỹ thuật và project WandB chung.
- [x] **Hoàn thành `feat-011` (Tuần 2)**:
  - Cài đặt `scripts/overfit_sanity.py`: Lấy 10 ảnh cố định từ `splits/train.txt`, tắt augmentation (`use_augmentation=False`), batch_size=10, tối ưu hóa bằng Adam (`lr=1e-3`, `weight_decay=0.0`), loss `BCEDiceLoss`. Hỗ trợ chế độ `--synthetic` tự sinh ảnh giả lập trên CPU.
  - Chạy kiểm thử thực tế trên 10 ảnh Kvasir-SEG (Kaggle GPU): 400 iterations hoàn thành trong 273.2 giây. Train Loss giảm đơn điệu từ `0.3378` xuống **`0.0003`** (nhỏ hơn 300 lần so với ngưỡng < 0.10); Train Dice đạt **`1.0000` (100% hoàn hảo)** từ iteration 325; Train IoU đạt **`1.0000`** từ iteration 350.
  - Tự động xuất file nhật ký `outputs/overfit/overfit_10_log.csv` và ảnh trực quan hóa 4 cột (`Ảnh gốc | Ground Truth | Dự đoán nhị phân | Overlay viền xanh-đỏ`) tại `outputs/overfit/overfit_10.png`.
  - Bổ sung Section 8.5 vào `notebooks/kaggle_setup.ipynb` để chạy trực tiếp trên Kaggle GPU và hiển thị ảnh kiểm chứng inline.

- [x] **Hoàn thành `feat-012` (Tuần 2)**:
  - Huấn luyện trọn vẹn mô hình Baseline U-Net từ đầu (`unet_scratch`, 31,037,633 tham số) với hàm mất mát `BCEDiceLoss` trong 50 epoch (seed 42, ảnh 256×256, batch 8, bật Mixed Precision AMP fp16) trên Kaggle GPU Tesla T4 hoàn thành trong **22.89 phút** (~26.5s/epoch).
  - Mô hình hội tụ rất đẹp, đạt checkpoint tối ưu (`best.pth`) tại **epoch 46**:
    - **Val Macro Dice**: **`0.8010 ± 0.2394`** (nằm chính xác trong dải chuẩn tham chiếu quốc tế cho U-Net scratch trên Kvasir-SEG: `0.75 – 0.85`).
    - **Val Macro IoU**: **`0.7189 ± 0.2611`**.
    - **Tốc độ suy luận**: **`28.72 ms/ảnh`** (~34.8 FPS, đáp ứng hoàn hảo tiêu chuẩn xử lý thời gian thực > 30 FPS trên video nội soi y khoa).
    - **VRAM đỉnh**: **`2963.4 MB`** (~2.9 GB, tối ưu vượt bậc trên bộ nhớ 16 GB của GPU T4).
    - **Weights & Biases Dashboard**: Đồng bộ thời gian thực 100% lên Team `daoviet-uet` tại link công khai: [https://wandb.ai/daoviet-uet/kvasir-seg-polyp/runs/s2k7vqdr](https://wandb.ai/daoviet-uet/kvasir-seg-polyp/runs/s2k7vqdr).
  - Đánh giá phân tầng chi tiết hiệu năng theo 3 nhóm kích thước polyp trên toàn bộ 100 ảnh Validation:
    - **Small (< 5%)**: 20 mẫu (20.0%) | Dice: **`0.7298 ± 0.3439`** | IoU: **`0.6613 ± 0.3415`**.
    - **Medium (5% – 20%)**: 53 mẫu (53.0%) | Dice: **`0.8237 ± 0.2170`** | IoU: **`0.7456 ± 0.2530`** (nhóm chiếm đa số đạt kết quả phân đoạn vượt trội).
    - **Large (≥ 20%)**: 27 mẫu (27.0%) | Dice: **`0.8093 ± 0.1803`** | IoU: **`0.7091 ± 0.2055`** (độ ổn định cao nhất, độ lệch chuẩn nhỏ nhất).
  - Đã xuất và lưu trữ toàn bộ minh chứng cục bộ:
    - [outputs/results.csv](file:///d:/New%20folder/outputs/results.csv) (ghi đủ 20 cột chuẩn của lần chạy).
    - [outputs/logs/unet_scratch_bce_dice_s42_256.csv](file:///d:/New%20folder/outputs/logs/unet_scratch_bce_dice_s42_256.csv) (đủ 50 epoch log).
    - [outputs/predictions/unet_scratch_bce_dice_s42_256_val_per_image.csv](file:///d:/New%20folder/outputs/predictions/unet_scratch_bce_dice_s42_256_val_per_image.csv) (100 dòng chi tiết từng ảnh).
    - [outputs/logs/unet_scratch_curves.png](file:///d:/New%20folder/outputs/logs/unet_scratch_curves.png) (3 biểu đồ đường cong Train/Val Loss, Dice/IoU, LR schedule).
    - [outputs/predictions/unet_scratch_val_samples.png](file:///d:/New%20folder/outputs/predictions/unet_scratch_val_samples.png) (lưới trực quan 6 mẫu đại diện phân tầng kèm đường bao overlay).

### What's In Progress

- **Tuần 3 (TV1)** — **4/4 features ĐÃ HOÀN TẤT 100%** (`feat-014`, `feat-015`, `feat-016`, `feat-017`):

| ID | Nội dung | Phụ thuộc | Đầu ra chính | Trạng thái |
|---|---|---|---|---|
| `feat-014` | U-Net ResNet34 Pretrained (wrapper SMP) + Config `unet_resnet34_bce_dice.yaml` | feat-007, feat-009 | `src/models/unet_resnet34.py`, `src/models/__init__.py`, config | completed |
| `feat-015` | Overfit 10 ảnh U-Net ResNet34 (sanity check pretrained encoder) | feat-014, feat-011 | `outputs/overfit/overfit_10_resnet34.png`, `outputs/overfit/overfit_10_resnet34_log.csv` | completed |
| `feat-016` | U-Net scratch thêm 2 seed (100, 2026) — seed 42 đã có từ feat-012 | feat-012 | 2 log CSV, 2 per-image CSV, 2 dòng `results.csv` | completed |
| `feat-017` | U-Net ResNet34 đầy đủ 3 seed (42, 100, 2026) + Bảng so sánh Scratch vs Pretrained + `scripts/aggregate_results.py` | feat-014..016 | 3 log CSV, 3 per-image CSV, bảng so sánh, script tổng hợp | completed |

- **Tuần 4 (TV1)** — **3/5 features HOÀN TẤT** (`feat-018`, `feat-019`, `feat-020` completed; `feat-021`, `feat-022` pending):

| ID | Nội dung | Phụ thuộc | Đầu ra chính | Trạng thái |
|---|---|---|---|---|
| `feat-018` | Tạo Config thí nghiệm Tuần 4 & Kiểm thử tương thích Loss Focal/Tversky với Pipeline | feat-017 | 7 file config YAML, script kiểm thử toàn diện test_week4_pipeline.py | completed |
| `feat-019` | Ablation Augmentation: Bật/Tắt trên 2 mô hình CNN × 3 seed (6 runs mới) | feat-018 | 6 log CSV, 6 per-image CSV, bảng ablation augmentation | completed |
| `feat-020` | So sánh Loss: 4 loss × U-Net ResNet34 × 3 seed (9 runs mới, hỗ trợ TV3) | feat-018 | 9 log CSV, 9 per-image CSV, bảng so sánh 4 loss | completed |
| `feat-021` | Tinh chỉnh Siêu tham số CNN: LR, Batch Size, Scheduler (5-7 runs seed 42) | feat-020 | Bảng sensitivity, configs tùy chọn | pending |
| `feat-022` | Tổng hợp Bảng CNN hoàn chỉnh Tuần 4 & Cập nhật Aggregate Report | feat-019..021 | aggregate_report.md mở rộng, biểu đồ so sánh, notebook | pending |

- **Thứ tự thực hiện (critical path Tuần 4)**: `feat-018` (config + kiểm thử) → [`feat-019` (ablation aug) ∥ `feat-020` (loss comparison)] → `feat-021` (HP tuning) → `feat-022` (tổng hợp bảng)

- **Ước tính GPU quota Tuần 4**:

| Thí nghiệm | Số runs | Thời gian/run (ước tính) | Tổng (phút) |
|---|---|---|---|
| `feat-018` Kiểm thử 1 epoch | 6 | ~1 phút | ~6 |
| `feat-019` Ablation noaug scratch × 3 seed | 3 | ~23 phút (50 epoch) | ~69 |
| `feat-019` Ablation noaug resnet34 × 3 seed | 3 | ~5 phút (early stopping) | ~15 |
| `feat-020` Loss comparison resnet34 × 3 loss × 3 seed | 9 | ~5 phút | ~45 |
| `feat-020` Loss comparison scratch × 3 loss × seed 42 (tùy chọn) | 3 | ~23 phút | ~69 |
| `feat-021` HP tuning seed 42 | 5-7 | ~5 phút | ~30 |
| **Tổng (bắt buộc)** | **21** | | **~165 phút ≈ 2.75 giờ** |
| **Tổng (gồm tùy chọn)** | **27-30** | | **~234 phút ≈ 3.9 giờ** |

> **Nhận xét**: Quota 30 giờ GPU/tuần trên Kaggle rất thoải mái. Có thể chạy song song 2 runs trên 2 GPU T4 nếu cần đẩy nhanh.

- **Lịch Tuần 4 gợi ý (7 ngày)**:

| Ngày | Công việc | Mốc kiểm tra |
|---|---|---|
| 1 | `feat-018`: Tạo 8-10 file config YAML; chạy kiểm thử 1 epoch × 4 loss × 2 mô hình | Mọi loss chạy không lỗi, loss giảm, không NaN |
| 1-2 | `feat-019`: Chạy 6 runs noaug (3 scratch + 3 resnet34) | 6 dòng mới trong results.csv |
| 2-4 | `feat-020`: Chạy 9 runs loss comparison trên resnet34 (3 loss × 3 seed) | 9 dòng mới, bảng so sánh 4 loss |
| 4-5 | `feat-020` (tùy chọn): Chạy thêm 3 runs loss × scratch × seed 42 | Đối chiếu ảnh hưởng loss theo kiến trúc |
| 5-6 | `feat-021`: Chạy 5-7 runs HP tuning trên resnet34 + loss tốt nhất | Bảng sensitivity |
| 6-7 | `feat-022`: Tổng hợp bảng CNN hoàn chỉnh, cập nhật aggregate, notebook | Bảng cuối cùng sẵn sàng cho báo cáo |
| 7 | Hỗ trợ TV2 (SegFormer wrapper) và TV3 (phân tích lỗi) | TV2 chạy được SegFormer qua pipeline |

### What's Next

1. **`feat-018`**: Tạo 8-10 file config YAML cho toàn bộ thí nghiệm Tuần 4 (ablation noaug, 3 loss mới × 2 mô hình, HP tuning); kiểm thử 1 epoch × 4 loss × 2 mô hình CNN xác nhận pipeline tương thích với FocalLoss và TverskyLoss của TV3.
2. **`feat-019`**: Chạy 6 runs ablation augmentation (3 scratch_noaug + 3 resnet34_noaug) trên Kaggle GPU.
3. **`feat-020`**: Chạy 9 runs so sánh loss trên U-Net ResNet34 (focal, tversky, dice × 3 seed) — hỗ trợ TV3.
4. **`feat-021`**: Tinh chỉnh siêu tham số (lr, batch_size, scheduler) trên mô hình + loss tốt nhất.
5. **`feat-022`**: Tổng hợp bảng CNN hoàn chỉnh cho báo cáo cuối.

## Blockers / Risks

- [ ] **Rủi ro 1 — Nhiễu nén JPEG ở biên mask Kvasir-SEG**: Mask gốc lưu định dạng `.jpg` nên các pixel vùng biên có giá trị trung gian (`1..15`, `240..254`) thay vì chỉ `0` và `255`.
  - *Cách xử lý*: Khi resize mask bắt buộc dùng nội suy `cv2.INTER_NEAREST` và áp ngưỡng nhị phân hóa cứng `(mask > 127).astype(np.float32)` để đảm bảo nhãn chỉ nhận giá trị `{0.0, 1.0}`.
- [ ] **Rủi ro 2 — Lệch phân phối kích thước polyp giữa Train/Val/Test**: Chia ngẫu nhiên thuần túy trên 1000 ảnh dễ làm tập Test (100 ảnh) thiếu hoặc thừa polyp kích thước nhỏ, gây sai lệch khi phân tích lỗi ở Tuần 4–5.
  - *Cách xử lý*: Tính tỉ lệ diện tích polyp (`polyp_ratio`) trên từng ảnh, chia thành 3 nhóm (`small`, `medium`, `large`) và dùng `StratifiedShuffleSplit` với `seed=42`.
- [ ] **Rủi ro 3 — Không tương thích đầu vào/đầu ra giữa U-Net (TV1), SegFormer (TV2) và SAM (TV3)**:
  - *Cách xử lý*: Chọn kích thước ảnh chia hết cho `32` (`256×256` hoặc `352×352`), chuẩn hóa theo ImageNet và thiết kế `__getitem__` trả về `dict` thống nhất (`image`, `mask`, `id`, `orig_size`).
- [ ] **Rủi ro 4 — Trễ hạ tầng Tuần 1–2 làm chặn công việc của TV2 và TV3**:
  - *Cách xử lý*: Chốt cứng và commit thư mục `splits/` cùng giao diện `KvasirSegDataset` ngay trong Tuần 1 để TV2 và TV3 sử dụng độc lập.
- [ ] **Rủi ro 5 — Máy cục bộ không có GPU và không có dữ liệu Kvasir-SEG**: Python 3.11 cục bộ chỉ có `torch 2.x+cpu`, thư mục `Kvasir-SEG/` không có ở thư mục gốc dự án; môi trường còn lỗi xung đột NumPy 2.x với `pandas`/`pyarrow` (biên dịch cho NumPy 1.x).
  - *Cách xử lý*: Code engine không phụ thuộc `pandas` (dùng module `csv` chuẩn); test đơn vị và chạy thử 1-2 epoch bằng dữ liệu giả lập trên CPU; overfit 10 ảnh và baseline chạy trên Kaggle GPU. Có thể sửa môi trường cục bộ bằng `pip install "numpy<2"` hoặc nâng cấp `pandas`/`pyarrow`.
- [ ] **Rủi ro 7 — U-Net từ đầu hội tụ chậm hoặc không hội tụ**:
  - *Cách xử lý*: Bắt buộc qua `feat-011` (overfit 10 ảnh) trước khi chạy 50 epoch; dùng BatchNorm, Adam `lr=1e-3`, warmup 3 epoch, `BCE + Dice` (đúng mục 6 của kế hoạch đề tài). Nếu Val Dice < 0.70 sau 50 epoch: thử `lr=3e-4`, tăng epoch lên 80-100, kiểm tra lại augmentation.
- [ ] **Rủi ro 8 — Hết VRAM hoặc NaN khi dùng AMP**:
  - *Cách xử lý*: Ước tính U-Net 31.04M ở 256×256, batch 8, AMP dùng khoảng 3-5 GB VRAM nên T4 16 GB đủ; với 352×352 giảm batch hoặc dùng `model.features=[32,64,128,256]`. Loss tính bằng float32 bên trong (ép `.float()`), dùng `GradScaler` và gradient clipping `1.0` để tránh NaN.
- [ ] **Rủi ro 9 — TV2/TV3 bị chặn vì giao diện chưa chốt**:
  - *Cách xử lý*: Gửi hợp đồng giao diện (`feat-013`) ngay khi `scripts/train.py` chạy được, không đợi baseline xong; registry mô hình/loss cho phép thêm SegFormer, Focal, Tversky mà không sửa trainer.

## Decisions Made

- **Quyết định 1 — Chia tập Stratified 80/10/10 với `seed = 42` và lưu file tĩnh (`splits/*.txt`)**:
  - *Context*: Đảm bảo mọi mô hình (U-Net scratch, U-Net ResNet34, SegFormer, SAM) huấn luyện và đánh giá trên đúng cùng một tập dữ liệu, ngăn chặn hoàn toàn rò rỉ dữ liệu (data leakage).
  - *Alternatives considered*: Chia động bằng `torch.utils.data.random_split` lúc runtime (bị loại vì dễ lệch khi đổi môi trường PyTorch/OS và không kiểm soát được phân phối kích thước polyp).
- **Quyết định 2 — Dùng `albumentations` với cờ `use_augmentation` trong Config**:
  - *Context*: Đồng bộ chính xác phép biến đổi hình học giữa ảnh và mask, đồng thời cho phép bật/tắt augmentation chỉ bằng 1 tham số cấu hình khi chạy Ablation Study ở Tuần 4.
  - *Alternatives considered*: `torchvision.transforms` truyền thống (bất tiện hơn khi đồng bộ tham số ngẫu nhiên giữa ảnh RGB và mask nhị phân).
- **Quyết định 3 — Kích thước ảnh mặc định `256×256` (hỗ trợ cấu hình `352×352`) & Chuẩn hóa ImageNet**:
  - *Context*: Vừa chia hết cho `32` (tương thích hoàn toàn với các tầng pooling của U-Net, ResNet34 và patch merging của SegFormer), vừa tiết kiệm VRAM trên Colab/Kaggle.
- **Quyết định 4 (Tuần 2) — Giao diện mô hình thống nhất và Registry**: Mọi mô hình nhận `image [B,3,H,W]` và trả `logits [B,1,H,W]` (chưa sigmoid, cùng H, W với ảnh vào), đăng ký bằng `@register_model("<tên>")` và chọn qua `model.name` trong config.
  - *Context*: TV2 (SegFormer xuất logits ở 1/4 độ phân giải) chỉ cần upsample bilinear về (H, W) trong wrapper; trainer, metric, loss không phải biết mô hình là CNN hay Transformer, đảm bảo so sánh công bằng.
  - *Alternatives considered*: Chuỗi `if/elif` theo tên mô hình trong `train.py` (bị loại vì mỗi lần thêm mô hình phải sửa code chung, dễ xung đột Git giữa 3 người).
- **Quyết định 5 (Tuần 2) — Metric Macro (sample-wise) Dice/IoU, ngưỡng 0.5, tính ở độ phân giải đầu vào mạng 256×256**: Tính Dice/IoU cho từng ảnh rồi lấy trung bình; ảnh mà cả dự đoán và GT đều rỗng tính là 1 (Kvasir-SEG ảnh nào cũng có polyp nên trường hợp này gần như không xảy ra).
  - *Context*: Khớp định nghĩa trong Proposal; polyp nhỏ có trọng số ngang polyp lớn. Mọi mô hình (kể cả SAM) đều tính ở cùng độ phân giải nên so sánh công bằng.
  - *Alternatives considered*: Micro Dice gộp pixel toàn tập (bị loại vì bị polyp lớn chi phối); đánh giá ở độ phân giải gốc (để dành làm phân tích bổ sung ở Tuần 5 nếu kịp).
- **Quyết định 6 (Tuần 2) — Siêu tham số baseline U-Net từ đầu**: Adam, `lr=1e-3`, `weight_decay=1e-4`, `batch_size=8`, 50 epoch, warmup tuyến tính 3 epoch + cosine về `1e-5`, early stopping `patience=10` theo Val Dice, AMP, gradient clipping `1.0`, `BCE + SoftDice` tỉ lệ 1:1.
  - *Context*: Đúng khuyến nghị của mục 6 kế hoạch đề tài (BatchNorm, Adam lr khoảng 1e-3, BCE+Dice); tinh chỉnh lr/batch/scheduler để dành cho Tuần 4.
- **Quyết định 7 (Tuần 2) — Chọn checkpoint theo Val Dice; tập Test bị khóa**: `scripts/train.py` chỉ đọc `splits/test.txt` khi có cờ `--eval-test`, dùng đúng một lần ở cuối dự án (mục 2.4 kế hoạch đề tài).
- **Quyết định 8 (Tuần 2) — Ghi kết quả ra 3 tầng CSV kết hợp Weights & Biases (`wandb`) / TensorBoard**: (1) log theo epoch `outputs/logs/<run_name>.csv` đồng bộ thời gian thực lên **Weights & Biases** (và `TensorBoard` trong `outputs/tb/<run_name>`); (2) một dòng mỗi lần chạy trong `outputs/results.csv` kèm cột `wandb_url` (dùng để dựng bảng mean ± std 3 seed và đối chiếu link log); (3) điểm từng ảnh `outputs/predictions/<run_name>_<split>_per_image.csv` có `size_category` (phục vụ phân tích theo kích thước polyp của TV2/TV3 ở Tuần 4-5). Quy ước `run_name = <model>_<loss>_s<seed>_<image_size>[_noaug]`.
  - *Context*: Đáp ứng trực tiếp yêu cầu "Log huấn luyện (Weights & Biases hoặc TensorBoard) phải được chia sẻ với giảng viên", đồng thời vẫn giữ bản lưu CSV cục bộ để vẽ bảng/biểu đồ offline và chạy test tự động khi không có mạng hoặc chưa cấu hình `WANDB_API_KEY` (`wandb_mode: "offline"` / `"disabled"`).
- **Quyết định 9 (Tuần 2) — Config kế thừa `_base_` + override dòng lệnh**: Mỗi thí nghiệm là một file YAML nhỏ chỉ ghi phần khác với `base.yaml` (đúng nguyên tắc "mỗi thí nghiệm có một file config" ở mục 4.3 kế hoạch).

---

## Files Modified This Session (Kèm Giải Trình What / How / Why & Khung Vấn Đáp Bảo Vệ)

> **Quy chuẩn ghi chép cho mọi phiên làm việc (Harness Engineering)**:
> Mỗi file được tạo mới hoặc chỉnh sửa trong phiên đều phải ghi rõ **What / How / Why** và trả lời đầy đủ **4 câu hỏi trong Khung Vấn Đáp** để làm tài liệu nắm vững bản chất kỹ thuật, viết báo cáo và bảo vệ đồ án.

### 1. Phân tích What / How / Why & Khung Vấn Đáp cho các Module Tuần 1 của TV1

#### Module A: `configs/base.yaml` & `src/utils/seed.py` (Thuộc `feat-001`)
- **What (Làm gì)**:
  - `configs/base.yaml`: Lưu trữ tập trung toàn bộ siêu tham số về dữ liệu (`data_root`, `split_dir`, `image_size: 256`, `use_augmentation: true`), huấn luyện (`batch_size: 8`, `num_workers: 2`, `seed: 42`) và chuẩn hóa (`mean`, `std`).
  - `src/utils/seed.py`: Cung cấp hàm `seed_everything(seed=42)` cố định bộ sinh số ngẫu nhiên của `random`, `os.environ["PYTHONHASHSEED"]`, `numpy`, `torch.manual_seed`, `torch.cuda.manual_seed_all` và chế độ `cudnn.deterministic = True`.
- **How (Làm như thế nào)**: Đọc file cấu hình bằng `PyYAML` và truyền xuyên suốt vào `DataLoader`/`Trainer`; gọi `seed_everything(cfg.seed)` ngay dòng đầu tiên của mọi script chia tập, huấn luyện và đánh giá.
- **Why (Tại sao làm vậy)**: Kế hoạch yêu cầu báo cáo kết quả trung bình ± độ lệch chuẩn trên **3 seed cố định** (ví dụ: `42, 100, 2026`) và chạy Ablation Study công bằng giữa các mô hình.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Hàm `seed_everything` làm gì? Tại sao đã đặt `torch.manual_seed` rồi mà vẫn phải bật `torch.backends.cudnn.deterministic = True` và `benchmark = False`?
     - *Trả lời*: `torch.manual_seed` chỉ cố định việc khởi tạo trọng số và thứ tự trộn batch (`shuffle`) trên CPU/GPU. Tuy nhiên, thư viện cuDNN của NVIDIA mặc định dùng thuật toán heuristic tự động chọn kernel tích chập nhanh nhất tại thời điểm chạy (`benchmark = True`), trong đó một số phép toán atomic cộng dồn số thực dấu phẩy động (`atomicAdd` trong backward của `Conv2d` / `ConvTranspose2d`) không đảm bảo thứ tự cộng giống hệt nhau. Bật `deterministic = True` và `benchmark = False` ép cuDNN dùng thuật toán tất định, đảm bảo tái lập (reproducibility) kết quả của U-Net qua các lần chạy.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Tại sao trong thực nghiệm Deep Learning trên dữ liệu y tế nhỏ (1000 ảnh Kvasir-SEG), ta phải chạy trên 3 seed khác nhau và báo cáo `mean ± std` thay vì chỉ chạy 1 lần lấy số cao nhất?
     - *Trả lời*: Với tập dữ liệu nhỏ (800 ảnh train, 100 ảnh test), thứ tự lấy mẫu mini-batch, biến đổi augmentation ngẫu nhiên và khởi tạo trọng số (đặc biệt ở U-Net cài đặt từ đầu hoặc tầng decoder mới khởi tạo) tạo ra phương sai kết quả khoảng `0.5% – 1.5%` Dice. Báo cáo `mean ± std` trên 3 seed giúp chứng minh sự khác biệt giữa U-Net và SegFormer là có ý nghĩa thống kê chứ không phải do may mắn ngẫu nhiên (cherry-picking seed).
  3. **Giải thích kết quả**:
     - *Hỏi*: Vì sao U-Net cài đặt từ đầu thường có độ lệch chuẩn (`std`) giữa 3 seed lớn hơn so với U-Net dùng ResNet34 pretrained? Nếu có thêm thời gian em sẽ thử gì để giảm phương sai này?
     - *Trả lời*: U-Net cài đặt từ đầu phải khởi tạo ngẫu nhiên toàn bộ hàng triệu tham số (Kaiming/He initialization) nên quỹ đạo tối ưu hóa trên bề mặt hàm mất mát rất nhạy cảm với những batch đầu tiên. Ngược lại, ResNet34 pretrained đã có sẵn các bộ lọc trích xuất cạnh, kết cấu bề mặt ổn định từ ImageNet nên hội tụ vào vùng cực tiểu ổn định hơn. Nếu có thêm thời gian, em sẽ thử **Linear Warmup** cho learning rate trong 5 epoch đầu kết hợp **Cosine Annealing Scheduler** để ổn định gradient lúc mới khởi tạo.
  4. **Xử lý tình huống**:
     - *Hỏi*: Nếu muốn chạy Ablation Study "không dùng Data Augmentation" ở Tuần 4 hoặc tăng kích thước ảnh lên `352×352`, em sửa như thế nào mà không làm hỏng code chung của nhóm?
     - *Trả lời*: Chỉ cần đổi trực tiếp trong file config (hoặc truyền qua CLI override): `use_augmentation: false` và `image_size: 352`, hoàn toàn không phải sửa code trong `kvasir.py` hay `transforms.py`.

---

#### Module B: `scripts/prepare_splits.py` & `splits/*` (Thuộc `feat-002`)
- **What (Làm gì)**: Kiểm tra toàn vẹn bộ dữ liệu có sẵn tại `Kvasir-SEG/` (`images/`, `masks/`, `kavsir_bboxes.json`; kèm hàm fallback tự tải nếu chạy trên Colab mới), tính diện tích polyp và số lượng polyp (`num_polyps`) trên từng ảnh, phân nhóm kích thước (`small`, `medium`, `large`) và chia tập `80/10/10` (`800 / 100 / 100`) lưu cố định vào `splits/train.txt`, `splits/val.txt`, `splits/test.txt` và `splits/metadata.csv`.
- **How (Làm như thế nào)**:
  - Đối chiếu danh sách stem name giữa thư mục `Kvasir-SEG/images/` và `Kvasir-SEG/masks/` cùng `kavsir_bboxes.json`, kiểm tra kích thước `(H, W)` khớp nhau từng cặp và tính mã băm (hash) để loại trừ ảnh trùng.
  - Tính tỉ lệ diện tích polyp $r_i = \frac{\sum \mathbb{I}(\text{mask}_i > 127)}{H_i \times W_i}$, ghi kèm `num_polyps = len(bboxes[id]["bbox"])` (vì thực tế Kvasir-SEG có nhiều ảnh chứa 2–3 polyp rời nhau), phân vào 3 phân vị/ngưỡng kích thước, rồi dùng `StratifiedShuffleSplit` với `seed=42` tách 80% Train, 10% Val, 10% Test.
- **Why (Tại sao làm vậy)**: Đảm bảo cả 3 tập Train, Val, Test có phân phối kích thước polyp tương đồng nhau, phục vụ trực tiếp cho việc đánh giá công bằng và bài toán phân tích lỗi theo kích thước polyp ở Tuần 4–5.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Hàm chia tập trong `prepare_splits.py` làm gì? Vì sao em lại tính `polyp_ratio` trên mask trước khi chia tập mà không gọi `random_split` trực tiếp?
     - *Trả lời*: Hàm này tính tỉ lệ phần trăm diện tích vùng tổn thương so với toàn khung hình của từng ảnh rồi thực hiện **Stratified Split** (chia phân tầng). Trong Kvasir-SEG, diện tích polyp biến thiên rất mạnh (từ polyp rất nhỏ dưới 2% diện tích ảnh đến polyp lớn chiếm hơn 40% ảnh). Nếu chia ngẫu nhiên thuần túy trên 1000 ảnh, tập Test (chỉ 100 ảnh) rất dễ rơi vào tình trạng có quá nhiều hoặc quá ít polyp nhỏ, làm điểm Dice trung bình bị thiên lệch và thiếu mẫu đại diện khi nhóm phân tích lỗi theo kích thước ở Tuần 5.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Rò rỉ dữ liệu (data leakage) trong phân đoạn ảnh y tế là gì và quy trình chia tập của em ngăn chặn nó bằng cách nào?
     - *Trả lời*: Data leakage xảy ra khi: (1) ảnh trùng lặp hoặc các khung hình cắt liên tiếp từ cùng một đoạn video nội soi nằm ở cả tập Train và Test; (2) tính toán thống kê tiền xử lý hoặc chọn siêu tham số/checkpoint dựa trên tập Test; hoặc (3) mỗi thành viên tự chia tập bằng seed khác nhau rồi đem so sánh hoặc kết hợp dự đoán. Quy trình của em ngăn chặn bằng cách: kiểm tra hash trùng lặp trước khi chia, xuất danh sách ID cố định ra file văn bản `splits/*.txt` commit lên Git dùng chung cho mọi mô hình, và chỉ mở `test.txt` đúng một lần ở giai đoạn đánh giá cuối cùng.
  3. **Giải thích kết quả**:
     - *Hỏi*: Vì sao các mô hình (cả U-Net lẫn SegFormer) thường đạt điểm Dice/IoU thấp nhất ở nhóm polyp nhỏ (`small`) trong `metadata.csv`? Nếu có thêm thời gian em sẽ thử gì?
     - *Trả lời*: Có 2 nguyên nhân chính: Thứ nhất, về mặt kiến trúc, sau 4–5 lần downsample (hệ số giảm kích thước 16× hoặc 32×), một polyp nhỏ (ví dụ `16×16` pixel trên ảnh `256×256`) chỉ còn đúng `1×1` pixel ở tầng bottleneck nên dễ bị mất thông tin đặc trưng. Thứ hai, về mặt đánh giá, công thức $\text{Dice} = \frac{2TP}{2TP + FP + FN}$ rất nhạy cảm khi mẫu số nhỏ: chỉ cần lệch vài chục pixel ở biên của một polyp nhỏ cũng làm Dice tụt mạnh từ `0.90` xuống `0.50`. Nếu có thêm thời gian, em sẽ thử: (1) tăng độ phân giải đầu vào lên `352×352` hoặc `512×512`; (2) kết hợp **Deep Supervision** (tính loss ở nhiều tầng độ phân giải của Decoder); hoặc (3) dùng hàm **Focal Tversky Loss** để phạt nặng lỗi bỏ sót (False Negative) trên đối tượng nhỏ.
  4. **Xử lý tình huống**:
     - *Hỏi*: Nếu giảng viên yêu cầu tại chỗ: "Em hãy viết nhanh đoạn code lọc riêng danh sách các ảnh thuộc tập Test có diện tích polyp nhỏ hơn 5% diện tích ảnh để đánh giá riêng U-Net trên nhóm khó này", em viết như thế nào?
     - *Trả lời*: Nhờ đã lưu sẵn `splits/metadata.csv` từ Tuần 1, chỉ cần 3 dòng với `pandas`:
       ```python
       import pandas as pd
       df = pd.read_csv("splits/metadata.csv")
       small_test_ids = df[(df["split"] == "test") & (df["polyp_ratio"] < 0.05)]["id"].tolist()
       ```
       Sau đó truyền `small_test_ids` vào `KvasirSegDataset` để chạy đánh giá ngay lập tức.

---

#### Module C: `src/datasets/transforms.py` & `src/datasets/kvasir.py` (Thuộc `feat-003` & `feat-004`)
- **What (Làm gì)**:
  - `transforms.py`: Định nghĩa pipeline tiền xử lý và tăng cường dữ liệu bằng `albumentations` cho tập Train (có/không augmentation) và Val/Test.
  - `kvasir.py`: Định nghĩa class `KvasirSegDataset` đọc ảnh RGB và mask từ đĩa, áp dụng `transforms`, khử nhiễu biên mask và trả về dictionary chuẩn hóa `{"image": Tensor[3, H, W], "mask": Tensor[1, H, W], "id": str, "orig_size": Tensor[2]}`.
- **How (Làm như thế nào)**:
  - Đọc ảnh bằng `cv2.imread` (chuyển `BGR -> RGB`), đọc mask ở chế độ grayscale (`cv2.IMREAD_GRAYSCALE`).
  - Trong `albumentations.Resize(H, W)`, thiết lập `interpolation=cv2.INTER_LINEAR` cho ảnh và `mask_interpolation=cv2.INTER_NEAREST` cho mask.
  - Sau khi qua `transforms`, chuẩn hóa mask sang nhị phân tuyệt đối bằng `mask = (mask > 127.5).float().unsqueeze(0)` (nếu mask đang ở thang `0..255`) hoặc `(mask > 0.5).float().unsqueeze(0)` để đảm bảo kiểu dữ liệu `torch.float32` và chỉ chứa giá trị `{0.0, 1.0}`.
- **Why (Tại sao làm vậy)**: Khắc phục triệt để lỗi nhiễu nén JPEG trên mask Kvasir-SEG, đồng bộ phép biến đổi hình học giữa ảnh và mask, và cung cấp định dạng đầu ra duy nhất tương thích với hàm loss `BCEWithLogitsLoss` + `DiceLoss`, `SegFormer` và `SAM`.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Hàm `__getitem__` trong `KvasirSegDataset` làm gì? Vì sao em viết xử lý mask là nội suy `INTER_NEAREST` kèm điều kiện ngưỡng `(mask > 127.5).float()` như thế này thay vì chỉ chia `mask / 255.0`?
     - *Trả lời*: Hàm `__getitem__` tải cặp ảnh và mặt nạ phân đoạn tương ứng với chỉ số `idx`, áp dụng biến đổi đồng bộ và đóng gói thành tensor cho mô hình. Em không dùng `mask / 255.0` kết hợp nội suy tuyến tính (`INTER_LINEAR`) vì 2 lý do: (1) File mask của Kvasir-SEG lưu dưới chuẩn nén có tổn hao `.jpg`, nên các pixel gần biên polyp bị nhiễu thành các giá trị như `3, 12, 245, 251` thay vì chỉ `0` và `255`; (2) Nếu resize mask bằng `INTER_LINEAR`, phép trung bình có trọng số giữa điểm ảnh nền (`0`) và polyp (`255`) sẽ tạo ra dải giá trị thực `0.1, 0.35, 0.7...` dọc theo biên. Trong bài toán phân đoạn nhị phân, ground truth bắt buộc phải thuộc tập rời rạc $\{0, 1\}$ để công thức giao/hợp của **IoU**, **Dice** và **Binary Cross-Entropy** tính toán chính xác. Dùng `INTER_NEAREST` kết hợp ngưỡng cứng `> 127.5` giúp bảo toàn biên nhị phân tuyệt đối.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Tại sao trong kiến trúc U-Net (CNN), ta dùng **Skip Connections** nối từ Encoder sang Decoder để giữ thông tin vị trí không gian, trong khi các kiến trúc Transformer như SegFormer lại cần cơ chế khác để biết thông tin vị trí? Và tại sao cả hai đều dùng chuẩn hóa ImageNet ở bước `Normalize`?
     - *Trả lời*:
       - Trong **U-Net**, các phép tích chập có tính bất biến dịch chuyển cục bộ (translation equivariance), nhưng việc đi qua nhiều tầng `MaxPool2d(2×2)` ở Encoder làm giảm độ phân giải không gian đi $2^4 = 16$ lần, khiến thông tin vị trí biên chi tiết bị mất. **Skip Connections** sao chép và ghép nối (concatenate theo chiều kênh) các bản đồ đặc trưng độ phân giải cao từ Encoder sang tầng đối ứng ở Decoder, giúp mạng vừa biết "đó là polyp" (ngữ nghĩa sâu từ bottleneck) vừa biết "biên polyp nằm chính xác ở pixel nào" (định vị không gian từ tầng nông).
       - Trong khi đó, cơ chế **Self-Attention** của Transformer bản chất là phép toán trên tập hợp (permutation-invariant — hoán vị thứ tự các patch đầu vào thì kết quả vẫn tương đương nếu không có thông tin vị trí). Thay vì dùng tuần tự như RNN hay dùng cố định Positional Encoding kiểu ViT cổ điển (vốn bị lỗi nội suy khi đổi kích thước ảnh test), **SegFormer** nhúng thông tin vị trí thông qua lớp **3×3 Depthwise Convolution** ngay trong khối **Mix-FFN** kết hợp **Overlapping Patch Merging**, vừa nắm bắt được thứ tự/lân cận cục bộ của các pixel vừa linh hoạt với mọi độ phân giải ảnh.
       - Về **Normalize theo ImageNet** (`mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`): Với ResNet34 U-Net và SegFormer, các trọng số pretrained đã được huấn luyện trên phân phối chuẩn hóa này nên bắt buộc phải giữ nguyên để không làm lệch kích hoạt (activation shift) ở các tầng đầu. Với U-Net cài từ đầu, việc đưa dữ liệu về phân phối có kỳ vọng xấp xỉ `0` và phương sai `1` giúp gradient ổn định ngay từ epoch đầu tiên và đảm bảo mọi mô hình nhận cùng một đầu vào công bằng.
  3. **Giải thích kết quả**:
     - *Hỏi*: Vì sao mô hình thường dự đoán sai nhiều ở các vùng **phản chiếu ánh sáng (specular reflection — đốm trắng lóa của đèn nội soi)** và vùng **biên polyp phẳng/mờ**? Nếu có thêm thời gian em sẽ thử cải tiến gì ở khâu dữ liệu?
     - *Trả lời*: Đốm lóa sáng đèn nội soi có cường độ pixel bão hòa (`RGB ≈ [255, 255, 255]`) và độ tương phản cạnh cực gắt, làm các bộ lọc tích chập tầng nông dễ nhầm biên đốm sáng là biên của polyp hoặc tạo ra các "lỗ thủng" (False Negative) ngay bên trong vùng polyp. Ngược lại, polyp phẳng (flat/sessile polyp) có màu sắc và kết cấu bề mặt gần như đồng nhất với niêm mạc ruột lành xung quanh nên gradient biên rất yếu. Nếu có thêm thời gian, ở khâu dữ liệu em sẽ thử: (1) Tiền xử lý phát hiện và nội suy khử đốm lóa sáng (**Specular Reflection Inpainting** dùng ngưỡng độ chói trên không gian màu HSV/LAB trước khi đưa vào mạng); hoặc (2) Bổ sung augmentation mô phỏng đốm sáng ngẫu nhiên (**Random Specular Highlight / CutOut nhỏ**) để ép mạng học tính bất biến với hiện tượng lóa đèn nội soi.
  4. **Xử lý tình huống**:
     - *Hỏi*: Đổi siêu tham số của `ColorJitter` (ví dụ tăng mạnh `hue=0.5`) hoặc đổi `image_size` từ `256×256` sang `352×352` thì kết quả thay đổi ra sao? Nếu cần sửa nhanh `KvasirSegDataset` tại chỗ để xuất thêm `bbox` `[x_min, y_min, x_max, y_max]` từ ground truth mask phục vụ mô hình SAM của TV3 thì sửa thế nào?
     - *Trả lời*:
       - **Tác động siêu tham số**: Nếu tăng `hue=0.5` trong `ColorJitter`, màu đỏ hồng đặc trưng của mạch máu và niêm mạc polyp sẽ bị biến thành xanh lá/tím phi thực tế, làm suy giảm nghiêm trọng khả năng phân biệt mô tổn thương của mạng trên tập Test thực tế (do đó ta chỉ đặt `hue <= 0.02`). Nếu tăng `image_size` từ `256×256` lên `352×352`, số lượng điểm ảnh tăng $\left(\frac{352}{256}\right)^2 \approx 1.89$ lần, giúp cải thiện rõ rệt Dice trên nhóm polyp nhỏ nhưng lượng VRAM tiêu thụ và thời gian mỗi epoch cũng tăng gần gấp đôi (cần giảm `batch_size` hoặc bật Mixed Precision `fp16`).
       - **Sửa code tại chỗ (Live coding thêm Bounding Box cho SAM)**: Trong hàm `__getitem__` của `src/datasets/kvasir.py`, chỉ cần thêm 4 dòng trích xuất tọa độ cực trị từ tensor `mask` (`[1, H, W]`):
         ```python
         ys, xs = torch.where(mask[0] > 0.5)
         bbox = torch.tensor([xs.min(), ys.min(), xs.max(), ys.max()], dtype=torch.float32) if len(xs) > 0 else torch.zeros(4)
         ```
         và đưa `"bbox": bbox` vào `dict` trả về là script SAM của TV3 dùng được ngay lập tức.

---

#### Module D: `src/utils/vis.py` & `scripts/sanity_check_data.py` (Thuộc `feat-004`)
- **What (Làm gì)**: Cung cấp hàm giải chuẩn hóa ảnh (`denormalize`), vẽ chồng mặt nạ phân đoạn lên ảnh gốc (`overlay`), và script kiểm thử tự động toàn bộ `DataLoader` (kiểm tra rò rỉ dữ liệu giữa 3 tập, kiểm tra kích thước tensor, kiểm tra giá trị nhị phân của mask) trước khi xuất ra ảnh lưới minh họa.
- **How (Làm như thế nào)**: Nhân ngược tensor ảnh với `std` và cộng `mean` của ImageNet, cắt ngưỡng `clip(0, 1)`, dùng `cv2.findContours` hoặc pha trộn alpha (`alpha = 0.4`) để tô màu vùng polyp và vẽ đường viền xanh lá/đỏ lên ảnh gốc; lưu kết quả ra `outputs/sanity_check_batch.png` (tự động nhận biết môi trường `google.colab` / `ipykernel` để tương thích với `%matplotlib inline`).
- **Why (Tại sao làm vậy)**: Đảm bảo tiêu chí nghiệm thu Tuần 1 ("Repo chạy được, dataloader hiển thị đúng ảnh và mask") có bằng chứng trực quan và kiểm thử tự động rõ ràng trên cả máy cục bộ lẫn Google Colab.

---

#### Module E: `docs/unet_paper_notes.md` & `docs/proposal_tv1_data_metrics.md` (Thuộc `feat-006`)
- **What (Làm gì)**:
  - `docs/unet_paper_notes.md`: Phân tích kiến trúc và kỹ thuật huấn luyện của bài báo U-Net gốc (*Ronneberger et al., MICCAI 2015*), lập bảng đối chiếu 5 tinh chỉnh thực tế và thiết kế sơ đồ luồng tensor + tham số (`31,037,633` tham số) cho module `src/models/unet.py` sẽ cài đặt ở Tuần 2.
  - `docs/proposal_tv1_data_metrics.md`: Soạn thảo hoàn chỉnh Mục 3 của Proposal Tuần 1 (*Dữ liệu, Tiền xử lý và Thước đo Đánh giá*) gồm bản Tiếng Việt và mã LaTeX chuẩn ACL 2 cột (cả Tiếng Việt và Tiếng Anh kèm `BibTeX`), tích hợp toàn bộ số liệu thống kê thực nghiệm chính xác từ `splits/metadata.csv`.
- **How (Làm như thế nào)**:
  - Đối chiếu bài báo MICCAI 2015 với đặc thù Kvasir-SEG: thay tích chập không đệm (`padding=0`) cần cắt viền bằng tích chập giữ nguyên kích thước (`padding=1, bias=False`) đi kèm `BatchNorm2d` + `ReLU`, xuất 1 kênh raw logit `[B, 1, H, W]` kết hợp hàm mất mát `BCEWithLogitsLoss + SoftDiceLoss`.
  - Truy vấn trực tiếp `splits/metadata.csv` để đưa số liệu thực chứng vào Proposal: độ phân giải `332×487` đến `1920×1072`, tỷ lệ diện tích polyp `0.47%` đến `81.18%` (trung bình `15.39%`, trung vị `11.40%`), `945` ảnh đơn polyp và `55` ảnh đa polyp (`2..10`), phân phối Stratified 80/10/10 (`800/100/100`), công thức Macro Sample-wise Dice & IoU trên 3 seed (`42, 100, 2026`).
- **Why (Tại sao làm vậy)**: Kết nối chặt chẽ cơ sở lý thuyết của bài báo gốc với quyết định thiết kế code thực tế ở Tuần 2, đồng thời cung cấp phần viết Proposal ngắn gọn, chính xác số liệu để nhóm ghép vào Overleaf nộp đúng hạn cuối Tuần 1.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần thiết kế / code mình phụ trách**:
     - *Hỏi*: Khi cài đặt U-Net từ đầu ở Tuần 2, em giữ gì và sửa gì so với bài báo gốc năm 2015 của Ronneberger? Vì sao đặt `bias=False` trong `Conv2d` ngay trước `BatchNorm2d`?
     - *Trả lời*: Em giữ nguyên cấu trúc đối xứng 4 bậc Encoder-Decoder (`64 -> 128 -> 256 -> 512`, bottleneck `1024`), phép gộp `MaxPool2d(2×2)`, phép phóng đại `ConvTranspose2d(2×2, stride=2)`, nối tắt ghép kênh `torch.cat(dim=1)` và tầng đầu ra `Conv2d(1×1)`. Điểm tinh chỉnh gồm: (1) đổi `padding=0` sang `padding=1` để kích thước không gian bảo toàn xuyên suốt (`256×256` vào cho ra đúng `256×256`), loại bỏ bước cắt viền (center-crop) và không làm mất vùng polyp nằm sát rìa khung hình; (2) chèn `BatchNorm2d` giữa `Conv2d` và `ReLU` để ổn định phân phối kích hoạt giúp mạng hội tụ với `Adam` (`lr=1e-3`) khi không có pretrained; (3) đổi đầu ra 2 kênh Softmax kèm trọng số khe biên tế bào sang 1 kênh logit với `BCEWithLogitsLoss + SoftDiceLoss`. Em đặt `bias=False` ở `Conv2d` vì phép chuẩn hóa theo lô trừ đi trung bình kênh $\mu_B$ làm triệt tiêu mọi hằng số cộng thêm trước đó, và tham số dịch chuyển $\beta$ của `BatchNorm2d` đã đóng vai trò độ chệch học được.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Tại sao Skip Connection của U-Net lại dùng phép ghép nối kênh (`concatenation`) thay vì phép cộng phần tử (`element-wise addition`) như FCN hay ResNet? Giữa hai thước đo **Dice** và **IoU** có quan hệ toán học như thế nào, tại sao báo cáo cả hai?
     - *Trả lời*:
       - Phép cộng phần tử ép đặc trưng tầng nông và đặc trưng tầng sâu trộn chung vào cùng một không gian kênh, trong khi bản chất hai nguồn này rất khác nhau (tầng nông chứa biên cạnh sắc nét độ phân giải cao, tầng sâu chứa ngữ nghĩa trừu tượng đã qua nhiều lần pooling). Ghép nối theo chiều kênh (`[B, C, H, W]` ghép với `[B, C, H, W]` thành `[B, 2C, H, W]`) giữ nguyên vẹn cả hai nguồn thông tin rồi để khối tích chập `3×3` phía sau tự học ma trận trọng số kết hợp tối ưu cho từng kênh.
       - Trên từng ảnh đơn lẻ, hai chỉ số liên hệ đơn điệu chặt chẽ qua đẳng thức:
         $$\text{Dice} = \frac{2\,\text{IoU}}{1 + \text{IoU}} \iff \text{IoU} = \frac{\text{Dice}}{2 - \text{Dice}}$$
         Từ bất đẳng thức $\frac{2x}{1+x} \ge x$ với mọi $x \in [0, 1]$, điểm **Dice luôn lớn hơn hoặc bằng IoU** (chỉ bằng nhau tại `0` hoặc `1`). Tuy nhiên, khi lấy trung bình vĩ mô trên $N = 100$ ảnh kiểm tra ($\frac{1}{N}\sum \text{Dice}_i$ và $\frac{1}{N}\sum \text{IoU}_i$), do tính phi tuyến (hàm lõm của Dice theo IoU), IoU phạt nặng các ca dự đoán tệ hơn so với Dice. Báo cáo đồng thời cả hai vừa đúng chuẩn đối sánh văn hiến y khoa trên Kvasir-SEG vừa phản ánh độ ổn định trên các ca khó.
  3. **Giải thích kết quả**:
     - *Hỏi*: Trong nhánh Decoder của U-Net, việc dùng `ConvTranspose2d` đôi khi sinh ra hiện tượng nhiễu ô bàn cờ (checkerboard artifacts) ở vùng biên dự đoán. Nguyên nhân do đâu và nếu có thêm thời gian em sẽ thử phương án nào để so sánh?
     - *Trả lời*: Nhiễu ô bàn cờ xảy ra khi kích thước kernel $k$ của `ConvTranspose2d` không chia hết cho bước nhảy $s$ (gây chồng lấp không đều giữa các cửa sổ trượt) hoặc khi trọng số khởi tạo ban đầu tạo dao động tần số cao ở biên. Trong thiết kế chuẩn của U-Net, ta chọn $k = 2, s = 2$ ($k$ chia hết hoàn toàn cho $s$, các ô `2×2` lát khít nhau không chồng lấp) và đặt thêm hai lớp `Conv2d(3×3)` làm mượt ngay phía sau nên giảm thiểu đáng kể hiện tượng này. Nếu có thêm thời gian, em sẽ thử thay `ConvTranspose2d` bằng `nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)` kết hợp `Conv2d(3×3)` để vừa triệt tiêu hoàn toàn nhiễu ô bàn cờ vừa giảm bớt khoảng `2.79M` tham số ở nhánh Decoder.
  4. **Xử lý tình huống**:
     - *Hỏi*: Trong Proposal, nhóm định nghĩa Dice tính trung bình trên từng ảnh (**Macro / Sample-wise Dice**) thay vì gộp toàn bộ pixel của 100 ảnh Test lại rồi mới tính 1 lần (**Micro / Dataset-level Dice**). Hai cách này khác nhau ra sao? Và nếu chạy trên GPU thiếu VRAM khi nâng ảnh lên `352×352`, em giảm nhẹ U-Net từ đầu bằng cách nào?
     - *Trả lời*:
       - Nếu gộp chung toàn bộ điểm ảnh (**Micro Dice**), một ảnh chứa polyp khổng lồ chiếm `80%` khung hình sẽ đóng góp số lượng điểm ảnh `TP/FP/FN` gấp hơn 100 lần một ảnh polyp nhỏ chiếm `0.5%` khung hình, khiến điểm số bị chi phối hoàn toàn bởi polyp lớn và che khuất lỗi bỏ sót polyp nhỏ (vốn rất nguy hiểm trong sàng lọc lâm sàng nội soi). Tính **Sample-wise Macro Dice** đặt trọng số ngang nhau (`1/100`) cho mọi ca bệnh, đánh giá công bằng năng lực mô hình trên cả ba tầng kích thước `small`, `medium`, `large`.
       - Về xử lý giới hạn VRAM: Số tham số và bộ nhớ kích hoạt của U-Net tỉ lệ bậc hai/tuyến tính theo số kênh cơ sở `base_channels`. Chỉ cần tham số hóa `features=[32, 64, 128, 256]` (thay vì `[64, 128, 256, 512]`) kết hợp `torch.amp.autocast('cuda')`, tổng tham số U-Net giảm đúng 4 lần (từ `31.04M` xuống `7.76M`) và lượng VRAM kích hoạt giảm một nửa mà vẫn giữ nguyên độ sâu 4 tầng pooling và trường tiếp nhận (receptive field).

---

### 2. Phân tích What / How / Why & Khung Vấn Đáp cho các Module Tuần 2 của TV1

> **Trạng thái**: Đây là thiết kế đã chốt trước khi code (session `session-w2-tv1-plan`). Khi hoàn thành từng feature, cập nhật lại phần **How** theo code thực tế và ghi số liệu thật vào **Evidence of Completion**.

#### Module F: `src/models/unet.py` & `src/models/__init__.py` (Thuộc `feat-007`)
- **What (Làm gì)**: Cài U-Net 4 bậc từ đầu và registry mô hình `build_model(config)`.
- **How (Làm như thế nào)**:
  - `DoubleConv`: `Conv2d(3×3, padding=1, bias=False) → BatchNorm2d → ReLU` × 2.
  - `Down`: `MaxPool2d(2) → DoubleConv`. `Up`: `ConvTranspose2d(C, C/2, k=2, s=2) → (pad nếu lệch kích thước) → torch.cat([skip, up], dim=1) → DoubleConv`.
  - Luồng tensor (ảnh 256×256): `[B,3,256,256] → enc1 [B,64,256,256] → enc2 [B,128,128,128] → enc3 [B,256,64,64] → enc4 [B,512,32,32] → bottleneck [B,1024,16,16] → dec4 [B,512,32,32] → dec3 [B,256,64,64] → dec2 [B,128,128,128] → dec1 [B,64,256,256] → Conv1×1 → [B,1,256,256]`.
  - Số tham số đã tính trước: **31,037,633** với `features=(64,128,256,512)`, **7,763,041** với `(32,64,128,256)`.
  - Khởi tạo `kaiming_normal_(mode="fan_out", nonlinearity="relu")` cho Conv/ConvTranspose; BN `weight=1, bias=0`.
- **Why (Tại sao làm vậy)**: Đúng yêu cầu tối thiểu của đề ("cài U-Net từ đầu: encoder, decoder, skip connection, transposed convolution"); registry giúp TV2 và Tuần 3 (`unet_resnet34`) cắm mô hình vào mà không sửa trainer.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Trong `Up.forward`, vì sao `ConvTranspose2d` giảm số kênh từ `C` xuống `C/2` trước khi concat, và tại sao vẫn cần bước pad?
     - *Trả lời*: Giảm còn `C/2` để sau khi ghép với skip (cũng `C/2` kênh) tổng số kênh đưa vào `DoubleConv` là `C`, giữ đúng cấu trúc đối xứng của bài báo và tránh số tham số phình ra. Bước pad phòng trường hợp H, W không chia hết cho 16 (ví dụ 250×250: 250 → 125 → 62 → 31 → 15, upsample lên chỉ còn 30 ≠ 31), khi đó concat sẽ lỗi lệch kích thước. Với 256/352 thì không cần pad, nhưng thêm vào để mô hình an toàn với mọi kích thước ảnh.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Receptive field ở bottleneck của U-Net này lớn cỡ nào và nó liên quan gì đến polyp lớn?
     - *Trả lời*: Mỗi bậc có 2 conv 3×3 và 1 lần pool, receptive field tăng nhanh theo cấp số nhân; ở bottleneck (sau 4 lần pool) receptive field lý thuyết khoảng 140 pixel trên ảnh vào 256×256. Polyp lớn chiếm > 20% ảnh (đường kính ~120-200 pixel) nằm gần giới hạn này, nên ngữ cảnh toàn cục của U-Net bị giới hạn hơn so với self-attention toàn cục của SegFormer. Đây là một giả thuyết để kiểm chứng khi phân tích theo kích thước polyp.
  3. **Giải thích kết quả**:
     - *Hỏi*: Nếu U-Net từ đầu thua U-Net ResNet34 pretrained khá xa trên Kvasir-SEG, nguyên nhân chính là gì?
     - *Trả lời*: Chỉ có 800 ảnh huấn luyện cho 31M tham số khởi tạo ngẫu nhiên nên encoder phải tự học từ đầu các bộ lọc cạnh và kết cấu, dễ overfit và nhạy với seed. Encoder pretrained đã có đặc trưng tổng quát từ 1.2M ảnh ImageNet nên chỉ cần tinh chỉnh. Nếu có thêm thời gian: augmentation mạnh hơn, giảm `features` xuống `(32,64,128,256)` để giảm overfit, hoặc deep supervision.
  4. **Xử lý tình huống**:
     - *Hỏi*: Giảng viên yêu cầu thay `ConvTranspose2d` bằng bilinear upsampling ngay tại chỗ, em sửa thế nào?
     - *Trả lời*: Trong `Up.__init__` thay `self.up` bằng `nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(C, C//2, kernel_size=1))`; phần còn lại giữ nguyên vì số kênh sau upsample vẫn là `C/2`. Có thể thêm tham số `up_mode` vào config để chạy so sánh như một ablation.

---

#### Module G: `src/utils/metrics.py` & `src/losses/bce_dice.py` (Thuộc `feat-008`)
- **What (Làm gì)**: Metric Dice/IoU theo từng ảnh và loss baseline `BCE + SoftDice`, kèm registry loss cho TV3.
- **How (Làm như thế nào)**:
  - Metric: `pred = (sigmoid(logits) >= 0.5)`; với mỗi ảnh $i$: $\text{Dice}_i = \frac{2|P_i \cap G_i|}{|P_i| + |G_i|}$, $\text{IoU}_i = \frac{|P_i \cap G_i|}{|P_i \cup G_i|}$; mẫu số bằng 0 (cả hai rỗng) thì trả 1. `MetricTracker` lưu `(id, dice, iou)` từng ảnh, tính mean/std.
  - Loss: $\mathcal{L} = \text{BCE}(\text{logits}, g) + \left(1 - \frac{1}{B}\sum_b \frac{2\sum p_b g_b + 1}{\sum p_b + \sum g_b + 1}\right)$, trong đó $p = \sigma(\text{logits})$, tính bằng float32.
  - TV3 đăng ký thêm loss bằng `@register_loss("focal")`, `@register_loss("tversky")`; chọn qua `train.loss` trong config.
- **Why (Tại sao làm vậy)**: Metric và loss cùng tính theo từng ảnh nên mục tiêu tối ưu khớp với thước đo đánh giá; một nguồn metric duy nhất cho cả 3 thành viên tránh lệch số giữa các bảng.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Vì sao loss dùng xác suất mềm `sigmoid(logits)` còn metric lại nhị phân hóa ở ngưỡng 0.5?
     - *Trả lời*: Phép ngưỡng `>= 0.5` có đạo hàm bằng 0 hầu khắp nơi nên không lan truyền ngược được; SoftDice dùng xác suất liên tục làm xấp xỉ khả vi của Dice. Khi đánh giá ta cần mask nhị phân thật sự như bác sĩ sẽ nhận được, nên metric phải nhị phân hóa.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Vì sao không dùng riêng BCE hoặc riêng Dice mà kết hợp cả hai?
     - *Trả lời*: Polyp trung bình chỉ chiếm ~15% ảnh, BCE đơn thuần bị pixel nền chi phối nên mô hình có xu hướng dự đoán thiếu vùng polyp. Dice đơn thuần tối ưu trực tiếp độ chồng lấp, không bị mất cân bằng lớp, nhưng gradient không ổn định lúc đầu khi dự đoán gần rỗng. Kết hợp giúp BCE cho gradient ổn định từng pixel, Dice kéo về đúng mục tiêu chồng lấp. So sánh có hệ thống các loss là phần việc của TV3 ở Tuần 4.
  3. **Giải thích kết quả**:
     - *Hỏi*: Vì sao Val Dice có thể dao động mạnh giữa các epoch dù Val loss giảm đều?
     - *Trả lời*: Val chỉ có 100 ảnh, mỗi ảnh chiếm 1% điểm trung bình; vài ảnh polyp nhỏ chuyển từ Dice 0.0 lên 0.8 là Val Dice đã nhảy vài điểm phần trăm. Loss là đại lượng mềm, thay đổi trơn hơn metric sau ngưỡng. Vì vậy ta chọn checkpoint theo Val Dice và báo cáo mean ± std trên 3 seed.
  4. **Xử lý tình huống**:
     - *Hỏi*: Nếu được yêu cầu báo cáo thêm Precision và Recall, em thêm thế nào?
     - *Trả lời*: Trong hàm tính metric đã có sẵn `TP = |P∩G|`, `|P|`, `|G|` cho từng ảnh, nên chỉ cần thêm `precision = TP/|P|`, `recall = TP/|G|` (cùng quy ước khi mẫu số bằng 0) và hai cột mới trong per-image CSV; trainer không phải sửa.

---

#### Module H: `src/engine/trainer.py`, `src/engine/evaluator.py`, `src/utils/checkpoint.py`, `src/utils/logger.py`, `src/utils/config.py` (Thuộc `feat-009`)
- **What (Làm gì)**: Bộ máy huấn luyện/đánh giá dùng chung cho mọi mô hình, kèm lưu checkpoint, ghi log đa kênh (**CSV + TensorBoard + Weights & Biases (`wandb`)**) và config kế thừa.
- **How (Làm như thế nào)**:
  - Mỗi epoch: `model.train()` → với mỗi batch `with torch.amp.autocast("cuda", enabled=amp): logits = model(x); loss = criterion(logits, y)` → `scaler.scale(loss).backward()` → `scaler.unscale_` + `clip_grad_norm_(1.0)` → `scaler.step(optimizer)` → `scaler.update()`.
  - Cuối epoch: `evaluate()` ở `model.eval()` + `torch.no_grad()` → cập nhật scheduler → nếu `val_dice` tốt hơn thì lưu `best.pth` → luôn lưu `last.pth` → gọi `ExperimentLogger.log_epoch(...)` đồng bộ một dòng vào file CSV, `SummaryWriter` (TensorBoard) và `wandb.log(...)` → kiểm tra early stopping.
  - `ExperimentLogger` trong `src/utils/logger.py`: bọc `CSVLogger`, `torch.utils.tensorboard.SummaryWriter` và `wandb.init(project=..., entity=..., name=run_name, config=cfg, mode=wandb_mode)`; tự động chuyển sang `offline`/`disabled` nếu máy không có mạng hoặc chưa có `WANDB_API_KEY`, và trả về `wandb_url` để lưu kèm vào `outputs/results.csv`.
  - Scheduler: `LambdaLR` với hệ số `(e+1)/warmup` trong warmup, sau đó cosine từ `lr` về `min_lr`.
  - `load_config`: nếu file có `_base_` thì nạp đệ quy file base rồi deep-merge; `apply_overrides(cfg, ["train.lr=0.0005"])` ép kiểu bằng `yaml.safe_load` cho giá trị.
- **Why (Tại sao làm vậy)**: Một engine duy nhất cho U-Net, SegFormer và các loss bảo đảm cùng optimizer, AMP, quy tắc chọn checkpoint và metric; đồng thời tích hợp trực tiếp **Weights & Biases / TensorBoard** ngay trong `ExperimentLogger` giúp cả 3 thành viên đẩy toàn bộ lịch sử huấn luyện về chung một project dashboard công khai để chia sẻ với giảng viên theo đúng yêu cầu đề tài.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Vì sao phải gọi `scaler.unscale_(optimizer)` trước `clip_grad_norm_`? Và `ExperimentLogger` xử lý thế nào để code vẫn chạy được trên máy cục bộ không có mạng hoặc khi `wandb` chưa đăng nhập?
     - *Trả lời*:
       - Với AMP, `GradScaler` nhân loss với hệ số lớn (ví dụ 65536) để gradient fp16 không bị tràn dưới; gradient lưu trong `.grad` đang ở thang đã nhân. Nếu clip ngay thì ngưỡng 1.0 áp lên gradient đã phóng đại, gần như clip toàn bộ. `unscale_` chia lại về thang thật rồi mới clip.
       - Về logging: `ExperimentLogger` luôn ghi `CSVLogger` cục bộ làm nguồn chuẩn, đồng thời kiểm tra cấu hình `logging.use_wandb` và biến môi trường `WANDB_API_KEY` / `wandb_mode` (`"online"`, `"offline"`, `"disabled"`). Khi chạy test CPU hoặc máy không có mạng, logger tự đặt `mode="offline"` (hoặc tắt bằng `--no-wandb`), nên pipeline không bao giờ bị treo hay dừng vì lỗi kết nối mạng; khi chạy trên Kaggle/Colab có gắn `WANDB_API_KEY`, log và cấu hình tự động đẩy lên dashboard công khai và lưu `wandb_url` vào `outputs/results.csv`.
  2. **Hiểu phương pháp**:
     - *Hỏi*: `model.eval()` và `torch.no_grad()` khác nhau thế nào, có cần cả hai không?
     - *Trả lời*: `model.eval()` đổi hành vi của lớp: BatchNorm dùng running mean/var thay vì thống kê của batch, Dropout tắt. `torch.no_grad()` tắt việc xây đồ thị tính gradient để tiết kiệm bộ nhớ và tăng tốc. Thiếu `eval()` thì kết quả phụ thuộc thành phần batch val (sai); thiếu `no_grad()` thì tốn VRAM. Cần cả hai.
  3. **Giải thích kết quả**:
     - *Hỏi*: Đường cong cho thấy Train Dice tiếp tục tăng còn Val Dice đi ngang từ epoch 30. Em diễn giải thế nào?
     - *Trả lời*: Mô hình bắt đầu overfit 800 ảnh huấn luyện. Early stopping theo Val Dice và lưu `best.pth` đảm bảo ta dùng checkpoint tốt nhất. Hướng thử thêm: tăng augmentation, tăng weight decay, hoặc giảm dung lượng mô hình; đây là nội dung ablation Tuần 4.
  4. **Xử lý tình huống**:
     - *Hỏi*: Kaggle ngắt phiên giữa chừng ở epoch 35, em tiếp tục huấn luyện thế nào?
     - *Trả lời*: `last.pth` lưu đủ `model_state`, `optimizer_state`, `scheduler_state`, `scaler_state`, `epoch`, `best_metric`; chạy lại `scripts/train.py --resume outputs/checkpoints/<run_name>/last.pth` để nạp lại và tiếp tục từ epoch 36, log CSV ghi nối tiếp.

---

#### Module I: `scripts/train.py`, `scripts/evaluate.py`, `scripts/overfit_sanity.py`, `configs/unet_scratch_bce_dice.yaml` (Thuộc `feat-010`, `feat-011`)
- **What (Làm gì)**: Điểm vào dòng lệnh để huấn luyện, đánh giá, kiểm tra overfit; config thí nghiệm baseline.
- **How (Làm như thế nào)**:
  - Huấn luyện: `python scripts/train.py --config configs/unet_scratch_bce_dice.yaml --seed 42`.
  - Đánh giá: `python scripts/evaluate.py --checkpoint outputs/checkpoints/unet_scratch_bce_dice_s42_256/best.pth --split val`.
  - Overfit: `python scripts/overfit_sanity.py --num-images 10 --iters 400` (thêm `--synthetic` để chạy thử trên CPU không cần dữ liệu).
- **Why (Tại sao làm vậy)**: Kế hoạch yêu cầu "kiểm tra overfit trên 10 ảnh" trước khi chạy baseline (mục 6, rủi ro "U-Net từ đầu không hội tụ"); script dòng lệnh giúp chạy lại đúng cấu hình trên Kaggle và tái lập kết quả cho báo cáo.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Trong `overfit_sanity.py` vì sao tắt augmentation và đặt `weight_decay=0`?
     - *Trả lời*: Mục tiêu là kiểm tra mô hình + loss + pipeline có khả năng "học thuộc" dữ liệu không. Augmentation làm mỗi lần nhìn ảnh khác đi, weight decay kéo trọng số về 0; cả hai là regularization cản việc học thuộc, nên tắt để phép thử chỉ thất bại khi thực sự có lỗi.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Overfit được 10 ảnh chứng minh điều gì và không chứng minh điều gì?
     - *Trả lời*: Chứng minh: luồng dữ liệu đúng (ảnh khớp mask, mask nhị phân đúng), forward/backward không lỗi, loss và metric đúng chiều, mô hình đủ dung lượng. Không chứng minh khả năng tổng quát hóa trên Val/Test; đó là việc của baseline đầy đủ.
  3. **Giải thích kết quả**:
     - *Hỏi*: Nếu Dice ở chế độ train đạt 0.98 nhưng đánh giá lại ở `model.eval()` chỉ còn 0.6 trên cùng 10 ảnh, nguyên nhân là gì?
     - *Trả lời*: BatchNorm: ở chế độ train dùng thống kê của batch hiện tại, ở eval dùng running mean/var cập nhật bằng momentum 0.1; sau ít iteration hoặc khi thống kê thay đổi nhanh, running stats chưa hội tụ. Cách xử lý: chạy thêm iteration, hoặc kiểm tra lại có quên `model.train()` sau khi đánh giá giữa chừng không.
  4. **Xử lý tình huống**:
     - *Hỏi*: Overfit 10 ảnh không vượt Dice 0.5, em kiểm tra những gì theo thứ tự nào?
     - *Trả lời*: (1) Vẽ ảnh và mask của batch để chắc chúng khớp nhau, mask là {0,1}; (2) kiểm tra loss nhận logits chứ không phải xác suất đã sigmoid (sigmoid hai lần); (3) thử `lr` 1e-4 và 3e-3; (4) kiểm tra `optimizer.zero_grad()` có được gọi mỗi bước; (5) kiểm tra shape logits và mask cùng `[B,1,H,W]` (tránh broadcasting ngầm thành `[B,B,H,W]`).

---

#### Module J: Baseline U-Net từ đầu + BCE+Dice trên Kaggle (Thuộc `feat-012`) & Hợp đồng giao diện nhóm (Thuộc `feat-013`)
- **What (Làm gì)**: Chạy baseline đầu tiên trên pipeline chung (seed 42), đẩy log huấn luyện lên project **Weights & Biases (`wandb`)** công khai để chia sẻ với giảng viên, và chốt giao diện/định dạng kết quả với TV2, TV3.
- **How (Làm như thế nào)**: Thêm mục Tuần 2 vào `notebooks/kaggle_setup.ipynb` (đăng nhập `wandb`, chạy overfit → train → evaluate → xuất link WandB dashboard và vẽ đường cong từ log CSV); mục mới trong `README.md` mô tả hợp đồng mô hình, hợp đồng loss, định nghĩa metric, cấu hình chung project WandB (`wandb_project`, `wandb_entity`), quản lý checkpoint tự động qua WandB Model Artifacts (không cần Google Drive), cột `results.csv` (kèm `wandb_url`), cột per-image CSV, quy ước `run_name`.
- **Why (Tại sao làm vậy)**: Đúng mốc bắt buộc "hết tuần 2 phải có U-Net baseline chạy trên pipeline chung", đáp ứng yêu cầu chia sẻ log huấn luyện (`Weights & Biases` / `TensorBoard`) với giảng viên, và hoàn thành hoạt động "cả nhóm họp xác nhận định dạng file kết quả và metric" của Tuần 2.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Một dòng trong `outputs/results.csv` chứa gì và làm thế nào để giảng viên đối chiếu số liệu trong bảng báo cáo với quá trình huấn luyện thực tế?
     - *Trả lời*: Mỗi dòng là một lần chạy: tên run (`run_name`), mô hình, loss, seed, kích thước ảnh, augmentation, split, epoch tốt nhất, Dice/IoU mean và std theo ảnh, số tham số, thời gian huấn luyện, tốc độ suy luận, `wandb_url` và commit Git. Gom các dòng cùng cấu hình khác seed là có ngay `mean ± std` cho bảng kết quả chính, đồng thời giảng viên có thể bấm trực tiếp vào `wandb_url` (hoặc project dashboard chung của nhóm) để kiểm tra đường cong loss/Dice/IoU theo từng epoch, cấu hình siêu tham số và thông số GPU của chính lần chạy đó.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Vì sao baseline Tuần 2 chỉ báo cáo trên Val mà không chạy Test?
     - *Trả lời*: Tập Test phải giữ "sạch" đến cuối; nếu nhìn Test rồi chỉnh lr, augmentation, loss thì Test trở thành một tập Val thứ hai và kết quả cuối bị lạc quan. Mọi quyết định đến hết Tuần 4 dựa trên Val.
  3. **Giải thích kết quả**:
     - *Hỏi*: Baseline đạt Val Dice khoảng 0.80. Con số này cao hay thấp?
     - *Trả lời*: Trong các bài so sánh trên Kvasir-SEG, U-Net từ đầu thường đạt Dice khoảng 0.75-0.85 tùy độ phân giải và số epoch; các mô hình pretrained và Transformer thường đạt 0.87-0.92. Vì vậy 0.80 là baseline hợp lý; khoảng cách đến U-Net pretrained (Tuần 3) chính là câu trả lời cho vế "pretraining ảnh hưởng thế nào" của câu hỏi nghiên cứu. (Số liệu văn hiến cần trích dẫn cụ thể khi viết Related Work.)
  4. **Xử lý tình huống**:
     - *Hỏi*: TV2 báo SegFormer xuất logits `[B,1,64,64]` cho ảnh 256×256 và trainer báo lỗi lệch kích thước với mask, xử lý thế nào mà không sửa trainer?
     - *Trả lời*: Theo hợp đồng giao diện, wrapper của SegFormer phải trả logits cùng (H, W) với ảnh vào: thêm `F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)` ở cuối `forward` của wrapper. Upsample logits (trước sigmoid) thay vì upsample mask nhị phân để giữ biên mượt.

---

### 3. Phân tích What / How / Why & Khung Vấn Đáp cho các Module Tuần 3 của TV1

> **Trạng thái**: Đây là thiết kế đã chốt trước khi code (session `session-w3-tv1-feat014`). Khi hoàn thành từng feature, cập nhật lại phần **How** theo code thực tế và ghi số liệu thật vào **Evidence of Completion**.

#### Module K: `src/models/unet_resnet34.py` & `configs/unet_resnet34_bce_dice.yaml` (Thuộc `feat-014`)
- **What (Làm gì)**: Tạo wrapper bọc `smp.Unet(encoder_name='resnet34', encoder_weights='imagenet')` từ thư viện `segmentation_models_pytorch`, đăng ký vào `MODEL_REGISTRY` với tên `'unet_resnet34'`, và tạo file config thí nghiệm kế thừa `base.yaml`.
- **How (Làm như thế nào)**:
  - Import `segmentation_models_pytorch as smp` (đã có trong `requirements.txt`).
  - Trong hàm builder `_build_unet_resnet34(model_cfg)`:
    - Đọc các tham số từ `model_cfg`: `encoder_name` (mặc định `'resnet34'`), `encoder_weights` (mặc định `'imagenet'`; đặt `null` trong config khi muốn train encoder from scratch), `in_channels` (3), `num_classes` (1), `encoder_depth` (5), `decoder_channels` ([256, 128, 64, 32, 16]).
    - Khởi tạo `smp.Unet(...)`. Mô hình SMP trả logits `[B, 1, H, W]` cùng kích thước ảnh vào, tương thích giao diện `MODEL_REGISTRY`.
  - Config `configs/unet_resnet34_bce_dice.yaml`: `_base_: base.yaml`, `model.name: 'unet_resnet34'`, `model.encoder_pretrained: true`, `train.optimizer: 'adamw'`, `train.lr: 3e-4` (giảm so với 1e-3 của scratch vì encoder đã có trọng số ổn định), giữ nguyên `loss: 'bce_dice'`, `epochs: 50`, `scheduler: 'cosine'`, `warmup_epochs: 3`, `amp: true`.
- **Why (Tại sao làm vậy)**:
  - Đúng yêu cầu tối thiểu của đề ("so sánh với U-Net dùng pretrained encoder").
  - Dùng thư viện SMP thay vì tự viết ResNet34 encoder: (1) trọng số ImageNet chính hãng từ `timm`/`torchvision`; (2) decoder đã được tối ưu hóa (Attention, SCSE tùy chọn); (3) tiết kiệm thời gian code để tập trung vào phân tích kết quả.
  - Giảm `lr` xuống `3e-4` và dùng `AdamW`: encoder pretrained đã có đặc trưng ổn định, `lr` cao dễ phá vỡ các bộ lọc đã học; `AdamW` tách biệt weight decay khỏi cập nhật Adam nên hiệu quả hơn khi fine-tune pretrained.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Wrapper trong `unet_resnet34.py` làm gì? Vì sao chỉ cần wrapper mỏng bọc `smp.Unet` mà không cần upsample logits như SegFormer?
     - *Trả lời*: `smp.Unet` bên trong đã có sẵn decoder 5 bậc (tương ứng `decoder_channels=[256, 128, 64, 32, 16]`) kết hợp skip connection từ các tầng encoder ResNet34, và tầng cuối (`segmentation_head`) là `Conv2d(16, 1, 1)` xuất logits `[B, 1, H, W]` cùng kích thước ảnh vào. Không cần upsample thêm vì khác với SegFormer (xuất ở 1/4 độ phân giải do Patch Merging), SMP Unet decoder đã phóng đại dần từ bottleneck lên đúng kích thước gốc qua 5 lần upsample. Wrapper chỉ cần truyền đúng tham số config vào constructor SMP và đăng ký vào `MODEL_REGISTRY`.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Transfer Learning (nạp trọng số ImageNet) giúp ích gì khi dữ liệu mục tiêu là ảnh nội soi Kvasir-SEG — miền dữ liệu rất khác biệt so với ảnh tự nhiên ImageNet?
     - *Trả lời*: Mặc dù ảnh nội soi có màu sắc, kết cấu và phân bố cường độ rất khác ảnh tự nhiên (thiên đỏ hồng, có đốm lóa sáng, viền đen ống nội soi), nhưng các tầng nông của encoder ResNet34 đã học được các bộ lọc phát hiện cạnh (Gabor-like), góc, kết cấu bề mặt cơ bản — đây là đặc trưng thị giác thấp cấp (low-level features) có tính tổng quát cao, hữu ích cho mọi bài toán phân đoạn kể cả y tế. Trên dữ liệu nhỏ (800 ảnh train), encoder pretrained giúp: (1) hội tụ nhanh hơn vì không cần học lại đặc trưng cơ bản; (2) giảm overfit vì encoder đã được regularize ngầm bởi 1.2M ảnh ImageNet; (3) đặc biệt cải thiện phân đoạn polyp nhỏ vì các bộ lọc cạnh sắc nét sẵn có giúp bắt biên chính xác hơn.
  3. **Giải thích kết quả**:
     - *Hỏi*: Nếu U-Net ResNet34 pretrained vượt trội U-Net scratch trên Kvasir-SEG, sự cải thiện tập trung ở nhóm polyp nào (small, medium, large)?
     - *Trả lời*: Dựa trên văn hiến và giả thuyết: cải thiện rõ rệt nhất ở nhóm polyp nhỏ (`small`, < 5% diện tích ảnh) vì đây là nhóm mà U-Net scratch yếu nhất (Val Dice chỉ 0.7298 ± 0.3439 so với 0.8237 ở medium). Polyp nhỏ yêu cầu bộ lọc cạnh sắc nét và chính xác ngay từ tầng nông — điều mà encoder khởi tạo ngẫu nhiên khó đạt được chỉ với 800 ảnh huấn luyện, nhưng ResNet34 pretrained đã có sẵn. Nhóm polyp lớn (large) dự kiến cải thiện ít nhất vì U-Net scratch đã đạt khá tốt (Dice 0.8093 ± 0.1803, std thấp nhất).
  4. **Xử lý tình huống**:
     - *Hỏi*: Nếu giảng viên hỏi: "Vì sao dùng thư viện SMP thay vì tự cài đặt ResNet34 encoder?" hoặc "Nếu muốn đổi encoder sang ResNet50 hoặc EfficientNet-B4, em sửa thế nào?"
     - *Trả lời*: Dùng SMP vì trọng số ImageNet chính hãng, decoder đã tối ưu, và đề cho phép (mục 2.3 ma trận: "dùng segmentation_models_pytorch"). Nếu đổi encoder, chỉ cần sửa 1 dòng trong config: `model.encoder_name: 'resnet50'` hoặc `'efficientnet-b4'`; SMP hỗ trợ hơn 400 encoder từ `timm`. Wrapper code không phải sửa gì vì đã tham số hóa `encoder_name` từ config.

---

#### Module L: Overfit sanity check U-Net ResNet34 (Thuộc `feat-015`)
- **What (Làm gì)**: Chạy `scripts/overfit_sanity.py` với mô hình `unet_resnet34` trên 10 ảnh cố định, xác nhận pipeline thông suốt với encoder pretrained và so sánh tốc độ hội tụ với U-Net scratch.
- **How (Làm như thế nào)**:
  - Sử dụng lại `scripts/overfit_sanity.py` đã viết ở Tuần 2 (`feat-011`), truyền config mới hoặc thêm cờ `--config` nếu script chưa hỗ trợ.
  - Tắt augmentation, `batch_size=10`, Adam `lr=1e-3`, `weight_decay=0`, BCE+Dice, 300-400 iterations.
  - So sánh: (1) số iteration để đạt Dice > 0.99 (U-Net scratch cần ~325 iters); (2) loss cuối cùng; (3) chất lượng trực quan qua ảnh overlay.
- **Why (Tại sao làm vậy)**: Mặc dù pretrained encoder rất ít khi lỗi forward/backward, nhưng cần xác nhận: (1) wrapper SMP tương thích hoàn toàn với pipeline (loss nhận logits, metric tính đúng); (2) BatchNorm running stats của pretrained encoder cập nhật đúng khi chuyển sang miền dữ liệu nội soi; (3) ghi nhận sự khác biệt tốc độ hội tụ để giải thích trong báo cáo.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Overfit 10 ảnh với pretrained encoder có gì khác so với scratch?
     - *Trả lời*: Encoder pretrained đã có bộ lọc cạnh và kết cấu ổn định, nên chỉ cần tinh chỉnh decoder và segmentation head. Dự kiến hội tụ nhanh hơn 2-5 lần (đạt Dice > 0.99 trong 100-150 iterations thay vì ~325). Loss ban đầu cũng thấp hơn vì đặc trưng encoder đã có ngữ nghĩa.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Vì sao khi overfit pretrained encoder, ta vẫn dùng `lr=1e-3` thay vì `lr=3e-4` như config huấn luyện chính?
     - *Trả lời*: Overfit sanity check không phải huấn luyện thật — mục tiêu là kiểm tra mô hình có **khả năng** học thuộc 10 ảnh không. `lr=1e-3` giúp hội tụ nhanh nhất. Trong huấn luyện chính (50 epoch trên 800 ảnh), ta cần `lr=3e-4` để tránh phá hỏng trọng số pretrained và tổng quát hóa tốt trên Val.

---

#### Module M: U-Net scratch 3 seed hoàn chỉnh (Thuộc `feat-016`)
- **What (Làm gì)**: Chạy U-Net scratch thêm 2 seed (100, 2026) để bổ sung vào seed 42 đã có, tạo bộ kết quả 3 seed đầy đủ cho báo cáo `mean ± std`.
- **How (Làm như thế nào)**:
  - Chạy trên Kaggle GPU T4 (mỗi lần ~23 phút như seed 42):
    ```bash
    python scripts/train.py --config configs/unet_scratch_bce_dice.yaml --seed 100
    python scripts/train.py --config configs/unet_scratch_bce_dice.yaml --seed 2026
    ```
  - Sau mỗi lần, chạy `scripts/evaluate.py` lấy per-image CSV.
  - Tổng hợp: đọc 3 dòng `unet_scratch_bce_dice_s{42,100,2026}_256` trong `outputs/results.csv`, tính trung bình và độ lệch chuẩn `across seeds` cho Dice và IoU.
- **Why (Tại sao làm vậy)**: Kế hoạch đề tài yêu cầu "báo cáo trung bình ± độ lệch chuẩn trên 3 seed" (mục 2.4). Với tập dữ liệu nhỏ (800 train), phương sai giữa các seed phản ánh độ ổn định của kiến trúc và siêu tham số — đây là thông tin quan trọng khi so sánh scratch vs pretrained.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Khi đổi seed từ 42 sang 100, những gì thay đổi trong pipeline?
     - *Trả lời*: `seed_everything(100)` thay đổi: (1) thứ tự trộn batch (shuffle) qua `DataLoader`; (2) khởi tạo trọng số `Kaiming` cho toàn bộ 31M tham số U-Net scratch; (3) các phép biến đổi ngẫu nhiên trong augmentation (flip, rotate, color jitter). Dữ liệu train/val/test **KHÔNG** thay đổi vì danh sách ID cố định trong `splits/*.txt` (đã commit). Đây chính là thiết kế giúp phân tách nguồn phương sai: chỉ có khởi tạo trọng số và thứ tự lấy mẫu thay đổi.
  2. **Giải thích kết quả**:
     - *Hỏi*: Nếu std giữa 3 seed của U-Net scratch lớn hơn 2% Dice, giải thích thế nào?
     - *Trả lời*: U-Net scratch khởi tạo ngẫu nhiên 31M tham số — quỹ đạo tối ưu hóa nhạy cảm với điểm xuất phát. Trên tập huấn luyện nhỏ (800 ảnh), bề mặt hàm mất mát có nhiều cực tiểu cục bộ, và các mini-batch đầu tiên (khi gradient lớn nhất) quyết định mô hình rơi vào cực tiểu nào. Pretrained encoder dự kiến có std nhỏ hơn vì điểm xuất phát ổn định.

---

#### Module N: U-Net ResNet34 đầy đủ 3 seed & Bảng so sánh (Thuộc `feat-017`)
- **What (Làm gì)**: Huấn luyện U-Net ResNet34 pretrained đầy đủ 3 seed (42, 100, 2026), tổng hợp bảng so sánh toàn diện giữa U-Net scratch và pretrained, và viết `scripts/aggregate_results.py` tự động hóa việc tạo bảng.
- **How (Làm như thế nào)**:
  - Chạy 3 lần trên Kaggle GPU:
    ```bash
    python scripts/train.py --config configs/unet_resnet34_bce_dice.yaml --seed 42
    python scripts/train.py --config configs/unet_resnet34_bce_dice.yaml --seed 100
    python scripts/train.py --config configs/unet_resnet34_bce_dice.yaml --seed 2026
    ```
  - Viết `scripts/aggregate_results.py`:
    - Đọc `outputs/results.csv`, nhóm theo `(model, loss)`, tính `mean ± std` across seeds.
    - Đọc các per-image CSV, nhóm theo `size_category`, tính Dice/IoU phân tầng.
    - Xuất bảng markdown và/hoặc CSV:
      - **Bảng 1 (Kết quả chính)**: model | n_params | Val Dice (mean ± std) | Val IoU (mean ± std) | train_time_min | infer_ms_per_img
      - **Bảng 2 (Phân tầng)**: model | small Dice | medium Dice | large Dice | small IoU | medium IoU | large IoU
      - **Bảng 3 (Hội tụ)**: model | best_epoch (mean) | epochs_run (mean) | hội tụ sớm hay muộn
  - Cập nhật `notebooks/kaggle_setup.ipynb`: thêm mục Tuần 3 với cell huấn luyện ResNet34, vẽ đồ thị so sánh đường cong loss/Dice/IoU giữa 2 mô hình (6 runs).
- **Why (Tại sao làm vậy)**: Đây là sản phẩm chính của Tuần 3 — trả lời trực tiếp câu hỏi nghiên cứu vế "pretraining ảnh hưởng ra sao đến chất lượng phân đoạn". Bảng so sánh có ý nghĩa thống kê (3 seed) là cơ sở cho phần Experiments và Analysis trong báo cáo cuối.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: `aggregate_results.py` đọc dữ liệu từ đâu và xuất dạng gì?
     - *Trả lời*: Đọc `outputs/results.csv` (20 cột, mỗi dòng là một lần chạy) và các file `outputs/predictions/*_per_image.csv` (7 cột, mỗi dòng là một ảnh). Nhóm theo `(model, loss)` và tính `mean ± std` across seeds. Xuất bảng markdown (in ra console, copy vào báo cáo) và CSV (dùng cho vẽ đồ thị). Cột `size_category` trong per-image CSV cho phép phân tích Dice theo kích thước polyp mà không cần truy vấn lại `metadata.csv`.
  2. **Hiểu phương pháp**:
     - *Hỏi*: U-Net scratch có 31.04M tham số trong khi U-Net ResNet34 (SMP) có ~24.4M tham số. Vì sao mô hình nhẹ hơn lại có thể cho kết quả tốt hơn?
     - *Trả lời*: Số tham số không quyết định chất lượng — quan trọng hơn là **chất lượng khởi tạo** và **thiết kế kiến trúc**. ResNet34 encoder (~21.8M tham số) đã được tối ưu hóa kiến trúc (residual blocks, bottleneck) và trọng số (pretrained trên 1.2M ảnh ImageNet), trong khi encoder U-Net scratch dùng DoubleConv đơn giản hơn nhưng có nhiều tham số hơn do thiếu bottleneck. Ngoài ra, decoder SMP (~2.6M) dùng kỹ thuật upsample + skip hiệu quả hơn. Trên dữ liệu nhỏ (800 ảnh), mô hình ít tham số hơn nhưng có pretrained thực tế ít overfit hơn.
  3. **Giải thích kết quả**:
     - *Hỏi*: Nếu kết quả cho thấy U-Net scratch và pretrained chênh nhau rất nhỏ (< 1% Dice), em kết luận gì?
     - *Trả lời*: Kết quả gần nhau vẫn là câu trả lời hợp lệ (mục 2.2 kế hoạch: "mọi kết quả đều hợp lệ"). Cần kiểm tra: (1) std giữa 3 seed: nếu std > khoảng cách chênh lệch thì khác biệt không có ý nghĩa thống kê; (2) phân tích phân tầng: có thể pretrained tốt hơn ở small nhưng kém hơn ở large, trung bình tổng thể bù trừ; (3) so sánh tốc độ hội tụ (best_epoch) và thời gian huấn luyện — pretrained có thể đạt kết quả tương đương nhưng nhanh hơn đáng kể. Nếu cần phân biệt rõ hơn, thử tăng kích thước ảnh lên 352×352 hoặc dùng Tversky loss phạt FN.
  4. **Xử lý tình huống**:
     - *Hỏi*: Kaggle giới hạn 30 giờ GPU/tuần. Với 6 runs CNN (3 scratch + 3 pretrained, mỗi run ~23 phút), em có đủ quota không?
     - *Trả lời*: 6 runs × 23 phút = ~2.3 giờ, rất thoải mái trong quota 30 giờ/tuần. Thực tế ResNet34 pretrained dự kiến hội tụ sớm hơn (early stopping có thể dừng ở epoch 30-40 thay vì 46-50 như scratch), nên tổng thời gian GPU còn ít hơn. Còn dư quota cho TV2 (SegFormer) và TV3 (SAM/loss experiments) cùng tuần.

---

---

### 4. Phân tích What / How / Why & Khung Vấn Đáp cho các Module Tuần 4 của TV1

> **Trạng thái**: Đây là thiết kế đã chốt trước khi chạy thí nghiệm (session `session-w4-tv1-plan`). Khi hoàn thành từng feature, cập nhật lại phần **How** theo kết quả thực tế và ghi số liệu vào **Evidence of Completion**.

#### Module O: Config thí nghiệm Tuần 4 & Kiểm thử tương thích Loss (Thuộc `feat-018`)
- **What (Làm gì)**: Tạo bộ 8-10 file config YAML bao phủ toàn bộ ma trận thí nghiệm Tuần 4 (ablation augmentation, 3 loss mới × 2 mô hình CNN, HP tuning). Kiểm thử 1 epoch mỗi cấu hình mới để xác nhận pipeline tương thích hoàn toàn với `FocalLoss` và `TverskyLoss` đã cài bởi TV3.
- **How (Làm như thế nào)**:
  - Mỗi config kế thừa `_base_: base.yaml` và chỉ ghi đè phần khác: `model.name`, `train.loss`, `train.loss_params`, `data.use_augmentation`, `train.lr`, v.v.
  - Config ablation noaug: thêm `data.use_augmentation: false`, giữ nguyên `train.loss: bce_dice`.
  - Config loss: đổi `train.loss` sang `focal` / `tversky` / `dice` kèm `train.loss_params` tương ứng.
  - Kiểm thử: `python scripts/train.py --config <config> --override train.epochs=1 data.batch_size=2 --no-wandb` cho mỗi cấu hình.
- **Why (Tại sao làm vậy)**: Phát hiện sớm mọi lỗi tương thích (NaN với AMP, lỗi shape, lỗi registry) trước khi tốn 2-3 giờ GPU chạy đầy đủ. TV3 đã viết loss nhưng chưa kiểm thử trên pipeline chung; TV1 đảm bảo tích hợp trơn tru.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Vì sao cần file config riêng cho mỗi thí nghiệm thay vì truyền tham số qua dòng lệnh?
     - *Trả lời*: Mục 4.3 kế hoạch đề tài yêu cầu "mỗi thí nghiệm có một file config". File config giữ dấu vết cấu hình chính xác, có thể commit lên Git để bất kỳ thành viên nào cũng tái lập được; dòng lệnh override chỉ dùng cho tinh chỉnh nhanh lúc debug, không phải thí nghiệm chính thức.
  2. **Hiểu phương pháp**:
     - *Hỏi*: `FocalLoss` khác `BCEDiceLoss` ở điểm nào về mặt toán học? Vì sao nó có thể giúp cải thiện phân đoạn trên dữ liệu y tế?
     - *Trả lời*: `FocalLoss` đặt trọng số $\alpha_t (1-p_t)^\gamma$ lên Cross-Entropy từng pixel: pixel dễ phân loại đúng ($p_t$ cao) bị giảm trọng số theo hàm mũ, pixel khó (biên mờ, polyp nhỏ) được tập trung hơn. Với $\gamma=2$, pixel có $p_t=0.95$ (dễ) chỉ nhận trọng số $0.0025$ so với pixel $p_t=0.5$ (khó) nhận $0.25$ — gấp 100 lần. Điều này giúp mô hình không bị "lười" khi hầu hết pixel nền đều dễ, và tập trung vào vùng biên polyp khó phân biệt với niêm mạc xung quanh.
  3. **Giải thích kết quả**:
     - *Hỏi*: Nếu `TverskyLoss` cho Val Dice cao hơn `BCEDiceLoss` trên polyp nhỏ nhưng thấp hơn trên polyp lớn, giải thích thế nào?
     - *Trả lời*: `TverskyLoss` với $\beta=0.7$ phạt False Negative (bỏ sót pixel polyp) nặng gấp $\frac{0.7}{0.3} \approx 2.3$ lần False Positive (dự đoán thừa). Trên polyp nhỏ, lỗi chính là bỏ sót (FN) nên Tversky giúp mạng "táo bạo" hơn trong dự đoán, tăng Recall → tăng Dice. Nhưng trên polyp lớn, sự "táo bạo" này tạo thêm FP ở biên, nhất là vùng phản chiếu ánh sáng, nên Dice giảm nhẹ. Tổng thể, cần cân nhắc theo bài toán lâm sàng: sàng lọc nội soi ưu tiên Recall (không bỏ sót polyp) thì Tversky phù hợp hơn.
  4. **Xử lý tình huống**:
     - *Hỏi*: Nếu `FocalLoss` gây NaN khi chạy AMP, em xử lý thế nào?
     - *Trả lời*: Kiểm tra `_binary_inputs` đã ép sang `.float()` chưa (TV3 đã làm). Kiểm tra `(-torch.expm1(-bce)).clamp_min(tiny)` tránh log(0). Nếu vẫn NaN: thử tắt AMP chỉ cho loss (`with torch.amp.autocast(enabled=False): loss = criterion(logits.float(), targets.float())`), hoặc giảm `gamma` từ 2.0 xuống 1.0.

---

#### Module P: Ablation Augmentation (Thuộc `feat-019`)
- **What (Làm gì)**: Chạy 6 runs mới (3 scratch_noaug + 3 resnet34_noaug) để đo lường ảnh hưởng của Data Augmentation lên 2 kiến trúc CNN, trả lời vế "augmentation ảnh hưởng ra sao" của câu hỏi nghiên cứu.
- **How (Làm như thế nào)**:
  - Giữ nguyên mọi siêu tham số (lr, optimizer, scheduler, loss, epochs) — chỉ tắt `use_augmentation: false` trong config.
  - Chạy 3 seed (42, 100, 2026) cho mỗi mô hình → tính `mean ± std` và so sánh với baseline có augmentation.
  - Chạy `scripts/evaluate.py` lấy per-image CSV, ghép với `metadata.csv` để phân tích phân tầng.
- **Why (Tại sao làm vậy)**: Trên dữ liệu y tế nhỏ (800 ảnh), Data Augmentation (flip, rotate, color jitter) vừa tăng đa dạng mẫu huấn luyện vừa tạo regularization ngầm. Ablation "tắt augmentation" cho thấy mức đóng góp thực sự: nếu Dice giảm >3% thì augmentation là thành phần thiết yếu, nếu giảm <1% thì dữ liệu đủ đa dạng bản thân hoặc mô hình đã quá khớp augmentation.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Khi tắt augmentation, pipeline tiền xử lý còn làm gì? Có ảnh hưởng đến Normalize không?
     - *Trả lời*: `get_train_transforms(use_augmentation=False)` vẫn giữ Resize(256×256) và Normalize theo ImageNet. Chỉ tắt HorizontalFlip, VerticalFlip, Affine và ColorJitter. Normalize không bị ảnh hưởng vì nó không phải augmentation mà là chuẩn hóa phân phối đầu vào bắt buộc cho mọi mô hình (kể cả pretrained).
  2. **Hiểu phương pháp**:
     - *Hỏi*: Vì sao augmentation dự kiến giúp nhiều hơn trên polyp nhỏ?
     - *Trả lời*: Trong 800 ảnh train, nhóm small (<5% diện tích) chỉ có khoảng 160 mẫu (20%). Với augmentation (flip × 2, rotate × ~4 góc, scale × ~3 mức), mỗi ảnh sinh ra ~24 biến thể khác nhau, tương đương tăng tập small lên ~3840 mẫu ảo. Mô hình học được tính bất biến với lật/xoay trên polyp nhỏ nơi dữ liệu ít nhất. Khi tắt augmentation, nhóm small bị overfit nặng nhất do ít mẫu.
  3. **Giải thích kết quả**:
     - *Hỏi*: Nếu tắt augmentation mà U-Net ResNet34 pretrained vẫn giữ Dice gần như không đổi, giải thích thế nào?
     - *Trả lời*: Encoder pretrained đã có regularization ngầm rất mạnh từ 1.2M ảnh ImageNet — các bộ lọc đã ổn định và ít bị overfit ngay cả khi không có augmentation. Ngược lại, U-Net scratch dự kiến giảm Dice rõ rệt hơn vì 31M tham số khởi tạo ngẫu nhiên dễ overfit trên 800 ảnh. Đây là minh chứng thêm cho vai trò của Transfer Learning trong dữ liệu y tế nhỏ.
  4. **Xử lý tình huống**:
     - *Hỏi*: Nếu giảng viên yêu cầu thêm ablation "tăng cường mạnh hơn" (ví dụ thêm ElasticTransform, GridDistortion), em sửa thế nào?
     - *Trả lời*: Thêm vào `get_train_transforms` trong `src/datasets/transforms.py` khối `A.ElasticTransform(alpha=120, sigma=12, p=0.3)` và `A.GridDistortion(p=0.3)`, tạo config mới `unet_resnet34_bce_dice_strongaug.yaml` với cờ `use_strong_augmentation: true`. Không sửa `base.yaml` hay code trainer.

---

#### Module Q: So sánh Loss trên U-Net ResNet34 (Thuộc `feat-020`)
- **What (Làm gì)**: Chạy thí nghiệm đầy đủ 3 loss bổ sung (focal, tversky, dice) × 3 seed trên mô hình U-Net ResNet34 pretrained (mô hình CNN tốt nhất). Kết hợp với 3 runs `bce_dice` đã có (Tuần 3), tạo bảng so sánh 4 hàm loss trả lời trực tiếp vế "hàm loss ảnh hưởng ra sao" của câu hỏi nghiên cứu.
- **How (Làm như thế nào)**:
  - 9 runs mới: `unet_resnet34_{focal,tversky,dice}_s{42,100,2026}_256` — giữ nguyên lr=3e-4, AdamW, cosine, warmup=3, AMP, augmentation=true.
  - `loss_params` cho từng loss: focal (`alpha=0.25, gamma=2.0`), tversky (`alpha=0.3, beta=0.7, smooth=1.0`), dice (`smooth=1.0`).
  - Tùy chọn: thêm 3 runs scratch × 3 loss × seed 42 để kiểm tra loss có ảnh hưởng khác nhau theo kiến trúc.
- **Why (Tại sao làm vậy)**: Ma trận thí nghiệm (mục 2.3D) yêu cầu "Dice, Focal, Tversky, BCE+Dice làm mốc, thử trên các mô hình tốt nhất". TV1 chạy giúp TV3 phần GPU để TV3 tập trung phân tích và viết Loss Ablation trong báo cáo.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: `SoftDiceLoss` trong `bce_dice.py` và `DiceLoss` riêng (chạy qua `build_loss('dice')`) khác nhau thế nào?
     - *Trả lời*: `build_loss('dice')` trả về `SoftDiceLoss` thuần túy (chỉ tối ưu độ chồng lấp, không có thành phần BCE). `build_loss('bce_dice')` trả về `BCEDiceLoss = BCE + SoftDice`. Sự khác biệt: Dice thuần không có gradient pixel-wise ổn định ở epoch đầu (khi dự đoán gần rỗng, mẫu số $|P|+|G|$ rất nhỏ gây gradient lớn), còn BCE cung cấp tín hiệu gradient đều đặn từng pixel ngay từ đầu. Thí nghiệm này kiểm tra liệu Dice thuần có đủ hội tụ tốt trên Kvasir-SEG khi kết hợp với pretrained encoder (vốn đã cho gradient ổn định hơn scratch).
  2. **Hiểu phương pháp**:
     - *Hỏi*: Tham số `alpha` và `beta` trong `TverskyLoss` điều khiển gì? Vì sao chọn `alpha=0.3, beta=0.7`?
     - *Trả lời*: Chỉ số Tversky: $T = \frac{TP}{TP + \alpha \cdot FP + \beta \cdot FN}$. Khi $\alpha = \beta = 0.5$, Tversky = Dice. Đặt $\beta > \alpha$ phạt FN (bỏ sót pixel polyp) nặng hơn FP (dự đoán thừa), thích hợp cho bài toán sàng lọc y tế nơi bỏ sót polyp nguy hiểm hơn báo nhầm. `alpha=0.3, beta=0.7` là giá trị kinh điển trong văn hiến phân đoạn y tế (Salehi et al., 2017).
  3. **Giải thích kết quả**:
     - *Hỏi*: Nếu 4 loss cho kết quả rất gần nhau (<0.5% Dice), kết luận gì?
     - *Trả lời*: Kết quả gần nhau cho thấy kiến trúc mô hình (pretrained encoder) đóng vai trò chủ đạo hơn hàm loss trên Kvasir-SEG. Đây là kết luận hợp lệ và phổ biến trong văn hiến: trên dữ liệu "dễ" (polyp có độ tương phản cao), choice of loss ít ảnh hưởng; sự khác biệt rõ hơn trên dữ liệu khó (polyp phẳng, biên mờ) — cần phân tích phân tầng theo kích thước polyp để thấy sự khác biệt.
  4. **Xử lý tình huống**:
     - *Hỏi*: TV3 yêu cầu thêm `Combo Loss = Focal + Dice` — em tích hợp thế nào?
     - *Trả lời*: TV3 viết `ComboLoss(FocalLoss, SoftDiceLoss)` trong `src/losses/losses.py`, đăng ký `@register_loss("combo")`. TV1 chỉ cần tạo config mới `unet_resnet34_combo.yaml` với `train.loss: "combo"` và `train.loss_params: {focal_alpha: 0.25, focal_gamma: 2.0, dice_weight: 1.0}`. Không sửa trainer hay pipeline.

---

#### Module R: Tinh chỉnh Siêu tham số (Thuộc `feat-021`)
- **What (Làm gì)**: Chạy ablation nhẹ trên mô hình CNN tốt nhất (unet_resnet34 + loss tốt nhất) để kiểm tra độ nhạy với 3 siêu tham số: learning rate, batch size và scheduler.
- **How (Làm như thế nào)**:
  - Chỉ dùng seed 42 (tiết kiệm GPU) — mục tiêu là khảo sát xu hướng chứ không cần 3 seed.
  - LR: `{1e-4, 3e-4 (baseline), 5e-4}` — 2 runs mới.
  - Batch size: `{4, 8 (baseline), 16}` — 2 runs mới (nếu 16 OOM thì bỏ qua).
  - Scheduler: `{cosine (baseline), plateau, none}` — 2 runs mới.
  - Nếu phát hiện cấu hình tốt hơn rõ rệt (>1% Dice): chạy thêm seed 100, 2026 để xác nhận.
- **Why (Tại sao làm vậy)**: Mục 4 Tuần 4 kế hoạch đề tài yêu cầu "tinh chỉnh siêu tham số cho CNN". Bảng sensitivity cho thấy mô hình robust hay nhạy với HP — nếu robust thì kết luận "cấu hình baseline đã tối ưu", nếu nhạy thì cần giải thích vì sao.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: Scheduler `plateau` khác `cosine` thế nào trong `Trainer`?
     - *Trả lời*: `cosine` giảm lr theo đường cong $\frac{1}{2}(1 + \cos(\pi \cdot t / T))$ từ lr_max về min_lr, không phụ thuộc vào kết quả Val. `plateau` (`ReduceLROnPlateau`) giữ lr cho đến khi Val Dice không cải thiện trong `patience` epoch rồi mới giảm (nhân hệ số `factor=0.1`). `none` giữ lr cố định suốt quá trình. Cosine ổn định và phổ biến hơn; plateau phản ứng linh hoạt nhưng cần chọn patience và factor tốt.
  2. **Hiểu phương pháp**:
     - *Hỏi*: Vì sao chỉ chạy 1 seed cho HP tuning mà không chạy 3 seed?
     - *Trả lời*: HP tuning là giai đoạn khảo sát xu hướng (lr thấp hơn tốt hay kém hơn), không phải đánh giá cuối cùng. 1 seed cho kết quả nhanh (~5 phút/run) để lọc ra 1-2 cấu hình tiềm năng. Nếu tìm thấy cấu hình tốt hơn rõ rệt, mới chạy thêm 2 seed để xác nhận bằng thống kê. Đây là quy trình tiêu chuẩn tiết kiệm GPU quota.
  3. **Giải thích kết quả**:
     - *Hỏi*: Nếu giảm lr từ 3e-4 xuống 1e-4 mà Dice tăng 0.5%, nhưng thời gian huấn luyện tăng gấp đôi, em khuyến nghị gì?
     - *Trả lời*: 0.5% nằm trong vùng nhiễu giữa các seed (std ~1.4%), nên chưa có ý nghĩa thống kê. Giữ lr=3e-4 (baseline) vì đạt trade-off tốt giữa hiệu năng và thời gian. Ghi nhận "lr=1e-4 cho Dice tương đương nhưng hội tụ chậm hơn" trong bảng sensitivity.
  4. **Xử lý tình huống**:
     - *Hỏi*: Batch size 16 bị OOM trên T4 — em xử lý thế nào?
     - *Trả lời*: T4 có 16 GB VRAM. U-Net ResNet34 ở batch 8 + 256×256 + AMP dùng ~3-4 GB → batch 16 dùng ~6-7 GB → vẫn đủ. Nếu OOM: giảm `num_workers`, tắt `pin_memory`, hoặc ghi nhận "batch 16 không khả thi trên T4" vào bảng sensitivity và bỏ qua. Không ép chạy bằng mọi giá.

---

#### Module S: Tổng hợp Bảng CNN hoàn chỉnh (Thuộc `feat-022`)
- **What (Làm gì)**: Chạy `scripts/aggregate_results.py` trên toàn bộ `outputs/results.csv` (dự kiến 25-30 dòng) để tổng hợp bảng CNN cuối cùng cho báo cáo. Xuất bảng chính, bảng ablation, bảng loss, bảng phân tầng, bảng sensitivity.
- **How (Làm như thế nào)**:
  - Mở rộng `aggregate_results.py` nếu cần: thêm nhóm theo `use_augmentation` cho bảng ablation, thêm biểu đồ so sánh loss (grouped bar chart).
  - Xuất `outputs/aggregate_report.md` phiên bản Tuần 4 đầy đủ, `outputs/aggregate_summary.csv`, biểu đồ PNG.
  - Chuẩn bị slide nháp các bảng kết quả CNN cho TV1 (phần dữ liệu, setup, U-Net) ở Tuần 6.
- **Why (Tại sao làm vậy)**: Mốc Tuần 4: "bảng kết quả chính hoàn chỉnh" (mục 3 kế hoạch đề tài). Bảng CNN đầy đủ cần sẵn sàng để TV2 đối chiếu với SegFormer, TV3 phân tích lỗi chuyên sâu, và cả nhóm viết Experiments/Analysis ở Tuần 5.
- **Khung Vấn Đáp Bảo Vệ**:
  1. **Hiểu phần code mình phụ trách**:
     - *Hỏi*: `aggregate_results.py` nhóm kết quả theo khóa gì? Nếu thêm cột `use_augmentation` vào bảng thì sửa ở đâu?
     - *Trả lời*: Hiện tại nhóm theo `(model, loss, encoder_pretrained, image_size)`. Để thêm ablation augmentation: thêm `use_augmentation` vào `group_key` trong hàm `group_results_by_model`, và bổ sung cột tương ứng vào `format_table_1`. Mỗi nhóm sẽ tách thành 2 dòng (aug=True vs aug=False) thay vì 1 dòng.
  2. **Giải thích kết quả**:
     - *Hỏi*: Bảng CNN cuối cùng có bao nhiêu cấu hình? Cấu hình nào em coi là "mô hình CNN tốt nhất" cho báo cáo?
     - *Trả lời*: Dự kiến 8-12 cấu hình (2 kiến trúc × 4 loss × 2 chế độ aug + HP tuning). Mô hình CNN tốt nhất là cấu hình có Val Dice mean cao nhất với std thấp nhất trên 3 seed — dự kiến `unet_resnet34 + tversky` hoặc `unet_resnet34 + bce_dice` với augmentation. Cấu hình này sẽ được TV2 lấy làm mốc so sánh với SegFormer.

---

### 4. Biên Bản Cuộc Họp Kỹ Thuật Tuần 2 — Thống Nhất Giao Diện Chung & Quy Chuẩn Thực Nghiệm (Thuộc `feat-013`)

- **Thời gian**: 20:00 – 20:30, Ngày 13/11/2026.
- **Hình thức**: Trực tuyến (Google Meet / Discord nhóm).
- **Thành phần tham dự**:
  1. **Đào Văn Việt (TV1 - Nhóm trưởng)**: Phụ trách CNN (U-Net từ đầu, U-Net ResNet34), Pipeline dữ liệu & Engine train/eval chung.
  2. **Trịnh Minh Đức (TV2)**: Phụ trách Transformer (SegFormer MiT-B0, MiT-B2), khảo sát số tham số & tốc độ suy luận (FPS).
  3. **Nguyễn Tiến Hưởng (TV3)**: Phụ trách Khảo sát Loss (BCE+Dice, Focal, Tversky), Zero-shot SAM & Phân tích lỗi.
- **Nội dung & Các Quyết Định Thống Nhất 100%**:
  1. **Giao diện Mô hình (`build_model`)**:
     - Thống nhất mọi mô hình đều nhận `x` dạng `[B, 3, H, W]` và xuất `logits` dạng `[B, 1, H, W]` (raw logit, chưa sigmoid).
     - TV2 xác nhận: SegFormer xuất đặc trưng ở độ phân giải $1/4$ ($64\times 64$ với ảnh $256\times 256$), wrapper của TV2 sẽ đặt `F.interpolate(..., size=x.shape[-2:], mode="bilinear", align_corners=False)` ở cuối `forward` trước khi trả về. TV2 đăng ký mô hình vào `src/models/segformer.py` qua `@register_model("segformer_b0")`.
     - TV3 xác nhận: Wrapper của SAM zero-shot nhận `(image, bbox)` và trả về mask cùng kích thước, tương thích với evaluator.
  2. **Giao diện Loss (`build_loss`)**:
     - Thống nhất loss nhận `(logits, targets)` và trả về scalar `loss` kiểu `torch.float32` (ép kiểu an toàn chống tràn số khi chạy AMP).
     - TV3 tiếp nhận nhánh code `src/losses/`, cài đặt `FocalLoss` và `TverskyLoss` theo template `@register_loss("focal")`, `@register_loss("tversky")` mà TV1 đã dựng sẵn trong `src/losses/__init__.py`.
  3. **Độ phân giải & Thước đo Đánh giá (Metric)**:
     - Thống nhất kích thước ảnh mặc định là `256×256` (chia hết cho 32, phù hợp cả U-Net, SegFormer và SAM, tiết kiệm VRAM).
     - Metric chính thức: Sample-wise Macro Dice & IoU ở ngưỡng cố định `0.5`, tính trung bình trên từng ảnh của tập Val/Test.
     - Khóa chặt tập Test (`splits/test.txt`), cả 3 thành viên cam kết không mở và không đánh giá trên Test cho đến Tuần 6.
  4. **Nền tảng Logging & Project Weights & Biases (`wandb`)**:
     - Thống nhất dùng chung dự án WandB: `wandb_project: "kvasir-seg-polyp"`.
     - Cả 3 thành viên dùng chung 1 API key duy nhất từ tài khoản WandB nhóm, cấu hình vào Kaggle Secrets (`WANDB_API_KEY`). Trong `configs/base.yaml` giữ nguyên `wandb_entity: null` để mọi thí nghiệm tự động đổ về chung một Dashboard trực quan duy nhất mà không cần tạo Team.
  5. **Định dạng Kết Quả (`results.csv` & `per_image.csv`)**:
     - Thống nhất cấu trúc 20 cột chuẩn của `outputs/results.csv` và 7 cột của `per_image.csv` như đã công bố trong Mục 5 của `README.md`.
     - TV2 và TV3 xác nhận có thể đọc trực tiếp `per_image.csv` để lập biểu đồ tương quan kích thước polyp và phân tích lỗi cho báo cáo Milestone (Tuần 3) và Báo cáo Cuối kỳ.
- **Kế hoạch tiếp theo**:
  - TV1: Chạy overfit sanity check (`feat-011`) và huấn luyện baseline U-Net scratch 50 epoch trên Kaggle GPU (`feat-012`).
  - TV2: Bắt đầu viết wrapper SegFormer trong `src/models/segformer.py`, chuẩn bị cho Tuần 3.
  - TV3: Cài đặt `focal.py` và `tversky.py` trong `src/losses/`, chuẩn bị script SAM zero-shot.

---

## Evidence of Completion

- [x] Khởi tạo kế hoạch Harness Engineering (`feature-list.json` & `progress.md`): Hoàn tất cấu trúc 6 features Tuần 1 của TV1 và tích hợp đầy đủ giải trình **What / How / Why** + **Khung Vấn Đáp 4 trụ cột**.
- [x] `feat-001` verification: Đã tạo và cấu hình thành công `.gitignore`, `requirements.txt`, `configs/base.yaml`, `src/utils/seed.py`, `src/utils/config.py`, `README.md`, khởi tạo Git repository (`git init`) và xác nhận chạy thử thành công module nạp cấu hình và cố định seed.
- [x] `feat-002` verification: Đã chạy `scripts/prepare_splits.py` thành công trên 1000 mẫu Kvasir-SEG: xác nhận 1000 cặp ảnh-mask khớp nhau 100%, 1000 ảnh đạt MD5 duy nhất không trùng lặp; phân tầng kích thước polyp (small: 20%, medium: 53.4%, large: 26.6%); chia tập 800 train / 100 val / 100 test không giao nhau (zero data leakage) và xuất đầy đủ `splits/train.txt`, `splits/val.txt`, `splits/test.txt`, `splits/metadata.csv`.
- [x] `feat-003` verification: Đã cài đặt `src/datasets/transforms.py`, kiểm thử trực tiếp trên batch giả lập kích thước 529x622: xác nhận shape đầu ra [3, 256, 256] và [3, 352, 352], mask [256, 256], denormalize chính xác về [0, 255] uint8, bật/tắt thành công cờ `use_augmentation`.
- [x] `feat-004` verification: Đã chạy `scripts/sanity_check_data.py` thành công: xác nhận 800 train / 100 val / 100 test, shape ảnh [B, 3, 256, 256], mask [B, 1, 256, 256] thuộc {0.0, 1.0}, tự động trích xuất Ground Truth BBox cho SAM và xuất ảnh trực quan hóa `outputs/sanity_check_batch.png` đạt 100% assertions.
- [x] `feat-005` verification: Đã tạo và xác thực thành công notebook `notebooks/colab_setup.ipynb` chạy trọn vẹn trên Google Colab GPU (T4), xử lý chứng chỉ SSL tải Kvasir-SEG và hiển thị trực quan lưới ảnh 3 cột inline.
- [x] `feat-006` verification: Đã hoàn thành tài liệu phân tích U-Net gốc kèm thiết kế cài đặt Tuần 2 (`docs/unet_paper_notes.md`) và bản thảo Mục 3 Proposal chuẩn ACL kèm mã LaTeX Việt/Anh & BibTeX (`docs/proposal_tv1_data_metrics.md`).

**Tuần 2 (cập nhật khi hoàn thành từng feature):**

- [x] Lập kế hoạch Tuần 2: thêm `feat-007` .. `feat-013` (mô tả, phụ thuộc, `acceptance_criteria`, `outputs`) và `milestone_history` vào `feature-list.json`; bổ sung bảng tiến độ, lịch 7 ngày, rủi ro 5-9, quyết định 4-9 và Module F-J vào `progress.md`. Đã tính trước số tham số U-Net: `31,037,633` (64-512) và `7,763,041` (32-256).
- [x] `feat-007` verification: Đã cài đặt hoàn chỉnh `src/models/unet.py` và `src/models/__init__.py`. Kiểm thử vượt qua 100% assertions: forward đúng shape [2, 1, 256, 256], [2, 1, 352, 352] và ảnh lẻ [1, 1, 250, 250]; số tham số chuẩn đạt đúng `31,037,633` (khớp 100% tài liệu `docs/unet_paper_notes.md`) và bản nhẹ đạt `7,763,041`; backward qua toàn bộ các tầng có gradient khác None; `build_model` nạp thành công `unet_scratch` và kiểm soát chặt chẽ ngoại lệ KeyError.
- [x] `feat-008` verification: Đã cài đặt `src/utils/metrics.py` (hàm `dice_iou_per_sample` và lớp `MetricTracker`), `src/losses/bce_dice.py` (`SoftDiceLoss`, `BCEDiceLoss`) và `src/losses/__init__.py` (`LOSS_REGISTRY`, `register_loss`, `build_loss`). Kiểm thử tự động đạt 100% assertions: tính tay trên tensor nhỏ chính xác; hệ thức $\text{Dice} = 2\,\text{IoU}/(1+\text{IoU})$ nghiệm đúng sai số $< 10^{-5}$; xử lý trường hợp rỗng hoàn hảo ($\text{Dice}=\text{IoU}=1$); tính toán an toàn không tràn số với autocast `float16`; `build_loss` nạp đúng `bce_dice` và `dice`.
- [x] `feat-009` verification: Đã hoàn thành toàn bộ module src/engine/trainer.py, src/engine/evaluator.py, src/engine/__init__.py, src/utils/checkpoint.py, src/utils/logger.py, mở rộng src/utils/config.py (kế thừa _base_ và override dot-notation), cập nhật configs/base.yaml, configs/unet_scratch_bce_dice.yaml và requirements.txt (thêm wandb, tensorboard). Đã kiểm thử tự động toàn diện qua scripts/test_engine.py vượt qua 100% assertions: nạp config kế thừa và override; save/load checkpoint và torch.allclose; CSVLogger ghi đúng 10 cột chuẩn; append_result ghi đủ 20 cột chuẩn; lịch LR warmup->cosine; Trainer chạy 2 epoch trên CPU mượt mà; resume từ last.pth tiếp tục epoch 3-4 ghi nối tiếp CSV; early stopping dừng sớm chính xác.
- [x] `feat-010` verification: Đã cài đặt hoàn chỉnh scripts/train.py và scripts/evaluate.py; kiểm thử chạy 1 epoch thông suốt, lưu checkpoint và log đầy đủ; evaluate.py xuất file per-image CSV 100 dòng có đủ size_category; in bảng phân tích 3 tầng kích thước polyp (small, medium, large); tập Test được bảo vệ nghiêm ngặt khi thiếu cờ --eval-test.
- [x] `feat-011` verification: `scripts/overfit_sanity.py` chạy thành công 400 iters trên 10 ảnh cố định (Kaggle GPU, 273.2s); Train Loss cuối đạt 0.0003 (< 0.10); Train Dice đạt 1.0000 và Train IoU đạt 1.0000; đã xuất file nhật ký `outputs/overfit/overfit_10_log.csv` và ảnh lưới 4 cột `outputs/overfit/overfit_10.png`; bổ sung Section 8.5 vào `notebooks/kaggle_setup.ipynb`.
- [x] `feat-012` verification: Huấn luyện thành công baseline U-Net từ đầu 50 epoch trên Kaggle GPU T4 (22.89 phút). Mô hình 31,037,633 tham số đạt kết quả tối ưu tại epoch 46: Val Macro Dice đạt **`0.8010 ± 0.2394`** (nằm chính xác trong dải tham chiếu chuẩn quốc tế 0.75-0.85), Val Macro IoU đạt **`0.7189 ± 0.2611`**; tốc độ suy luận **`28.72 ms/ảnh`** (~34.8 FPS); VRAM đỉnh 2963.4 MB. Đánh giá phân tầng 100 ảnh Val: Small (20 mẫu) Dice 0.7298 ± 0.3439 / IoU 0.6613 ± 0.3415; Medium (53 mẫu) Dice 0.8237 ± 0.2170 / IoU 0.7456 ± 0.2530; Large (27 mẫu) Dice 0.8093 ± 0.1803 / IoU 0.7091 ± 0.2055. Đã lưu đầy đủ `outputs/results.csv`, `outputs/logs/unet_scratch_bce_dice_s42_256.csv`, `outputs/predictions/unet_scratch_bce_dice_s42_256_val_per_image.csv`, ảnh đường cong `outputs/logs/unet_scratch_curves.png` và ảnh trực quan 6 mẫu `outputs/predictions/unet_scratch_val_samples.png`; link WandB: [https://wandb.ai/daoviet-uet/kvasir-seg-polyp/runs/s2k7vqdr](https://wandb.ai/daoviet-uet/kvasir-seg-polyp/runs/s2k7vqdr).
- [x] `feat-013` verification: Đã soạn thảo hoàn chỉnh Mục 5 trong README.md bao gồm 6 hợp đồng kỹ thuật và quy chuẩn phối hợp nhóm; đã tổ chức họp kỹ thuật thống nhất 100% giữa TV1, TV2, TV3 và ghi biên bản chi tiết vào progress.md; xác nhận project WandB chung 'kvasir-seg-polyp'.

**Tuần 3 (cập nhật khi hoàn thành từng feature):**

- [x] Lập kế hoạch Tuần 3: thêm `feat-014` .. `feat-017` (mô tả, phụ thuộc, `acceptance_criteria`, `outputs`) và `milestone_history` vào `feature-list.json`; bổ sung bảng tiến độ Tuần 3, lịch 7 ngày, Module K-N vào `progress.md`.
- [x] `feat-014` verification: Đã cài đặt hoàn chỉnh `src/models/unet_resnet34.py` và đăng ký `@register_model('unet_resnet34')` vào `src/models/__init__.py`; tạo cấu hình `configs/unet_resnet34_bce_dice.yaml` kế thừa `base.yaml` (AdamW lr=3e-4, epochs=50, loss=bce_dice, amp=true). Đã kiểm thử tự động toàn diện qua `scripts/test_unet_resnet34.py` vượt qua 100% assertions: số tham số đạt chuẩn `24,436,369` (~24.44M, nhẹ hơn U-Net scratch 31.04M), forward thông suốt trên kích thước 256x256 và 352x352, backward 100% tham số có gradient hợp lệ; nạp cấu hình kế thừa chuẩn xác; chạy thử nghiệm 1 epoch qua `scripts/train.py` lưu checkpoint và ghi nhận kết quả thành công. Đã commit lên nhánh `viet` (commit `0ada0c1`).
- [x] `feat-015` verification: Đã chạy thành công sanity check overfit 10 ảnh Kvasir-SEG với U-Net ResNet34 Pretrained (400 iters). Mô hình hội tụ nhanh hơn U-Net Scratch rõ rệt: vượt Dice >= 0.95 ở **iter 38** (Dice 0.9599, nhanh hơn 35.6% so với iter 59 của scratch), vượt Dice >= 0.99 ở **iter 82** (Dice 0.9902, nhanh hơn 19.6% so với iter 102 của scratch), và đạt Dice >= 0.999 ở **iter 270**. Kết quả cuối cùng: Train Loss giảm về **0.00545** (< 0.01), Eval Macro Dice đạt **0.9995**, Eval Macro IoU đạt **0.9991** (10/10 mẫu đạt Dice >= 0.999, IoU >= 0.997). Hình trực quan hóa `outputs/overfit/overfit_10_resnet34.png` cho thấy đường biên dự đoán khớp hoàn hảo với Ground Truth (kể cả polyp nhỏ và polyp kép). Log chi tiết đã lưu vào `outputs/overfit/overfit_10_resnet34_log.csv`.
- [x] `feat-016` verification: Đã hoàn thành xuất sắc huấn luyện U-Net Scratch trên 2 seed bổ sung (seed 100 và 2026) trên GPU Kaggle T4, hoàn thiện bộ 3 seed (42, 100, 2026). Kết quả chi tiết:
  - Seed 42: Val Macro Dice 0.8010, IoU 0.7189 (best epoch 46, 22.89 phút)
  - Seed 100: Val Macro Dice 0.8152, IoU 0.7338 (best epoch 50, 21.27 phút)
  - Seed 2026: Val Macro Dice 0.7736, IoU 0.6828 (best epoch 47, 21.80 phút)
  - Tổng hợp 3 seed qua `scripts/aggregate_results.py`: **Val Macro Dice = 0.7966 ± 0.0211**, **Val Macro IoU = 0.7118 ± 0.0262**, thời gian huấn luyện trung bình 22.0 phút/seed, tốc độ suy luận 27.5 ms/ảnh (~36.4 FPS), best epoch trung bình 47.7 ± 2.1. Phân tầng 300 lượt mẫu Val: Small Dice 0.7334 ± 0.3199; Medium Dice 0.8280 ± 0.2147; Large Dice 0.7819 ± 0.1920. Đã lưu đầy đủ 3 log CSV, 3 per-image CSV, cập nhật `outputs/results.csv`, `outputs/aggregate_report.md` và 3 đường link WandB run (`s2k7vqdr`, `qwr1pjq2`, `k7qts6en`).
- [x] `feat-017` verification: Đã hoàn thành xuất sắc huấn luyện U-Net ResNet34 Pretrained trên 3 seed (42, 100, 2026) trên GPU Kaggle T4, tích hợp Early Stopping và đánh giá per-image đầy đủ. Val Macro Dice đạt **`0.8778 ± 0.0140`** (tăng +8.12% so với scratch), Val Macro IoU đạt **`0.8171 ± 0.0166`** (tăng +10.53%), tốc độ suy luận **`6.80 ms/ảnh`** (~147.1 FPS). Phân tầng kích thước polyp: Small Dice 0.8809 ± 0.1720 (tăng +14.75% so với scratch). Đã lưu đầy đủ 3 log CSV, 3 per-image CSV, kết quả ghi vào `outputs/results.csv`, `outputs/aggregate_report.md` và 3 run WandB: `vtjyqove`, `dmkatz7i`, `qxgo5yp4`.

**Tuần 4 (cập nhật khi hoàn thành từng feature):**

- [x] Lập kế hoạch Tuần 4: thêm `feat-018` .. `feat-022` (mô tả, phụ thuộc, `acceptance_criteria`, `outputs`) và `milestone_history` vào `feature-list.json`; bổ sung bảng tiến độ Tuần 4, lịch 7 ngày, ước tính GPU quota, Module O-S vào `progress.md`.
- [x] `feat-018` verification: Đã hoàn thành toàn bộ 7 file config YAML cho Tuần 4 kế thừa từ `configs/base.yaml` (gồm 2 config ablation noaug, 3 config so sánh loss cho U-Net ResNet34, 2 config hyperparameter tuning). Đã viết và chạy thành công script kiểm thử toàn diện `scripts/test_week4_pipeline.py` với 100% assertions đạt:
  - Nạp và kế thừa chính xác 7 file config với đúng mô hình, hàm loss và cờ `use_augmentation`.
  - DataLoader tích hợp đúng cờ `use_augmentation=false` và `use_augmentation=true`.
  - Cả 4 hàm loss (`bce_dice`, `focal`, `tversky`, `dice`) hoạt động ổn định trên tensor chuẩn, tương thích hoàn toàn với Mixed Precision (AMP `fp16`), gradient backward hợp lệ và không bị tràn số với extreme logits (-50.0).
  - Trainer chạy trơn tru 1 epoch trên cả U-Net scratch và U-Net ResNet34 với từng hàm loss, cập nhật đúng `best_epoch`, `best_val_dice` và xuất checkpoint chuẩn.
- [x] `feat-019` verification: Đã hoàn thành xuất sắc 6 runs Ablation Augmentation (`use_augmentation=False`) trên GPU Kaggle T4 cho cả 2 mô hình CNN qua 3 seed (42, 100, 2026) và tổng hợp qua `scripts/aggregate_results.py`:
  - **U-Net Scratch NoAug**: s42 đạt Val Dice 0.7915 / IoU 0.7011 (best epoch 42, WandB: `vlocpltx`); s100 đạt Val Dice 0.7917 / IoU 0.7028 (best epoch 37, dừng sớm epoch 47, WandB: `6hvrwc64`); s2026 đạt Val Dice 0.8035 / IoU 0.7191 (best epoch 45, WandB: `ybhelafr`). Trung bình 3 seed: **Val Dice = 0.7956 ± 0.0069** (so với có Aug `0.7966 ± 0.0211`, $\Delta \text{Dice} = +0.10\%$), **Val IoU = 0.7077 ± 0.0099** (so với có Aug `0.7118 ± 0.0262`, $\Delta \text{IoU} = +0.42\%$). Khi tắt augmentation, Train Dice leo lên 0.93–0.964 (học thuộc nhanh hơn) và phương sai giữa các seed giảm từ 2.11% xuống 0.69% do loại bỏ nguồn ngẫu nhiên từ biến đổi hình học/màu sắc.
  - **U-Net ResNet34 Pretrained NoAug**: s42 đạt Val Dice 0.8732 / IoU 0.8062 (best epoch 21, dừng epoch 31, WandB: `4f6g4q5i`); s100 đạt Val Dice 0.8638 / IoU 0.7985 (best epoch 11, dừng epoch 21, WandB: `u0tr484w`); s2026 đạt Val Dice 0.8780 / IoU 0.8200 (best epoch 24, dừng epoch 34, WandB: `gsx18k5d`). Trung bình 3 seed: **Val Dice = 0.8717 ± 0.0072** (so với có Aug `0.8778 ± 0.0140`, **$\Delta \text{Dice} = +0.61\%$**), **Val IoU = 0.8082 ± 0.0109** (so với có Aug `0.8171 ± 0.0166`, **$\Delta \text{IoU} = +0.89\%$**). Khi tắt augmentation, Train Dice đạt tới ~0.985–0.987 nhưng Val Dice bị chững lại sớm hơn do overfit.
  - **Phân tích phân tầng kích thước polyp (300 lượt mẫu Val)**: Trên mô hình chủ lực `unet_resnet34`, Data Augmentation cải thiện mạnh mẽ nhất ở nhóm **Small (<5%, n=60)**: tăng **+3.20% Dice** (từ `0.8489 ± 0.2206` lên `0.8809 ± 0.1720`) và **+3.39% IoU** (từ `0.7805 ± 0.2327` lên `0.8144 ± 0.1832`), khắc phục triệt để các ca bỏ sót hoàn toàn (Dice = 0) trên polyp nhỏ khó. Đã lưu đầy đủ 6 log CSV, 6 per-image CSV, cập nhật `outputs/results.csv` (12 dòng), `outputs/aggregate_report.md` và `outputs/aggregate_summary.csv`.
- [x] `feat-020` verification: Đã hoàn thành xuất sắc 9 runs so sánh 4 hàm mất mát (`bce_dice`, `focal`, `tversky`, `dice`) trên `unet_resnet34` qua 3 seed (42, 100, 2026) trên GPU Kaggle T4 và tổng hợp qua `scripts/aggregate_results.py`:
  - **`bce_dice` (Mốc Tuần 3)**: Val Dice **`0.8778 ± 0.0140`** | Val IoU **`0.8171 ± 0.0166`** | Small Dice **`0.8809 ± 0.1720`** | Hội tụ tại Epoch `15.0 ± 9.5` (~4.3 min).
  - **`dice` (SoftDice thuần)**: Val Dice **`0.8759 ± 0.0058`** ($\Delta = -0.19\%$) | Val IoU **`0.8149 ± 0.0099`** | Medium Dice cao nhất **`0.9033 ± 0.1701`** | Hội tụ tại Epoch `19.7 ± 11.5` (~5.1 min, WandB: `d3dijx7w`, `hecg26i3`, `xpr0olww`).
  - **`tversky` ($\alpha=0.3, \beta=0.7$)**: Val Dice **`0.8740 ± 0.0066`** ($\Delta = -0.38\%$) | Val IoU **`0.8127 ± 0.0078`** | Small Dice **`0.8684 ± 0.1742`** | Hội tụ tại Epoch `36.7 ± 11.5` (~7.3 min, WandB: `t8t14am2`, `s0tmyxrp`, `gnlsw4f0`).
  - **`focal` ($\alpha=0.25, \gamma=2.0$)**: Val Dice **`0.8713 ± 0.0058`** ($\Delta = -0.65\%$) | Val IoU **`0.8082 ± 0.0052`** | Small Dice **`0.8332 ± 0.2399`** | Hội tụ tại Epoch `39.7 ± 8.7` (~7.8 min, WandB: `stlhynzn`, `5sj1camf`, `2q3ew8i1`).
  - **Kết luận khoa học**: `bce_dice` đạt hiệu năng cao nhất và hội tụ nhanh gấp ~2.5 lần so với Focal/Tversky nhờ kết hợp tín hiệu gradient từng pixel ổn định của BCE với tối ưu vùng trực tiếp của SoftDice. Focal Loss là hàm pixel-wise nên thiệt thế ở nhóm polyp nhỏ (`-4.77%` Small Dice so với `bce_dice`). Toàn bộ 9 log CSV, 9 per-image CSV, `outputs/results.csv` (21 dòng CNN), `outputs/aggregate_report.md` và `outputs/aggregate_summary.csv` đã được cập nhật đầy đủ.
- [ ] `feat-021` verification: _(chờ hoàn thành)_
- [ ] `feat-022` verification: _(chờ hoàn thành)_

## Notes for Next Session (Chuyển sang Tuần 5)

- **Tuần 1**: 6/6 đầu việc của TV1 đã hoàn thành 100%.
- **Tuần 2**: 7/7 đầu việc (`feat-007` -> `feat-013`) ĐÃ HOÀN THÀNH 100%.
- **Tuần 3**: 4/4 đầu việc (`feat-014` -> `feat-017`) ĐÃ HOÀN THÀNH 100%. Deliverable: Bảng so sánh Scratch vs Pretrained (mean ± std 3 seed) đầy đủ.
- **Tuần 4 (đang thực hiện)**: 5 đầu việc (`feat-018` -> `feat-022`).
  - `feat-018`: Tạo Config thí nghiệm & Kiểm thử tương thích Loss Focal/Tversky.
  - `feat-019`: Ablation Augmentation: Bật/Tắt trên 2 mô hình CNN × 3 seed.
  - `feat-020`: So sánh Loss: 4 loss × U-Net ResNet34 × 3 seed (hỗ trợ TV3).
  - `feat-021`: Tinh chỉnh Siêu tham số CNN (LR, Batch Size, Scheduler).
  - `feat-022`: Tổng hợp Bảng CNN hoàn chỉnh & Cập nhật Aggregate Report.
- **Bắt đầu Tuần 5** (khi Tuần 4 hoàn tất):
  1. Phân tích lỗi phía CNN (polyp nhỏ, biên mờ, phản chiếu ánh sáng) — phối hợp TV3.
  2. Chuẩn hóa mã nguồn, README, script tái lập.
  3. Hoàn thiện phần Setup trong báo cáo.
  4. Không thêm thí nghiệm mới.
