"""Script chuẩn bị file đánh giá Test Set (per-image CSV) và metadata W&B KHÔNG cần train lại.

Chức năng:
1. Kiểm tra đủ 9 run chính trên tập Test (hoặc Val):
   - unet_scratch_bce_dice_s{42,100,2026}_256
   - unet_resnet34_bce_dice_s{42,100,2026}_256_lr1e4 (bản chốt đã tune của TV1 - Việt)
   - segformer_b2_bce_dice_s{42,100,2026}_256 (hoặc hậu tố tùy chỉnh qua --model-variants)
2. Với mỗi run:
   - Nếu `outputs/predictions/<run_name>_<split>_per_image.csv` đã tồn tại -> Bỏ qua (trừ khi truyền --force-eval).
   - Nếu chưa có CSV: kiểm tra `outputs/checkpoints/<run_name>/best.pth`.
   - Nếu chưa có checkpoint cục bộ: tự động tải từ Weights & Biases Artifacts (`<entity>/<project>/<run_name>_model:best` hoặc `:latest`).
   - Gọi `scripts/evaluate.py --checkpoint ... --split <split>` để xuất `<run_name>_<split>_per_image.csv`.
3. Truy xuất metadata các lần chạy (train_time_min, epochs_run, best_epoch, n_params, wandb_url, ...) từ W&B API
   và lưu ra `outputs/report_tv2/wandb_runs_summary.csv` theo đúng chuẩn 20 cột của dự án.
"""

import argparse
import csv
import importlib.util
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT_DIR)

try:
    from src.utils.logger import RESULT_COLUMNS
except ModuleNotFoundError:
    # Tránh lỗi thiếu cv2 từ src/utils/__init__.py khi chạy --dry-run trên máy chưa cài đủ dependencies
    _logger_spec = importlib.util.spec_from_file_location(
        "_standalone_logger", os.path.join(_ROOT_DIR, "src", "utils", "logger.py")
    )
    _logger_mod = importlib.util.module_from_spec(_logger_spec)
    assert _logger_spec and _logger_spec.loader
    _logger_spec.loader.exec_module(_logger_mod)
    RESULT_COLUMNS = _logger_mod.RESULT_COLUMNS

DEFAULT_MODEL_VARIANTS: Dict[str, str] = {
    "unet_scratch": "",
    "unet_resnet34": "lr1e4",
    "segformer_b2": "",
}


def parse_model_variants(raw_items: Optional[List[str]]) -> Dict[str, str]:
    """Phân tích các cặp model=variant (ghi đè lên DEFAULT_MODEL_VARIANTS)."""
    variants = dict(DEFAULT_MODEL_VARIANTS)
    if not raw_items:
        return variants
    for item in raw_items:
        if "=" not in item:
            raise ValueError(
                f"Định dạng --model-variants không hợp lệ: '{item}'. Cần dạng 'model=variant' (ví dụ: segformer_b2=lr1e4)."
            )
        model_key, suffix = item.split("=", 1)
        variants[model_key.strip()] = suffix.strip().lstrip("_")
    return variants


def canonical_run_name(model_name: str, seed: int, variants: Dict[str, str]) -> str:
    """Tạo run_name chuẩn có gắn hậu tố variant nếu được cấu hình."""
    base = f"{model_name}_bce_dice_s{seed}_256"
    suffix = variants.get(model_name, "").strip().lstrip("_")
    return f"{base}_{suffix}" if suffix else base


def _find_pth_in_dir(directory: str) -> Optional[str]:
    for root, _, files in os.walk(directory):
        for fname in files:
            if fname.endswith(".pth") or fname.endswith(".pt"):
                return os.path.join(root, fname)
    return None


def _download_artifact_checkpoint(
    api: Any,
    entity: str,
    project: str,
    run_name: str,
    dest_ckpt: str,
) -> bool:
    """Tải best.pth từ W&B Artifacts về dest_ckpt."""
    candidates = [
        f"{entity}/{project}/{run_name}_model:best",
        f"{entity}/{project}/{run_name}_model:latest",
        f"{entity}/{project}/{run_name}:best",
        f"{entity}/{project}/{run_name}:latest",
    ]

    for ref in candidates:
        try:
            artifact = api.artifact(ref, type="model")
            tmp_dir = os.path.join(os.path.dirname(dest_ckpt), "_wandb_tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            dl_dir = artifact.download(root=tmp_dir)
            found_pth = _find_pth_in_dir(dl_dir)
            if found_pth:
                os.makedirs(os.path.dirname(dest_ckpt), exist_ok=True)
                shutil.copy2(found_pth, dest_ckpt)
                shutil.rmtree(tmp_dir, ignore_errors=True)
                print(f"  [W&B] Đã tải checkpoint '{ref}' -> {dest_ckpt}")
                return True
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            continue

    # Fallback: tìm trong lịch sử runs trên W&B nếu tên artifact hơi khác
    try:
        runs = api.runs(f"{entity}/{project}", filters={"display_name": run_name})
        for run in runs:
            for art in run.logged_artifacts():
                if art.type == "model":
                    tmp_dir = os.path.join(os.path.dirname(dest_ckpt), "_wandb_tmp")
                    os.makedirs(tmp_dir, exist_ok=True)
                    dl_dir = art.download(root=tmp_dir)
                    found_pth = _find_pth_in_dir(dl_dir)
                    if found_pth:
                        os.makedirs(os.path.dirname(dest_ckpt), exist_ok=True)
                        shutil.copy2(found_pth, dest_ckpt)
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                        print(f"  [W&B] Đã tải checkpoint từ run '{run.name}' -> {dest_ckpt}")
                        return True
                    shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        pass

    return False


def _pick_best_wandb_run(runs: List[Any]) -> Optional[Any]:
    """Chọn run tốt nhất nếu cùng run_name bị log lặp trên W&B (ưu tiên finished và nhiều epoch nhất)."""
    if not runs:
        return None

    def _score(r: Any):
        state_ok = 1 if getattr(r, "state", "") == "finished" else 0
        summary = getattr(r, "summary", {}) or {}
        epoch_val = int(summary.get("epoch", 0) or 0)
        created = str(getattr(r, "created_at", "") or "")
        return (state_ok, epoch_val, created)

    return max(runs, key=_score)


def export_wandb_metadata(
    api: Any,
    entity: str,
    project: str,
    target_run_names: List[str],
    out_csv: str,
) -> None:
    """Trích xuất metadata huấn luyện từ W&B runs ra file CSV chuẩn 20 cột."""
    print(f"\nĐang truy vấn metadata W&B từ {entity}/{project}...")
    all_runs = list(api.runs(f"{entity}/{project}"))
    runs_by_name: Dict[str, List[Any]] = {}
    for run in all_runs:
        r_name = getattr(run, "name", "") or ""
        if r_name in target_run_names:
            runs_by_name.setdefault(r_name, []).append(run)

    rows = []
    for run_name in target_run_names:
        best_run = _pick_best_wandb_run(runs_by_name.get(run_name, []))
        if best_run is None:
            print(f"  [Cảnh báo W&B] Không tìm thấy run '{run_name}' trên {entity}/{project}.")
            continue

        cfg = getattr(best_run, "config", {}) or {}
        summary = getattr(best_run, "summary", {}) or {}

        model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
        train_cfg = cfg.get("train", {}) if isinstance(cfg.get("train"), dict) else {}
        data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data"), dict) else {}

        runtime_sec = summary.get("_runtime")
        train_time_min = round(float(runtime_sec) / 60.0, 2) if runtime_sec is not None else ""

        epochs_run = summary.get("epoch", "")
        best_epoch = summary.get("best_epoch", "")
        if best_epoch == "" and hasattr(best_run, "history"):
            try:
                hist = best_run.history(keys=["epoch", "val_dice", "is_best"])
                if not hist.empty and "val_dice" in hist.columns:
                    idx_best = hist["val_dice"].idxmax()
                    best_epoch = int(hist.loc[idx_best, "epoch"])
            except Exception:
                pass

        val_dice = summary.get("val_dice", "")
        val_iou = summary.get("val_iou", "")
        if val_dice != "":
            val_dice = round(float(val_dice), 4)
        if val_iou != "":
            val_iou = round(float(val_iou), 4)

        rows.append(
            {
                "run_name": run_name,
                "model": model_cfg.get("name", run_name.split("_bce_dice")[0]),
                "encoder_pretrained": model_cfg.get("encoder_pretrained", True),
                "loss": train_cfg.get("loss", "bce_dice"),
                "seed": cfg.get("seed", ""),
                "image_size": data_cfg.get("image_size", 256),
                "use_augmentation": data_cfg.get("use_augmentation", True),
                "split": "val",
                "epochs_run": epochs_run,
                "best_epoch": best_epoch,
                "dice_mean": val_dice,
                "dice_std": "",
                "iou_mean": val_iou,
                "iou_std": "",
                "n_params": summary.get("n_params", ""),
                "train_time_min": train_time_min,
                "infer_ms_per_img": "",
                "wandb_url": getattr(best_run, "url", "") or "",
                "timestamp": str(getattr(best_run, "created_at", "") or ""),
                "git_commit": "",
            }
        )
        print(
            f"  [W&B] {run_name}: epochs={epochs_run}, best_ep={best_epoch}, "
            f"time={train_time_min} min | {getattr(best_run, 'url', '')}"
        )

    out_abs = os.path.abspath(out_csv)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    with open(out_abs, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in RESULT_COLUMNS})
    print(f"[OK] Đã xuất metadata W&B ({len(rows)}/{len(target_run_names)} runs) vào: {out_abs}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chuẩn bị per-image CSV trên Test/Val (tải checkpoint từ W&B nếu thiếu) không cần train lại."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["segformer_b2", "unet_scratch", "unet_resnet34"],
        help="Danh sách mô hình cần chuẩn bị",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 100, 2026],
        help="Danh sách seed (mặc định: 42 100 2026)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val"],
        help="Tập dữ liệu cần đánh giá (mặc định: test)",
    )
    parser.add_argument("--entity", type=str, default="daoviet-uet", help="W&B entity/team")
    parser.add_argument("--project", type=str, default="kvasir-seg-polyp", help="W&B project")
    parser.add_argument("--ckpt-dir", type=str, default="outputs/checkpoints", help="Thư mục checkpoint cục bộ")
    parser.add_argument("--pred-dir", type=str, default="outputs/predictions", help="Thư mục lưu per-image CSV")
    parser.add_argument(
        "--wandb-summary-csv",
        type=str,
        default="outputs/report_tv2/wandb_runs_summary.csv",
        help="File CSV lưu metadata W&B runs",
    )
    parser.add_argument(
        "--force-eval",
        action="store_true",
        help="Chạy lại evaluate.py ngay cả khi file per-image CSV đã tồn tại",
    )
    parser.add_argument(
        "--skip-wandb-metadata",
        action="store_true",
        help="Bỏ qua bước tải metadata từ W&B API",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ kiểm tra trạng thái file hiện có, không tải hay chạy evaluate.py",
    )
    parser.add_argument(
        "--model-variants",
        nargs="*",
        default=None,
        help=(
            "Hậu tố biến thể cho từng model dạng model=variant "
            "(mặc định: unet_resnet34=lr1e4; truyền ví dụ segformer_b2=lr1e4 nếu đã chạy đủ 3 seed, "
            "hoặc unet_resnet34= để quay về baseline)."
        ),
    )
    args = parser.parse_args()
    variants = parse_model_variants(args.model_variants)

    api = None
    if not args.dry_run:
        try:
            import wandb

            api = wandb.Api()
        except Exception as e:
            print(f"[Cảnh báo] Không khởi tạo được W&B API ({e}). Chỉ dùng checkpoint/CSV cục bộ.")

    target_run_names: List[str] = []
    ready_csvs: List[str] = []
    missing_runs: List[str] = []

    print("=" * 80)
    print(f"CHUẨN BỊ DỮ LIỆU ĐÁNH GIÁ SPLIT='{args.split.upper()}' (KHÔNG TRAIN LẠI)")
    print(f"Variants đang dùng: {variants}")
    print("=" * 80)

    for model_name in args.models:
        for seed in args.seeds:
            run_name = canonical_run_name(model_name, seed, variants)
            target_run_names.append(run_name)
            pred_csv = os.path.join(args.pred_dir, f"{run_name}_{args.split}_per_image.csv")
            best_ckpt = os.path.join(args.ckpt_dir, run_name, "best.pth")

            if os.path.exists(pred_csv) and not args.force_eval:
                print(f"[SKIP] Đã có sẵn {pred_csv}")
                ready_csvs.append(pred_csv)
                continue

            if args.dry_run:
                ckpt_status = "CO_CKPT" if os.path.exists(best_ckpt) else "THIEU_CKPT"
                print(f"[DRY-RUN] {run_name}: chưa có {pred_csv} ({ckpt_status})")
                missing_runs.append(run_name)
                continue

            if not os.path.exists(best_ckpt):
                if api is not None:
                    print(f"[FETCH] Chưa có {best_ckpt}, đang thử tải từ W&B Artifacts...")
                    _download_artifact_checkpoint(api, args.entity, args.project, run_name, best_ckpt)
                else:
                    print(f"[MISSING] Thiếu {best_ckpt} và không có W&B API.")

            if not os.path.exists(best_ckpt):
                print(
                    f"[MISSING] Không tìm thấy checkpoint cho '{run_name}'. "
                    f"Hãy xin file '{os.path.basename(pred_csv)}' hoặc 'best.pth' từ thành viên phụ trách."
                )
                missing_runs.append(run_name)
                continue

            cmd = [
                sys.executable,
                "scripts/evaluate.py",
                "--checkpoint",
                best_ckpt,
                "--split",
                args.split,
                "--output-csv",
                pred_csv,
            ]
            print(f"[EVAL] Đang chạy: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
            ready_csvs.append(pred_csv)

    if not args.dry_run and not args.skip_wandb_metadata and api is not None:
        export_wandb_metadata(
            api=api,
            entity=args.entity,
            project=args.project,
            target_run_names=target_run_names,
            out_csv=args.wandb_summary_csv,
        )

    print("\n" + "=" * 80)
    print(f"TỔNG KẾT CHUẨN BỊ ({args.split.upper()}): {len(ready_csvs)}/{len(target_run_names)} runs sẵn sàng.")
    if missing_runs:
        print("CÁC RUN CÒN THIẾU:")
        for rn in missing_runs:
            print(f"  - {rn} (cần {rn}_{args.split}_per_image.csv hoặc checkpoints/{rn}/best.pth)")
        sys.exit(2)
    else:
        print("[OK] Tất cả các run yêu cầu đã sẵn sàng để chạy compare_cnn_vs_transformer.py!")


if __name__ == "__main__":
    main()
