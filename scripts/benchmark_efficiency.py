import argparse
import datetime
import json
import math
import os
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import torch
import torch.nn as nn

from src.models import build_model, count_parameters
from src.utils.seed import seed_everything

def _sample_std(values: List[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean_v = sum(values) / n
    var = sum((x - mean_v) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)

def benchmark_model(
    model: nn.Module,
    device: torch.device,
    image_size: int = 256,
    batch_size: int = 1,
    precision: str = "fp32",
    warmup_runs: int = 10,
    test_runs: int = 50,
) -> Dict[str, float]:
    """Đo độ trễ suy luận, FPS và VRAM đỉnh cho một mô hình với batch size & precision cụ thể."""
    model.eval()
    precision = precision.lower().strip()
    use_amp_fp16 = (precision == "fp16") and (device.type == "cuda")

    dummy_input = torch.randn(batch_size, 3, image_size, image_size, device=device)

    n_params = count_parameters(model)
    n_params_m = round(n_params / 1e6, 2)

    with torch.no_grad():
        for _ in range(warmup_runs):
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp_fp16):
                _ = model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

    per_img_latencies: List[float] = []
    with torch.no_grad():
        for _ in range(test_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp_fp16):
                _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            per_img_latencies.append(((t1 - t0) * 1000.0) / batch_size)

    latency_ms = sum(per_img_latencies) / len(per_img_latencies)
    latency_std_ms = _sample_std(per_img_latencies)
    fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0

    peak_mem_mb = 0.0
    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    return {
        "n_params": int(n_params),
        "params_m": n_params_m,
        "latency_ms": round(latency_ms, 2),
        "latency_std_ms": round(latency_std_ms, 2),
        "fps": round(fps, 1),
        "peak_mem_mb": round(peak_mem_mb, 1),
    }

def _parse_int_list(raw: str) -> List[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def _parse_str_list(raw: str) -> List[str]:
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description="Benchmark hiệu năng tính toán CNN vs Transformer.")
    parser.add_argument("--device", type=str, default=None, help="'cuda' hoặc 'cpu'")
    parser.add_argument("--image_size", type=int, default=256, help="Kích thước ảnh vuông (mặc định: 256)")
    parser.add_argument(
        "--batch_sizes",
        type=str,
        default="1",
        help="Danh sách batch size phân tách bằng dấu phẩy (ví dụ '1,8')",
    )
    parser.add_argument(
        "--precisions",
        type=str,
        default=None,
        help="Danh sách precision phân tách bằng dấu phẩy ('fp32,fp16' trên CUDA, 'fp32' trên CPU)",
    )
    parser.add_argument("--warmup", type=int, default=10, help="Số lần chạy làm nóng GPU/CPU")
    parser.add_argument("--runs", type=int, default=50, help="Số lần chạy đo lặp")
    parser.add_argument(
        "--output_csv",
        type=str,
        default="outputs/report_tv2/efficiency_benchmark.csv",
        help="Đường dẫn file CSV kết quả",
    )
    parser.add_argument(
        "--include-b0",
        action="store_true",
        help="Bao gồm thêm SegFormer-B0 ngoài 3 mô hình chính",
    )
    parser.add_argument(
        "--include-refined",
        action="store_true",
        help="Bao gồm thêm biến thể SegFormer-B2-HR-Edge",
    )
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_sizes = _parse_int_list(args.batch_sizes)
    if args.precisions:
        precisions = _parse_str_list(args.precisions)
    else:
        precisions = ["fp32", "fp16"] if device.type == "cuda" else ["fp32"]

    if device.type != "cuda":
        precisions = [p for p in precisions if p == "fp32"] or ["fp32"]

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    cuda_version = torch.version.cuda if device.type == "cuda" else "N/A"

    print("=" * 80)
    print(f"BENCHMARK CHI PHÍ TÍNH TOÁN | Thiết bị: {gpu_name} ({device})")
    print(
        f"Ảnh: {args.image_size}x{args.image_size} | Batch sizes: {batch_sizes} | "
        f"Precisions: {precisions} | Warmup/Runs: {args.warmup}/{args.runs}"
    )
    print("=" * 80)

    models_to_test = [
        {
            "name": "unet_scratch",
            "display_name": "U-Net Scratch",
            "architecture": "CNN (Scratch)",
            "cfg": {"model": {"name": "unet_scratch"}},
        },
        {
            "name": "unet_resnet34",
            "display_name": "U-Net ResNet34",
            "architecture": "CNN (Pretrained)",
            "cfg": {"model": {"name": "unet_resnet34", "encoder_pretrained": False}},
        },
        {
            "name": "segformer_b2",
            "display_name": "SegFormer-B2",
            "architecture": "Transformer (Pretrained)",
            "cfg": {"model": {"name": "segformer_b2", "encoder_pretrained": False, "pretrained_name": "nvidia/mit-b2"}},
        },
    ]

    if args.include_b0:
        models_to_test.insert(
            2,
            {
                "name": "segformer_b0",
                "display_name": "SegFormer-B0",
                "architecture": "Transformer (Pretrained)",
                "cfg": {"model": {"name": "segformer_b0", "encoder_pretrained": False, "pretrained_name": "nvidia/mit-b0"}},
            },
        )

    if args.include_refined:
        models_to_test.append(
            {
                "name": "segformer_b2_hr_edge",
                "display_name": "SegFormer-B2-HR-Edge",
                "architecture": "Transformer + HR-Edge (Pretrained)",
                "cfg": {
                    "model": {
                        "name": "segformer_b2_hr_edge",
                        "encoder_pretrained": False,
                        "pretrained_name": "nvidia/mit-b2",
                    }
                },
            }
        )

    results = []
    for item in models_to_test:
        model_name = item["name"]
        print(f"\nĐang khởi tạo mô hình: {item['display_name']} ({model_name}) ...")
        model = build_model(item["cfg"]).to(device)
        n_params = count_parameters(model)

        if model_name == "segformer_b2" and n_params <= 20_000_000:
            raise RuntimeError(
                f"SegFormer-B2 có số tham số bất thường ({n_params:,} <= 20M). "
                "Kiểm tra lại SegformerConfig để tránh fallback nhầm sang MiT-B0!"
            )

        for bs in batch_sizes:
            for prec in precisions:
                res = benchmark_model(
                    model=model,
                    device=device,
                    image_size=args.image_size,
                    batch_size=bs,
                    precision=prec,
                    warmup_runs=args.warmup,
                    test_runs=args.runs,
                )
                row = {
                    "model": model_name,
                    "display_name": item["display_name"],
                    "architecture": item["architecture"],
                    "batch_size": bs,
                    "precision": prec,
                    "image_size": args.image_size,
                    "n_params": res["n_params"],
                    "params_m": res["params_m"],
                    "latency_ms": res["latency_ms"],
                    "latency_std_ms": res["latency_std_ms"],
                    "fps": res["fps"],
                    "peak_mem_mb": res["peak_mem_mb"],
                    "gpu_name": gpu_name,
                    "warmup_runs": args.warmup,
                    "test_runs": args.runs,
                }
                results.append(row)
                print(
                    f"  -> bs={bs}, {prec.upper()}: {res['params_m']:.2f}M params | "
                    f"{res['latency_ms']:.2f} ± {res['latency_std_ms']:.2f} ms/img | "
                    f"{res['fps']:.1f} FPS | VRAM: {res['peak_mem_mb']:.1f} MB"
                )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("BẢNG TỔNG HỢP CHI PHÍ TÍNH TOÁN (BENCHMARK EFFICIENCY)")
    print("=" * 80)
    try:
        print(df.to_markdown(index=False))
    except ImportError:
        print(df.to_string(index=False))

    out_csv_abs = os.path.abspath(args.output_csv)
    out_dir = os.path.dirname(out_csv_abs)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_csv_abs, index=False, encoding="utf-8")

    stem, _ = os.path.splitext(out_csv_abs)
    meta_path = f"{stem}_meta.json"
    meta_payload = {
        "gpu_name": gpu_name,
        "device": str(device),
        "pytorch_version": torch.__version__,
        "cuda_version": cuda_version,
        "image_size": args.image_size,
        "batch_sizes": batch_sizes,
        "precisions": precisions,
        "warmup_runs": args.warmup,
        "test_runs": args.runs,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "output_csv": out_csv_abs,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Đã lưu bảng CSV vào: {out_csv_abs}")
    print(f"[OK] Đã lưu metadata JSON vào: {meta_path}")

if __name__ == "__main__":
    main()
