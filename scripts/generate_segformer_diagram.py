"""Tạo sơ đồ kiến trúc SegFormer-B2 (MiT-B2 + All-MLP Decoder) chất lượng cao 300 DPI cho Slide 8.

Script thuần Matplotlib (không import torch/transformers), hỗ trợ tiếng Việt có dấu đầy đủ.
"""

import argparse
import os
import sys
import tempfile

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

import matplotlib

if (
    "ipykernel" not in sys.modules
    and "google.colab" not in sys.modules
    and "KAGGLE_KERNEL_RUN_TYPE" not in os.environ
):
    matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt


def _add_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.6,
    radius: float = 0.8,
    zorder: int = 2,
    linestyle: str = "-",
) -> patches.FancyBboxPatch:
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.15,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _add_arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    lw: float = 1.6,
    zorder: int = 4,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            mutation_scale=12,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder,
    )


def generate_segformer_diagram(output_path: str = "outputs/report_tv2/figures/segformer_b2_architecture.png") -> str:
    """Vẽ và lưu sơ đồ kiến trúc SegFormer-B2 trong pipeline phân đoạn Kvasir-SEG."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(16, 7.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    # Tiêu đề chính
    ax.text(
        50,
        44.0,
        "Kiến trúc SegFormer-B2 (MiT-B2 + All-MLP Decoder) trong Pipeline Kvasir-SEG",
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        50,
        41.6,
        "Phân đoạn nhị phân Polyp vs. Nền ở độ phân giải 256×256  |  ~27.4M tham số (Encoder tiền huấn luyện ImageNet-1K)",
        ha="center",
        va="center",
        fontsize=10.2,
        color="#475569",
    )

    # 1. Input Card (x=1.8..13.8)
    _add_box(ax, 1.8, 17.5, 12.0, 15.0, facecolor="#F1F5F9", edgecolor="#64748B", lw=1.6, radius=0.9)
    ax.text(7.8, 29.8, "Ảnh đầu vào", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.text(
        7.8,
        24.2,
        "Ảnh nội soi RGB\n[B, 3, 256, 256]\n\nChuẩn hóa\nImageNet\n(mean / std)",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#334155",
        linespacing=1.35,
    )

    # Mũi tên Input -> Encoder
    _add_arrow(ax, 14.0, 25.0, 16.8, 25.0, color="#1E3A8A", lw=1.8)

    # 2. Hierarchical Mix Transformer Encoder Container (x=17.0..51.5, y=10.5..39.0)
    _add_box(ax, 17.0, 10.5, 34.5, 28.5, facecolor="#EFF6FF", edgecolor="#2563EB", lw=1.8, radius=1.0)
    ax.text(
        34.25,
        37.2,
        "Hierarchical Mix Transformer Encoder (nvidia/mit-b2)",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color="#1E3A8A",
    )

    stages = [
        ("Stage 1 (H/4)", "64×64 × 64  |  depth=3, head=1, SR=8", 31.3, "#DBEAFE"),
        ("Stage 2 (H/8)", "32×32 × 128 |  depth=4, head=2, SR=4", 26.0, "#BFDBFE"),
        ("Stage 3 (H/16)", "16×16 × 320 |  depth=6, head=5, SR=2", 20.7, "#93C5FD"),
        ("Stage 4 (H/32)", "8×8 × 512   |  depth=3, head=8, SR=1", 15.4, "#60A5FA"),
    ]
    stage_x = 18.6
    stage_w = 31.2
    stage_h = 3.7

    for idx, (s_title, s_desc, s_y, s_color) in enumerate(stages):
        _add_box(ax, stage_x, s_y, stage_w, stage_h, facecolor=s_color, edgecolor="#1D4ED8", lw=1.3, radius=0.6)
        ax.text(stage_x + 1.0, s_y + stage_h / 2, s_title, ha="left", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
        ax.text(stage_x + 10.5, s_y + stage_h / 2, s_desc, ha="left", va="center", fontsize=8.3, color="#1E293B")
        if idx < len(stages) - 1:
            next_y = stages[idx + 1][2]
            _add_arrow(ax, stage_x + 4.8, s_y - 0.15, stage_x + 4.8, next_y + stage_h + 0.15, color="#1D4ED8", lw=1.3)

    # Callout đặc điểm MiT ở đáy Encoder
    _add_box(ax, 18.2, 11.1, 32.1, 3.2, facecolor="#FFFFFF", edgecolor="#3B82F6", lw=1.1, radius=0.5, linestyle="--")
    ax.text(
        34.25,
        12.7,
        "Overlapping Patch Merging • Efficient Self-Attention\nMix-FFN (3×3 DWConv, không dùng Pos. Encoding)",
        ha="center",
        va="center",
        fontsize=7.4,
        color="#1E40AF",
        fontweight="bold",
        linespacing=1.3,
    )

    # 3. Lightweight All-MLP Decoder Container (x=55.5..79.0, y=10.5..39.0)
    _add_box(ax, 55.5, 10.5, 23.5, 28.5, facecolor="#FFF7ED", edgecolor="#EA580C", lw=1.8, radius=1.0)
    ax.text(
        67.25,
        37.2,
        "Lightweight All-MLP Decoder",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#9A3412",
    )

    mlp_labels = [
        "MLP → 768\nUp 1× (64×64)",
        "MLP → 768\nUp 2× (64×64)",
        "MLP → 768\nUp 4× (64×64)",
        "MLP → 768\nUp 8× (64×64)",
    ]
    mlp_x = 56.6
    mlp_w = 10.2
    for idx, ((_, _, s_y, _), m_lbl) in enumerate(zip(stages, mlp_labels)):
        _add_box(ax, mlp_x, s_y, mlp_w, stage_h, facecolor="#FFEDD5", edgecolor="#EA580C", lw=1.2, radius=0.5)
        ax.text(mlp_x + mlp_w / 2, s_y + stage_h / 2, m_lbl, ha="center", va="center", fontsize=7.6, color="#7C2D12", linespacing=1.25)
        # Skip arrow từ Encoder Stage -> MLP box
        _add_arrow(ax, stage_x + stage_w + 0.15, s_y + stage_h / 2, mlp_x - 0.15, s_y + stage_h / 2, color="#EA580C", lw=1.5)
        # Arrow từ MLP box -> Fuse box
        _add_arrow(ax, mlp_x + mlp_w + 0.15, s_y + stage_h / 2, 68.5, 25.0 + (1.5 - idx) * 1.4, color="#C2410C", lw=1.3)

    # Fuse MLP & Classifier box
    _add_box(ax, 68.7, 18.2, 9.2, 13.6, facecolor="#FED7AA", edgecolor="#C2410C", lw=1.4, radius=0.7)
    ax.text(
        73.3,
        25.0,
        "Concat\n(4 × 768)\n↓\nFuse MLP\n↓\nClassifier\n[B, 1, 64, 64]",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#7C2D12",
        linespacing=1.32,
    )

    _add_box(ax, 56.6, 11.1, 21.3, 3.2, facecolor="#FFFFFF", edgecolor="#F97316", lw=1.1, radius=0.5, linestyle="--")
    ax.text(
        67.25,
        12.7,
        "decoder_hidden_size = 768\nnum_labels = 1",
        ha="center",
        va="center",
        fontsize=7.7,
        color="#9A3412",
        fontweight="bold",
        linespacing=1.3,
    )

    # Mũi tên Decoder -> Wrapper
    _add_arrow(ax, 79.2, 25.0, 81.8, 25.0, color="#0F766E", lw=1.8)

    # 4. Wrapper & Output Card (x=82.0..98.2)
    _add_box(ax, 82.0, 14.0, 16.2, 22.0, facecolor="#ECFDF5", edgecolor="#059669", lw=1.8, radius=1.0)
    ax.text(
        90.1,
        33.8,
        "Wrapper & Đầu ra",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#065F46",
    )

    _add_box(ax, 83.1, 25.6, 14.0, 6.2, facecolor="#D1FAE5", edgecolor="#059669", lw=1.2, radius=0.6)
    ax.text(
        90.1,
        28.7,
        "Bilinear Upsample (4×)\nsrc/models/segformer.py\nRaw Logits [B, 1, 256, 256]",
        ha="center",
        va="center",
        fontsize=7.8,
        color="#064E3B",
        linespacing=1.35,
    )

    _add_arrow(ax, 90.1, 25.4, 90.1, 22.6, color="#059669", lw=1.5)

    _add_box(ax, 83.1, 15.6, 14.0, 6.8, facecolor="#A7F3D0", edgecolor="#047857", lw=1.3, radius=0.6)
    ax.text(
        90.1,
        19.0,
        "Train: BCE + SoftDice\nEval: Sigmoid ≥ 0.5\n→ Mask Polyp [256×256]",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#064E3B",
        linespacing=1.35,
    )

    # 5. Config Strip ở phía dưới
    _add_box(ax, 1.8, 4.3, 96.4, 4.2, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.2, radius=0.6)
    ax.text(
        50,
        6.4,
        "Cấu hình thực nghiệm chuẩn:  Ảnh 256×256  |  Batch size = 8  |  Optimizer: AdamW (lr = 6e-5, wd = 1e-4)  |  "
        "Scheduler: Warmup 3 + Cosine (min_lr = 1e-5)\n"
        "Loss chính: BCE + SoftDice  |  Epochs tối đa = 50 (Early Stopping patience = 10)  |  AMP fp16  |  "
        "Augmentation: HFlip, VFlip, Affine, ColorJitter  |  Seeds: 42, 100, 2026",
        ha="center",
        va="center",
        fontsize=8.1,
        color="#1E293B",
        linespacing=1.45,
    )

    # 6. Citation footer
    ax.text(
        50,
        1.6,
        'Nguồn kiến trúc: Xie et al., "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers" (NeurIPS 2021).',
        ha="center",
        va="center",
        fontsize=8.2,
        style="italic",
        color="#475569",
    )

    out_abs = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    fig.savefig(out_abs, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[OK] Đã tạo sơ đồ kiến trúc SegFormer-B2 tại: {out_abs}")
    return out_abs


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo sơ đồ kiến trúc SegFormer-B2 cho Slide 7.")
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/report_tv2/figures/segformer_b2_architecture.png",
        help="Đường dẫn file PNG đầu ra (300 DPI).",
    )
    args = parser.parse_args()
    generate_segformer_diagram(args.output)


if __name__ == "__main__":
    main()
