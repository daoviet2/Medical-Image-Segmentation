import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

import matplotlib

if (
    "ipykernel" not in sys.modules
    and "google.colab" not in sys.modules
    and "KAGGLE_KERNEL_RUN_TYPE" not in os.environ
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def resolve_kvasir_root_safe(data_root: str = "./Kvasir-SEG") -> str:
    def _is_valid(path: str) -> bool:
        img_dir = os.path.join(path, "images")
        msk_dir = os.path.join(path, "masks")
        if not (os.path.isdir(img_dir) and os.path.isdir(msk_dir)):
            return False
        return len([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png"))]) >= 100

    try:
        from src.datasets.kvasir import resolve_kvasir_root
        resolved = resolve_kvasir_root(data_root)
        if _is_valid(resolved):
            return resolved
    except Exception:
        pass

    if _is_valid(data_root):
        return data_root

    kaggle_input = "/kaggle/input"
    if os.path.isdir(kaggle_input):
        base_depth = kaggle_input.rstrip(os.sep).count(os.sep)
        for root, dirs, _ in os.walk(kaggle_input):
            if root.count(os.sep) - base_depth > 4:
                dirs[:] = []
                continue
            if "images" in dirs and "masks" in dirs and _is_valid(root):
                return root

    candidates = (
        "./Kvasir-SEG",
        "/kaggle/working/Kvasir-SEG",
        "/kaggle/working/DL-Group7/Kvasir-SEG",
        "./datasets/Kvasir-SEG",
        "./src/datasets/Kvasir-SEG",
        "../Kvasir-SEG",
    )
    for cand in candidates:
        if _is_valid(cand):
            return cand
    return data_root


def compute_phash_bits(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    dct_low = dctn(gray, type=2, norm="ortho")[:8, :8]
    ac = dct_low.reshape(-1)[1:]
    med = float(np.median(ac))
    return (dct_low.reshape(-1) > med).astype(np.uint8)


def compute_dhash_bits(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.float32)
    return (gray[:, 1:] > gray[:, :-1]).reshape(-1).astype(np.uint8)


def canonical_pair_type(split_a: str, split_b: str) -> str:
    order = {"train": 0, "val": 1, "test": 2}
    sa = split_a.strip().lower()
    sb = split_b.strip().lower()
    if sa == sb:
        return f"within-{sa}"
    pair = sorted([sa, sb], key=lambda s: (order.get(s, 99), s))
    return f"{pair[0]}-{pair[1]}"


def extract_resnet18_embeddings(image_paths: Sequence[Path], device_str: Optional[str] = None) -> np.ndarray:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    device = torch.device(device_str) if device_str else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=weights)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    class _ImgDS(Dataset):
        def __len__(self) -> int:
            return len(image_paths)

        def __getitem__(self, idx: int) -> torch.Tensor:
            with Image.open(image_paths[idx]) as im:
                return preprocess(im.convert("RGB"))

    loader = DataLoader(_ImgDS(), batch_size=32, shuffle=False, num_workers=0)
    feats: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            out = backbone(batch.to(device))
            out = torch.nn.functional.normalize(out, dim=1)
            feats.append(out.cpu().numpy())
    return np.concatenate(feats, axis=0)


def _load_split_records(data_root: str, split_dir: str) -> List[Dict[str, str]]:
    meta_path = Path(split_dir) / "metadata.csv"
    img_dir = Path(data_root) / "images"
    records: List[Dict[str, str]] = []

    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                img_id = row["id"].strip()
                split = row["split"].strip().lower()
                cand = img_dir / f"{img_id}.jpg"
                if not cand.is_file():
                    cand = img_dir / f"{img_id}.png"
                if not cand.is_file() and row.get("image_path"):
                    cand = Path(row["image_path"])
                records.append({"id": img_id, "split": split, "path": str(cand)})
        return records

    for split in ("train", "val", "test"):
        txt = Path(split_dir) / f"{split}.txt"
        if not txt.is_file():
            continue
        for line in txt.read_text(encoding="utf-8-sig").splitlines():
            img_id = line.strip()
            if not img_id:
                continue
            cand = img_dir / f"{img_id}.jpg"
            if not cand.is_file():
                cand = img_dir / f"{img_id}.png"
            records.append({"id": img_id, "split": split, "path": str(cand)})
    return records


def plot_pair_grid(
    pairs: List[Dict[str, Any]],
    path_lookup: Dict[str, str],
    out_path: Path,
    max_pairs: int = 12,
) -> None:
    cross_pairs = [p for p in pairs if p["pair_type"] == "train-test"]
    title_scope = "train-test"
    if not cross_pairs:
        cross_pairs = [p for p in pairs if not p["pair_type"].startswith("within-")]
        title_scope = "cross-split"
    if not cross_pairs:
        cross_pairs = pairs
        title_scope = "all"

    selected = cross_pairs[:max_pairs]
    if not selected:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        ax.text(0.5, 0.5, "Khong co cap anh nao vuot nguong near-duplicate.", ha="center", va="center", fontsize=12)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    n = len(selected)
    fig, axes = plt.subplots(n, 2, figsize=(8, max(3.0, 2.6 * n)), constrained_layout=True)
    if n == 1:
        axes = np.array([axes])

    for idx, pair in enumerate(selected):
        id_a, id_b = pair["id_a"], pair["id_b"]
        for col, (sid, sp) in enumerate(((id_a, pair["split_a"]), (id_b, pair["split_b"]))):
            ax = axes[idx, col]
            with Image.open(path_lookup[sid]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"{sp}: {sid}", fontsize=9)
            ax.axis("off")
        cos_txt = f" | cos={pair['cosine_sim']}" if pair["cosine_sim"] != "" else ""
        axes[idx, 0].set_ylabel(
            f"pH={pair['phash_dist']}, dH={pair['dhash_dist']}{cos_txt}",
            fontsize=8,
        )

    fig.suptitle(f"Near-Duplicate Candidates ({title_scope}, top {n})", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_sensitivity_check(
    pairs: List[Dict[str, Any]],
    pred_dir: Path,
    out_csv: Path,
) -> Optional[pd.DataFrame]:
    flagged_test_ids = set()
    for p in pairs:
        if p["pair_type"] == "train-test":
            if p["split_a"] == "test":
                flagged_test_ids.add(p["id_a"])
            if p["split_b"] == "test":
                flagged_test_ids.add(p["id_b"])

    test_files = sorted(pred_dir.glob("*_test_per_image.csv"))
    if not test_files:
        return None

    rows = []
    for fpath in test_files:
        df = pd.read_csv(fpath)
        if "id" not in df.columns or "dice" not in df.columns:
            continue
        clean_df = df[~df["id"].astype(str).isin(flagged_test_ids)]
        rows.append({
            "file": fpath.name,
            "n_total": len(df),
            "n_flagged_test_ids": len(flagged_test_ids),
            "n_clean": len(clean_df),
            "dice_all": round(float(df["dice"].mean()), 4),
            "dice_clean": round(float(clean_df["dice"].mean()), 4) if len(clean_df) > 0 else np.nan,
            "delta_clean_minus_all": round(float(clean_df["dice"].mean() - df["dice"].mean()), 4)
            if len(clean_df) > 0
            else np.nan,
        })
    if not rows:
        return None
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False, encoding="utf-8")
    return out_df


def run_near_duplicate_check(
    data_root: str = "./Kvasir-SEG",
    split_dir: str = "./splits",
    phash_thresh: int = 8,
    dhash_thresh: int = 8,
    use_embedding: bool = False,
    cos_thresh: float = 0.92,
    max_grid_pairs: int = 12,
    pred_dir: Optional[str] = None,
    output_dir: str = "outputs/report_tv2",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    resolved_root = resolve_kvasir_root_safe(data_root)
    records = _load_split_records(resolved_root, split_dir)
    if not records:
        raise FileNotFoundError(f"Khong tim thay danh sach anh trong '{split_dir}' hoac '{resolved_root}'.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(records)
    phash_bits = np.zeros((n, 64), dtype=np.uint8)
    dhash_bits = np.zeros((n, 64), dtype=np.uint8)
    path_lookup: Dict[str, str] = {}

    for i, rec in enumerate(records):
        p = Path(rec["path"])
        if not p.is_file():
            raise FileNotFoundError(f"Khong tim thay anh: {p}")
        path_lookup[rec["id"]] = str(p)
        with Image.open(p) as im:
            phash_bits[i] = compute_phash_bits(im)
            dhash_bits[i] = compute_dhash_bits(im)

    cos_mat: Optional[np.ndarray] = None
    if use_embedding:
        cos_mat = extract_resnet18_embeddings([Path(r["path"]) for r in records], device_str=device)
        cos_mat = cos_mat @ cos_mat.T

    tri_i, tri_j = np.triu_indices(n, k=1)

    phash_dist_mat = np.zeros((n, n), dtype=np.uint8)
    dhash_dist_mat = np.zeros((n, n), dtype=np.uint8)
    for i in range(n - 1):
        phash_dist_mat[i, i + 1 :] = np.count_nonzero(phash_bits[i] != phash_bits[i + 1 :], axis=1)
        dhash_dist_mat[i, i + 1 :] = np.count_nonzero(dhash_bits[i] != dhash_bits[i + 1 :], axis=1)

    ph_vals = phash_dist_mat[tri_i, tri_j]
    dh_vals = dhash_dist_mat[tri_i, tri_j]

    thresholds = (0, 4, 6, 8, 10)
    phash_hist = {str(t): int(np.sum(ph_vals <= t)) for t in thresholds}
    dhash_hist = {str(t): int(np.sum(dh_vals <= t)) for t in thresholds}

    flag_mask = (ph_vals <= phash_thresh) | (dh_vals <= dhash_thresh)
    if cos_mat is not None:
        cos_vals = cos_mat[tri_i, tri_j]
        flag_mask = flag_mask | (cos_vals >= cos_thresh)
    else:
        cos_vals = None

    flagged_indices = np.where(flag_mask)[0]
    pairs: List[Dict[str, Any]] = []
    pair_type_counts: Dict[str, int] = {}

    for k in flagged_indices:
        ia, ib = int(tri_i[k]), int(tri_j[k])
        ra, rb = records[ia], records[ib]
        ptype = canonical_pair_type(ra["split"], rb["split"])
        pair_type_counts[ptype] = pair_type_counts.get(ptype, 0) + 1

        phd = int(ph_vals[k])
        dhd = int(dh_vals[k])
        reasons = []
        if phd <= phash_thresh:
            reasons.append(f"phash<={phash_thresh}")
        if dhd <= dhash_thresh:
            reasons.append(f"dhash<={dhash_thresh}")
        cs_val: Any = ""
        if cos_vals is not None:
            c = float(cos_vals[k])
            cs_val = round(c, 4)
            if c >= cos_thresh:
                reasons.append(f"cosine>={cos_thresh}")

        pairs.append({
            "id_a": ra["id"],
            "id_b": rb["id"],
            "split_a": ra["split"],
            "split_b": rb["split"],
            "pair_type": ptype,
            "phash_dist": phd,
            "dhash_dist": dhd,
            "cosine_sim": cs_val,
            "flag_reason": "+".join(reasons),
        })

    priority = {"train-test": 0, "val-test": 1, "train-val": 2}
    pairs.sort(key=lambda r: (priority.get(r["pair_type"], 3), r["phash_dist"] + r["dhash_dist"], r["id_a"], r["id_b"]))

    pairs_csv = out_dir / "near_duplicate_pairs.csv"
    fieldnames = ["id_a", "id_b", "split_a", "split_b", "pair_type", "phash_dist", "dhash_dist", "cosine_sim", "flag_reason"]
    with pairs_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pairs)

    split_counts: Dict[str, int] = {}
    for r in records:
        split_counts[r["split"]] = split_counts.get(r["split"], 0) + 1

    summary = {
        "n_images": n,
        "n_total_pairs": int(len(tri_i)),
        "split_counts": split_counts,
        "phash_thresh": phash_thresh,
        "dhash_thresh": dhash_thresh,
        "use_embedding": bool(use_embedding),
        "cos_thresh": cos_thresh if use_embedding else None,
        "phash_cumulative_counts": phash_hist,
        "dhash_cumulative_counts": dhash_hist,
        "n_flagged_pairs": len(pairs),
        "pair_type_counts": pair_type_counts,
        "n_train_test_flagged": pair_type_counts.get("train-test", 0),
    }
    if cos_vals is not None:
        summary["embedding_cos_ge_thresh"] = int(np.sum(cos_vals >= cos_thresh))

    summary_json = out_dir / "near_duplicate_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    grid_png = out_dir / "near_duplicate_grid.png"
    plot_pair_grid(pairs, path_lookup, grid_png, max_pairs=max_grid_pairs)

    if pred_dir:
        sens_csv = out_dir / "near_duplicate_sensitivity.csv"
        sens_df = run_sensitivity_check(pairs, Path(pred_dir), sens_csv)
        if sens_df is not None:
            print("\n=== NEAR-DUPLICATE SENSITIVITY CHECK ===")
            print(sens_df.to_string(index=False))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiem tra near-duplicate (pHash, dHash, embedding) tren Kvasir-SEG.")
    parser.add_argument("--data-root", type=str, default="./Kvasir-SEG")
    parser.add_argument("--split-dir", type=str, default="./splits")
    parser.add_argument("--phash-thresh", type=int, default=8)
    parser.add_argument("--dhash-thresh", type=int, default=8)
    parser.add_argument("--use-embedding", action="store_true")
    parser.add_argument("--cos-thresh", type=float, default=0.92)
    parser.add_argument("--max-grid-pairs", type=int, default=12)
    parser.add_argument("--pred-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs/report_tv2")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--sensitivity-only", action="store_true")
    args = parser.parse_args()

    if args.sensitivity_only:
        if not args.pred_dir:
            parser.error("--sensitivity-only yeu cau --pred-dir.")
        pairs_csv = Path(args.output_dir) / "near_duplicate_pairs.csv"
        if not pairs_csv.is_file():
            raise FileNotFoundError(f"Chua co {pairs_csv}. Hay chay khong co --sensitivity-only truoc.")
        with pairs_csv.open("r", encoding="utf-8-sig", newline="") as f:
            pairs = list(csv.DictReader(f))
        sens_csv = Path(args.output_dir) / "near_duplicate_sensitivity.csv"
        sens_df = run_sensitivity_check(pairs, Path(args.pred_dir), sens_csv)
        if sens_df is not None:
            print("=== NEAR-DUPLICATE SENSITIVITY CHECK ===")
            print(sens_df.to_string(index=False))
        else:
            print("[Info] Khong tim thay file *_test_per_image.csv nao trong --pred-dir.")
        return

    summary = run_near_duplicate_check(
        data_root=args.data_root,
        split_dir=args.split_dir,
        phash_thresh=args.phash_thresh,
        dhash_thresh=args.dhash_thresh,
        use_embedding=args.use_embedding,
        cos_thresh=args.cos_thresh,
        max_grid_pairs=args.max_grid_pairs,
        pred_dir=args.pred_dir,
        output_dir=args.output_dir,
        device=args.device,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
