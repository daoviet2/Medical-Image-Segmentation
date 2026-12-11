import argparse
import ast
import csv
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_sam_pred_box import (
    CSV_COLUMNS,
    evaluate_pipeline,
    mask_to_box,
    predict_sam_from_box,
    sam_mask_to_logits,
    validate_data_root,
)
from src.datasets.kvasir import KvasirSegDataset
from src.datasets.transforms import denormalize_image
from src.utils.metrics import dice_iou_per_sample


def _load_make_gt_box_from_visualize_sam_cases():
    src = (ROOT / "scripts" / "visualize_sam_cases.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_gt_box"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns = {"cv2": cv2, "np": np, "torch": torch}
    exec(compile(mod, str(ROOT / "scripts" / "visualize_sam_cases.py"), "exec"), ns)
    return ns["make_gt_box"]


make_gt_box = _load_make_gt_box_from_visualize_sam_cases()


def test_mask_to_box_edge_cases() -> None:
    # 1. Empty mask
    empty = np.zeros((256, 256), dtype=np.uint8)
    box, is_empty, is_deg = mask_to_box(empty)
    assert box is None and is_empty is True and is_deg is False

    # 2. Full foreground
    full = np.ones((256, 256), dtype=np.uint8)
    box, is_empty, is_deg = mask_to_box(full)
    assert np.array_equal(box, np.array([0, 0, 255, 255], dtype=np.float32))
    assert is_empty is False and is_deg is False

    # 3. Single pixel 
    one_px = np.zeros((256, 256), dtype=np.uint8)
    one_px[10, 20] = 1
    box, is_empty, is_deg = mask_to_box(one_px)
    assert np.array_equal(box, np.array([20, 10, 20, 10], dtype=np.float32))
    assert is_empty is False and is_deg is True

    # 4. Single row 
    one_row = np.zeros((256, 256), dtype=np.uint8)
    one_row[50, 10:41] = 1
    box, is_empty, is_deg = mask_to_box(one_row)
    assert np.array_equal(box, np.array([10, 50, 40, 50], dtype=np.float32))
    assert is_empty is False and is_deg is True

    # 5. Single col 
    one_col = np.zeros((256, 256), dtype=np.uint8)
    one_col[10:41, 60] = 1
    box, is_empty, is_deg = mask_to_box(one_col)
    assert np.array_equal(box, np.array([60, 10, 60, 40], dtype=np.float32))
    assert is_empty is False and is_deg is True

    # 6. Border pixels
    border = np.zeros((256, 256), dtype=np.uint8)
    border[0:2, 0:2] = 1
    border[254:256, 254:256] = 1
    box, is_empty, is_deg = mask_to_box(border)
    assert np.array_equal(box, np.array([0, 0, 255, 255], dtype=np.float32))
    assert is_empty is False and is_deg is False

    # 7. Multi-component with 1px noise
    multi = np.zeros((256, 256), dtype=np.uint8)
    multi[10:13, 10:13] = 1
    multi[200, 200] = 1  # isolated 1px noise
    box, is_empty, is_deg = mask_to_box(multi)
    assert np.array_equal(box, np.array([10, 10, 12, 12], dtype=np.float32))
    assert is_empty is False and is_deg is False

    # 8. Distant >1px components -> single union box
    distant = np.zeros((256, 256), dtype=np.uint8)
    distant[20:25, 30:35] = 1
    distant[180:190, 210:220] = 1
    box, is_empty, is_deg = mask_to_box(distant)
    assert np.array_equal(box, np.array([30, 20, 219, 189], dtype=np.float32))
    assert is_empty is False and is_deg is False
    print("[PASS] test_mask_to_box_edge_cases")


def test_mask_to_box_matches_gt_box_scripts() -> None:
    rng = np.random.default_rng(42)
    for _ in range(15):
        m = np.zeros((256, 256), dtype=np.uint8)
        for _comp in range(rng.integers(1, 5)):
            y, x = int(rng.integers(0, 240)), int(rng.integers(0, 240))
            h, w = int(rng.integers(1, 15)), int(rng.integers(1, 15))
            m[y : y + h, x : x + w] = 1
        for _dot in range(rng.integers(0, 4)):
            m[int(rng.integers(0, 256)), int(rng.integers(0, 256))] = 1

        box_new, is_empty, _ = mask_to_box(m)
        box_old = make_gt_box(torch.from_numpy(m).unsqueeze(0))
        assert not is_empty
        assert np.array_equal(box_new, box_old), f"Mismatch: {box_new} vs {box_old}"
    print("[PASS] test_mask_to_box_matches_gt_box_scripts")


class _MockPredictor:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, box: np.ndarray, multimask_output: bool = False):
        self.calls += 1
        assert multimask_output is False
        mask = np.zeros((256, 256), dtype=bool)
        x1, y1, x2, y2 = [int(v) for v in box]
        mask[y1 : y2 + 1, x1 : x2 + 1] = True
        return mask[None], np.array([1.0]), None


def test_gt_isolation_and_no_sample_bbox() -> None:
    src_text = (ROOT / "scripts" / "evaluate_sam_pred_box.py").read_text(encoding="utf-8")
    assert 'sample["bbox"]' not in src_text and "sample['bbox']" not in src_text

    cnn_mask = np.zeros((256, 256), dtype=bool)
    cnn_mask[40:80, 50:100] = True

    predictor_a = _MockPredictor()
    box_a, emp_a, deg_a = mask_to_box(cnn_mask)
    sam_a = predict_sam_from_box(predictor_a, box_a, cnn_mask.shape)

    predictor_b = _MockPredictor()
    box_b, emp_b, deg_b = mask_to_box(cnn_mask)
    sam_b = predict_sam_from_box(predictor_b, box_b, cnn_mask.shape)

    assert emp_a == emp_b and deg_a == deg_b
    assert np.array_equal(box_a, box_b)
    assert np.array_equal(sam_a, sam_b)
    print("[PASS] test_gt_isolation_and_no_sample_bbox")


def test_rejects_dummy_data_root() -> None:
    dummy_path = ROOT / "Kvasir-SEG"
    if dummy_path.is_dir():
        try:
            validate_data_root(dummy_path)
            raise AssertionError("Expected validate_data_root('./Kvasir-SEG') to fail")
        except ValueError:
            pass

    with tempfile.TemporaryDirectory() as tmp:
        troot = Path(tmp)
        (troot / "images").mkdir()
        (troot / "masks").mkdir()
        payload = b"identical_dummy_bytes"
        for i in range(1000):
            (troot / "images" / f"img_{i:04d}.jpg").write_bytes(payload)
            (troot / "masks" / f"img_{i:04d}.jpg").write_bytes(payload)
        try:
            validate_data_root(troot)
            raise AssertionError("Expected duplicated temp dataset to fail")
        except ValueError:
            pass
    print("[PASS] test_rejects_dummy_data_root")


def test_empty_mask_and_sam_logits_metric() -> None:
    predictor = _MockPredictor()
    empty_pred = predict_sam_from_box(predictor, None, (256, 256))
    assert predictor.calls == 0
    assert empty_pred.shape == (256, 256) and not empty_pred.any()

    empty_logits = sam_mask_to_logits(empty_pred)
    empty_gt = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
    d_ee, u_ee = dice_iou_per_sample(empty_logits, empty_gt, threshold=0.5)
    assert abs(d_ee.item() - 1.0) < 1e-6 and abs(u_ee.item() - 1.0) < 1e-6

    nonempty_gt = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
    nonempty_gt[0, 0, 10:20, 10:20] = 1.0
    d_en, u_en = dice_iou_per_sample(empty_logits, nonempty_gt, threshold=0.5)
    assert abs(d_en.item() - 0.0) < 1e-6 and abs(u_en.item() - 0.0) < 1e-6

    exact_logits = sam_mask_to_logits(nonempty_gt[0, 0].numpy() > 0.5)
    d_ok, u_ok = dice_iou_per_sample(exact_logits, nonempty_gt, threshold=0.5)
    assert abs(d_ok.item() - 1.0) < 1e-6 and abs(u_ok.item() - 1.0) < 1e-6
    print("[PASS] test_empty_mask_and_sam_logits_metric")


def run_smoke_test(limit: int = 3) -> None:
    smoke_dir = ROOT / "outputs" / "sam_pred_box" / "smoke"
    args = SimpleNamespace(
        resnet_checkpoints=[ROOT / "outputs" / "checkpoints" / "unet_resnet34" / "best_s42.pth"],
        sam_checkpoint=ROOT / "outputs" / "checkpoints" / "sam_vit_b_01ec64.pth",
        config="configs/unet_resnet34_bce_dice_lr1e4.yaml",
        data_root=ROOT / "src" / "datasets" / "Kvasir-SEG",
        split="val",
        device="cpu",
        output_dir=smoke_dir,
        save_vis=limit,
        limit=limit,
        threshold=0.5,
        with_gt_oracle=False,
    )

    ds = KvasirSegDataset(
        split="val",
        data_root=str(args.data_root),
        split_dir="splits",
        image_size=256,
        use_augmentation=False,
        return_bbox=False,
    )
    img_rgb = denormalize_image(ds[0]["image"])
    assert img_rgb.shape == (256, 256, 3) and img_rgb.dtype == np.uint8

    summaries = evaluate_pipeline(args)
    assert 42 in summaries
    csv_path = Path(summaries[42]["csv_path"])
    manifest_path = Path(summaries[42]["manifest_path"])
    assert csv_path.is_file() and manifest_path.is_file()

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8", newline="")))
    assert len(rows) == limit, f"Expected {limit} rows, got {len(rows)}"
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == limit

    for r in rows:
        if r["empty_prompt"] == "0":
            x1, y1, x2, y2 = int(r["box_xmin"]), int(r["box_ymin"]), int(r["box_xmax"]), int(r["box_ymax"])
            assert 0 <= x1 <= x2 <= 255 and 0 <= y1 <= y2 <= 255
        vis_file = smoke_dir / "val" / "s42" / "vis" / f"{r['id']}.png"
        assert vis_file.is_file() and vis_file.stat().st_size > 0
        vis_img = cv2.imread(str(vis_file))
        assert vis_img is not None and vis_img.ndim == 3

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["n_images"] == limit
    assert manifest["data_validation"]["unique_image_md5"] == 1000
    print(f"[PASS] run_smoke_test ({limit} val images -> {smoke_dir.as_posix()})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unit and smoke tests for SAM pred-box pipeline.")
    parser.add_argument("--skip-smoke", action="store_true", help="Run unit tests only.")
    parser.add_argument("--smoke-limit", type=int, default=3, help="Number of val images for smoke test.")
    args = parser.parse_args()

    test_mask_to_box_edge_cases()
    test_mask_to_box_matches_gt_box_scripts()
    test_gt_isolation_and_no_sample_bbox()
    test_rejects_dummy_data_root()
    test_empty_mask_and_sam_logits_metric()

    if not args.skip_smoke:
        run_smoke_test(limit=args.smoke_limit)

    print("ALL TESTS PASSED.")


if __name__ == "__main__":
    main()
