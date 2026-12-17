import os
import sys
sys.path.insert(0, os.path.abspath("."))
import torch
from transformers import SegformerConfig
from src.models import build_model, count_parameters
from src.models.segformer import SegFormerRefinedSegmentation, SegFormerSegmentation
from src.losses.bce_dice import BCEDiceLoss

def test_segformer():
    config = SegformerConfig(num_labels=1, depths=[2, 2, 2, 2],hidden_sizes=[32, 64, 160, 256],num_attention_heads=[1, 2, 5, 8],)

    print("Khởi tạo segformer.")
    model = SegFormerSegmentation(pretrained=False)

    n_params = count_parameters(model)
    print(f"SegFormer số tham số: {n_params:,}")

    print("Kiểm tra forward pass với dummy batch")
    x = torch.randn(2, 3, 256, 256)
    y_gt = torch.randint(0, 2, (2, 1, 256, 256)).float()

    model.eval()
    with torch.no_grad():
        logits = model(x)

    print(f"  -> Input shape : {list(x.shape)}")
    print(f"  -> Output shape: {list(logits.shape)}")
    assert logits.shape == (2, 1, 256, 256), f"Output shape sai: {logits.shape}"

    print("Kiểm tra tính loss với BCEDiceLoss...")
    criterion = BCEDiceLoss()
    loss = criterion(logits, y_gt)
    print(f"  -> Loss value: {loss.item():.4f}")
    assert torch.isfinite(loss), "Loss bị NaN hoặc Inf"

    print("\nKiểm tra SegFormerRefinedSegmentation (segformer_b2_hr_edge)...")
    refined = build_model({
        "model": {
            "name": "segformer_b2_hr_edge",
            "encoder_pretrained": False,
            "pretrained_name": "nvidia/mit-b2",
            "aux_edge_weight": 0.3,
        }
    })
    refined.eval()
    with torch.no_grad():
        r_eval = refined(x)
    assert r_eval.shape == (2, 1, 256, 256)
    assert refined.last_aux_edge_logits is None

    refined.train()
    r_train = refined(x)
    assert r_train.shape == (2, 1, 256, 256)
    assert refined.last_aux_edge_logits is not None
    edge_gt = (
        torch.nn.functional.max_pool2d(y_gt, 3, 1, 1)
        + torch.nn.functional.max_pool2d(-y_gt, 3, 1, 1)
    ).clamp(0.0, 1.0)
    edge_pred = torch.nn.functional.interpolate(
        refined.last_aux_edge_logits.float(), size=(256, 256), mode="bilinear", align_corners=False
    )
    total_loss = criterion(r_train, y_gt) + 0.3 * torch.nn.functional.binary_cross_entropy_with_logits(edge_pred, edge_gt)
    total_loss.backward()
    assert torch.isfinite(total_loss)
    print(f"  -> Refined params: {count_parameters(refined):,} | Loss: {total_loss.item():.4f}")

    print("\nSegFormer wrapper hoạt động chính xác và tương thích với pipeline!")

if __name__ == "__main__":
    test_segformer()
