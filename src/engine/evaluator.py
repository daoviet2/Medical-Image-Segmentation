import math
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.metrics import MetricTracker, clinical_metrics_per_sample, dice_iou_per_sample

def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: Optional[nn.Module] = None,
    device: Union[str, torch.device] = "cpu",
    threshold: float = 0.5,
    compute_clinical: bool = False,
    boundary_tol: int = 2,
) -> Dict[str, Any]:
    device = torch.device(device) if isinstance(device, str) else device
    model.eval()

    tracker = MetricTracker()
    total_loss = 0.0
    num_loss_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, dict):
                images = batch["image"]
                masks = batch["mask"]
                sample_ids = batch.get("id", None)
            elif isinstance(batch, (list, tuple)):
                images = batch[0]
                masks = batch[1]
                sample_ids = batch[2] if len(batch) > 2 else None
            else:
                raise TypeError(f"Batch format không được hỗ trợ: {type(batch)}")

            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)

            if criterion is not None:
                loss = criterion(logits, masks)
                total_loss += loss.item()
                num_loss_batches += 1

            dices, ious = dice_iou_per_sample(logits, masks, threshold=threshold)
            tracker.update(dices, ious, sample_ids=sample_ids)

            if compute_clinical:
                clin_list = clinical_metrics_per_sample(
                    logits, masks, threshold=threshold, boundary_tol=boundary_tol
                )
                for rec, clin in zip(tracker.records[-len(clin_list):], clin_list):
                    rec.update(clin)

    metric_summary = tracker.compute()
    avg_loss = (total_loss / num_loss_batches) if num_loss_batches > 0 else 0.0

    result: Dict[str, Any] = {
        "val_loss": float(avg_loss),
        "dice_mean": metric_summary["dice_mean"],
        "dice_std": metric_summary["dice_std"],
        "iou_mean": metric_summary["iou_mean"],
        "iou_std": metric_summary["iou_std"],
        "count": metric_summary["count"],
        "records": tracker.get_records(),
    }

    if compute_clinical and tracker.records:
        precs = [float(r["precision"]) for r in tracker.records]
        recs = [float(r["recall"]) for r in tracker.records]
        bf1s = [float(r["boundary_f1"]) for r in tracker.records]
        hd95s = [float(r["hd95"]) for r in tracker.records if not math.isnan(float(r["hd95"]))]
        n_empty = sum(1 for r in tracker.records if math.isnan(float(r["hd95"])))
        result.update({
            "precision_mean": float(np.mean(precs)),
            "recall_mean": float(np.mean(recs)),
            "boundary_f1_mean": float(np.mean(bf1s)),
            "hd95_mean": float(np.mean(hd95s)) if hd95s else float("nan"),
            "n_empty_pred": n_empty,
        })

    return result
