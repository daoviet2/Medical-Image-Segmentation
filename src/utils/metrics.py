from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

def dice_iou_per_sample(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim == 4:
        logits = logits.squeeze(1)
    if targets.ndim == 4:
        targets = targets.squeeze(1)

    assert logits.shape == targets.shape, f"Lệch shape giữa logits {logits.shape} và targets {targets.shape}"

    probs = torch.sigmoid(logits.float())
    preds = (probs >= threshold).float()
    targets = (targets.float() > 0.5).float()

    batch_size = preds.shape[0]
    preds_flat = preds.view(batch_size, -1)
    targets_flat = targets.view(batch_size, -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    card_p = preds_flat.sum(dim=1)
    card_g = targets_flat.sum(dim=1)
    union = card_p + card_g - intersection

    dice = torch.zeros(batch_size, dtype=torch.float32, device=logits.device)
    iou = torch.zeros(batch_size, dtype=torch.float32, device=logits.device)

    for i in range(batch_size):
        cp = card_p[i].item()
        cg = card_g[i].item()
        inter = intersection[i].item()
        un = union[i].item()

        if cp == 0 and cg == 0:
            dice[i] = 1.0
            iou[i] = 1.0
        elif (cp + cg) == 0:
            dice[i] = 1.0
            iou[i] = 1.0
        else:
            dice[i] = (2.0 * inter) / (cp + cg)
            iou[i] = inter / un if un > 0 else 0.0

    return dice, iou

class MetricTracker:

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.records: List[Dict[str, Union[str, float]]] = []

    def update(
        self,
        dice_scores: Union[torch.Tensor, np.ndarray, List[float]],
        iou_scores: Union[torch.Tensor, np.ndarray, List[float]],
        sample_ids: Optional[List[str]] = None,
    ) -> None:
        if isinstance(dice_scores, torch.Tensor):
            dice_scores = dice_scores.detach().cpu().numpy().tolist()
        elif isinstance(dice_scores, np.ndarray):
            dice_scores = dice_scores.tolist()

        if isinstance(iou_scores, torch.Tensor):
            iou_scores = iou_scores.detach().cpu().numpy().tolist()
        elif isinstance(iou_scores, np.ndarray):
            iou_scores = iou_scores.tolist()

        n = len(dice_scores)
        if sample_ids is None:
            sample_ids = [f"sample_{len(self.records) + i}" for i in range(n)]

        for sid, d, u in zip(sample_ids, dice_scores, iou_scores):
            self.records.append({
                "id": str(sid),
                "dice": float(d),
                "iou": float(u),
            })

    def compute(self) -> Dict[str, float]:
        if not self.records:
            return {
                "dice_mean": 0.0,
                "dice_std": 0.0,
                "iou_mean": 0.0,
                "iou_std": 0.0,
                "count": 0,
            }

        dices = [r["dice"] for r in self.records]
        ious = [r["iou"] for r in self.records]

        ddof = 1 if len(self.records) > 1 else 0

        return {
            "dice_mean": float(np.mean(dices)),
            "dice_std": float(np.std(dices, ddof=ddof)),
            "iou_mean": float(np.mean(ious)),
            "iou_std": float(np.std(ious, ddof=ddof)),
            "count": len(self.records),
        }

    def get_records(self) -> List[Dict[str, Union[str, float]]]:
        return list(self.records)
