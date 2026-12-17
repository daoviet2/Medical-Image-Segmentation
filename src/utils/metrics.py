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


def _extract_boundary(mask_bool: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_erosion

    if not np.any(mask_bool):
        return mask_bool
    structure = np.ones((3, 3), dtype=bool)
    eroded = binary_erosion(mask_bool, structure=structure, border_value=0)
    return np.logical_xor(mask_bool, eroded)


def clinical_metrics_per_sample(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    boundary_tol: int = 2,
) -> List[Dict[str, float]]:
    from scipy.ndimage import distance_transform_edt

    if logits.ndim == 4:
        logits = logits.squeeze(1)
    if targets.ndim == 4:
        targets = targets.squeeze(1)

    assert logits.shape == targets.shape, f"Lệch shape giữa logits {logits.shape} và targets {targets.shape}"

    probs = torch.sigmoid(logits.float())
    preds_np = (probs >= threshold).detach().cpu().numpy().astype(bool)
    gts_np = (targets.float() > 0.5).detach().cpu().numpy().astype(bool)

    results: List[Dict[str, float]] = []
    for i in range(preds_np.shape[0]):
        pred = preds_np[i]
        gt = gts_np[i]

        pred_any = bool(np.any(pred))
        gt_any = bool(np.any(gt))

        if not pred_any and not gt_any:
            results.append({
                "precision": 1.0,
                "recall": 1.0,
                "hd95": 0.0,
                "boundary_f1": 1.0,
            })
            continue

        if not pred_any or not gt_any:
            results.append({
                "precision": 0.0,
                "recall": 0.0,
                "hd95": float("nan"),
                "boundary_f1": 0.0,
            })
            continue

        tp = float(np.count_nonzero(np.logical_and(pred, gt)))
        pred_sum = float(np.count_nonzero(pred))
        gt_sum = float(np.count_nonzero(gt))

        precision = tp / pred_sum if pred_sum > 0 else 0.0
        recall = tp / gt_sum if gt_sum > 0 else 0.0

        pred_edge = _extract_boundary(pred)
        gt_edge = _extract_boundary(gt)

        dt_gt = distance_transform_edt(~gt_edge)
        dt_pred = distance_transform_edt(~pred_edge)

        d_p2g = dt_gt[pred_edge]
        d_g2p = dt_pred[gt_edge]

        b_prec = float(np.mean(d_p2g <= boundary_tol)) if d_p2g.size > 0 else 0.0
        b_rec = float(np.mean(d_g2p <= boundary_tol)) if d_g2p.size > 0 else 0.0
        boundary_f1 = (2.0 * b_prec * b_rec / (b_prec + b_rec)) if (b_prec + b_rec) > 0.0 else 0.0
        hd95 = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95))

        results.append({
            "precision": precision,
            "recall": recall,
            "hd95": hd95,
            "boundary_f1": boundary_f1,
        })

    return results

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
