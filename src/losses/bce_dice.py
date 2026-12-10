from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftDiceLoss(nn.Module):

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 4:
            logits = logits.squeeze(1)
        if targets.ndim == 4:
            targets = targets.squeeze(1)

        assert logits.shape == targets.shape, f"Lệch shape logits {logits.shape} và targets {targets.shape}"

        probs = torch.sigmoid(logits.float())
        targets = targets.float()

        batch_size = probs.shape[0]
        probs_flat = probs.view(batch_size, -1)
        targets_flat = targets.view(batch_size, -1)

        intersection = (probs_flat * targets_flat).sum(dim=1)
        card_p = probs_flat.sum(dim=1)
        card_g = targets_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (card_p + card_g + self.smooth)
        return 1.0 - dice.mean()

class BCEDiceLoss(nn.Module):

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1.0,
        pos_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.dice_loss = SoftDiceLoss(smooth=smooth)
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 4:
            logits = logits.squeeze(1)
        if targets.ndim == 4:
            targets = targets.squeeze(1)

        assert logits.shape == targets.shape, f"Lệch shape logits {logits.shape} và targets {targets.shape}"

        logits_f32 = logits.float()
        targets_f32 = targets.float()

        bce = F.binary_cross_entropy_with_logits(
            logits_f32,
            targets_f32,
            pos_weight=self.pos_weight,
        )
        dice = self.dice_loss(logits_f32, targets_f32)

        return self.bce_weight * bce + self.dice_weight * dice
