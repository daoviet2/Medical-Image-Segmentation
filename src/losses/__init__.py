from typing import Any, Callable, Dict

import torch.nn as nn

from .bce_dice import BCEDiceLoss, SoftDiceLoss

LOSS_REGISTRY: Dict[str, Callable[[Dict[str, Any]], nn.Module]] = {}

def register_loss(name: str):

    def _wrap(fn: Callable[[Dict[str, Any]], nn.Module]):
        LOSS_REGISTRY[name] = fn
        return fn

    return _wrap

@register_loss("bce_dice")
def _build_bce_dice(loss_cfg: Dict[str, Any]) -> nn.Module:
    return BCEDiceLoss(
        bce_weight=float(loss_cfg.get("bce_weight", 1.0)),
        dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
        smooth=float(loss_cfg.get("smooth", 1.0)),
    )

@register_loss("dice")
def _build_dice(loss_cfg: Dict[str, Any]) -> nn.Module:
    return SoftDiceLoss(
        smooth=float(loss_cfg.get("smooth", 1.0)),
    )

def build_loss(config: Dict[str, Any]) -> nn.Module:
    train_cfg = config.get("train", config)
    loss_name = train_cfg.get("loss", "bce_dice")
    loss_params = train_cfg.get("loss_params", {}) or {}

    if loss_name not in LOSS_REGISTRY:
        raise KeyError(
            f"Hàm mất mát '{loss_name}' chưa được đăng ký trong LOSS_REGISTRY. "
            f"Các loss hiện có: {sorted(LOSS_REGISTRY.keys())}"
        )

    return LOSS_REGISTRY[loss_name](loss_params)

__all__ = [
    "SoftDiceLoss",
    "BCEDiceLoss",
    "LOSS_REGISTRY",
    "register_loss",
    "build_loss",
]

from . import losses as _losses