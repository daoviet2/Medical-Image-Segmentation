from typing import Any, Callable, Dict

import torch.nn as nn

from .unet import UNet, count_parameters

MODEL_REGISTRY: Dict[str, Callable[[Dict[str, Any]], nn.Module]] = {}

def register_model(name: str):

    def _wrap(fn: Callable[[Dict[str, Any]], nn.Module]):
        MODEL_REGISTRY[name] = fn
        return fn

    return _wrap

@register_model("unet_scratch")
def _build_unet_scratch(model_cfg: Dict[str, Any]) -> nn.Module:
    return UNet(
        in_channels=model_cfg.get("in_channels", 3),
        num_classes=model_cfg.get("num_classes", 1),
        features=tuple(model_cfg.get("features", (64, 128, 256, 512))),
    )

def build_model(config: Dict[str, Any]) -> nn.Module:
    model_cfg = config.get("model", config)
    name = model_cfg.get("name", "unet_scratch")
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Mô hình '{name}' chưa được đăng ký trong MODEL_REGISTRY. "
            f"Các mô hình hiện có: {sorted(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name](model_cfg)

from .unet_resnet34 import UNetResNet34, build_unet_resnet34

try:
    from . import segformer as _segformer
    from .segformer import SegFormerSegmentation
except ImportError:
    SegFormerSegmentation = None

__all__ = [
    "UNet",
    "UNetResNet34",
    "build_unet_resnet34",
    "count_parameters",
    "build_model",
    "register_model",
    "MODEL_REGISTRY",
]

if SegFormerSegmentation is not None:
    __all__.append("SegFormerSegmentation")
