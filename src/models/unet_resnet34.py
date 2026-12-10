from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from . import register_model

class UNetResNet34(nn.Module):

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 3,
        num_classes: int = 1,
        encoder_depth: int = 5,
        decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.in_channels = in_channels
        self.num_classes = num_classes

        if isinstance(encoder_weights, str) and encoder_weights.lower() in ("none", "null"):
            encoder_weights = None

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            encoder_depth=encoder_depth,
            decoder_channels=list(decoder_channels),
            in_channels=in_channels,
            classes=num_classes,
            activation=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def get_encoder_params(self) -> List[nn.Parameter]:
        return list(self.model.encoder.parameters())

    def get_decoder_params(self) -> List[nn.Parameter]:
        params = list(self.model.decoder.parameters())
        params.extend(list(self.model.segmentation_head.parameters()))
        return params

@register_model("unet_resnet34")
def build_unet_resnet34(model_cfg: Dict[str, Any]) -> nn.Module:
    encoder_name = model_cfg.get("encoder_name", "resnet34")
    encoder_weights = model_cfg.get("encoder_weights", "imagenet")
    in_channels = model_cfg.get("in_channels", 3)
    num_classes = model_cfg.get("num_classes", 1)
    encoder_depth = model_cfg.get("encoder_depth", 5)
    decoder_channels = model_cfg.get("decoder_channels", (256, 128, 64, 32, 16))

    if not model_cfg.get("encoder_pretrained", True):
        encoder_weights = None

    return UNetResNet34(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_depth=encoder_depth,
        decoder_channels=decoder_channels,
    )
