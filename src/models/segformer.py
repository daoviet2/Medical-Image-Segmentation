from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from . import register_model

class SegFormerSegmentation(nn.Module):

    def __init__(
        self,
        model_name: str = "nvidia/mit-b0",
        num_classes: int = 1,
        pretrained: bool = True,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.pretrained = pretrained

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_name,
                num_labels=num_classes,
                ignore_mismatched_sizes=True,
            )
        else:
            try:
                config = SegformerConfig.from_pretrained(model_name, num_labels=num_classes)
            except Exception:
                name_lower = str(model_name).lower()
                if "mit-b2" in name_lower or "b2" in name_lower:
                    config = SegformerConfig(
                        num_labels=num_classes,
                        num_encoder_blocks=4,
                        depths=[3, 4, 6, 3],
                        sr_ratios=[8, 4, 2, 1],
                        hidden_sizes=[64, 128, 320, 512],
                        patch_sizes=[7, 3, 3, 3],
                        strides=[4, 2, 2, 2],
                        num_attention_heads=[1, 2, 5, 8],
                        mlp_ratios=[4, 4, 4, 4],
                        decoder_hidden_size=768,
                        drop_path_rate=0.1,
                    )
                else:
                    config = SegformerConfig(num_labels=num_classes)
            self.model = SegformerForSemanticSegmentation(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]

        outputs = self.model(pixel_values=x)
        logits = outputs.logits

        logits = F.interpolate(
            logits,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        return logits

@register_model("segformer_b0")
def _build_segformer_b0(model_cfg: Dict[str, Any]) -> nn.Module:
    pretrained = model_cfg.get("encoder_pretrained", True)
    pretrained_name = model_cfg.get("pretrained_name", "nvidia/mit-b0")
    num_classes = model_cfg.get("num_classes", 1)
    return SegFormerSegmentation(
        model_name=pretrained_name,
        num_classes=num_classes,
        pretrained=pretrained,
    )

@register_model("segformer_b2")
def _build_segformer_b2(model_cfg: Dict[str, Any]) -> nn.Module:
    pretrained = model_cfg.get("encoder_pretrained", True)
    pretrained_name = model_cfg.get("pretrained_name", "nvidia/mit-b2")
    num_classes = model_cfg.get("num_classes", 1)
    return SegFormerSegmentation(
        model_name=pretrained_name,
        num_classes=num_classes,
        pretrained=pretrained,
    )

__all__ = ["SegFormerSegmentation"]
