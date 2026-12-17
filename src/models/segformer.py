from typing import Any, Dict, Optional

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


class SegFormerRefinedSegmentation(nn.Module):

    def __init__(
        self,
        model_name: str = "nvidia/mit-b2",
        num_classes: int = 1,
        pretrained: bool = True,
        aux_edge_weight: float = 0.3,
    ):
        super().__init__()
        base = SegFormerSegmentation(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
        )
        self.model = base.model
        self.model_name = model_name
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.aux_edge_weight = float(aux_edge_weight)
        self.last_aux_edge_logits: Optional[torch.Tensor] = None
        self._decoder_feat: Optional[torch.Tensor] = None

        def _capture_decoder_feat(_mod: nn.Module, inputs: tuple) -> None:
            self._decoder_feat = inputs[0]

        self.model.decode_head.classifier.register_forward_pre_hook(_capture_decoder_feat)

        dec_ch = int(getattr(self.model.config, "decoder_hidden_size", 768))
        self.detail_stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.dec_proj = nn.Sequential(
            nn.Conv2d(dec_ch, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.fuse_head = nn.Sequential(
            nn.Conv2d(96, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )
        self.edge_head = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        self._decoder_feat = None
        _ = self.model(pixel_values=x)
        dec_raw = self._decoder_feat
        self._decoder_feat = None
        if dec_raw is None:
            raise RuntimeError("Không lấy được decoder feature từ decode_head.classifier.")

        hr_feat = self.detail_stem(x)
        dec_feat = self.dec_proj(dec_raw)
        dec_feat = F.interpolate(
            dec_feat,
            size=hr_feat.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        fused = self.fuse_head(torch.cat([dec_feat, hr_feat], dim=1))
        logits = F.interpolate(
            fused,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

        if self.training and self.aux_edge_weight > 0.0:
            self.last_aux_edge_logits = self.edge_head(hr_feat)
        else:
            self.last_aux_edge_logits = None

        return logits


@register_model("segformer_b2_hr_edge")
def _build_segformer_b2_hr_edge(model_cfg: Dict[str, Any]) -> nn.Module:
    pretrained = model_cfg.get("encoder_pretrained", True)
    pretrained_name = model_cfg.get("pretrained_name", "nvidia/mit-b2")
    num_classes = model_cfg.get("num_classes", 1)
    aux_edge_weight = float(model_cfg.get("aux_edge_weight", 0.3))
    return SegFormerRefinedSegmentation(
        model_name=pretrained_name,
        num_classes=num_classes,
        pretrained=pretrained,
        aux_edge_weight=aux_edge_weight,
    )


__all__ = ["SegFormerSegmentation", "SegFormerRefinedSegmentation"]
