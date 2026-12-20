"""ACT-ViT: lerobot 0.7.0 ACT whose ResNet18 layer4 feature map is replaced by ViT patch tokens on the same grid.

What changes, and nothing else:
  backbone   ViTBackbone resizes each camera (480x640 -> backbone_input_hw, 210x280 for DINOv2 ViT-S/14), applies the
             backbone's own mean/std, runs the ViT and keeps only the patch tokens (CLS and registers dropped), reshaped
             to a (B, C, 15, 20) map. It answers like torchvision's IntermediateLayerGetter: {"feature_map": map}.
  input proj ACT's 1x1 conv now maps C = 384 (ViT-S) or 768 (ViT-B) to dim_model. The 2D sinusoidal position
             embedding of ACT is reused as it is (it reads the map's height and width).
  frozen     with freeze_backbone the backbone has no gradient, runs under no_grad and stays in eval mode.
So each camera still gives 300 tokens, and ACT's forward pass, loss and optimizer groups (lr_backbone for every
parameter under model.backbone) are untouched.
"""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import ACT, ACTPolicy, ACTTemporalEnsembler

from .configuration_act_vit import BACKBONES, ACTViTConfig


def _hf_model_class(family: str):
    if family == "siglip":
        from transformers import SiglipVisionModel

        return SiglipVisionModel
    from transformers import AutoModel

    return AutoModel


class ViTBackbone(nn.Module):
    def __init__(self, config: ACTViTConfig) -> None:
        super().__init__()
        spec = BACKBONES[config.vision_backbone_type]
        self.family, self.prefix, self.patch = spec["family"], spec["prefix"], spec["patch"]
        self.input_hw = tuple(config.backbone_input_hw)
        self.frozen = config.freeze_backbone
        cls = _hf_model_class(self.family)
        if config.backbone_hf_config is None:  # first build (training): the pretrained weights, once
            self.vit = cls.from_pretrained(spec["repo"], dtype=torch.float32)
            config.backbone_hf_config = self.vit.config.to_json_string(use_diff=False)
        else:  # a checkpoint: same architecture from the saved config; its weights come from the checkpoint
            from transformers import AutoConfig

            d = json.loads(config.backbone_hf_config)
            hf_cfg = AutoConfig.for_model(d.pop("model_type"), **d)
            self.vit = cls.from_config(hf_cfg) if hasattr(cls, "from_config") else cls(hf_cfg)
            self.vit.float()
        self.out_channels = int(self.vit.config.hidden_size)
        mean, std = spec["norm"]
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        if self.frozen:
            self.vit.requires_grad_(False)
            self.vit.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.vit.eval()
        return self

    def preprocess(self, img: Tensor) -> Tensor:
        """(B, 3, H, W) in [0, 1] -> resized and normalized with the backbone's own statistics"""
        if tuple(img.shape[-2:]) != self.input_hw:
            img = F.interpolate(img, size=self.input_hw, mode="bilinear", align_corners=False, antialias=True)
        return (img - self.mean) / self.std

    def patch_tokens(self, img: Tensor) -> Tensor:
        """(B, 3, H, W) in [0, 1] -> (B, N, C) patch tokens, without CLS and register tokens"""
        x = self.preprocess(img)
        kw = {"interpolate_pos_encoding": True} if self.family == "siglip" else {}
        out = self.vit(pixel_values=x, **kw).last_hidden_state
        return out[:, self.prefix:]

    def forward(self, img: Tensor) -> dict[str, Tensor]:
        h, w = self.input_hw[0] // self.patch, self.input_hw[1] // self.patch
        if self.frozen:
            with torch.no_grad():
                tok = self.patch_tokens(img)
        else:
            tok = self.patch_tokens(img)
        if tok.shape[1] != h * w:
            raise RuntimeError(f"{tok.shape[1]} patch tokens, expected {h}x{w}")
        return {"feature_map": tok.transpose(1, 2).reshape(tok.shape[0], -1, h, w)}


class ACTViT(ACT):
    def __init__(self, config: ACTViTConfig) -> None:
        super().__init__(config)
        if config.vision_backbone_type != "resnet18" and config.image_features:
            self.backbone = ViTBackbone(config)
            self.encoder_img_feat_input_proj = nn.Conv2d(self.backbone.out_channels, config.dim_model, kernel_size=1)


class ACTViTPolicy(ACTPolicy):
    config_class = ACTViTConfig
    name = "act_vit"

    def __init__(self, config: ACTViTConfig, **kwargs):
        super(ACTPolicy, self).__init__(config)  # PreTrainedPolicy: the model is built once, as ACTViT
        config.validate_features()
        self.config = config
        self.model = ACTViT(config)
        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)
        self.reset()
