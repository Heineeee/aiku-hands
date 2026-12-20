"""Configuration of ACT with a ViT backbone. Every ACT field keeps its meaning and default."""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.policies.act.configuration_act import ACTConfig

# backbone type -> (HF repo, patch size, input (H, W) that gives a 15x20 patch grid, normalization mean, std,
#                   number of non-patch tokens before the patch tokens: CLS + registers)
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
BACKBONES: dict[str, dict] = {
    "dinov2_vits14": dict(repo="facebook/dinov2-small", patch=14, hw=(210, 280), norm=IMAGENET, prefix=1, family="dinov2"),
    "dinov3_vits16": dict(repo="facebook/dinov3-vits16-pretrain-lvd1689m", patch=16, hw=(240, 320), norm=IMAGENET,
                          prefix=5, family="dinov3"),  # gated: accept the DINOv3 license on HF first
    "siglip_b16": dict(repo="google/siglip-base-patch16-224", patch=16, hw=(240, 320),
                       norm=((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), prefix=0, family="siglip"),
}


@PreTrainedConfig.register_subclass("act_vit")
@dataclass
class ACTViTConfig(ACTConfig):
    """ACT plus a ViT backbone (modeling_act_vit.py).

    vision_backbone_type  resnet18 (= plain ACT, for B0 through the same code path) or a key of BACKBONES.
    backbone_input_hw     input size the wrapper resizes each camera to (None: the table's size, a 15x20 grid).
    freeze_backbone       no gradient to the backbone, which also stays in eval mode (D2-F).
    backbone_hf_config    the backbone's HF config, filled in at the first build. A checkpoint carries it, so loading
                          one builds the backbone from it and the checkpoint's weights, with no download.
    """

    vision_backbone_type: str = "dinov2_vits14"
    backbone_input_hw: tuple[int, int] | None = None
    freeze_backbone: bool = False
    backbone_hf_config: str | None = None  # JSON of the backbone's HF config
    # images reach the policy in [0, 1]; the backbone wrapper applies the backbone's own mean/std
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    def __post_init__(self):
        super().__post_init__()
        if self.vision_backbone_type == "resnet18":
            self.normalization_mapping = dict(self.normalization_mapping, VISUAL=NormalizationMode.MEAN_STD)
            return
        if self.vision_backbone_type not in BACKBONES:
            raise ValueError(f"vision_backbone_type {self.vision_backbone_type!r} not in {['resnet18', *BACKBONES]}")
        self.pretrained_backbone_weights = None  # ACT's ResNet18 is replaced: do not fetch its ImageNet weights
        if self.backbone_input_hw is None:
            self.backbone_input_hw = BACKBONES[self.vision_backbone_type]["hw"]
        self.backbone_input_hw = tuple(int(v) for v in self.backbone_input_hw)
        patch = BACKBONES[self.vision_backbone_type]["patch"]
        if any(v % patch for v in self.backbone_input_hw):
            raise ValueError(f"backbone_input_hw {self.backbone_input_hw} is not a multiple of the patch size {patch}")
