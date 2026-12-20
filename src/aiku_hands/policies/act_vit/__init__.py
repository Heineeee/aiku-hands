"""ACT with a ViT vision backbone ("act_vit"): lerobot 0.7.0 ACT whose ResNet18 is swapped for DINOv2 / DINOv3 / SigLIP
patch tokens on the same 15x20 grid per camera. Importing this package registers the policy type with lerobot."""

from .configuration_act_vit import ACTViTConfig

__all__ = ["ACTViTConfig"]
