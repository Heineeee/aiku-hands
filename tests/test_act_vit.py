"""ACT with a ViT backbone (src/aiku_hands/policies/act_vit): the properties the DINO experiment relies on.

Tiny randomly initialised backbones (built from a small HF config, as when a checkpoint is loaded) keep the tests
offline and fast; the real weights are exercised by the 200-step smoke run."""

from __future__ import annotations

import json

import pytest
import torch

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature

from aiku_hands.policies.act_vit.configuration_act_vit import ACTViTConfig
from aiku_hands.policies.act_vit.modeling_act_vit import ACTViTPolicy
from aiku_hands.policies.act_vit.processor_act_vit import make_act_vit_pre_post_processors

H, W, CHUNK = 480, 640, 10


def tiny_hf_config(family: str) -> str:
    if family == "dinov2_vits14":
        from transformers import Dinov2Config

        c = Dinov2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, patch_size=14, image_size=518)
    elif family == "dinov3_vits16":
        from transformers import DINOv3ViTConfig

        c = DINOv3ViTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                            patch_size=16, num_register_tokens=4)
    else:
        from transformers import SiglipVisionConfig

        c = SiglipVisionConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                               patch_size=16, image_size=224)
    return c.to_json_string(use_diff=False)


def make(backbone: str = "dinov2_vits14", **over) -> ACTViTPolicy:
    cfg = ACTViTConfig(
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (6,)),
                        "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, H, W)),
                        "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, H, W))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
        chunk_size=CHUNK, n_action_steps=5, dim_model=64, n_heads=4, dim_feedforward=128, n_encoder_layers=1,
        n_vae_encoder_layers=1, dropout=0.0, device="cpu", vision_backbone_type=backbone,
        backbone_hf_config=tiny_hf_config(backbone), **over)
    return ACTViTPolicy(cfg)


def batch(seed: int = 0, b: int = 2) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"observation.state": torch.randn(b, 6, generator=g),
            "observation.images.front": torch.rand(b, 3, H, W, generator=g),
            "observation.images.wrist": torch.rand(b, 3, H, W, generator=g),
            "action": torch.randn(b, CHUNK, 6, generator=g), "action_is_pad": torch.zeros(b, CHUNK, dtype=torch.bool)}


@pytest.mark.parametrize("backbone", ["dinov2_vits14", "dinov3_vits16", "siglip_b16"])
def test_each_camera_gives_300_tokens_on_a_15x20_grid(backbone):
    policy = make(backbone).eval()
    fmap = policy.model.backbone(batch()["observation.images.front"])["feature_map"]
    assert fmap.shape == (2, 32, 15, 20)
    seen = {}
    policy.model.encoder.register_forward_pre_hook(lambda m, args: seen.update(n=args[0].shape[0]))
    policy.predict_action_chunk(batch())
    assert seen["n"] == 2 + 2 * 300  # latent, joints, 300 image tokens per camera (as ResNet18 layer4 on 480x640)


def test_register_and_cls_tokens_are_dropped():
    from aiku_hands.policies.act_vit.configuration_act_vit import BACKBONES

    assert BACKBONES["dinov2_vits14"]["prefix"] == 1 and BACKBONES["dinov3_vits16"]["prefix"] == 5
    policy = make("dinov3_vits16").eval()
    bb = policy.model.backbone
    x = batch()["observation.images.front"]
    full = bb.vit(pixel_values=bb.preprocess(x)).last_hidden_state
    assert full.shape[1] == 5 + 300 and torch.equal(bb.patch_tokens(x), full[:, 5:])


def test_images_are_normalized_once_by_the_backbone():
    policy = make()
    assert policy.config.normalization_mapping["VISUAL"] == NormalizationMode.IDENTITY
    stats = {"observation.images.front": {"mean": torch.full((3, 1, 1), 0.3), "std": torch.full((3, 1, 1), 0.2)},
             "observation.images.wrist": {"mean": torch.full((3, 1, 1), 0.3), "std": torch.full((3, 1, 1), 0.2)},
             "observation.state": {"mean": torch.zeros(6), "std": torch.ones(6)},
             "action": {"mean": torch.zeros(6), "std": torch.ones(6)}}
    pre, _ = make_act_vit_pre_post_processors(policy.config, stats)
    b = batch()
    out = pre({k: v for k, v in b.items() if k.startswith("observation")})
    assert torch.equal(out["observation.images.front"], b["observation.images.front"])  # untouched by the pipeline
    bb = policy.model.backbone  # ... and normalized with ImageNet statistics inside the wrapper
    x = torch.full((1, 3, 210, 280), 0.485)
    assert bb.preprocess(x)[0, 0].abs().max() < 1e-6


def test_resnet18_type_is_plain_act():
    cfg = ACTViTConfig(vision_backbone_type="resnet18", pretrained_backbone_weights=None)
    assert cfg.normalization_mapping["VISUAL"] == NormalizationMode.MEAN_STD


def test_frozen_backbone_gets_no_gradient_and_stays_in_eval():
    policy = make(freeze_backbone=True).train()
    assert not policy.model.backbone.vit.training
    loss, _ = policy(batch())
    loss.backward()
    assert all(p.grad is None and not p.requires_grad for p in policy.model.backbone.parameters())
    assert policy.model.encoder_img_feat_input_proj.weight.grad is not None
    groups = policy.get_optim_params()
    trainable = sum(p.numel() for g in groups for p in g["params"])
    assert trainable == sum(p.numel() for p in policy.parameters() if p.requires_grad)


def test_finetuned_backbone_trains_and_has_no_dropout():
    policy = make(freeze_backbone=False)
    x = batch()["observation.images.front"]
    policy.train()
    a = policy.model.backbone(x)["feature_map"]
    policy.eval()
    b = policy.model.backbone(x)["feature_map"]
    assert torch.allclose(a, b, atol=1e-6)  # no dropout / drop path in the backbone
    policy.train()
    loss, _ = policy(batch())
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.model.backbone.parameters())


def test_checkpoint_round_trip_needs_no_download(tmp_path, monkeypatch):
    policy = make().eval()
    policy.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["type"] == "act_vit" and json.loads(saved["backbone_hf_config"])["model_type"] == "dinov2"

    def no_download(*a, **k):
        raise AssertionError("tried to fetch pretrained weights")

    import transformers

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", no_download)
    from lerobot.configs.policies import PreTrainedConfig

    loaded = ACTViTPolicy.from_pretrained(tmp_path, config=PreTrainedConfig.from_pretrained(tmp_path)).eval()
    b = batch()
    assert torch.allclose(policy.predict_action_chunk(b), loaded.predict_action_chunk(b))
