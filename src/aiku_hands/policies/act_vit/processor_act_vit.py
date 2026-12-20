"""Pre- and post-processing of ACT-ViT: exactly ACT's. The config maps VISUAL to IDENTITY, so images reach the policy in
[0, 1] and the backbone wrapper applies the backbone's own mean/std (no double normalization)."""

from __future__ import annotations

from lerobot.policies.act.processor_act import make_act_pre_post_processors


def make_act_vit_pre_post_processors(config, dataset_stats=None):
    return make_act_pre_post_processors(config, dataset_stats)
