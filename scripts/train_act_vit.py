#!/usr/bin/env python
"""lerobot-train for ACT with a ViT backbone (src/aiku_hands/policies/act_vit).

    python scripts/train_act_vit.py --policy.type=act_vit --policy.vision_backbone_type=dinov2_vits14 \
        [--policy.freeze_backbone=true] <lerobot-train args>

Importing the package registers the policy type `act_vit`; lerobot then finds the policy and its processors by naming
convention.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # aiku_hands, also when it is not pip-installed


def main() -> None:
    import aiku_hands.policies.act_vit  # noqa: F401  (registers the policy type)
    import lerobot.scripts.lerobot_train as lerobot_train

    lerobot_train.main()


if __name__ == "__main__":
    main()
