#!/usr/bin/env python
"""Serve a lerobot 0.7.0 ACT checkpoint to the LeIsaac sim over TCP (see sim/act_bridge.py).

Run in a Python >= 3.12 env with lerobot==0.7.0 (NOT the leisaac conda env):

    python sim/act_policy_server.py --ckpt ~/policies/E001/070000/pretrained_model --device cuda

Inference per request: one observation -> full action chunk (chunk_size x 6, lerobot units).
The sim decides how many of those actions to execute before asking again.

--temporal_ensemble COEFF (ACT temporal ensembling, original ACT value 0.01): sets n_action_steps=1 and
answers the `act` command with ONE ensembled action per call (policy.select_action); the sim must then
query every step (rollout --policy_mode step).

--policy_class smolvla --task "<instruction>" (default: act, unchanged): loads a lerobot 0.7.0 SmolVLA checkpoint
(needs the `lerobot[smolvla]` extra) in float32. The sim still sends the dataset's cameras (front, wrist): the
camera rename map saved with the checkpoint (or --rename_map) says which policy camera each one feeds.

--policy_class goal_act: the goal-conditioned ACT of this repo (src/aiku_hands/policies/goal_act); same inputs and
answers as ACT.

--policy_class act_vit: ACT with a ViT (DINOv2 / DINOv3 / SigLIP) backbone (src/aiku_hands/policies/act_vit); same inputs
and answers as ACT. The backbone is built from the HF config saved in the checkpoint, so nothing is downloaded.

--takeover_ckpt PATH [--place_free on|strict]: a second ACT checkpoint answers after the arm has stalled, until it has put
something down; a held orange is let go of when the arm stands still with it; --place_free puts oranges down on a free
spot inside the plate (simulator only). See src/aiku_hands/inference/takeover.py. Without the flag nothing changes.

--ema: serve lerobot's averaged weights (`pretrained_model_ema`, saved next to --ckpt by `--ema.type=...` trainings).
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from act_bridge import DEFAULT_PORT, PROTOCOL_VERSION, listen, pack, unpack  # noqa: E402


def pick_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ActServer:
    def __init__(self, ckpt: Path, device: str, temporal_ensemble: float | None = None,
                 policy_class: str = "act", task: str | None = None, rename_map: dict[str, str] | None = None):
        from lerobot import __version__ as lerobot_version
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors

        if policy_class in ("goal_act", "act_vit"):  # a policy of this repo: its config type is registered before the checkpoint's config is read
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
            if policy_class == "goal_act":
                from aiku_hands.policies.goal_act.modeling_goal_act import GoalACTPolicy as repo_policy_cls
            else:
                from aiku_hands.policies.act_vit.modeling_act_vit import ACTViTPolicy as repo_policy_cls
        cfg = PreTrainedConfig.from_pretrained(ckpt)
        cfg.device = device  # checkpoint was trained on mps; override for this host
        overrides = {"device_processor": {"device": device}}
        if policy_class in ("act", "goal_act", "act_vit"):
            from lerobot.policies.act.modeling_act import ACTPolicy

            if temporal_ensemble is not None:  # must be set before the policy is built (creates the ensembler)
                cfg.temporal_ensemble_coeff = float(temporal_ensemble)
                cfg.n_action_steps = 1
            policy_cls = ACTPolicy if policy_class == "act" else repo_policy_cls
            self.policy = policy_cls.from_pretrained(ckpt, config=cfg).to(device).eval()
        else:
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
            from safetensors.torch import load_model

            if temporal_ensemble is not None or not task:
                raise ValueError("--policy_class smolvla needs --task and has no temporal ensembling")
            # float32 (repo rule): lerobot 0.7.0 builds the VLM and most of the action expert in bfloat16 (the dtype
            # in the VLM's own config), and from_pretrained would round a float32 checkpoint into them. So the empty
            # model is cast first and then filled with every weight of the checkpoint (the public VLM is not fetched).
            cfg.load_vlm_weights = False
            self.policy = SmolVLAPolicy(cfg).float()
            load_model(self.policy, str(ckpt / "model.safetensors"), strict=True)
            self.policy.to(device).eval()
            if rename_map:
                overrides["rename_observations_processor"] = {"rename_map": rename_map}
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=str(ckpt), preprocessor_overrides=overrides,
        )
        self.device = device
        self.task = task
        self.image_keys = [k for k, f in cfg.input_features.items() if f.type.name == "VISUAL"]
        self.image_shapes = {k: tuple(cfg.input_features[k].shape) for k in self.image_keys}  # (C,H,W)
        if policy_class == "smolvla":
            # The sim sends the dataset's cameras; the preprocessor renames them. A pretrained VLA can declare more
            # cameras than the dataset has, so only the policy cameras with a source are requested, and the frame
            # size is not checked (the policy resizes whatever it gets).
            renamed = next((s.rename_map for s in self.pre.steps if hasattr(s, "rename_map")), {})
            source = {policy_key: sim_key for sim_key, policy_key in renamed.items()}
            self.image_keys = [source.get(k, k) for k in self.image_keys if k in source or not source]
            self.image_shapes = {}
        self.info = {
            "protocol": PROTOCOL_VERSION, "ckpt": str(ckpt), "lerobot": lerobot_version, "device": device,
            "image_keys": self.image_keys, "chunk_size": cfg.chunk_size, "n_action_steps": cfg.n_action_steps,
            "state_dim": cfg.input_features["observation.state"].shape[0],
            "temporal_ensemble": temporal_ensemble, "mode": "step" if temporal_ensemble is not None else "chunk",
        }

    def reset(self) -> None:
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def _batch(self, state: np.ndarray, images: dict[str, np.ndarray]):
        obs = {"observation.state": torch.from_numpy(state.astype(np.float32))}
        for key in self.image_keys:
            cam = key.split(".")[-1]  # observation.images.front -> front
            if cam not in images:
                raise KeyError(f"missing camera {cam!r}; got {sorted(images)}")
            img = images[cam]
            if key in self.image_shapes:
                c, h, w = self.image_shapes[key]
                if img.shape != (h, w, c):
                    raise ValueError(f"{cam}: expected HWC {(h, w, c)}, got {img.shape}")
            # training saw float32 CHW in [0,1] (decoded video); normalizer applies ImageNet mean/std
            obs[key] = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0)
        if self.task is not None:
            obs["task"] = self.task
        return self.pre(obs)

    @torch.no_grad()
    def act(self, state: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        """One action per call: temporal ensemble if enabled, else the action queue (n_action_steps)."""
        action = self.policy.select_action(self._batch(state, images))  # (1, 6), normalized
        return self.post(action)[0].float().numpy()

    @torch.no_grad()
    def infer(self, state: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        batch = self._batch(state, images)
        chunk = self.policy.predict_action_chunk(batch)  # (1, chunk, 6), normalized
        chunk = self.post(chunk)  # unnormalized, cpu
        return chunk[0].float().numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path, help=".../checkpoints/<step>/pretrained_model")
    ap.add_argument("--device", default="auto", help="cuda | mps | cpu | auto")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 only on a trusted network (Tailscale)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--temporal_ensemble", type=float, default=None, help="ACT temporal ensembling coeff (0.01)")
    ap.add_argument("--policy_class", default="act", choices=["act", "smolvla", "goal_act", "act_vit"], help="checkpoint type")
    ap.add_argument("--task", default=None, help="language instruction (required by --policy_class smolvla)")
    ap.add_argument("--rename_map", type=json.loads, default=None,
                    help='smolvla: JSON {sim camera key: policy camera key}; default = the map saved with the checkpoint')
    ap.add_argument("--ema", action="store_true", help="load the averaged weights saved next to --ckpt")
    ap.add_argument("--takeover_ckpt", type=Path, default=None, help="second ACT checkpoint, answers after a stall")
    ap.add_argument("--place_free", default="off", choices=["off", "on", "strict"],
                    help="with --takeover_ckpt: put oranges down on a free spot (strict: not when re-trying beside the plate)")
    a = ap.parse_args()
    if a.place_free != "off" and a.takeover_ckpt is None:
        ap.error("--place_free needs --takeover_ckpt")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ckpt = a.ckpt.expanduser()
    if a.ema:
        ckpt = ckpt.with_name(ckpt.name + "_ema")
    srv = ActServer(ckpt, pick_device(a.device), a.temporal_ensemble,
                    a.policy_class, a.task, a.rename_map)
    if a.takeover_ckpt is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from aiku_hands.inference.takeover import Takeover

        srv = Takeover(srv, ActServer(a.takeover_ckpt.expanduser(), pick_device(a.device)), a.place_free)
    logging.info("loaded %s", srv.info)
    with listen(a.host, a.port) as lst:
        logging.info("listening on %s:%d", a.host, a.port)
        while True:
            conn = lst.accept()
            logging.info("client connected: %s", lst.last_accepted)
            n, t_sum = 0, 0.0
            try:
                while True:
                    msg = conn.recv()
                    cmd = msg.get("cmd")
                    try:
                        if cmd == "hello":
                            conn.send(srv.info)
                        elif cmd == "reset":
                            srv.reset()
                            conn.send({"ok": True})
                        elif cmd == "infer":
                            t0 = time.perf_counter()
                            act = srv.infer(unpack(msg["state"]), {k: unpack(v) for k, v in msg["images"].items()})
                            dt = (time.perf_counter() - t0) * 1000
                            n, t_sum = n + 1, t_sum + dt
                            conn.send({"actions": pack(act.astype(np.float32)), "infer_ms": dt})
                        elif cmd == "act":
                            t0 = time.perf_counter()
                            act = srv.act(unpack(msg["state"]), {k: unpack(v) for k, v in msg["images"].items()})
                            dt = (time.perf_counter() - t0) * 1000
                            n, t_sum = n + 1, t_sum + dt
                            conn.send({"action": pack(act.astype(np.float32)), "infer_ms": dt})
                        elif cmd == "bye":
                            break
                        else:
                            conn.send({"error": f"unknown cmd {cmd!r}"})
                    except Exception as e:  # report to client, keep serving
                        logging.exception("request failed")
                        conn.send({"error": f"{type(e).__name__}: {e}"})
            except (EOFError, ConnectionResetError):
                pass
            finally:
                conn.close()
                logging.info("client disconnected (%d inferences, mean %.1f ms)", n, t_sum / max(n, 1))


if __name__ == "__main__":
    sys.exit(main())
