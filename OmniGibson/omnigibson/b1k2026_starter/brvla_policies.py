"""Minimal BRVLA policies for official ``omnigibson.eval.eval`` (Step 1 Replay & Step 2 Model Eval)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch as th

from omnigibson.action_primitives.curobo import CuRoboEmbodimentSelection
from omnigibson.b1k2026_starter.brvla_decoder import (
    CHEST_LINK,
    decode_brvla_chunk,
    get_live_brvla_anchors,
    load_converted_episode,
    pack_r1pro_proprio_256,
)
from omnigibson.b1k2026_starter.motion_planner import (
    NativeMotionPlanner,
    q_to_native_action,
)
from omnigibson.eval.utils.network_utils import Packer, unpackb

logger = logging.getLogger(__name__)

# Wire camera & proprio keys expected by frozen s2_2_action_server_ws_step3922_corrected.py
HEAD_CAM_KEY = "robot_r1::robot_r1:zed_link:Camera:0::rgb"
LW_CAM_KEY = "robot_r1::robot_r1:left_realsense_link:Camera:0::rgb"
RW_CAM_KEY = "robot_r1::robot_r1:right_realsense_link:Camera:0::rgb"
PROPRIO_KEY = "robot_r1::proprio"


def _build_fast_ik_planner(robot, device: str = "cuda:0") -> NativeMotionPlanner:
    """Create a fast continuous-tracking ARM+torso CuRobo IK planner (no CUDA graph)."""
    return NativeMotionPlanner(
        robot=robot,
        device=device,
        embodiments=(CuRoboEmbodimentSelection.ARM,),
        extra_link_names=[CHEST_LINK],
        use_cuda_graph=False,
        batch_size=1,
        motion_cfg_kwargs={
            "num_ik_seeds": 24,
            "num_batch_ik_seeds": 24,
            "ik_opt_iters": 80,
            "self_collision_check": False,
        },
        collision_activation_distance=0.005,
    )


def _pose_pos_errors(robot, target_mats: Dict[str, np.ndarray]) -> Dict[str, float]:
    live = get_live_brvla_anchors(robot)
    return {
        k: float(np.linalg.norm(live[k][:3, 3] - target_mats[k][:3, 3]))
        for k in ("left", "right", "chest")
        if k in target_mats
    }


def _summary_stats(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


class BRVLAReplayPolicy:
    """Step 1: BRVLA converted-data replay policy running inside official ``BatchedEvaluator``."""

    def __init__(
        self,
        converted_dir: str,
        *,
        device: str = "cuda:0",
        metrics_output_path: Optional[str] = None,
    ) -> None:
        self.converted_dir = str(converted_dir)
        self.device = device
        self.metrics_output_path = metrics_output_path
        self.episode = load_converted_episode(self.converted_dir)
        self.robot = None
        self.planner: Optional[NativeMotionPlanner] = None
        self.step_idx = 0
        self.ik_ok = 0
        self.ik_fail = 0
        self.step_ms: List[float] = []
        self.errors: Dict[str, List[float]] = {"left": [], "right": [], "chest": []}
        self._prev_targets: Optional[Dict[str, np.ndarray]] = None

    def bind_evaluator(self, evaluator) -> None:
        self.robot = evaluator.instance_eval_states[0].env_accessor.robot

    def reset(self) -> None:
        if self.step_idx > 0:
            self.write_metrics()
        self.step_idx = 0
        self.ik_ok = 0
        self.ik_fail = 0
        self.step_ms.clear()
        for v in self.errors.values():
            v.clear()
        self._prev_targets = None

    def _ensure_planner(self) -> NativeMotionPlanner:
        if self.robot is None:
            raise RuntimeError("BRVLAReplayPolicy.bind_evaluator() was not called")
        if self.planner is None:
            self.planner = _build_fast_ik_planner(self.robot, device=self.device)
        return self.planner

    def summary(self) -> Dict[str, Any]:
        total = self.ik_ok + self.ik_fail
        return {
            "converted_dir": self.converted_dir,
            "episode_length": self.episode["length"],
            "steps_executed": self.step_idx,
            "ik_ok": self.ik_ok,
            "ik_fail": self.ik_fail,
            "ik_success_rate": float(self.ik_ok / total) if total else 0.0,
            "mean_step_ms": float(np.mean(self.step_ms)) if self.step_ms else 0.0,
            "tracking_pos_error_m": {k: _summary_stats(v) for k, v in self.errors.items()},
        }

    def write_metrics(self) -> None:
        if not self.metrics_output_path:
            return
        out = Path(self.metrics_output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.summary(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def forward(self, obs: dict, *args, **kwargs) -> th.Tensor:
        planner = self._ensure_planner()
        t0 = time.perf_counter()
        robot = self.robot

        # Measure achieved tracking error against the PREVIOUS step's commanded target
        if self._prev_targets is not None:
            errs = _pose_pos_errors(robot, self._prev_targets)
            for k, val in errs.items():
                self.errors[k].append(val)

        idx = min(self.step_idx, self.episode["length"] - 1)
        t_left = self.episode["target_matrices"]["left"][idx]
        t_right = self.episode["target_matrices"]["right"][idx]
        t_chest = self.episode["target_matrices"]["chest"][idx]
        base_vel = self.episode["base_vel"][idx]
        g_widths = self.episode["gripper_widths"][idx]

        cur_q = robot.get_joint_positions().detach().cpu().to(th.float32)
        target_links = {
            robot.eef_link_names["left"]: t_left,
            robot.eef_link_names["right"]: t_right,
            CHEST_LINK: t_chest,
        }
        ok, q_sol = planner.solve_ik(
            target_links,
            frame="base_link",
            emb_sel=CuRoboEmbodimentSelection.ARM,
            seed_q=cur_q,
            world_collision_check=False,
            update_obstacles=False,
        )
        if ok and q_sol is not None:
            self.ik_ok += 1
            q_cmd = q_sol
        else:
            self.ik_fail += 1
            q_cmd = cur_q

        action = q_to_native_action(
            robot,
            q_cmd,
            base_vel=base_vel,
            gripper_widths={"left": float(g_widths[0]), "right": float(g_widths[1])},
            dt=self.episode["dt"],
            current_q=cur_q,
        )
        self._prev_targets = {"left": t_left, "right": t_right, "chest": t_chest}
        self.step_idx += 1
        self.step_ms.append((time.perf_counter() - t0) * 1000.0)
        if self.step_idx % 50 == 0 or self.step_idx == self.episode["length"]:
            self.write_metrics()
            s = self.summary()
            logger.info(
                f"[brvla_replay] step={self.step_idx}/{self.episode['length']} "
                f"ik_ok={self.ik_ok} ms={s['mean_step_ms']:.1f} "
                f"left_p95={s['tracking_pos_error_m']['left']['p95']:.4f}m "
                f"right_p95={s['tracking_pos_error_m']['right']['p95']:.4f}m"
            )
        return action.unsqueeze(0)


class BRVLAWebsocketPolicy:
    """Step 2: Frozen BRVLA model websocket client wired to official ``omnigibson.eval.eval``."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 28660,
        *,
        chunk_horizon: int = 32,
        device: str = "cuda:0",
    ) -> None:
        self.host = host
        self.port = int(port)
        self.chunk_horizon = int(chunk_horizon)
        self.device = device
        self.robot = None
        self.planner: Optional[NativeMotionPlanner] = None
        self._ws = None
        self._packer = Packer()
        self._server_metadata: Dict[str, Any] = {}
        self._decoded_chunk: Optional[Dict[str, Any]] = None
        self._chunk_step = 0
        self._chunk_len = 0
        self.total_steps = 0
        self.ws_queries = 0
        self.ik_ok = 0
        self.ik_fail = 0

    def bind_evaluator(self, evaluator) -> None:
        self.robot = evaluator.instance_eval_states[0].env_accessor.robot

    def _connect(self):
        if self._ws is not None:
            return self._ws
        import websockets.sync.client as ws_sync

        uri = f"ws://{self.host}:{self.port}"
        logger.info(f"[brvla_ws] connecting to {uri}")
        self._ws = ws_sync.connect(uri, compression=None, max_size=None)
        raw_meta = self._ws.recv()
        self._server_metadata = unpackb(raw_meta, strict_map_key=False)
        logger.info(f"[brvla_ws] connected, server metadata={self._server_metadata}")
        return self._ws

    def _ensure_planner(self) -> NativeMotionPlanner:
        if self.robot is None:
            raise RuntimeError("BRVLAWebsocketPolicy.bind_evaluator() was not called")
        if self.planner is None:
            self.planner = _build_fast_ik_planner(self.robot, device=self.device)
        return self.planner

    def reset(self) -> None:
        self._decoded_chunk = None
        self._chunk_step = 0
        self._chunk_len = 0
        ws = self._connect()
        ws.send(self._packer.pack({"reset": True}))

    @staticmethod
    def _extract_rgb_uint8(obs: dict, target_key: str, role_hint: str) -> np.ndarray:
        val = obs.get(target_key)
        if val is None:
            # Fallback match if robot name differs in custom config
            for k, v in obs.items():
                if k.endswith("::rgb") and role_hint in k:
                    val = v
                    break
        if val is None:
            raise KeyError(f"Missing camera obs {target_key!r} (available: {list(obs.keys())})")
        arr = val.detach().cpu().numpy() if isinstance(val, th.Tensor) else np.asarray(val)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        return np.ascontiguousarray(arr, dtype=np.uint8)

    def _query_chunk(self, obs: dict) -> Dict[str, Any]:
        ws = self._connect()
        payload = {
            HEAD_CAM_KEY: self._extract_rgb_uint8(obs, HEAD_CAM_KEY, "zed_link"),
            LW_CAM_KEY: self._extract_rgb_uint8(obs, LW_CAM_KEY, "left_realsense_link"),
            RW_CAM_KEY: self._extract_rgb_uint8(obs, RW_CAM_KEY, "right_realsense_link"),
            PROPRIO_KEY: pack_r1pro_proprio_256(self.robot),
            "need_new_action": True,
        }
        ws.send(self._packer.pack(payload))
        resp = unpackb(ws.recv(), strict_map_key=False)
        if isinstance(resp, str):
            raise RuntimeError(f"BRVLA server returned error:\n{resp}")
        chunk = resp.get("action_chunk")
        if chunk is None:
            chunk = np.asarray(resp["action"], dtype=np.float32).reshape(-1, 23)
        else:
            chunk = np.asarray(chunk, dtype=np.float32)
            if chunk.ndim == 3:
                chunk = chunk[0]
        self.ws_queries += 1
        anchors = get_live_brvla_anchors(self.robot)
        horizon = min(self.chunk_horizon, len(chunk))
        decoded = decode_brvla_chunk(
            chunk[:horizon],
            anchors,
            representation="chunk_cumulative",
            gripper_normalized=True,
        )
        self._decoded_chunk = decoded
        self._chunk_step = 0
        self._chunk_len = horizon
        return decoded

    def forward(self, obs: dict, *args, **kwargs) -> th.Tensor:
        planner = self._ensure_planner()
        robot = self.robot
        if self._decoded_chunk is None or self._chunk_step >= self._chunk_len:
            self._query_chunk(obs)

        k = self._chunk_step
        self._chunk_step += 1
        self.total_steps += 1

        t_left = self._decoded_chunk["target_matrices"]["left"][k]
        t_right = self._decoded_chunk["target_matrices"]["right"][k]
        t_chest = self._decoded_chunk["target_matrices"]["chest"][k]
        base_vel = self._decoded_chunk["base_vel"][k]
        g_widths = self._decoded_chunk["gripper_widths"][k]

        cur_q = robot.get_joint_positions().detach().cpu().to(th.float32)
        target_links = {
            robot.eef_link_names["left"]: t_left,
            robot.eef_link_names["right"]: t_right,
            CHEST_LINK: t_chest,
        }
        ok, q_sol = planner.solve_ik(
            target_links,
            frame="base_link",
            emb_sel=CuRoboEmbodimentSelection.ARM,
            seed_q=cur_q,
            world_collision_check=False,
            update_obstacles=False,
        )
        if ok and q_sol is not None:
            self.ik_ok += 1
            q_cmd = q_sol
        else:
            self.ik_fail += 1
            q_cmd = cur_q

        action = q_to_native_action(
            robot,
            q_cmd,
            base_vel=base_vel,
            gripper_widths={"left": float(g_widths[0]), "right": float(g_widths[1])},
            dt=self._decoded_chunk["dt"],
            current_q=cur_q,
        )
        if self.total_steps % 50 == 0:
            logger.info(
                f"[brvla_ws] step={self.total_steps} ws_queries={self.ws_queries} "
                f"ik_ok={self.ik_ok} ik_fail={self.ik_fail}"
            )
        return action.unsqueeze(0)
