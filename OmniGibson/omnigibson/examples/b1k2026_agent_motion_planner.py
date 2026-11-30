"""End-to-end GPU verification for Step 3: Agent Motion Planner wiring on B1K 2026.

Exercises the shared ``omnigibson.b1k2026_starter.NativeMotionPlanner`` on a real B1K 2026
``picking_up_trash`` scene with the official ``omnigibson/eval/r1pro.yaml`` controller profile:
  1. ``ARM`` collision-free motion plan with live scene obstacles (``update_obstacles=True``)
  2. ``DEFAULT`` whole-body (base + torso + arm) collision-free motion plan with scene obstacles
  3. Closed-loop execution via ``q_to_native_action`` (``ControllerView`` + ``MultiFingerGripperController``)
  4. Writes decodable MP4 video and JSON verification report.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import av
import numpy as np
import torch as th
from omegaconf import OmegaConf

import omnigibson as og
from omnigibson.action_primitives.curobo import CuRoboEmbodimentSelection
from omnigibson.b1k2026_starter import NativeMotionPlanner, q_to_native_action
from gello.utils.og_teleop_utils import load_available_tasks
from omnigibson.eval.evaluator import DEFAULT_ROBOT_CONFIG_PATH
from omnigibson.eval.utils.eval_utils import (
    TASK_NAMES_TO_ROOMS,
    generate_basic_environment_config,
)
from omnigibson.macros import gm
import omnigibson.utils.transform_utils as T


def _pose_mat(link) -> th.Tensor:
    pos, quat = link.get_position_orientation()
    return T.pose2mat((pos.detach().cpu().float(), quat.detach().cpu().float()))


def _capture_head_frame(robot) -> np.ndarray:
    obs, _ = robot.get_obs()
    for k, v in obs.items():
        if "zed_link" in k and isinstance(v, dict) and "rgb" in v:
            img = v["rgb"]
            arr = img.detach().cpu().numpy() if isinstance(img, th.Tensor) else np.asarray(img)
            return np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
    raise RuntimeError(f"Head camera rgb not found in robot obs keys: {list(obs.keys())}")


def _write_mp4(frames: list[np.ndarray], path: Path, fps: int = 30) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), mode="w")
    h, w, _ = frames[0].shape
    stream = container.add_stream("libx264", rate=fps)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    for f in frames:
        frame = av.VideoFrame.from_ndarray(f, format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-name", default="picking_up_trash")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gm.HEADLESS = True
    gm.RENDER_VIEWER_CAMERA = False

    available_tasks = load_available_tasks()
    task_cfg = available_tasks[args.task_name][0]
    cfg = generate_basic_environment_config(task_name=args.task_name, task_cfg=task_cfg)
    cfg["scene"]["load_room_instances"] = TASK_NAMES_TO_ROOMS[args.task_name]

    robot_cfg = OmegaConf.to_container(OmegaConf.load(DEFAULT_ROBOT_CONFIG_PATH), resolve=True)
    robot_cfg.pop("eval", None)
    robot_cfg["position"] = task_cfg["robot_start_position"]
    robot_cfg["orientation"] = task_cfg["robot_start_orientation"]
    robot_cfg["obs_modalities"] = ["proprio", "rgb"]
    robot_cfg.setdefault("sensor_config", {})["zed_link:Camera:0"] = {
        "sensor_kwargs": {"image_height": 256, "image_width": 256}
    }
    cfg["robots"] = [robot_cfg]
    cfg["task"]["include_obs"] = False

    t_start = time.perf_counter()
    env = og.Environment(configs=cfg)
    env.reset()
    is_batched = isinstance(env.robots[0], (list, tuple))
    robot = env.robots[0][0] if is_batched else env.robots[0]
    def _step_env(act):
        env.step(act.unsqueeze(0) if is_batched else act, n_render_iterations=1)

    # Step 1: Initialize shared NativeMotionPlanner with ARM + DEFAULT embodiments
    t_mp = time.perf_counter()
    planner = NativeMotionPlanner(
        robot=robot,
        device="cuda:0",
        embodiments=(CuRoboEmbodimentSelection.ARM, CuRoboEmbodimentSelection.DEFAULT),
        use_cuda_graph=False,
        batch_size=2,
        collision_activation_distance=0.005,
    )
    planner_init_s = time.perf_counter() - t_mp
    print(f"[step3] NativeMotionPlanner initialized in {planner_init_s:.2f}s")

    frames = [_capture_head_frame(robot)]
    report = {
        "task_name": args.task_name,
        "robot_model": robot.model,
        "action_dim": int(robot.action_dim),
        "planner_init_s": round(planner_init_s, 3),
        "plans": [],
    }

    left_link = robot.eef_link_names["left"]
    right_link = robot.eef_link_names["right"]

    # --- Plan 1: ARM embodiment collision-free bimanual target in base_link frame ---
    base_mat = _pose_mat(robot.links["base_link"])
    base_inv = T.pose_inv(base_mat)
    l_local = base_inv @ _pose_mat(robot.links[left_link])
    r_local = base_inv @ _pose_mat(robot.links[right_link])

    l_goal1 = l_local.clone()
    l_goal1[:3, 3] += th.tensor([0.15, 0.05, 0.18])
    r_goal1 = r_local.clone()
    r_goal1[:3, 3] += th.tensor([0.15, -0.05, 0.18])

    t0 = time.perf_counter()
    plan1 = planner.plan_motion(
        {left_link: l_goal1, right_link: r_goal1},
        frame="base_link",
        emb_sel=CuRoboEmbodimentSelection.ARM,
        update_obstacles=True,
        max_attempts=10,
        timeout=15.0,
        enable_finetune_trajopt=True,
    )
    plan1_s = time.perf_counter() - t0
    print(f"[step3] Plan 1 (ARM): success={plan1.success} waypoints={plan1.num_waypoints} time={plan1_s:.2f}s")
    assert plan1.success, "ARM collision-free motion plan failed"

    for i in range(plan1.num_waypoints):
        act = q_to_native_action(robot, plan1.q_traj[i], gripper_widths={"left": 0.05, "right": 0.05}, dt=plan1.dt)
        _step_env(act)
        frames.append(_capture_head_frame(robot))
    for _ in range(15):
        act = q_to_native_action(robot, plan1.q_traj[-1], gripper_widths={"left": 0.05, "right": 0.05}, dt=plan1.dt)
        _step_env(act)
        frames.append(_capture_head_frame(robot))

    base_inv_after1 = T.pose_inv(_pose_mat(robot.links["base_link"]))
    l_after1 = base_inv_after1 @ _pose_mat(robot.links[left_link])
    r_after1 = base_inv_after1 @ _pose_mat(robot.links[right_link])
    l_err1 = float(th.linalg.norm(l_after1[:3, 3] - l_goal1[:3, 3]).item())
    r_err1 = float(th.linalg.norm(r_after1[:3, 3] - r_goal1[:3, 3]).item())
    print(f"[step3] Plan 1 achieved pos err: left={l_err1:.4f}m right={r_err1:.4f}m")
    report["plans"].append({
        "name": "arm_bimanual_collision_free",
        "embodiment": "ARM",
        "success": True,
        "plan_time_s": round(plan1_s, 3),
        "num_waypoints": plan1.num_waypoints,
        "left_pos_err_m": round(l_err1, 5),
        "right_pos_err_m": round(r_err1, 5),
    })

    # --- Plan 2: DEFAULT whole-body (base + torso + arm) collision-free plan in world frame ---
    base_pos_before2 = robot.get_position_orientation()[0].detach().cpu().clone()
    l_world2 = _pose_mat(robot.links[left_link])
    r_world2 = _pose_mat(robot.links[right_link])
    # Shift target forward in robot's +X direction by 0.25m in world frame (requires base + arm coordination)
    forward_w = _pose_mat(robot.links["base_link"])[:3, 0]
    l_world2[:3, 3] += 0.25 * forward_w
    r_world2[:3, 3] += 0.25 * forward_w

    t0 = time.perf_counter()
    plan2 = planner.plan_motion(
        {left_link: l_world2, right_link: r_world2},
        frame="world",
        emb_sel=CuRoboEmbodimentSelection.DEFAULT,
        update_obstacles=True,
        max_attempts=10,
        timeout=15.0,
        enable_finetune_trajopt=True,
    )
    plan2_s = time.perf_counter() - t0
    print(f"[step3] Plan 2 (DEFAULT whole-body): success={plan2.success} waypoints={plan2.num_waypoints} time={plan2_s:.2f}s")
    assert plan2.success, "DEFAULT whole-body collision-free motion plan failed"

    for i in range(plan2.num_waypoints):
        act = q_to_native_action(robot, plan2.q_traj[i], gripper_widths={"left": 0.0, "right": 0.0}, dt=plan2.dt)
        _step_env(act)
        frames.append(_capture_head_frame(robot))
    for _ in range(20):
        act = q_to_native_action(robot, plan2.q_traj[-1], gripper_widths={"left": 0.0, "right": 0.0}, dt=plan2.dt)
        _step_env(act)
        frames.append(_capture_head_frame(robot))

    base_pos_after2 = robot.get_position_orientation()[0].detach().cpu().clone()
    base_disp = float(th.linalg.norm(base_pos_after2[:2] - base_pos_before2[:2]).item())
    l_err2 = float(th.linalg.norm(_pose_mat(robot.links[left_link])[:3, 3] - l_world2[:3, 3]).item())
    r_err2 = float(th.linalg.norm(_pose_mat(robot.links[right_link])[:3, 3] - r_world2[:3, 3]).item())
    print(f"[step3] Plan 2 achieved: base_disp={base_disp:.4f}m left_err={l_err2:.4f}m right_err={r_err2:.4f}m")
    report["plans"].append({
        "name": "whole_body_collision_free_with_gripper_close",
        "embodiment": "DEFAULT",
        "success": True,
        "plan_time_s": round(plan2_s, 3),
        "num_waypoints": plan2.num_waypoints,
        "base_displacement_m": round(base_disp, 5),
        "left_pos_err_m": round(l_err2, 5),
        "right_pos_err_m": round(r_err2, 5),
    })

    video_path = out_dir / "agent_motion_planner_verify.mp4"
    _write_mp4(frames, video_path, fps=30)
    report["video_path"] = str(video_path)
    report["video_frames"] = len(frames)
    report["total_wall_s"] = round(time.perf_counter() - t_start, 2)

    report_path = out_dir / "agent_motion_planner_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[step3] VERIFICATION_PASSED:", json.dumps(report))
    og.shutdown()


if __name__ == "__main__":
    main()
