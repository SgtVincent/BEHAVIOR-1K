"""Shared native CuRobo motion planner & ControllerView action bridge for B1K 2026.

Used by all three deliverables:
  1. BRVLA converted-data replay (30 Hz multi-link IK via ``solve_ik``)
  2. BRVLA frozen-model full episode eval on ``omnigibson.eval.eval`` (``solve_ik``)
  3. Agent motion planner wiring (collision-free whole-body / arm planning via ``plan_motion``)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch as th

from omnigibson.action_primitives.curobo import (
    CuRoboEmbodimentSelection,
    CuRoboMotionGenerator,
)
from omnigibson.controllers import (
    ControllerView,
    HolonomicBaseJointController,
    JointController,
    MultiFingerGripperController,
    NullJointController,
)
import omnigibson.utils.transform_utils as T
def _wrap_angle(angle: th.Tensor) -> th.Tensor:
    return th.atan2(th.sin(angle), th.cos(angle))


def _clamp_to_limits(cmd: th.Tensor, limits) -> th.Tensor:
    if limits is None:
        return cmd
    lo = th.as_tensor(limits[0], dtype=cmd.dtype, device=cmd.device)
    hi = th.as_tensor(limits[1], dtype=cmd.dtype, device=cmd.device)
    return th.clamp(cmd, min=lo, max=hi)


def _reverse_with_clamp(group_key: str, physical_cmd: th.Tensor) -> th.Tensor:
    controller = ControllerView._controller_groups[group_key]
    out_limits = getattr(controller, "_command_output_limits", None)
    cmd = _clamp_to_limits(physical_cmd.to(dtype=th.float32), out_limits)
    raw = ControllerView.reverse_preprocess_command(group_key, cmd).to(dtype=th.float32)
    in_limits = getattr(controller, "_command_input_limits", None)
    if bool(getattr(controller, "_inverted", False)) and in_limits is not None:
        lo = th.as_tensor(in_limits[0], dtype=raw.dtype, device=raw.device)
        hi = th.as_tensor(in_limits[1], dtype=raw.dtype, device=raw.device)
        raw = hi - (raw - lo)
    return _clamp_to_limits(raw, in_limits)


def q_to_native_action(
    robot,
    q_target: th.Tensor,
    *,
    base_vel: Optional[Sequence[float]] = None,
    gripper_widths: Optional[Mapping[str, float]] = None,
    dt: Optional[float] = None,
    current_q: Optional[th.Tensor] = None,
) -> th.Tensor:
    """Convert target joint configuration + optional base velocity / gripper widths to native action.

    Unlike ``robot.q_to_action()``, this supports ``MultiFingerGripperController`` (mode ``smooth``,
    ``independent``, or ``binary``) and ``HolonomicBaseJointController`` in both ``position`` and
    ``velocity`` modes, matching ``omnigibson/eval/r1pro.yaml`` out of the box.
    """
    q = th.as_tensor(q_target, dtype=th.float32).detach().cpu().reshape(-1)
    q_cur = (
        robot.get_joint_positions().detach().cpu().to(th.float32)
        if current_q is None
        else th.as_tensor(current_q, dtype=th.float32).detach().cpu().reshape(-1)
    )

    parts: List[th.Tensor] = []
    for name, (group_key, _) in robot.controllers.items():
        if ControllerView.is_controller_type(group_key, NullJointController):
            continue

        # Check HolonomicBaseJointController BEFORE JointController (it is a subclass).
        if ControllerView.is_controller_type(group_key, HolonomicBaseJointController):
            if base_vel is not None:
                cmd = th.as_tensor(base_vel, dtype=th.float32).reshape(3)
            else:
                dof_idx = th.as_tensor(ControllerView.get_dof_idx(group_key), dtype=th.long).cpu()
                tgt_base = q[dof_idx]  # absolute [x, y, rz] in robot root frame
                base_q = q_cur[robot.base_idx]
                yaw = base_q[5]
                dx = tgt_base[0] - base_q[0]
                dy = tgt_base[1] - base_q[1]
                dyaw = _wrap_angle(tgt_base[2] - yaw)
                c, s = th.cos(yaw), th.sin(yaw)
                body_delta = th.stack([c * dx + s * dy, -s * dx + c * dy, dyaw]).to(th.float32)
                ctrl = ControllerView._controller_groups[group_key]
                motor_type = str(getattr(ctrl, "motor_type", getattr(ctrl, "_motor_type", "velocity"))).lower()
                if motor_type == "velocity":
                    step_dt = float(dt) if dt is not None else float(1.0 / 30.0)
                    cmd = body_delta / step_dt
                else:
                    cmd = body_delta
            parts.append(_reverse_with_clamp(group_key, cmd).reshape(-1))
            continue

        if ControllerView.is_controller_type(group_key, MultiFingerGripperController):
            dof_idx = th.as_tensor(ControllerView.get_dof_idx(group_key), dtype=th.long).cpu()
            side = name.replace("gripper_", "")
            ctrl = ControllerView._controller_groups[group_key]
            mode = str(getattr(ctrl, "_mode", getattr(ctrl, "mode", "smooth")))
            if gripper_widths is not None and (name in gripper_widths or side in gripper_widths):
                w = float(gripper_widths[name] if name in gripper_widths else gripper_widths[side])
                if mode == "independent":
                    cmd = th.full((len(dof_idx),), w, dtype=th.float32)
                elif mode == "binary":
                    cmd = th.tensor([1.0 if w > 0.025 else -1.0], dtype=th.float32)
                else:
                    cmd = th.tensor([w], dtype=th.float32)
            else:
                finger_q = q[dof_idx]
                if mode == "independent":
                    cmd = finger_q
                elif mode == "binary":
                    cmd = th.tensor([1.0 if float(finger_q.mean()) > 0.025 else -1.0], dtype=th.float32)
                else:
                    cmd = th.tensor([float(finger_q.mean())], dtype=th.float32)
            parts.append(_reverse_with_clamp(group_key, cmd).reshape(-1))
            continue

        if ControllerView.is_controller_type(group_key, JointController):
            dof_idx = th.as_tensor(ControllerView.get_dof_idx(group_key), dtype=th.long).cpu()
            cmd = q[dof_idx]
            if ControllerView.get_use_delta_commands(group_key):
                cmd = cmd - q_cur[dof_idx]
            parts.append(_reverse_with_clamp(group_key, cmd).reshape(-1))
            continue

        raise TypeError(f"Unsupported controller for group {name!r}: {ControllerView.get_controller_type_str(group_key)}")

    action = th.cat(parts, dim=0)
    if action.shape[0] != robot.action_dim:
        raise RuntimeError(f"Assembled action dim {action.shape[0]} != robot.action_dim {robot.action_dim}")
    return action


@dataclass
class MotionPlanResult:
    """Result of a native CuRobo motion plan ready for controller execution."""

    success: bool
    q_traj: Optional[th.Tensor]
    dt: float
    emb_sel: CuRoboEmbodimentSelection
    num_waypoints: int = 0

    def to_actions(
        self,
        robot,
        *,
        gripper_widths: Optional[Mapping[str, float]] = None,
    ) -> List[th.Tensor]:
        """Convert planned joint waypoints ``(T, D)`` into native controller action tensors."""
        if not self.success or self.q_traj is None or len(self.q_traj) == 0:
            return []
        actions: List[th.Tensor] = []
        q_prev = robot.get_joint_positions().detach().cpu().to(th.float32)
        for i in range(len(self.q_traj)):
            q_i = self.q_traj[i].detach().cpu().to(th.float32)
            actions.append(
                q_to_native_action(
                    robot,
                    q_i,
                    gripper_widths=gripper_widths,
                    dt=self.dt,
                    current_q=q_prev,
                )
            )
            q_prev = q_i
        return actions


class NativeMotionPlanner:
    """Thin shared wrapper over OmniGibson's native ``CuRoboMotionGenerator``."""

    def __init__(
        self,
        robot,
        *,
        device: str = "cuda:0",
        embodiments: Optional[Sequence[CuRoboEmbodimentSelection]] = None,
        extra_link_names: Optional[Sequence[str]] = None,
        use_cuda_graph: bool = False,
        batch_size: int = 2,
        motion_cfg_kwargs: Optional[Dict[str, Any]] = None,
        collision_activation_distance: float = 0.005,
    ) -> None:
        self.robot = robot
        self.device = device
        robot_cfg_path = robot.curobo_path
        if embodiments is not None and isinstance(robot_cfg_path, dict):
            robot_cfg_path = {emb: robot_cfg_path[emb] for emb in embodiments}

        self.generator = CuRoboMotionGenerator(
            robot=robot,
            robot_cfg_path=robot_cfg_path,
            device=device,
            motion_cfg_kwargs=motion_cfg_kwargs,
            batch_size=batch_size,
            use_cuda_graph=use_cuda_graph,
            debug=False,
            collision_activation_distance=collision_activation_distance,
            extra_link_names=list(extra_link_names) if extra_link_names is not None else None,
        )

    def _to_world_pos_quat(
        self,
        target_poses: Mapping[str, Any],
        frame: str,
    ) -> Tuple[Dict[str, th.Tensor], Dict[str, th.Tensor]]:
        if frame not in ("world", "base_link"):
            raise ValueError(f"Unsupported pose frame {frame!r}; expected 'world' or 'base_link'")

        base_mat = None
        if frame == "base_link":
            base_pos, base_quat = self.robot.links["base_link"].get_position_orientation()
            base_mat = T.pose2mat((base_pos.detach().cpu().float(), base_quat.detach().cpu().float()))

        pos_dict: Dict[str, th.Tensor] = {}
        quat_dict: Dict[str, th.Tensor] = {}
        for link_name, pose in target_poses.items():
            if isinstance(pose, tuple) and len(pose) == 2:
                p = th.as_tensor(pose[0], dtype=th.float32).reshape(3)
                q = th.as_tensor(pose[1], dtype=th.float32).reshape(4)
                mat = T.pose2mat((p, q))
            else:
                mat = th.as_tensor(np.asarray(pose, dtype=np.float32), dtype=th.float32).reshape(4, 4)
            if base_mat is not None:
                mat = base_mat @ mat
            pos_dict[link_name] = mat[:3, 3].unsqueeze(0)
            quat_dict[link_name] = T.mat2quat(mat[:3, :3]).unsqueeze(0)
        return pos_dict, quat_dict

    def solve_ik(
        self,
        target_poses: Mapping[str, Any],
        *,
        frame: str = "base_link",
        emb_sel: CuRoboEmbodimentSelection = CuRoboEmbodimentSelection.ARM,
        seed_q: Optional[th.Tensor] = None,
        world_collision_check: bool = False,
        update_obstacles: bool = False,
        accept_best_effort: bool = True,
        max_best_effort_pos_err: float = 0.05,
    ) -> Tuple[bool, Optional[th.Tensor]]:
        """Solve single-step multi-link IK via native ``CuRoboMotionGenerator(ik_only=True)``.

        When ``accept_best_effort=True`` (default for 30 Hz tracking), if no seed satisfies cuRobo's
        strict tolerance, the minimum-error finite seed within ``max_best_effort_pos_err`` metres is
        returned rather than freezing the trajectory.
        """
        target_pos, target_quat = self._to_world_pos_quat(target_poses, frame=frame)
        results = self.generator.compute_trajectories(
            target_pos=target_pos,
            target_quat=target_quat,
            is_local=False,
            initial_joint_pos=seed_q,
            enable_finetune_trajopt=False,
            return_full_result=True,
            skip_obstacle_update=not update_obstacles,
            ik_only=True,
            ik_world_collision_check=world_collision_check,
            emb_sel=emb_sel,
        )
        ik_res = results[0]
        succ_mask = ik_res.success[0]
        pos_err = ik_res.position_error[0]
        rot_err = ik_res.rotation_error[0]
        total_err = pos_err + rot_err

        if bool(succ_mask.any().item()):
            masked = total_err.masked_fill(~succ_mask, float("inf"))
            best_idx = int(masked.argmin().item())
            accepted = True
        elif accept_best_effort:
            finite = th.isfinite(pos_err) & th.isfinite(rot_err)
            if not bool(finite.any().item()):
                return False, None
            masked = total_err.masked_fill(~finite, float("inf"))
            best_idx = int(masked.argmin().item())
            accepted = float(pos_err[best_idx].item()) <= max_best_effort_pos_err
            if not accepted:
                return False, None
        else:
            return False, None

        js_best = ik_res.js_solution[0, best_idx]
        q = self.generator.path_to_joint_trajectory(js_best, get_full_js=True, emb_sel=emb_sel)
        if q.ndim == 2:
            q = q[0]
        return accepted, q.detach().cpu().to(th.float32)

    def plan_motion(
        self,
        target_poses: Mapping[str, Any],
        *,
        frame: str = "world",
        emb_sel: CuRoboEmbodimentSelection = CuRoboEmbodimentSelection.DEFAULT,
        seed_q: Optional[th.Tensor] = None,
        update_obstacles: bool = True,
        ignore_objects: Optional[Sequence[Any]] = None,
        attached_obj: Optional[Dict[str, Any]] = None,
        attached_obj_scale: Optional[Dict[str, float]] = None,
        motion_constraint: Optional[Sequence[float]] = None,
        max_attempts: int = 5,
        timeout: float = 10.0,
        enable_finetune_trajopt: bool = True,
        interpolate_max_step: Optional[float] = None,
    ) -> MotionPlanResult:
        """Plan a collision-free joint trajectory via native ``CuRoboMotionGenerator``.

        Pass ``emb_sel=CuRoboEmbodimentSelection.DEFAULT`` for unified 21-DoF whole-body
        (base + torso + dual-arm) trajectory optimization, ``motion_constraint`` for 6D
        ``PoseCostMetric`` partial-pose locking ``[qx, qy, qz, x, y, z]``, and ``attached_obj``
        to include grasped objects in collision checking.
        """
        import omnigibson as og

        dt = float(og.sim.get_sim_step_dt())
        if update_obstacles:
            self.generator.update_obstacles(ignore_objects=list(ignore_objects) if ignore_objects else None)

        target_pos, target_quat = self._to_world_pos_quat(target_poses, frame=frame)
        successes, paths = self.generator.compute_trajectories(
            target_pos=target_pos,
            target_quat=target_quat,
            is_local=False,
            initial_joint_pos=seed_q,
            max_attempts=max_attempts,
            timeout=timeout,
            enable_finetune_trajopt=enable_finetune_trajopt,
            attached_obj=attached_obj,
            attached_obj_scale=attached_obj_scale,
            motion_constraint=list(motion_constraint) if motion_constraint is not None else None,
            skip_obstacle_update=True,
            ik_only=False,
            emb_sel=emb_sel,
        )
        ok = bool(successes[0].item()) and paths[0] is not None
        if not ok:
            return MotionPlanResult(success=False, q_traj=None, dt=dt, emb_sel=emb_sel, num_waypoints=0)

        q_traj = self.generator.path_to_joint_trajectory(paths[0], get_full_js=True, emb_sel=emb_sel)
        if q_traj.ndim == 1:
            q_traj = q_traj.unsqueeze(0)
        if interpolate_max_step is not None and len(q_traj) > 1:
            q_traj = self.generator.add_linearly_interpolated_waypoints(q_traj, max_inter_dist=interpolate_max_step)
        q_traj = q_traj.detach().cpu().to(th.float32)
        return MotionPlanResult(
            success=True,
            q_traj=q_traj,
            dt=dt,
            emb_sel=emb_sel,
            num_waypoints=int(len(q_traj)),
        )

    def check_collisions(
        self,
        q_batch: th.Tensor,
        *,
        self_collision_check: bool = True,
        skip_obstacle_update: bool = True,
        attached_obj: Optional[Dict[str, Any]] = None,
        attached_obj_scale: Optional[Dict[str, float]] = None,
    ) -> th.Tensor:
        """Batch-check world & self collisions for candidate joint configs ``(N, D)``."""
        return self.generator.check_collisions(
            q_batch,
            self_collision_check=self_collision_check,
            skip_obstacle_update=skip_obstacle_update,
            attached_obj=attached_obj,
            attached_obj_scale=attached_obj_scale,
        )

    def execute_plan(
        self,
        env,
        plan: MotionPlanResult,
        *,
        gripper_widths: Optional[Mapping[str, float]] = None,
        settle_steps: int = 10,
        render: bool = True,
    ) -> Dict[str, Any]:
        """Step ``env`` along a planned collision-free trajectory using closed-loop native actions."""
        if not plan.success or plan.q_traj is None or len(plan.q_traj) == 0:
            return {"executed_steps": 0, "success": False}
        is_batched = bool(getattr(env, "robots", None) and isinstance(env.robots[0], (list, tuple)))
        steps = 0
        for i in range(len(plan.q_traj)):
            action = q_to_native_action(
                self.robot,
                plan.q_traj[i],
                gripper_widths=gripper_widths,
                dt=plan.dt,
            )
            env.step(action.unsqueeze(0) if is_batched else action, n_render_iterations=1 if render else 0)
            steps += 1
        final_q = plan.q_traj[-1]
        for _ in range(settle_steps):
            action = q_to_native_action(
                self.robot,
                final_q,
                gripper_widths=gripper_widths,
                dt=plan.dt,
            )
            env.step(action.unsqueeze(0) if is_batched else action, n_render_iterations=1 if render else 0)
            steps += 1
        return {"executed_steps": steps, "waypoints": plan.num_waypoints, "success": True}
