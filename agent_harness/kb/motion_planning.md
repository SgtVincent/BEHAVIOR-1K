# Agent Motion Planning (`CuRoboMotionGenerator` + `ControllerView`)

Implementation: `OmniGibson/omnigibson/b1k2026_starter/motion_planner.py`.

## R1Pro Native CuRobo Embodiments (Active DOFs)
| Embodiment | Active DOFs | Typical Agent Use |
|---|---|---|
| `DEFAULT` | **21-DoF unified whole-body**: base `(x,y,rz)` + torso `(4)` + left arm `(7)` + right arm `(7)` | Whole-body mobile manipulation TrajOpt |
| `ARM` | **18-DoF upper-body**: torso `(4)` + left arm `(7)` + right arm `(7)` | Stationary bimanual / torso reach |
| `ARM_NO_TORSO` | **14-DoF dual-arm** | Pure arm reach with fixed torso |
| `BASE` | **3-DoF holonomic base** | Base-only navigation |

## Core Starter API
- `NativeMotionPlanner.solve_ik(target_poses, frame="base_link", emb_sel=ARM, accept_best_effort=True)`: fast single-step multi-link IK (used by BRVLA 30 Hz tracking).
- `NativeMotionPlanner.plan_motion(target_poses, frame="world", emb_sel=DEFAULT, update_obstacles=True, ignore_objects=..., attached_obj=..., motion_constraint=...)`: full collision-free cuRobo TrajOpt trajectory generation.
- `NativeMotionPlanner.check_collisions(q_batch, ...)`: batch GPU world + self-collision check for candidate configs.
- `q_to_native_action(robot, q_target, base_vel=None, gripper_widths=None, dt=...)`: converts planned joint states into native 23D actions compatible with `omnigibson/eval/r1pro.yaml` (`HolonomicBaseJointController`, `JointController`, `MultiFingerGripperController(smooth)`).

## Extending Toward MoMaGen-Style Objective Planning
Current starter provides the verified **collision-free whole-body TrajOpt + collision checker + controller bridge** (`DEFAULT` 21-DoF). To add MoMaGen-style task-level objective optimization on top without bloating core code:
1. **Candidate sampling + scoring** (outside cuRobo): sample grasp/place/base poses scored by reachability, visibility (head camera frustum), and clearance; filter in batch with `planner.check_collisions(q_candidates)`.
2. **Constrained whole-body solve**: pass winning target pose(s) + `motion_constraint=[qx,qy,qz,x,y,z]` (`PoseCostMetric` partial-pose lock, e.g. keep held container upright or linear grasp approach) + `attached_obj` + `ignore_objects` to `planner.plan_motion(..., emb_sel=DEFAULT)`.
3. **Custom cuRobo cost terms** (only if needed): attach custom cost/constraint on `planner.generator.mg[emb_sel]` rollout instances rather than forking `curobo.py`.
