# Skill: Run & Extend Agent Motion Planner

## When to Use
Verify or build Agent mobile-manipulation planning on B1K 2026 using `NativeMotionPlanner` (`CuRoboMotionGenerator` + `ControllerView`).

## Run Verified Demo (`picking_up_trash`, ARM + DEFAULT Whole-Body)
```bash
CUDA_VISIBLE_DEVICES=0 bash agent_harness/run.sh mp-demo /tmp/b1k_mp_demo picking_up_trash
```

## Minimal Integration Pattern
```python
from omnigibson.action_primitives.curobo import CuRoboEmbodimentSelection
from omnigibson.b1k2026_starter import NativeMotionPlanner

planner = NativeMotionPlanner(
    robot=robot,
    embodiments=(CuRoboEmbodimentSelection.ARM, CuRoboEmbodimentSelection.DEFAULT),
    use_cuda_graph=False,
)
plan = planner.plan_motion(
    {robot.eef_link_names["left"]: left_pose_w, robot.eef_link_names["right"]: right_pose_w},
    frame="world",
    emb_sel=CuRoboEmbodimentSelection.DEFAULT,  # 21-DoF unified base+torso+arms
    update_obstacles=True,
    motion_constraint=None,                      # optional 6D PoseCostMetric lock
    attached_obj=None,                           # optional grasped object collision
)
planner.execute_plan(env, plan, gripper_widths={"left": 0.05, "right": 0.05})
```

## Verification Checklist
- Both `ARM` and `DEFAULT` plans succeed with live `update_obstacles=True` and achieved EE pos error `< 0.03 m`.
- `agent_motion_planner_verify.mp4` decodes cleanly.
