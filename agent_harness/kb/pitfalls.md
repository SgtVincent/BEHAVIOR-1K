# Verified Pitfalls & Fixes

| Symptom | Root Cause | Fix |
|---|---|---|
| `ImportError: Numba needs NumPy 1.26 or less` | `~/.local` has NumPy 2.4.6 shadowing conda NumPy 1.26.0 | Pass `-s` to python or set `PYTHONNOUSERSITE=1` |
| `AttributeError: 'NoneType' object has no attribute ...` in `WorldMeshCollision` | Isaac Sim Kit prepends bundled `omni.warp.core-1.8.2` before pip `warp 1.12.0` initializes | Fixed globally in `simulator.py` (`import warp.torch; wp.init()` before `SimulationApp`) |
| `AttributeError: 'GeomPrim' object has no attribute 'get_world_scale'` | B1K 2026 `GeomPrim` exposes `scaled_transform`, not `get_world_scale()` | Fixed in `curobo.py` (`th.linalg.norm(scaled_transform[:3, :3], dim=0)`) |
| `CUDA error 700: cudaErrorIllegalAddress` in cuRobo IK/TrajOpt | cuRobo CUDA graph replay conflict under Isaac Sim 5.1 / torch 2.7 / L20 | Use `use_cuda_graph=False` (default in `NativeMotionPlanner`) |
| `ValueError: lock_joints is also listed in self.joint_names` | `solve_ik_batch` returns full joint names; `mg.get_full_js` rejects overlap | Fixed in `curobo.py:path_to_joint_trajectory` |
| `AssertionError` in `robot.q_to_action()` or `ControllerView.get_mode()` | `r1pro.yaml` uses `MultiFingerGripperController(mode=smooth)` storing `_mode` | Always use `q_to_native_action()` from `omnigibson.b1k2026_starter` |
| Cascading IK freeze during deep crouch / workspace edge | Strict cuRobo `result.success` misses by 1–2 mm and caller holds frozen `cur_q` | Keep `accept_best_effort=True` (`max_best_effort_pos_err=0.05`) in `solve_ik` |
| `AttributeError: 'list' object has no attribute ...` on `env.robots[0]` | B1K 2026 `og.Environment` batches `env.robots` as `list[list[Robot]]` | Unwrap `env.robots[0][0]` if `isinstance(env.robots[0], (list, tuple))` and unsqueeze actions |
| `pytest` hangs on CPU or boots Isaac Sim | `OmniGibson/tests/conftest.py` loads full simulator fixtures | Run CPU tests with `pytest -o addopts="" --noconftest` |
