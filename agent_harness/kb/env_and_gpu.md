# Environment, Paths & Upstream Fixes

## Conda Environments
- **OmniGibson + native cuRobo v1** (`behavior2026`): `/mnt/bn/behavior-data-hl/chenjunting/miniconda3/envs/behavior2026/bin/python`
  - Python 3.11.17, torch `2.7.0+cu128`, numpy `1.26.0`, warp `1.12.0`, `nvidia-curobo` (`StanfordVL/curobo@78612f45`, editable).
  - Always invoke with **`-s`** or `PYTHONNOUSERSITE=1`.
- **Frozen BRVLA model server** (`mariana-serve-nas`): `/mnt/bn/behavior-data-hl/chenjunting/miniconda3/envs/mariana-serve-nas/bin/python`
  - torch `2.7.1+cu126`, shards model across `cuda:1..7`, leaves `cuda:0` for OmniGibson.

## Canonical Paths
- Repo (editable install): `/mnt/bn/navigation-hl/mlx/users/chenjunting/repo/2026/BEHAVIOR-1K` (branch `b1k2026-starter`)
- Fork worktree (`SgtVincent/BEHAVIOR-1K`): `/mnt/bn/navigation-hl/mlx/users/chenjunting/repo/2026/worktrees/b1k2026_dev` (branch `dev/b1k2026`)
- 2026 Assets (`OMNIGIBSON_DATA_PATH`): `/mnt/bn/navigation-hl/mlx/users/chenjunting/data/2026/omnigibson_data`
- Converted replay sample: `/mnt/bn/navigation-hl/mlx/users/chenjunting/data/b1k_to_br_replay/runs/batch_resume46_20261027T1158Z/artifacts/task0021/unit119_demo_episode_00212380/converted`
- Frozen WS server: `/mnt/bn/behavior-data-hl/chenjunting/repo/b1k_to_br_replay/s2_2_mariana_serve_20261112/server/s2_2_action_server_ws_step3922_corrected.py`

## Upstream Compat Fixes Already Committed (Commit 1)
1. `simulator.py`: calls `import warp.torch; wp.init()` before `SimulationApp(...)` so pip `warp 1.12.0` binds before Kit prepends `omni.warp.core-1.8.2`.
2. `action_primitives/curobo.py`:
   - `extra_link_names` arg appends tracked links (e.g. `torso_link4`) in-memory without writing derived YAMLs.
   - `update_obstacles` falls back to `scaled_transform[:3, :3]` column norms when `get_world_scale()` is absent, and calls `next(iter(self.mg.values())).update_world(world)`.
   - `path_to_joint_trajectory` avoids `ValueError: lock_joints is also listed in self.joint_names` when `ik_only=True` returns full joint names.
3. `eval/evaluator.py` + `eval/eval.py`: optional `policy.bind_evaluator(self)` hook and `--policy brvla_ws | brvla_replay`.

## GPU Pod Hygiene
- Never kill `formal_job_keepalive.py`.
- Put `OMNIGIBSON_APPDATA_PATH` / `WARP_CACHE_PATH` under `/tmp/<run_id>` (avoid filling `/dev/shm`).
- Always stop background WS servers after eval runs.
