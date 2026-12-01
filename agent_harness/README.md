# Agent Harness (BEHAVIOR-1K 2026 Starter)

Minimal, index-first operating harness for AI agents developing and running **BRVLA** and **Agent Motion Planning** on BEHAVIOR-1K 2026 (`bd049de3`).

> Rule: Read **only** the one doc or skill needed for your current task. Keep commits minimal and prefer native OmniGibson/cuRobo APIs over custom wrappers.

## Directory Index

| Path | Read when... |
|---|---|
| `run.sh` | Running unit tests, BRVLA replay, BRVLA WS eval, or Agent MP demo with verified env vars |
| `kb/env_and_gpu.md` | Setting up conda env, data paths, GPU pod hygiene, or checking upstream compat fixes |
| `kb/brvla_contracts.md` | Working on BRVLA converted replay, frozen step3922 WS server, SE(3) decoding, or 256-D proprio |
| `kb/motion_planning.md` | Wiring Agent motion planning (`CuRoboMotionGenerator` embodiments, `ControllerView`, MoMaGen-style objectives) |
| `kb/pitfalls.md` | Hitting an error (check verified root causes before debugging from scratch) |
| `skills/run-brvla-replay.md` | Executing & verifying Step 1 (BRVLA converted data replay) |
| `skills/run-brvla-eval.md` | Executing & verifying Step 2 (BRVLA frozen model full episode eval on `omnigibson.eval.eval`) |
| `skills/run-agent-mp.md` | Executing & extending Step 3 (Agent collision-free whole-body / arm motion planner) |
| `skills/verify-and-iterate.md` | Making code changes, running tests, and updating this harness without context bloat |

## 5 Non-Negotiable Invariants

1. Always run `behavior2026` python with **`-s`** (or `PYTHONNOUSERSITE=1`) — prevents `~/.local` NumPy 2.x from shadowing conda NumPy 1.26.
2. Always use `OMNIGIBSON_DATA_PATH=/mnt/bn/navigation-hl/mlx/users/chenjunting/data/2026/omnigibson_data` (2026 assets), `OMNIGIBSON_HEADLESS=1`, `OMNI_KIT_ACCEPT_EULA=Y`.
3. Never swap `omnigibson/eval/r1pro.yaml` controllers for eval — route joint targets through `q_to_native_action` (`ControllerView`).
4. Keep `use_cuda_graph=False` on `CuRoboMotionGenerator` (prevents L20 / Isaac Sim 5.1 `CUDA error 700`).
5. Never touch frozen server/checkpoint files or kill `formal_job_keepalive.py` on the GPU pod.
