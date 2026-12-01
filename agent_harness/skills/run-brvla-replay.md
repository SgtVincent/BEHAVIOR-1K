# Skill: Run BRVLA Converted Data Replay

## When to Use
Verify BRVLA delta-TF converted replay (`brvla_saved_execution23_v1`) on official `omnigibson.eval.eval` using native `CuRoboMotionGenerator` + `ControllerView`.

## Command
```bash
CUDA_VISIBLE_DEVICES=0 bash agent_harness/run.sh replay \
  /mnt/bn/navigation-hl/mlx/users/chenjunting/data/b1k_to_br_replay/runs/batch_resume46_20261027T1158Z/artifacts/task0021/unit119_demo_episode_00212380/converted \
  /tmp/b1k_replay_run 2500 238 collecting_childrens_toys
```

## Verification Checklist
1. `<out>/replay_metrics.json`: `ik_success_rate >= 0.99`, `tracking_pos_error_m.{left,right,chest}.p95 <= 0.02`.
2. `<out>/json/collecting_childrens_toys_238_0.json`: valid official eval JSON with `steps`, `agent_distance`, `q_score`.
3. `<out>/videos/collecting_childrens_toys_238_0.mp4`: decodable via `av.open(...)` with expected frame count.
