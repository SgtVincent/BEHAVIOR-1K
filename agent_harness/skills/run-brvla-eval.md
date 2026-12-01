# Skill: Run BRVLA Frozen Model Full Episode Eval

## When to Use
Run the frozen step3922 BRVLA model on official `omnigibson.eval.eval` (`--policy brvla_ws`) with `cuda:1..7` serving the model and `cuda:0` running OmniGibson.

## Step 1: Start Frozen WS Server (GPUs 1..7)
```bash
MASTER_PORT=29649 W0_MASTER_PORT=29649 W0_WS_PORT=28660 \
W0_RUN_ID=eval_run W0_SERVER_TOKEN=starter_token \
PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 NO_PROXY=localhost,127.0.0.1,::1 \
nohup /mnt/bn/behavior-data-hl/chenjunting/miniconda3/envs/mariana-serve-nas/bin/python -u \
  /mnt/bn/behavior-data-hl/chenjunting/repo/b1k_to_br_replay/s2_2_mariana_serve_20261112/server/s2_2_action_server_ws_step3922_corrected.py \
  --host 127.0.0.1 --port 28660 --task-name turning_on_radio \
  > /tmp/brvla_server.log 2>&1 </dev/null &
```
Wait until `curl --noproxy '*' -fsS http://127.0.0.1:28660/healthz` returns `{"ok": true, ...}` (~5 min).

## Step 2: Run Official Eval (GPU 0, Full Episode — No `--max-steps`)
```bash
CUDA_VISIBLE_DEVICES=0 bash agent_harness/run.sh eval-ws turning_on_radio /tmp/b1k_ws_eval 28660 0 public_test
```

## Step 3: Teardown & Verify
1. Verify `<out>/json/*.json` (`steps == 1.5x human demo + 1` or `success == true`) and decodable `<out>/videos/*.mp4`.
2. Stop the WS server cleanly (`kill <server_pid>`) and confirm `nvidia-smi` shows clean GPUs.
