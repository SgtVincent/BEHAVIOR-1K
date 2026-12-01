#!/usr/bin/env bash
# Unified agent runner for BEHAVIOR-1K 2026 starter workflows.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${B1K_PYTHON:-/mnt/bn/behavior-data-hl/chenjunting/miniconda3/envs/behavior2026/bin/python}"
ROBOT_CFG="$REPO_ROOT/OmniGibson/omnigibson/eval/r1pro.yaml"

export PYTHONNOUSERSITE=1
export OMNIGIBSON_DATA_PATH="${OMNIGIBSON_DATA_PATH:-/mnt/bn/navigation-hl/mlx/users/chenjunting/data/2026/omnigibson_data}"
export OMNIGIBSON_HEADLESS="${OMNIGIBSON_HEADLESS:-1}"
export OMNI_KIT_ACCEPT_EULA=Y
export PYTHONBREAKPOINT=0
export NO_PROXY="localhost,127.0.0.1,::1"
export no_proxy="localhost,127.0.0.1,::1"

cmd="${1:-help}"
shift || true

case "$cmd" in
  test)
    cd "$REPO_ROOT"
    exec "$PY" -s -m pytest -o addopts="" --noconftest -v OmniGibson/tests/test_b1k2026_starter.py "$@"
    ;;
  replay)
    CONV_DIR="${1:?usage: run.sh replay <converted_dir> <out_dir> [max_steps] [instance_id] [task_name]}"
    OUT_DIR="${2:?usage: run.sh replay <converted_dir> <out_dir> [max_steps] [instance_id] [task_name]}"
    MAX_STEPS="${3:-2500}"
    INST_ID="${4:-238}"
    TASK_NAME="${5:-collecting_childrens_toys}"
    mkdir -p "$OUT_DIR"
    cd "$REPO_ROOT"
    exec "$PY" -s -u -m omnigibson.eval.eval \
      --task-name "$TASK_NAME" --robot-config "$ROBOT_CFG" \
      --mode train --instance-indices "$INST_ID" \
      --policy brvla_replay --converted-dir "$CONV_DIR" \
      --replay-metrics-path "$OUT_DIR/replay_metrics.json" \
      --max-steps "$MAX_STEPS" --output-dir "$OUT_DIR" --write-video
    ;;
  eval-ws)
    TASK_NAME="${1:?usage: run.sh eval-ws <task_name> <out_dir> [port] [instance_idx] [mode]}"
    OUT_DIR="${2:?usage: run.sh eval-ws <task_name> <out_dir> [port] [instance_idx] [mode]}"
    PORT="${3:-28660}"
    INST_IDX="${4:-0}"
    MODE="${5:-public_test}"
    mkdir -p "$OUT_DIR"
    cd "$REPO_ROOT"
    exec "$PY" -s -u -m omnigibson.eval.eval \
      --task-name "$TASK_NAME" --robot-config "$ROBOT_CFG" \
      --mode "$MODE" --instance-indices "$INST_IDX" \
      --policy brvla_ws --host 127.0.0.1 --port "$PORT" --chunk-horizon 32 \
      --output-dir "$OUT_DIR" --write-video
    ;;
  mp-demo)
    OUT_DIR="${1:?usage: run.sh mp-demo <out_dir> [task_name]}"
    TASK_NAME="${2:-picking_up_trash}"
    mkdir -p "$OUT_DIR"
    cd "$REPO_ROOT"
    exec "$PY" -s -u OmniGibson/omnigibson/examples/b1k2026_agent_motion_planner.py \
      --task-name "$TASK_NAME" --output-dir "$OUT_DIR"
    ;;
  *)
    echo "Usage: bash agent_harness/run.sh {test|replay|eval-ws|mp-demo} [args...]"
    exit 1
    ;;
esac
