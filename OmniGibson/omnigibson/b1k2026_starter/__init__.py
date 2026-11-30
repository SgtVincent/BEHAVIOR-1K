"""Shared minimal starter layer for BEHAVIOR-1K 2026 (BRVLA & Agent motion planning)."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "BRVLA_ACTION_DIM": "omnigibson.b1k2026_starter.brvla_decoder",
    "BRVLA_COLUMNS": "omnigibson.b1k2026_starter.brvla_decoder",
    "CHEST_LINK": "omnigibson.b1k2026_starter.brvla_decoder",
    "PHYSICAL_BASE_LINK": "omnigibson.b1k2026_starter.brvla_decoder",
    "accumulate_pairwise_delta": "omnigibson.b1k2026_starter.brvla_decoder",
    "decode_brvla_chunk": "omnigibson.b1k2026_starter.brvla_decoder",
    "euler_to_mat": "omnigibson.b1k2026_starter.brvla_decoder",
    "get_live_brvla_anchors": "omnigibson.b1k2026_starter.brvla_decoder",
    "load_converted_episode": "omnigibson.b1k2026_starter.brvla_decoder",
    "mat_to_euler": "omnigibson.b1k2026_starter.brvla_decoder",
    "mat_to_pose6": "omnigibson.b1k2026_starter.brvla_decoder",
    "pack_r1pro_proprio_256": "omnigibson.b1k2026_starter.brvla_decoder",
    "pose6_to_mat": "omnigibson.b1k2026_starter.brvla_decoder",
    "MotionPlanResult": "omnigibson.b1k2026_starter.motion_planner",
    "NativeMotionPlanner": "omnigibson.b1k2026_starter.motion_planner",
    "q_to_native_action": "omnigibson.b1k2026_starter.motion_planner",
    "BRVLAReplayPolicy": "omnigibson.b1k2026_starter.brvla_policies",
    "BRVLAWebsocketPolicy": "omnigibson.b1k2026_starter.brvla_policies",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        mod = import_module(_EXPORTS[name])
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
