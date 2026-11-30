"""Pure-NumPy BRVLA delta-TF SE(3) decoding and 2026->2025 R1Pro proprio packing.

Conventions pinned from production BRVLA (``br1_vla_transforms.py`` / ``rotation_util.py`` /
``br_state45_adapter.py``):
  - Action23 columns:
      left_pose[0:6], right_pose[6:12], continuous_gripper[12:14],
      move[14:17], chest_pose[17:23]
  - Pose frame: ``base_link``, units: metres & radians, Euler ``(rx, ry, rz)`` with ``Rz @ Ry @ Rx``
  - SE(3) composition: right-multiply (``T_anchor @ T_cum``)
  - Chest link: ``torso_link4``
  - Converted replay (``brvla_saved_execution23_v1``): ``pairwise_delta``, gripper in ``[0, 0.05]`` m
  - Frozen BRVLA model server (``step3922``): ``chunk_cumulative`` (50x23), gripper normalized ``[0, 1]``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Union

import numpy as np

BRVLA_ACTION_DIM = 23
BRVLA_COLUMNS = {
    "left_pose": (0, 6),
    "right_pose": (6, 12),
    "continuous_gripper": (12, 14),
    "move": (14, 17),
    "chest_pose": (17, 23),
}
PHYSICAL_BASE_LINK = "base_link"
CHEST_LINK = "torso_link4"
GRIPPER_MAX_WIDTH_M = 0.05
DEFAULT_DT_SECONDS = 1.0 / 30.0


def euler_to_mat(euler_angles: np.ndarray) -> np.ndarray:
    """Convert Euler ``(rx, ry, rz)`` angles (``..., 3``) to ``Rz @ Ry @ Rx`` rotation matrices."""
    e = np.asarray(euler_angles)
    if not np.issubdtype(e.dtype, np.floating):
        e = e.astype(np.float64)
    rx, ry, rz = e[..., 0], e[..., 1], e[..., 2]
    ca, sa = np.cos(rx), np.sin(rx)
    cb, sb = np.cos(ry), np.sin(ry)
    cg, sg = np.cos(rz), np.sin(rz)

    rotm = np.zeros(e.shape[:-1] + (3, 3), dtype=e.dtype)
    rotm[..., 0, 0] = cb * cg
    rotm[..., 0, 1] = -sg * ca + cg * sb * sa
    rotm[..., 0, 2] = sg * sa + cg * sb * ca
    rotm[..., 1, 0] = sg * cb
    rotm[..., 1, 1] = cg * ca + sg * sb * sa
    rotm[..., 1, 2] = -cg * sa + sg * sb * ca
    rotm[..., 2, 0] = -sb
    rotm[..., 2, 1] = cb * sa
    rotm[..., 2, 2] = cb * ca
    return rotm


def mat_to_euler(rotm: np.ndarray) -> np.ndarray:
    """Convert rotation matrices (``..., 3, 3``) to Euler ``(rx, ry, rz)`` wrapped to ``[-pi, pi)``."""
    R = np.asarray(rotm, dtype=np.float64)
    batch_shape = R.shape[:-2]
    Rm = R.reshape(-1, 3, 3)

    sy = np.sqrt(Rm[:, 0, 0] ** 2 + Rm[:, 1, 0] ** 2)
    singular = sy < 1e-6

    euler = np.zeros((Rm.shape[0], 3), dtype=np.float64)
    ns = ~singular
    euler[ns, 0] = np.arctan2(Rm[ns, 2, 1], Rm[ns, 2, 2])
    euler[ns, 1] = np.arctan2(-Rm[ns, 2, 0], sy[ns])
    euler[ns, 2] = np.arctan2(Rm[ns, 1, 0], Rm[ns, 0, 0])

    euler[singular, 0] = np.arctan2(-Rm[singular, 1, 2], Rm[singular, 1, 1])
    euler[singular, 1] = np.arctan2(-Rm[singular, 2, 0], sy[singular])
    euler[singular, 2] = 0.0

    euler = (euler + np.pi) % (2.0 * np.pi) - np.pi
    return euler.reshape(batch_shape + (3,))


def pose6_to_mat(poses: np.ndarray) -> np.ndarray:
    """Convert ``(..., 6)`` ``[x, y, z, rx, ry, rz]`` poses to ``(..., 4, 4)`` SE(3) matrices."""
    p = np.asarray(poses, dtype=np.float64)
    mats = np.zeros(p.shape[:-1] + (4, 4), dtype=np.float64)
    mats[..., :3, :3] = euler_to_mat(p[..., 3:6])
    mats[..., :3, 3] = p[..., :3]
    mats[..., 3, 3] = 1.0
    return mats


def mat_to_pose6(mats: np.ndarray) -> np.ndarray:
    """Convert ``(..., 4, 4)`` SE(3) matrices to ``(..., 6)`` ``[x, y, z, rx, ry, rz]`` poses."""
    m = np.asarray(mats, dtype=np.float64)
    return np.concatenate([m[..., :3, 3], mat_to_euler(m[..., :3, :3])], axis=-1)


def _as_mat4(pose_or_mat: Any) -> np.ndarray:
    arr = np.asarray(pose_or_mat, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (6,):
        return pose6_to_mat(arr)
    raise ValueError(f"Expected (4, 4) matrix or (6,) pose, got shape {arr.shape}")


def accumulate_pairwise_delta(rows23: np.ndarray) -> np.ndarray:
    """Accumulate pairwise-delta ``(N, 23)`` actions into chunk-cumulative ``(N, 23)`` actions."""
    rows = np.asarray(rows23, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != BRVLA_ACTION_DIM or len(rows) == 0:
        raise ValueError(f"Expected non-empty (N, 23) array, got {rows.shape}")

    out = rows.copy()
    for lo, hi in ((0, 6), (6, 12), (17, 23)):
        mats = np.zeros((len(rows), 4, 4), dtype=np.float32)
        mats[:, :3, 3] = rows[:, lo:lo + 3]
        mats[:, :3, :3] = euler_to_mat(rows[:, lo + 3:hi])
        mats[:, 3, 3] = 1.0
        for i in range(1, len(mats)):
            mats[i] = mats[i - 1] @ mats[i]
        out[:, lo:lo + 3] = mats[:, :3, 3]
        out[:, lo + 3:hi] = mat_to_euler(mats[:, :3, :3]).astype(np.float32)

    dx, dy, dyaw = rows[:, 14], rows[:, 15], rows[:, 16]
    yaw_abs = np.cumsum(dyaw)
    yaw_prev = np.concatenate([np.zeros(1, dtype=np.float32), yaw_abs[:-1]])
    c, s = np.cos(yaw_prev), np.sin(yaw_prev)
    out[:, 14] = np.cumsum(dx * c - dy * s)
    out[:, 15] = np.cumsum(dx * s + dy * c)
    out[:, 16] = yaw_abs
    return out.astype(np.float64)


def decode_brvla_chunk(
    rows23: np.ndarray,
    anchors: Mapping[str, Any],
    *,
    dt: float = DEFAULT_DT_SECONDS,
    representation: str = "chunk_cumulative",
    gripper_normalized: bool = True,
) -> Dict[str, Any]:
    """Decode ``(N, 23)`` BRVLA actions into per-step physical targets in ``base_link`` frame.

    Args:
        rows23: ``(N, 23)`` BRVLA physical actions.
        anchors: Dict with keys ``"left"``, ``"right"``, ``"chest"``, each a ``(6,)`` pose or
            ``(4, 4)`` SE(3) matrix in ``base_link`` frame at chunk start.
        dt: Control step duration in seconds (default ``1/30``).
        representation: ``"pairwise_delta"`` (converted replay) or ``"chunk_cumulative"`` (model).
        gripper_normalized: If True, ``[0, 1]`` gripper channels are scaled to ``[0, 0.05]`` m;
            if False, channels are already in metres ``[0, 0.05]``.

    Returns:
        Dict with:
          - ``target_matrices``: ``{"left": (N,4,4), "right": (N,4,4), "chest": (N,4,4)}``
          - ``base_vel``: ``(N, 3)`` body-frame ``[vx, vy, wz]``
          - ``gripper_widths``: ``(N, 2)`` physical finger widths in metres ``[left, right]``
          - ``dt``: float
    """
    rows = np.asarray(rows23, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != BRVLA_ACTION_DIM or len(rows) == 0:
        raise ValueError(f"Expected non-empty (N, 23) array, got {rows.shape}")
    if not np.isfinite(rows).all():
        raise ValueError("BRVLA action chunk contains NaN or Inf")
    if representation not in ("pairwise_delta", "chunk_cumulative"):
        raise ValueError(f"Unsupported representation: {representation}")

    cum = accumulate_pairwise_delta(rows) if representation == "pairwise_delta" else rows

    target_matrices: Dict[str, np.ndarray] = {}
    for key, lo in (("left", 0), ("right", 6), ("chest", 17)):
        anchor_mat = _as_mat4(anchors[key])
        delta_mats = pose6_to_mat(cum[:, lo:lo + 6])
        target_matrices[key] = anchor_mat[None] @ delta_mats

    # Recover per-step body-frame SE(2) increment from cumulative move [14:17]
    cmove = cum[:, 14:17]
    prev = np.concatenate([np.zeros((1, 3), dtype=np.float64), cmove[:-1]], axis=0)
    diff = cmove - prev
    c, s = np.cos(prev[:, 2]), np.sin(prev[:, 2])
    move_delta = np.column_stack([
        c * diff[:, 0] + s * diff[:, 1],
        -s * diff[:, 0] + c * diff[:, 1],
        diff[:, 2],
    ])
    base_vel = move_delta / float(dt)

    grip = rows[:, 12:14]
    if gripper_normalized:
        gripper_widths = np.clip(grip, 0.0, 1.0) * GRIPPER_MAX_WIDTH_M
    else:
        gripper_widths = np.clip(grip, 0.0, GRIPPER_MAX_WIDTH_M)

    return {
        "target_matrices": target_matrices,
        "base_vel": base_vel,
        "gripper_widths": gripper_widths,
        "dt": float(dt),
    }


def load_converted_episode(converted_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load a converted BRVLA replay directory (``manifest.json`` + ``actions.npy``)."""
    root = Path(converted_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "brvla_saved_execution23_v1":
        raise ValueError(f"Unsupported converted manifest schema: {manifest.get('schema')}")
    rows = np.load(root / manifest["action_file"], allow_pickle=False)
    chunk0 = manifest["chunks"][0]
    decoded = decode_brvla_chunk(
        rows,
        chunk0["anchors"],
        dt=float(manifest["dt_seconds"]),
        representation=manifest["representation"],
        gripper_normalized=False,
    )
    decoded["manifest"] = manifest
    decoded["length"] = int(len(rows))
    return decoded


def get_live_brvla_anchors(robot) -> Dict[str, np.ndarray]:
    """Read live ``(left_eef_link, right_eef_link, torso_link4)`` 4x4 poses in ``base_link`` frame."""
    import omnigibson.utils.transform_utils as T

    base_pos, base_quat = robot.links[PHYSICAL_BASE_LINK].get_position_orientation()
    base_inv = T.pose_inv(T.pose2mat((base_pos, base_quat)))

    link_map = {
        "left": robot.eef_link_names["left"],
        "right": robot.eef_link_names["right"],
        "chest": CHEST_LINK,
    }
    anchors: Dict[str, np.ndarray] = {}
    for key, link_name in link_map.items():
        pos, quat = robot.links[link_name].get_position_orientation()
        rel = base_inv @ T.pose2mat((pos, quat))
        anchors[key] = rel.detach().cpu().numpy().astype(np.float64)
    return anchors


def pack_r1pro_proprio_256(robot) -> np.ndarray:
    """Pack live 2026 R1Pro robot state into the 256-D 2025 ``PROPRIOCEPTION_INDICES['R1Pro']`` layout.

    The frozen BRVLA model server (``br_state45_adapter.py``) slices:
      - ``robot_lin_vel`` [152:155], ``robot_ang_vel`` [155:158] (body frame)
      - ``arm_left_qpos`` [158:165], ``gripper_left_qpos`` [193:195]
      - ``arm_right_qpos`` [197:204], ``gripper_right_qpos`` [232:234]
      - ``trunk_qpos`` [236:240]
    """
    import torch as th

    prop = robot._get_proprioception_dict()

    def _np(val) -> np.ndarray:
        if isinstance(val, th.Tensor):
            return val.detach().cpu().numpy().astype(np.float32).reshape(-1)
        return np.asarray(val, dtype=np.float32).reshape(-1)

    out = np.zeros(256, dtype=np.float32)
    slices = {
        "joint_qpos": slice(0, 28),
        "joint_qpos_sin": slice(28, 56),
        "joint_qpos_cos": slice(56, 84),
        "joint_qvel": slice(84, 112),
        "joint_qeffort": slice(112, 140),
        "robot_pos": slice(140, 143),
        "robot_ori_cos": slice(143, 146),
        "robot_ori_sin": slice(146, 149),
        "robot_2d_ori": slice(149, 150),
        "robot_2d_ori_cos": slice(150, 151),
        "robot_2d_ori_sin": slice(151, 152),
        "robot_lin_vel": slice(152, 155),
        "robot_ang_vel": slice(155, 158),
        "arm_left_qpos": slice(158, 165),
        "arm_left_qpos_sin": slice(165, 172),
        "arm_left_qpos_cos": slice(172, 179),
        "arm_left_qvel": slice(179, 186),
        "eef_left_pos": slice(186, 189),
        "eef_left_quat": slice(189, 193),
        "gripper_left_qpos": slice(193, 195),
        "gripper_left_qvel": slice(195, 197),
        "arm_right_qpos": slice(197, 204),
        "arm_right_qpos_sin": slice(204, 211),
        "arm_right_qpos_cos": slice(211, 218),
        "arm_right_qvel": slice(218, 225),
        "eef_right_pos": slice(225, 228),
        "eef_right_quat": slice(228, 232),
        "gripper_right_qpos": slice(232, 234),
        "gripper_right_qvel": slice(234, 236),
        "trunk_qpos": slice(236, 240),
        "trunk_qvel": slice(240, 244),
        "base_qpos": slice(244, 247),
        "base_qpos_sin": slice(247, 250),
        "base_qpos_cos": slice(250, 253),
        "base_qvel": slice(253, 256),
    }
    for key, sl in slices.items():
        if key in prop:
            arr = _np(prop[key])
            if arr.shape[0] == (sl.stop - sl.start):
                out[sl] = arr

    return out
