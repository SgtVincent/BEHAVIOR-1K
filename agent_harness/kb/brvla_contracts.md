# BRVLA Action, Frame & WebSocket Contracts

Implementation: `OmniGibson/omnigibson/b1k2026_starter/{brvla_decoder.py,brvla_policies.py}`.

## Action23 Layout (`dt = 1/30 s`)
| Slice | Meaning | Frame / Units |
|---|---|---|
| `0:6` | `left_eef_link` pose `(x, y, z, rx, ry, rz)` | `base_link`, m & rad, Euler `Rz @ Ry @ Rx` |
| `6:12` | `right_eef_link` pose `(x, y, z, rx, ry, rz)` | `base_link`, m & rad, Euler `Rz @ Ry @ Rx` |
| `12:14` | `[left, right]` gripper | Replay: metres `[0, 0.05]`; Model: normalized `[0, 1]` -> `* 0.05` |
| `14:17` | base move `(dx, dy, dyaw)` | Body-frame SE(2) increment -> `base_vel = delta / dt` |
| `17:23` | `torso_link4` (chest) pose | `base_link`, m & rad, Euler `Rz @ Ry @ Rx` |

## Two Action Representations (Same Decoder)
- **Converted replay** (`brvla_saved_execution23_v1`): `representation="pairwise_delta"`, `gripper_normalized=False`. Accumulated via right-multiply SE(3) from `manifest.json:chunks[0].anchors`.
- **Frozen step3922 model server**: returns `action_chunk` shape `(50, 23)` with `representation="chunk_cumulative"`, `gripper_normalized=True`. Anchor on live `get_live_brvla_anchors(robot)` at chunk start; execute receding horizon `chunk_horizon=32`.

## Frozen WS Server Wire Keys
- Cameras (`224x224x3` uint8, unbatched):
  - `robot_r1::robot_r1:zed_link:Camera:0::rgb`
  - `robot_r1::robot_r1:left_realsense_link:Camera:0::rgb`
  - `robot_r1::robot_r1:right_realsense_link:Camera:0::rgb`
- Proprio (`256,` float32): `robot_r1::proprio` — **must** use `pack_r1pro_proprio_256(robot)` (maps 2026 R1Pro proprio into 2025 `PROPRIOCEPTION_INDICES["R1Pro"]` consumed by server-side `br_state45_adapter.py`).

## Why BRVLA Uses Joint IK (`ik_only=True`) Instead of TrajOpt
- BRVLA outputs 30 Hz dense trajectories (1–5 mm/step) including contact manipulation (grasping/pressing).
- `CuRoboMotionGenerator(ik_only=True, emb_sel=ARM, extra_link_names=["torso_link4"])` jointly solves 18-DoF torso+dual-arm IK into `r1pro.yaml` native 23D actions (`P95 = 0.34 mm`), preserving 30 Hz timing and avoiding contact-collision deadlock.
