"""CPU unit tests for the minimal B1K 2026 shared starter layer."""

from pathlib import Path
import sys
import numpy as np

from omnigibson.b1k2026_starter.brvla_decoder import (
    accumulate_pairwise_delta,
    decode_brvla_chunk,
    euler_to_mat,
    load_converted_episode,
    mat_to_euler,
    pose6_to_mat,
)


CONVERTED_EP_212380 = Path(
    "/mnt/bn/navigation-hl/mlx/users/chenjunting/data/b1k_to_br_replay/runs/"
    "batch_resume46_20261027T1158Z/artifacts/task0021/"
    "unit119_demo_episode_00212380/converted"
)
UPSTREAM_2025_BRVLA_FK = Path(
    "/mnt/bn/behavior-data-hl/chenjunting/repo/brvla_main_damped_20261019/"
    "OmniGibson/omnigibson/learning/brvla_fk"
)


def test_euler_roundtrip_and_orthogonality():
    rng = np.random.default_rng(42)
    eulers = rng.uniform(-1.2, 1.2, size=(64, 3))
    mats = euler_to_mat(eulers)
    eye = np.einsum("nij,nkj->nik", mats, mats)
    assert np.allclose(eye, np.eye(3)[None], atol=1e-12)
    recovered = mat_to_euler(mats)
    assert np.allclose(recovered, eulers, atol=1e-12)


def test_cumulative_vs_pairwise_consistency():
    rng = np.random.default_rng(7)
    n = 32
    rows = np.zeros((n, 23), dtype=np.float32)
    rows[:, 0:3] = rng.uniform(-0.01, 0.01, size=(n, 3))
    rows[:, 3:6] = rng.uniform(-0.02, 0.02, size=(n, 3))
    rows[:, 6:9] = rng.uniform(-0.01, 0.01, size=(n, 3))
    rows[:, 9:12] = rng.uniform(-0.02, 0.02, size=(n, 3))
    rows[:, 12:14] = np.linspace(0.0, 0.05, n)[:, None]
    rows[:, 14:17] = rng.uniform(-0.005, 0.005, size=(n, 3))
    rows[:, 17:23] = rng.uniform(-0.002, 0.002, size=(n, 6))

    anchors = {
        "left": [0.12, 0.25, 0.44, -3.14, -0.04, 3.14],
        "right": [0.12, -0.25, 0.44, -3.14, -0.04, 3.14],
        "chest": [0.14, 0.0, 0.92, 0.0, 0.045, 0.0],
    }
    dec_pair = decode_brvla_chunk(
        rows, anchors, dt=1.0 / 30.0, representation="pairwise_delta", gripper_normalized=False
    )
    cum = accumulate_pairwise_delta(rows)
    dec_cum = decode_brvla_chunk(
        cum, anchors, dt=1.0 / 30.0, representation="chunk_cumulative", gripper_normalized=False
    )
    for k in ("left", "right", "chest"):
        assert np.allclose(dec_pair["target_matrices"][k], dec_cum["target_matrices"][k], atol=1e-6)
    assert np.allclose(dec_pair["base_vel"], dec_cum["base_vel"], atol=1e-6)
    assert np.allclose(dec_pair["base_vel"] * (1.0 / 30.0), rows[:, 14:17], atol=1e-6)


def test_model_normalized_gripper_scaling():
    rows = np.zeros((4, 23), dtype=np.float32)
    rows[:, 12:14] = [[0.0, 1.0], [0.5, 0.2], [-0.5, 1.5], [1.0, 0.0]]
    anchors = {k: np.eye(4) for k in ("left", "right", "chest")}
    dec = decode_brvla_chunk(rows, anchors, representation="chunk_cumulative", gripper_normalized=True)
    expected = np.array([[0.0, 0.05], [0.025, 0.01], [0.0, 0.05], [0.05, 0.0]])
    assert np.allclose(dec["gripper_widths"], expected, atol=1e-7)


def test_converted_episode_parity_with_2025_saved_targets():
    if not CONVERTED_EP_212380.is_dir() or not UPSTREAM_2025_BRVLA_FK.is_dir():
        return
    import hashlib
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ref_converted_actions", UPSTREAM_2025_BRVLA_FK / "converted_actions.py"
    )
    ref_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mod)

    manifest_sha = hashlib.sha256((CONVERTED_EP_212380 / "manifest.json").read_bytes()).hexdigest()
    ref = ref_mod.SavedTargets(CONVERTED_EP_212380, manifest_sha)
    ours = load_converted_episode(CONVERTED_EP_212380)

    assert ours["length"] == ref.length == 13333
    for idx in (0, 1, 10, 500, 5000, 13332):
        rt = ref.target(idx)
        for k in ("left", "right", "chest"):
            assert np.allclose(ours["target_matrices"][k][idx], rt["pose_matrices"][k], atol=1e-6)
        assert np.allclose(ours["base_vel"][idx], rt["base_velocity_body"], atol=1e-6)
        assert np.allclose(ours["gripper_widths"][idx], rt["continuous_gripper"], atol=1e-7)
