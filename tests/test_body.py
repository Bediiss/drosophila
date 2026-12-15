"""M4 body (ADR 0010). Needs the optional `body` group (FlyGym); skipped otherwise, e.g. in CI."""

import math

import pandas as pd
import pytest

pytest.importorskip("flygym")

from drosophila.body.motor import MotorCommands, from_spikes_parquet  # noqa: E402
from drosophila.body.takeoff import (  # noqa: E402
    Body,
    CouplingConfig,
    WindowConfig,
    synthetic_commands,
)

WIN = WindowConfig(pre_ms=5.0, post_ms=30.0)


@pytest.fixture(scope="module")
def coupled():
    return Body(CouplingConfig(mode="coupled", jump_kp=3000.0, jump_force=300.0))


@pytest.fixture(scope="module")
def literal():
    return Body(CouplingConfig(mode="literal", jump_kp=3000.0, jump_force=300.0))


def test_no_motor_output_means_no_takeoff(coupled):
    cmd = MotorCommands("x", "c", 40.0, 0, 400.0, 800.0, 840.0, {})
    r = coupled.run(cmd, WIN)
    assert not r.took_off and r.motor_onset_ms is None and r.trajectory == {}


def test_bilateral_ttmn_jump_lifts_off_quickly(coupled):
    r = coupled.run(synthetic_commands("LR"), WIN)
    assert r.took_off and r.ttm_to_liftoff_ms < 7.0  # short mode (von Reyn 2014)
    assert r.jump_onset_ms == pytest.approx(100.0 + 0.71)
    assert abs(r.body_roll_deg) < 10  # symmetric push: no roll at takeoff


def test_coupled_mode_extends_both_legs_for_a_one_sided_ttmn(coupled):
    a = coupled.run(synthetic_commands("LR"), WIN)
    b = coupled.run(synthetic_commands("L"), WIN)
    assert a.takeoff_ms == b.takeoff_ms
    assert a.takeoff_speed_mm_s == pytest.approx(b.takeoff_speed_mm_s)


def test_literal_one_sided_push_is_weaker_and_rolls(coupled, literal):
    both = coupled.run(synthetic_commands("LR"), WIN)
    one = literal.run(synthetic_commands("L"), WIN)
    assert one.took_off
    assert one.takeoff_speed_mm_s < 0.7 * both.takeoff_speed_mm_s
    assert abs(one.body_roll_deg) > 20


def test_dlm_force_applied_once_from_the_first_dlmn_spike(coupled):
    """Both sides' DLMn (7.4 ms apart) must not double the wing force (owner, M4 step 1)."""
    two = synthetic_commands("LR", side_gap_ms=7.4)
    one = MotorCommands(
        "synthetic",
        "test",
        math.nan,
        0,
        math.nan,
        math.nan,
        math.nan,
        {"TTMn": dict(two.spikes["TTMn"]), "DLMn": {"L": two.spikes["DLMn"]["L"]}},
    )
    a, b = coupled.run(two, WIN), coupled.run(one, WIN)
    assert a.dlm_onset_ms == pytest.approx(two.first("DLMn") + 0.71)
    assert a.trajectory["z"] == pytest.approx(b.trajectory["z"])


def test_from_spikes_parquet_reads_m3_format(tmp_path):
    trials = pd.DataFrame(
        {
            "experiment": ["E1_control"] * 2,
            "condition": ["control"] * 2,
            "rv_ms": [40.0, 40.0],
            "trial": [0, 1],
            "loom_onset_ms": [400.0] * 2,
            "loom_stop_ms": [817.0] * 2,
            "collision_ms": [857.0] * 2,
        }
    )
    spikes = pd.DataFrame(
        {
            "experiment": ["E1_control"] * 3,
            "condition": ["control"] * 3,
            "rv_ms": [40.0] * 3,
            "trial": [0, 0, 0],
            "cell_type": ["GF", "TTMn", "DLMn"],
            "body_id": [1, 2, 3],
            "side": ["L", "L", "R"],
            "t_ms": [790.0, 790.1, 792.5],
            "t_rel_collision_ms": [-67.0, -66.9, -64.5],
        }
    )
    trials.to_parquet(tmp_path / "trials.parquet")
    spikes.to_parquet(tmp_path / "spikes.parquet")
    cmds = from_spikes_parquet(tmp_path)
    assert len(cmds) == 2
    assert cmds[0].ttmn_sides == "L" and cmds[0].first("DLMn") == 792.5
    assert cmds[1].ttmn_sides == "" and cmds[1].collision_ms == 857.0
