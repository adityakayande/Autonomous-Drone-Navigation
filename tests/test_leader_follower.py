import numpy as np
import pytest

from uav_swarm.leader_follower import (
    FormationManager,
    LeaderFollowerSimulation,
    LeaderPacket,
    run_headless,
)


def test_initializes_one_leader_and_three_followers():
    sim = LeaderFollowerSimulation()
    assert len(sim.vehicles) == 4
    assert [v.name for v in sim.vehicles] == ["LEADER", "F1", "F2", "F3"]
    assert sim.safety.minimum_distance(sim.vehicles) > sim.safety.minimum_separation


def test_followers_track_a_stationary_leader_formation_target():
    sim = LeaderFollowerSimulation()
    sim.step((1.0, 0.0))
    for _ in range(200):
        telemetry = sim.step((0.0, 0.0))
    packet = sim.communication.latest_packet
    expected = sim.formation_manager.targets(packet)
    errors = [np.linalg.norm(f.position - target)
              for f, target in zip(sim.followers, expected)]
    assert max(errors) < 0.35
    assert telemetry["link_ok"] is True


def test_formation_rotation_and_validation():
    manager = FormationManager("V")
    packet = LeaderPacket(np.zeros(2), np.zeros(2), np.pi / 2, 0.0)
    targets = manager.targets(packet)
    assert np.allclose(targets[0], (-2.0, -3.0), atol=1e-8)
    with pytest.raises(ValueError):
        manager.set_formation("CIRCLE")


def test_communication_loss_causes_followers_to_hold_and_recovers():
    sim = LeaderFollowerSimulation(communication_timeout=0.2)
    sim.toggle_communication()
    for _ in range(10):
        telemetry = sim.step((0.5, 0.0))
    assert telemetry["link_ok"] is False
    follower_positions = [f.position.copy() for f in sim.followers]
    for _ in range(5):
        sim.step((0.0, 0.0))
    assert all(np.linalg.norm(f.position - p) < 0.2
               for f, p in zip(sim.followers, follower_positions))
    sim.toggle_communication()
    assert sim.telemetry()["link_ok"] is True


def test_emergency_stop_brakes_leader_and_followers():
    sim = LeaderFollowerSimulation()
    for _ in range(20):
        sim.step((1.0, 0.0))
    sim.emergency_stop()
    for _ in range(30):
        sim.step((1.0, 0.0))
    assert np.linalg.norm(sim.leader.velocity) < 1e-8
    assert all(np.linalg.norm(f.velocity) < 1e-8 for f in sim.followers)
    assert sim.telemetry()["estop"] is True


def test_headless_demo_is_finite_and_repeatable():
    first, history_a = run_headless(steps=120)
    second, history_b = run_headless(steps=120)
    assert len(history_a) == 121
    assert np.isfinite([row["minimum_separation"] for row in history_a]).all()
    assert np.allclose(first.leader.position, second.leader.position)
    assert history_a[-1]["formation"] == "V"


def test_invalid_command_is_rejected():
    sim = LeaderFollowerSimulation()
    with pytest.raises(ValueError):
        sim.step((1.0, 2.0, 3.0))
