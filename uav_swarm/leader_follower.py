"""Lightweight 2-D human-supervised leader/follower UAV coordination.

This is a kinematic software simulation, not a flight dynamics model or
flight-control system. It is intentionally independent of the existing MARL
navigation benchmark in :mod:`uav_swarm.env`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable
import math

import numpy as np

Vec2 = np.ndarray


def _vec2(value: Iterable[float], name: str) -> Vec2:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (2,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite 2D vector")
    return result.copy()


def _limit_norm(vector: Vec2, maximum: float) -> Vec2:
    magnitude = float(np.linalg.norm(vector))
    if magnitude > maximum > 0.0:
        return vector * (maximum / magnitude)
    return vector.copy()


@dataclass
class UAVState:
    """Position and velocity of one simulated vehicle in a 2-D world."""

    name: str
    position: Vec2
    velocity: Vec2 = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    heading: float = 0.0

    def __post_init__(self) -> None:
        self.position = _vec2(self.position, "position")
        self.velocity = _vec2(self.velocity, "velocity")
        if not math.isfinite(self.heading):
            raise ValueError("heading must be finite")


@dataclass(frozen=True)
class LeaderPacket:
    """Latest leader state received by the follower subsystem."""

    position: Vec2
    velocity: Vec2
    heading: float
    timestamp: float


class FormationManager:
    """Transforms body-frame formation slots into world-frame targets.

    Body-frame +x is forward and +y is left. The slot coordinates are kept
    separate from controllers so additional formations can be added cleanly.
    """

    _SLOTS = {
        "V": ((-3.0, 2.0), (-3.0, -2.0), (-6.0, 0.0)),
        "LINE": ((-3.0, 0.0), (-6.0, 0.0), (-9.0, 0.0)),
        "ECHELON": ((-3.0, 2.0), (-6.0, 4.0), (-9.0, 6.0)),
    }

    def __init__(self, formation: str = "V") -> None:
        self.set_formation(formation)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._SLOTS)

    def set_formation(self, formation: str) -> None:
        normalized = formation.upper()
        if normalized not in self._SLOTS:
            raise ValueError(f"formation must be one of {', '.join(self._SLOTS)}")
        self.formation = normalized

    def targets(self, packet: LeaderPacket) -> list[Vec2]:
        c, s = math.cos(packet.heading), math.sin(packet.heading)
        rotation = np.array(((c, -s), (s, c)), dtype=np.float64)
        return [packet.position + rotation @ np.asarray(slot, dtype=np.float64)
                for slot in self._SLOTS[self.formation]]


class CommunicationManager:
    """In-process leader telemetry channel with a configurable timeout."""

    def __init__(self, timeout: float = 1.0) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = float(timeout)
        self.enabled = True
        self.latest_packet: LeaderPacket | None = None

    def transmit(self, leader: UAVState, now: float) -> None:
        if self.enabled:
            self.latest_packet = LeaderPacket(
                leader.position.copy(), leader.velocity.copy(), leader.heading, now
            )

    def link_ok(self, now: float) -> bool:
        return (self.enabled and self.latest_packet is not None
                and now - self.latest_packet.timestamp <= self.timeout)

    def packet_age(self, now: float) -> float:
        if self.latest_packet is None:
            return math.inf
        return max(0.0, now - self.latest_packet.timestamp)


class SafetySupervisor:
    """Basic separation monitor and bounded repulsive correction."""

    def __init__(self, minimum_separation: float = 1.5,
                 repulsion_gain: float = 2.0) -> None:
        if minimum_separation <= 0 or repulsion_gain < 0:
            raise ValueError("invalid safety parameters")
        self.minimum_separation = float(minimum_separation)
        self.repulsion_gain = float(repulsion_gain)

    def minimum_distance(self, vehicles: list[UAVState]) -> float:
        if len(vehicles) < 2:
            return math.inf
        positions = np.stack([vehicle.position for vehicle in vehicles])
        distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
        distances[np.diag_indices_from(distances)] = np.inf
        return float(np.min(distances))

    def apply(self, vehicles: list[UAVState], accelerations: list[Vec2]) -> list[Vec2]:
        corrected = [a.copy() for a in accelerations]
        for i in range(len(vehicles)):
            for j in range(i + 1, len(vehicles)):
                delta = vehicles[i].position - vehicles[j].position
                distance = float(np.linalg.norm(delta))
                if 1e-9 < distance < self.minimum_separation:
                    strength = self.repulsion_gain * (self.minimum_separation - distance)
                    push = delta / distance * strength
                    corrected[i] += push
                    corrected[j] -= push
        return [_limit_norm(a, 5.0) for a in corrected]


class LeaderFollowerSimulation:
    """Four-vehicle leader/follower simulator with deterministic fixed-step updates."""

    def __init__(self, formation: str = "V", dt: float = 0.05,
                 max_speed: float = 5.0, leader_acceleration: float = 4.0,
                 follower_kp: float = 1.8, follower_kd: float = 1.4,
                 max_acceleration: float = 5.0, communication_timeout: float = 1.0,
                 minimum_separation: float = 1.5) -> None:
        if dt <= 0 or max_speed <= 0 or leader_acceleration <= 0:
            raise ValueError("dt, max_speed and leader_acceleration must be positive")
        self.dt = float(dt)
        self.max_speed = float(max_speed)
        self.leader_acceleration = float(leader_acceleration)
        self.follower_kp = float(follower_kp)
        self.follower_kd = float(follower_kd)
        self.max_acceleration = float(max_acceleration)
        self.leader = UAVState("LEADER", np.array((0.0, 0.0)))
        self.followers = [UAVState(f"F{i + 1}", np.zeros(2)) for i in range(3)]
        self.formation_manager = FormationManager(formation)
        self.communication = CommunicationManager(communication_timeout)
        self.safety = SafetySupervisor(minimum_separation)
        self.time = 0.0
        self.estop = False
        self._initialize_followers()
        self.communication.transmit(self.leader, self.time)

    @property
    def vehicles(self) -> list[UAVState]:
        return [self.leader, *self.followers]

    @property
    def formation(self) -> str:
        return self.formation_manager.formation

    def _initialize_followers(self) -> None:
        packet = LeaderPacket(self.leader.position.copy(), self.leader.velocity.copy(),
                              self.leader.heading, self.time)
        for follower, target in zip(self.followers, self.formation_manager.targets(packet)):
            follower.position = target.copy()
            follower.velocity = np.zeros(2, dtype=np.float64)

    def set_formation(self, formation: str) -> None:
        self.formation_manager.set_formation(formation)

    def cycle_formation(self) -> str:
        names = self.formation_manager.names
        index = (names.index(self.formation) + 1) % len(names)
        self.set_formation(names[index])
        return self.formation

    def toggle_communication(self) -> bool:
        self.communication.enabled = not self.communication.enabled
        if self.communication.enabled:
            self.communication.transmit(self.leader, self.time)
        return self.communication.enabled

    def emergency_stop(self) -> None:
        self.estop = True

    def reset_emergency_stop(self) -> None:
        self.estop = False

    def _update_leader(self, command: Vec2) -> None:
        desired = _limit_norm(command, 1.0) * self.max_speed
        delta_v = _limit_norm(desired - self.leader.velocity,
                              self.leader_acceleration * self.dt)
        self.leader.velocity = _limit_norm(self.leader.velocity + delta_v, self.max_speed)
        self.leader.position += self.leader.velocity * self.dt
        speed = float(np.linalg.norm(self.leader.velocity))
        if speed > 0.08:
            self.leader.heading = math.atan2(self.leader.velocity[1], self.leader.velocity[0])

    def _follower_accelerations(self, packet: LeaderPacket) -> list[Vec2]:
        targets = self.formation_manager.targets(packet)
        accelerations: list[Vec2] = []
        for follower, target in zip(self.followers, targets):
            position_error = target - follower.position
            velocity_error = packet.velocity - follower.velocity
            acceleration = self.follower_kp * position_error + self.follower_kd * velocity_error
            accelerations.append(_limit_norm(acceleration, self.max_acceleration))
        return accelerations

    def step(self, leader_command: Iterable[float] = (0.0, 0.0)) -> dict[str, float | bool | str]:
        """Advance one time step. Command components are normalized world x/y."""
        command = _vec2(leader_command, "leader_command")
        if self.estop:
            command[:] = 0.0
        self._update_leader(command)
        self.time += self.dt
        self.communication.transmit(self.leader, self.time)
        link_ok = self.communication.link_ok(self.time)

        if self.estop or not link_ok:
            # Fail closed: followers brake and hold rather than extrapolating stale state.
            accelerations = [-f.velocity / self.dt for f in self.followers]
        else:
            packet = self.communication.latest_packet
            assert packet is not None
            accelerations = self._follower_accelerations(packet)

        all_accelerations = [np.zeros(2, dtype=np.float64), *accelerations]
        corrected = self.safety.apply(self.vehicles, all_accelerations)
        for follower, acceleration in zip(self.followers, corrected[1:]):
            follower.velocity = _limit_norm(
                follower.velocity + acceleration * self.dt, self.max_speed
            )
            follower.position += follower.velocity * self.dt

        for vehicle in self.vehicles:
            if np.linalg.norm(vehicle.velocity) > 0.08:
                vehicle.heading = math.atan2(vehicle.velocity[1], vehicle.velocity[0])

        return self.telemetry()

    def telemetry(self) -> dict[str, float | bool | str]:
        return {
            "time": self.time,
            "formation": self.formation,
            "link_ok": self.communication.link_ok(self.time),
            "packet_age": self.communication.packet_age(self.time),
            "estop": self.estop,
            "minimum_separation": self.safety.minimum_distance(self.vehicles),
            "leader_speed": float(np.linalg.norm(self.leader.velocity)),
        }


def run_headless(steps: int = 800, formation: str = "V") -> tuple[LeaderFollowerSimulation, list[dict[str, float | bool | str]]]:
    """Run a repeatable test route without a display server."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    sim = LeaderFollowerSimulation(formation=formation)
    history = [sim.telemetry()]
    # A smooth rectangular route; commands are normalized and change by leg.
    for index in range(steps):
        phase = (index // max(1, steps // 4)) % 4
        commands = ((0.7, 0.0), (0.0, 0.7), (-0.7, 0.0), (0.0, -0.7))
        history.append(sim.step(commands[phase]))
    return sim, history
