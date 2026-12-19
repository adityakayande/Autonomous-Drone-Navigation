"""Matplotlib keyboard interface for the leader/follower simulation."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from .leader_follower import LeaderFollowerSimulation


KEY_COMMANDS = {
    "w": (0.0, 1.0), "up": (0.0, 1.0),
    "s": (0.0, -1.0), "down": (0.0, -1.0),
    "a": (-1.0, 0.0), "left": (-1.0, 0.0),
    "d": (1.0, 0.0), "right": (1.0, 0.0),
}


def launch_interactive(formation: str = "V", csv_path: str | None = None) -> None:
    sim = LeaderFollowerSimulation(formation=formation)
    pressed: set[str] = set()
    trails = [[] for _ in sim.vehicles]
    log: list[dict[str, float | bool | str]] = []

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.canvas.manager.set_window_title("Human-Supervised Leader–Follower UAV Simulation")
    ax.set_title("Leader–Follower UAV Coordination | 2D Kinematic Simulation")
    ax.set_xlabel("World X (simulation units)")
    ax.set_ylabel("World Y (simulation units)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_xlim(-25, 25)
    ax.set_ylim(-25, 25)

    colors = ("#d62728", "#1f77b4", "#2ca02c", "#9467bd")
    scatters = [ax.scatter([], [], s=115 if i == 0 else 80, color=colors[i],
                           marker="*" if i == 0 else "o", label=vehicle.name)
                for i, vehicle in enumerate(sim.vehicles)]
    lines = [ax.plot([], [], color=colors[i], alpha=0.35, linewidth=1.2)[0]
             for i in range(len(sim.vehicles))]
    target_scatter = ax.scatter([], [], marker="x", s=65, color="black", label="Follower targets")
    status = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top",
                     family="monospace", fontsize=9,
                     bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.8"})
    help_text = ("WASD / arrows: move leader | SPACE: emergency stop | ENTER: release stop\n"
                 "F: cycle formation | L: toggle telemetry link | Q: close window")
    ax.text(0.02, 0.02, help_text, transform=ax.transAxes, va="bottom", fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.8"})
    ax.legend(loc="upper right")

    def on_press(event) -> None:
        key = (event.key or "").lower()
        if key in KEY_COMMANDS:
            pressed.add(key)
        elif key == " " or key == "space":
            sim.emergency_stop()
            pressed.clear()
        elif key == "enter":
            sim.reset_emergency_stop()
        elif key == "f":
            sim.cycle_formation()
        elif key == "l":
            sim.toggle_communication()
        elif key == "q":
            plt.close(fig)

    def on_release(event) -> None:
        key = (event.key or "").lower()
        pressed.discard(key)

    fig.canvas.mpl_connect("key_press_event", on_press)
    fig.canvas.mpl_connect("key_release_event", on_release)

    def update(_frame):
        command = np.zeros(2, dtype=np.float64)
        for key in pressed:
            command += np.asarray(KEY_COMMANDS[key], dtype=np.float64)
        telemetry = sim.step(command)
        log.append(telemetry)
        for i, vehicle in enumerate(sim.vehicles):
            scatters[i].set_offsets(vehicle.position.reshape(1, 2))
            trails[i].append(vehicle.position.copy())
            trail = np.asarray(trails[i])
            lines[i].set_data(trail[:, 0], trail[:, 1])
        packet = sim.communication.latest_packet
        if packet is not None and telemetry["link_ok"]:
            targets = sim.formation_manager.targets(packet)
            target_scatter.set_offsets(np.asarray(targets))
        else:
            target_scatter.set_offsets(np.empty((0, 2)))
        link_label = "CONNECTED" if telemetry["link_ok"] else "LOST - FOLLOWERS HOLD"
        stop_label = "ACTIVE" if not telemetry["estop"] else "EMERGENCY STOP"
        status.set_text(
            f"t = {telemetry['time']:6.2f}s   Formation: {telemetry['formation']}\n"
            f"Leader speed: {telemetry['leader_speed']:.2f}   Link: {link_label}\n"
            f"Minimum separation: {telemetry['minimum_separation']:.2f}   Safety: {stop_label}"
        )
        return [*scatters, *lines, target_scatter, status]

    animation = FuncAnimation(fig, update, interval=sim.dt * 1000, blit=False,
                              cache_frame_data=False)
    # Keep a live reference for Matplotlib's animation timer.
    fig._leader_follower_animation = animation
    plt.tight_layout()
    plt.show()

    if csv_path and log:
        destination = Path(csv_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(log[0]))
            writer.writeheader()
            writer.writerows(log)
        print(f"Telemetry saved to {destination}")
