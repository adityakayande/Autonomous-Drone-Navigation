# Milestone 1 — Human-Supervised Leader–Follower Simulation

## Scope

A lightweight 2-D, fixed-step kinematic simulation with one keyboard-controlled
leader and three autonomous followers. It is a software coordination prototype,
not a flight dynamics model, safety-certified controller, or real-UAV system.
It runs independently of the existing communication-aware MARL benchmark.

## Components

- `LeaderFollowerSimulation`: owns vehicle state and the simulation clock.
- `FormationManager`: transforms body-frame follower slots into world coordinates.
- `CommunicationManager`: publishes an in-process leader-state packet and detects
  stale telemetry using a timeout.
- `SafetySupervisor`: monitors closest pairwise separation and applies bounded
  repulsive acceleration when vehicles approach the configured threshold.
- `leader_follower_view`: Matplotlib keyboard interface and live telemetry.

## Controls

| Key | Action |
| --- | --- |
| W / Up | Move leader in +Y |
| S / Down | Move leader in -Y |
| A / Left | Move leader in -X |
| D / Right | Move leader in +X |
| Space | Emergency stop / brake all vehicles |
| Enter | Release emergency stop |
| F | Cycle V, LINE and ECHELON formations |
| L | Toggle leader telemetry link (followers hold on timeout) |
| Q | Close the viewer |

The leader input is a normalized 2-D world-frame velocity command. Followers use
PD position/velocity tracking of their assigned relative slots. Heading is
estimated from leader velocity; this is not a full attitude or yaw controller.

## Setup on Ubuntu 24.04 in WSL 2

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip python3-tk

git clone https://github.com/adityakayande/Autonomous-Drone-Navigation.git
cd Autonomous-Drone-Navigation

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-m1.txt
```

No ROS 2, PX4, Gazebo, PyTorch or CUDA installation is needed for this milestone.
Matplotlib's interactive window requires WSLg (or another working X/Wayland display).

## Run and validate

```bash
# Interactive keyboard-controlled viewer
python -m uav_swarm.cli leader-follower

# Run a deterministic headless smoke scenario and write telemetry
python -m uav_swarm.cli leader-follower --headless --steps 800 --csv runs/leader_follower.csv

# Unit tests
python -m pytest -q
```

## Model and limitations

The vehicles are point-mass kinematic agents in a 2-D plane. The leader's
velocity changes are acceleration-limited. Followers track formation slots using
proportional-derivative feedback. The communication link is an in-process state
packet with a simulated enable/disable switch and timeout; it is not a network,
radio, MAVLink, DDS or ROS 2 transport. The separation supervisor is a simple
simulation guard, not a collision-avoidance guarantee. The emergency stop is a
simulated braking behaviour and must not be interpreted as a real aircraft
failsafe.

The project should not be used to control real aircraft. Real-world integration
would require a separate requirements, hazard-analysis, validation and qualified
safety-engineering effort.
