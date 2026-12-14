# Communication-Aware Decentralized UAV Coordination

A simulation-first portfolio/research project exploring shared-policy multi-agent reinforcement learning (MAPPO-style centralized training with decentralized execution) for cooperative UAV navigation under constrained neighbor communication.

> **Scope & honesty:** This repository is an independent implementation inspired by embedded RL UAV-control literature. It does not reproduce or contain the thesis authors' code. The initial environment is a 2-D kinematic simulator, not flight-certified software. No PX4 or real-aircraft integration is claimed.

## Features
- Configurable 3–8-agent 2-D cooperative goal-navigation environment
- Local observations and optional neighbor message exchange
- Communication range, stochastic packet loss and message-age/delay approximation
- Shared actor and centralized critic PPO training (CTDE)
- Rule-based baseline and deterministic evaluation
- Metrics: success, collisions, episode return, steps and communication availability
- Reproducible CLI, CSV output and trajectory plotting

## Quick start (Python 3.10+)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m uav_swarm.cli demo
python -m uav_swarm.cli train --episodes 800 --agents 4
python -m uav_swarm.cli evaluate --checkpoint runs/policy.pt --episodes 100
```

Training is compute-light but stochastic; tune episode count and seed. The included smoke test:
```bash
python -m pytest
```

## Model and experiment
Each agent receives normalized own position/velocity, goal-relative vector, and pooled neighbor information. Communication is simulated by availability of neighbor state packets, controlled by range and packet-drop probability. A shared actor produces bounded acceleration commands. During training, the critic receives the global state (centralized training); execution uses local observation only (decentralized execution).

The PPO implementation is intentionally compact for inspectability. Treat results as an experimental baseline, not a state-of-the-art claim. Run multiple seeds and compare to the heuristic baseline before drawing conclusions.

## Repository structure
- `uav_swarm/env.py`: multi-agent environment and communication model
- `uav_swarm/models.py`: shared actor / centralized critic
- `uav_swarm/ppo.py`: PPO rollout/update loop
- `uav_swarm/baselines.py`: heuristic controller
- `uav_swarm/evaluate.py`: evaluation and CSV metrics
- `uav_swarm/cli.py`: commands
- `tests/`: deterministic smoke tests

## Research extensions
1. Replace pooled neighbor state with learned message encoder / attention.
2. Add explicit time-stamped delayed packets and bandwidth accounting.
3. Compare no-communication, ideal-communication and constrained-communication conditions.
4. Add variable swarm sizes and held-out layouts.
5. Integrate policy as a companion-level ROS 2 node, then validate with PX4 SITL (not directly into flight control without safety review).

## Safety
This is a toy 2-D research simulation. It is not suitable for real-world flight, defense use, navigation, collision avoidance, or deployment. Real aircraft require validated estimators, safety envelopes, failsafes, hardware-in-the-loop and qualified review.

## Attribution
This repository is an independent project. Cite and respect licenses of any upstream thesis, simulator, PX4 or third-party assets you separately use. Do not copy upstream source without checking its license and attribution requirements.

## License
MIT for original files in this repository; third-party dependencies retain their own licenses.
