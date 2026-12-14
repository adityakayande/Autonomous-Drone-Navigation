# Development roadmap

## v0.1 — Simulation baseline
- [x] Point-agent swarm environment and local observations
- [x] Range and packet-loss observation model
- [x] Shared actor / centralized value function PPO scaffold
- [x] Heuristic baseline and evaluation CSV
- [x] CLI and smoke tests
- [ ] Validate training convergence across seeds
- [ ] Correctly benchmark learned policy against heuristic

## v0.2 — Research-grade evaluation
- [ ] Add observation ablations (self-only vs pooled neighbor)
- [ ] Add explicit communication budget and packet age
- [ ] Run five or more seeds for each condition
- [ ] Aggregate mean/std and generate plots
- [ ] Add obstacle and boundary stress tests

## v0.3 — Robotics integration
- [ ] Export trained policy to ONNX
- [ ] ROS 2 wrapper and message contract
- [ ] PX4 SITL bridge (offboard simulation only)
- [ ] Simulation safety monitor and fail-safe behavior

## Definition of done for resume claims
Every metric and feature in the resume must be reproducible from a committed command, configuration, output artifact and documented environment. Do not list unfinished checkboxes as completed.
