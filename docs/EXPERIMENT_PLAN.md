# Experimental protocol

## Research question
How do local neighbor-state messages and imperfect message availability affect cooperative goal completion in a small shared-policy multi-agent navigation benchmark?

## Conditions
- Independent: policy sees only own state/goal (ablate pooled neighbor feature).
- Ideal communication: neighbors in configured range, no packet loss.
- Constrained communication: range-limited visibility and packet drops (0.1, 0.3, 0.5).
- Heuristic baseline: proportional goal seeking.

## Metrics
- success rate (all agents reach goal)
- mean episode return
- mean steps
- collision count
- available communication edges per step

## Protocol
Use at least 5 seeds per condition, fixed evaluation episode count and identical scenario generation. Report mean and standard deviation. Avoid comparing a single lucky seed. Include failure cases and disclose simulator simplifications.

## Limitations
The initial observation pooling is not a learned communication protocol; packet loss is sampled per observation and delay is not yet modeled as a queue. The environment has point-agent kinematics, no obstacles, no wind, no radio propagation, no estimator noise and no PX4 dynamics. Do not claim operational swarm capability.
