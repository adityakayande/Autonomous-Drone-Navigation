"""Command-line entry point for UAV swarm experiments."""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser("uav-swarm")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("demo", help="run the original independent-goal navigation demo")
    train_parser = sub.add_parser("train", help="train the existing PPO benchmark")
    train_parser.add_argument("--episodes", type=int, default=500)
    train_parser.add_argument("--agents", type=int, default=4)
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.add_argument("--packet-loss", type=float, default=0.1)
    train_parser.add_argument("--checkpoint", default="runs/policy.pt")
    eval_parser = sub.add_parser("evaluate", help="evaluate the existing PPO benchmark")
    eval_parser.add_argument("--checkpoint", default=None)
    eval_parser.add_argument("--episodes", type=int, default=50)
    eval_parser.add_argument("--agents", type=int, default=4)
    eval_parser.add_argument("--seed", type=int, default=123)
    eval_parser.add_argument("--packet-loss", type=float, default=0.1)
    eval_parser.add_argument("--out", default="runs/evaluation.csv")
    eval_parser.add_argument("--baseline", action="store_true")

    lf_parser = sub.add_parser("leader-follower", help="run the 1+3 leader-follower simulator")
    lf_parser.add_argument("--formation", choices=("V", "LINE", "ECHELON"), default="V")
    lf_parser.add_argument("--headless", action="store_true",
                           help="run a repeatable route without opening a window")
    lf_parser.add_argument("--steps", type=int, default=800)
    lf_parser.add_argument("--csv", default=None, help="optional telemetry CSV path")

    args = parser.parse_args()
    if args.cmd == "demo":
        import matplotlib.pyplot as plt
        import numpy as np
        from .env import SwarmEnv
        from .baselines import goal_seeking

        env = SwarmEnv(seed=7)
        obs = env.reset()
        trajectory = [env.pos.copy()]
        for _ in range(250):
            obs, _, done, _ = env.step(goal_seeking(obs))
            trajectory.append(env.pos.copy())
            if done:
                break
        positions = np.asarray(trajectory)
        for i in range(env.n):
            plt.plot(positions[:, i, 0], positions[:, i, 1], label=f"UAV {i}")
        plt.scatter(env.goal[:, 0], env.goal[:, 1], marker="x", s=80, label="goals")
        plt.xlim(-1, 1)
        plt.ylim(-1, 1)
        plt.grid(True)
        plt.legend()
        plt.title("2-D UAV goal navigation")
        plt.savefig("trajectory.png", dpi=160)
        print("Saved trajectory.png")
    elif args.cmd == "train":
        from .ppo import train
        train(args.episodes, args.agents, args.seed, args.packet_loss, args.checkpoint)
    elif args.cmd == "evaluate":
        from .evaluate import evaluate
        evaluate(args.checkpoint, args.episodes, args.agents, args.seed,
                 args.packet_loss, args.out, args.baseline)
    elif args.cmd == "leader-follower":
        if args.headless:
            import csv
            from pathlib import Path
            from .leader_follower import run_headless

            sim, history = run_headless(args.steps, args.formation)
            final = history[-1]
            minimum = min(float(row["minimum_separation"]) for row in history)
            print(f"Completed {args.steps} steps ({sim.time:.2f} simulated seconds)")
            print(f"Formation: {sim.formation}; minimum observed separation: {minimum:.3f}")
            print(f"Final leader position: {sim.leader.position.tolist()}")
            print(f"Final telemetry: link_ok={final['link_ok']}, estop={final['estop']}")
            if args.csv:
                destination = Path(args.csv)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(history[0]))
                    writer.writeheader()
                    writer.writerows(history)
                print(f"Telemetry saved to {destination}")
        else:
            from .leader_follower_view import launch_interactive
            launch_interactive(args.formation, args.csv)


if __name__ == "__main__":
    main()
