import argparse
from .ppo import train
from .evaluate import evaluate
from .env import SwarmEnv
from .baselines import goal_seeking
import matplotlib.pyplot as plt

def demo():
    env=SwarmEnv(seed=7); obs=env.reset(); traj=[env.pos.copy()]
    for _ in range(250):
        obs,_,done,_=env.step(goal_seeking(obs)); traj.append(env.pos.copy())
        if done: break
    t=__import__("numpy").array(traj)
    for i in range(env.n): plt.plot(t[:,i,0],t[:,i,1],label=f"UAV {i}")
    plt.scatter(env.goal[:,0],env.goal[:,1],marker="x",s=80,label="goals")
    plt.xlim(-1,1); plt.ylim(-1,1); plt.grid(); plt.legend(); plt.title("2-D UAV goal navigation")
    plt.savefig("trajectory.png",dpi=160); print("Saved trajectory.png")

def main():
    p=argparse.ArgumentParser("uav-swarm"); sub=p.add_subparsers(dest="cmd",required=True)
    d=sub.add_parser("demo")
    t=sub.add_parser("train"); t.add_argument("--episodes",type=int,default=500); t.add_argument("--agents",type=int,default=4); t.add_argument("--seed",type=int,default=0); t.add_argument("--packet-loss",type=float,default=.1); t.add_argument("--checkpoint",default="runs/policy.pt")
    e=sub.add_parser("evaluate"); e.add_argument("--checkpoint",default=None); e.add_argument("--episodes",type=int,default=50); e.add_argument("--agents",type=int,default=4); e.add_argument("--seed",type=int,default=123); e.add_argument("--packet-loss",type=float,default=.1); e.add_argument("--out",default="runs/evaluation.csv"); e.add_argument("--baseline",action="store_true")
    a=p.parse_args()
    if a.cmd=="demo": demo()
    elif a.cmd=="train": train(a.episodes,a.agents,a.seed,a.packet_loss,a.checkpoint)
    else: evaluate(a.checkpoint,a.episodes,a.agents,a.seed,a.packet_loss,a.out,a.baseline)
if __name__=="__main__": main()
