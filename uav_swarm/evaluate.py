import numpy as np, torch, csv, os
from .env import SwarmEnv
from .models import ActorCritic
from .baselines import goal_seeking

def evaluate(checkpoint=None,episodes=50,n_agents=4,seed=123,packet_loss=0.1,out="runs/evaluation.csv",baseline=False):
    env=SwarmEnv(n_agents=n_agents,seed=seed,packet_loss=packet_loss)
    model=None
    if checkpoint:
        ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
        model=ActorCritic(ck["obs_dim"],ck["state_dim"]); model.load_state_dict(ck["model"]); model.eval()
    rows=[]
    for e in range(episodes):
        obs=env.reset(); total=0.; done=False; collisions=0
        while not done:
            if baseline or model is None: actions=goal_seeking(obs)
            else:
                with torch.no_grad(): actions=torch.tanh(model.actor(torch.tensor(obs))).numpy()
            obs,reward,done,info=env.step(actions); total+=float(reward.mean()); collisions+=info["collisions"]
        rows.append({"episode":e,"success":int(info["success"]),"return":total,"steps":env.steps,"collisions":collisions})
    os.makedirs(os.path.dirname(out) or ".",exist_ok=True)
    with open(out,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"success_rate={np.mean([r['success'] for r in rows]):.3f} mean_return={np.mean([r['return'] for r in rows]):.3f} mean_collisions={np.mean([r['collisions'] for r in rows]):.3f}")
    return rows
