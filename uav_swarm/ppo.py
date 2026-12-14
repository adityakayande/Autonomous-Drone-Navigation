from __future__ import annotations
import numpy as np, torch
from .env import SwarmEnv
from .models import ActorCritic

def train(episodes=500,n_agents=4,seed=0,packet_loss=0.1,save="runs/policy.pt"):
    torch.manual_seed(seed); np.random.seed(seed)
    env=SwarmEnv(n_agents=n_agents,seed=seed,packet_loss=packet_loss)
    obs_dim=10; state_dim=6*n_agents
    model=ActorCritic(obs_dim,state_dim); opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    gamma=.99; lam=.95; clip=.2
    history=[]
    for ep in range(episodes):
        obs=env.reset(); rows=[]; ep_reward=0.; done=False
        while not done:
            state=env.global_state
            ot=torch.tensor(obs)
            with torch.no_grad():
                act,lp=model.act(ot); val=model.value(torch.tensor(state)).item()
            nxt,reward,done,info=env.step(act.numpy())
            rows.append((obs,state,act.numpy(),lp.numpy(),reward, val, done))
            ep_reward+=float(reward.mean()); obs=nxt
        # per-agent GAE, centralized value repeated across agents
        adv=[]; ret=[]; gae=np.zeros(n_agents); nextv=0.
        for row in reversed(rows):
            _,_,_,_,r,v,d=row
            delta=r+gamma*(0 if d else nextv)-v
            gae=delta+gamma*lam*(0 if d else gae)
            adv.append(gae); ret.append(gae+v); nextv=v
        adv=np.concatenate(adv[::-1]); ret=np.concatenate(ret[::-1])
        ob=torch.tensor(np.concatenate([r[0] for r in rows]),dtype=torch.float32)
        st=torch.tensor(np.repeat(np.stack([r[1] for r in rows]),n_agents,axis=0),dtype=torch.float32)
        ac=torch.tensor(np.concatenate([r[2] for r in rows]),dtype=torch.float32)
        oldlp=torch.tensor(np.concatenate([r[3] for r in rows]),dtype=torch.float32)
        advt=torch.tensor(adv,dtype=torch.float32); rett=torch.tensor(ret,dtype=torch.float32)
        advt=(advt-advt.mean())/(advt.std()+1e-8)
        for _ in range(4):
            perm=torch.randperm(len(ob))
            for ix in perm.split(256):
                newlp,ent=model.evaluate_actions(ob[ix],ac[ix])
                ratio=(newlp-oldlp[ix]).exp()
                loss_pi=-torch.min(ratio*advt[ix],torch.clamp(ratio,1-clip,1+clip)*advt[ix]).mean()
                # critic input is global state repeated per agent; corresponding returns
                vpred=model.value(st[ix]); loss_v=.5*(vpred-rett[ix]).pow(2).mean()
                loss=loss_pi+.5*loss_v-.01*ent.mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        history.append(ep_reward)
        if (ep+1)%25==0: print(f"episode {ep+1}/{episodes} mean25={np.mean(history[-25:]):.3f} success={info['success']}")
    import os
    os.makedirs(os.path.dirname(save) or ".",exist_ok=True)
    torch.save({"model":model.state_dict(),"n_agents":n_agents,"obs_dim":obs_dim,"state_dim":state_dim},save)
    return history
