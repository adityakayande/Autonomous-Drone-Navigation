from __future__ import annotations
import numpy as np

class SwarmEnv:
    """Small 2-D kinematic cooperative-navigation benchmark.

    Agents are point masses; communication is an observation channel, not a
    radio/network stack. Reward shaping is intentionally transparent.
    """
    def __init__(self, n_agents=4, seed=0, world=1.0, comm_range=0.45, packet_loss=0.0,
                 max_steps=250, dt=0.04):
        if n_agents < 2: raise ValueError("n_agents must be >= 2")
        if not 0 <= packet_loss < 1: raise ValueError("packet_loss must be in [0,1)")
        self.n=n_agents; self.world=world; self.comm_range=comm_range
        self.packet_loss=packet_loss; self.max_steps=max_steps; self.dt=dt
        self.rng=np.random.default_rng(seed); self.reset()

    def reset(self):
        self.pos=self.rng.uniform(-0.75,0.75,(self.n,2))
        self.goal=self.rng.uniform(-0.75,0.75,(self.n,2))
        self.vel=np.zeros((self.n,2)); self.steps=0
        self.last_neighbors=np.zeros((self.n,self.n),dtype=bool)
        return self.observe()

    def observe(self):
        # Own state(6) + pooled visible neighbor relative position/velocity(4)
        obs=[]
        for i in range(self.n):
            delta=self.goal[i]-self.pos[i]
            mask=np.linalg.norm(self.pos-self.pos[i],axis=1)<self.comm_range
            mask[i]=False
            mask &= self.rng.random(self.n)>=self.packet_loss
            self.last_neighbors[i]=mask
            rel=self.pos[mask]-self.pos[i]
            rv=self.vel[mask]-self.vel[i]
            pooled=np.concatenate([rel.mean(0),rv.mean(0)]) if len(rel) else np.zeros(4)
            obs.append(np.concatenate([self.pos[i],self.vel[i],delta,pooled]))
        return np.asarray(obs,dtype=np.float32)

    def step(self, actions):
        a=np.clip(np.asarray(actions,dtype=np.float32),-1,1)
        if a.shape!=(self.n,2): raise ValueError(f"actions must be ({self.n},2)")
        prev=np.linalg.norm(self.goal-self.pos,axis=1)
        self.vel=np.clip(self.vel+0.035*a,-0.06,0.06)
        self.pos=np.clip(self.pos+self.vel,-self.world,self.world)
        now=np.linalg.norm(self.goal-self.pos,axis=1)
        reached=now<0.07
        pair=np.linalg.norm(self.pos[:,None,:]-self.pos[None,:,:],axis=-1)
        collision=(pair<0.08)&(~np.eye(self.n,dtype=bool))
        coll_agents=collision.any(axis=1)
        reward=(prev-now)*8.0-0.015-0.15*coll_agents
        reward += reached.astype(float)*0.25
        self.steps+=1
        done=bool(reached.all() or self.steps>=self.max_steps)
        info={"success":bool(reached.all()),"reached":int(reached.sum()),
              "collisions":int(np.triu(collision,1).sum()),
              "communication_edges":int(self.last_neighbors.sum())}
        return self.observe(),reward.astype(np.float32),done,info

    @property
    def global_state(self):
        return np.concatenate([self.pos.flatten(),self.vel.flatten(),self.goal.flatten()]).astype(np.float32)
