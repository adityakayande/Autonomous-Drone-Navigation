import torch
from torch import nn

class ActorCritic(nn.Module):
    def __init__(self, obs_dim=10, state_dim=12, hidden=128):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(obs_dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,2))
        self.log_std=nn.Parameter(torch.full((2,),-0.7))
        self.critic=nn.Sequential(nn.Linear(state_dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,1))
    def act(self,obs):
        mean=self.actor(obs); std=self.log_std.exp().expand_as(mean)
        dist=torch.distributions.Normal(mean,std)
        raw=dist.rsample(); action=torch.tanh(raw)
        # log probability correction for tanh squashing
        logp=(dist.log_prob(raw)-torch.log(1-action.pow(2)+1e-6)).sum(-1)
        return action,logp
    def evaluate_actions(self,obs,actions):
        # PPO uses bounded actions; inverse tanh for approximate density evaluation
        z=torch.atanh(actions.clamp(-0.999,0.999))
        mean=self.actor(obs); std=self.log_std.exp().expand_as(mean)
        dist=torch.distributions.Normal(mean,std)
        logp=(dist.log_prob(z)-torch.log(1-actions.pow(2)+1e-6)).sum(-1)
        return logp,dist.entropy().sum(-1)
    def value(self,state): return self.critic(state).squeeze(-1)
