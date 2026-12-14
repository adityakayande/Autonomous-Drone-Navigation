import numpy as np
from uav_swarm.env import SwarmEnv
from uav_swarm.baselines import goal_seeking

def test_shapes_and_bounds():
    env=SwarmEnv(n_agents=3,seed=1)
    obs=env.reset()
    assert obs.shape==(3,10)
    nxt,r,done,info=env.step(goal_seeking(obs))
    assert nxt.shape==(3,10) and r.shape==(3,)
    assert np.isfinite(nxt).all()

def test_packet_loss_validation():
    try: SwarmEnv(packet_loss=1.0)
    except ValueError: pass
    else: raise AssertionError("expected invalid packet loss")
