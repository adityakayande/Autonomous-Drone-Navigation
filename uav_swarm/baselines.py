import numpy as np

def goal_seeking(obs):
    """Independent proportional goal-seeking baseline; neighbor features ignored."""
    delta=obs[:,6:8]
    return np.clip(delta*3.0,-1,1)
