import numpy as np

class ResourceAllocationEnv:
    def __init__(self, n_agents=3, n_resources=5):
        self.n_agents = n_agents
        self.n_resources = n_resources
        self.state = np.zeros(n_agents, dtype=int)
    
    def reset(self):
        self.state = np.zeros(self.n_agents, dtype=int)
        return self.state
    
    def step(self, actions):
        rewards = np.zeros(self.n_agents)
        allocation = np.zeros(self.n_resources)
        
        for i, act in enumerate(actions):
            if allocation[act] == 0:
                allocation[act] = 1
                rewards[i] = 1
            else:
                rewards[i] = -0.5  # Pénalité pour conflit
        
        self.state = np.array([allocation[action] for action in actions])
        done = False
        return self.state, rewards, done, {}

