from env import ResourceAllocationEnv
from agent import Agent

def train(n_agents=3, n_resources=5, episodes=500):
    env = ResourceAllocationEnv(n_agents, n_resources)
    agents = [Agent(n_resources) for _ in range(n_agents)]
    
    for ep in range(episodes):
        state = env.reset()
        done = False
        while not done:
            actions = [agents[i].choose_action(state[i]) for i in range(n_agents)]
            next_state, rewards, done, _ = env.step(actions)
            
            for i in range(n_agents):
                agents[i].update_Q(state[i], actions[i], rewards[i], next_state[i])
            
            state = next_state
    return agents, env
