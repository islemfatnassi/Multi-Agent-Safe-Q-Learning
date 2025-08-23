from train import train

if __name__ == "__main__":
    agents, env = train()
    state = env.reset()
    actions = [agent.Q.argmax() for agent in agents]
    state, rewards, _, _ = env.step(actions)
    print("Actions des agents :", actions)
    print("Récompenses :", rewards)
