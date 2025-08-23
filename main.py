from train import train

if __name__ == "__main__":
    print("Début du training Multi-Agent Safe Q-Learning...")
    agents, env = train()
    print("Training terminé. Test final :")
    
    state = env.reset()
    actions = [agent.Q.argmax() for agent in agents]
    state, rewards, _, _ = env.step(actions)
    print("Actions finales :", actions)
    print("Récompenses finales :", rewards)
