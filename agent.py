import numpy as np
import random

class Agent:
    def __init__(self, n_resources, alpha=0.1, gamma=0.9, epsilon=0.2):
        self.n_resources = n_resources
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.Q = np.zeros((n_resources, n_resources))
    
    def choose_action(self, state):
        """
        Choix d'action selon une stratégie epsilon-greedy
        """
        state = int(state)  # s'assurer que state est un entier
        if random.uniform(0, 1) < self.epsilon:
            return random.randint(0, self.n_resources - 1)
        else:
            return np.argmax(self.Q[state])
    
    def update_Q(self, state, action, reward, next_state):
        """
        Mise à jour de la Q-table pour un agent
        """
        state = int(state)
        next_state = int(next_state)
        
        best_next = np.max(self.Q[next_state])
        self.Q[state, action] = self.Q[state, action] + \
            self.alpha * (reward + self.gamma * best_next - self.Q[state, action])
