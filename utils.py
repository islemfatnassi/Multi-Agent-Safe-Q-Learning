import random

def epsilon_greedy(Q_table, state, epsilon=0.2):
    if random.uniform(0,1) < epsilon:
        return random.randint(0, Q_table.shape[1]-1)
    else:
        return Q_table[state].argmax()
