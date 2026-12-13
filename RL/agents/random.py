import numpy as np


class RandomAgent:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def select_action(self, observation, mask):
        legal = np.flatnonzero(mask)
        if not len(legal):
            raise ValueError("No legal decision (terminal or wrong seat)")
        return int(self.rng.choice(legal))
