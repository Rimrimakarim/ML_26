import numpy as np
from game_engine.observation import OBSERVATION_SIZE
from game_engine.actions import ACTION_COUNT


class ReplayBuffer:
    """Array-backed uniform or proportional replay with a sum tree.

    Only filled rows are serialized. Priorities are raw |TD|+epsilon;
    exponentiation by alpha happens exactly once in the tree.
    """
    def __init__(self, capacity=100_000, seed=0, prioritized=False, alpha=.6):
        if capacity < 1 or not 0 <= alpha <= 1:
            raise ValueError("Invalid replay configuration")
        self.capacity = capacity
        self.prioritized = prioritized
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.position = self.size = 0
        self.max_priority = 1.
        self.observations = np.empty((capacity, OBSERVATION_SIZE), np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.next_masks = np.empty((capacity, ACTION_COUNT), bool)
        self.actions = np.empty(capacity, np.int64)
        self.rewards = np.empty(capacity, np.float32)
        self.discounts = np.empty(capacity, np.float32)
        self.terminated = np.empty(capacity, bool)
        self.truncated = np.empty(capacity, bool)
        self.episode_ids = np.empty(capacity, np.int64)
        self.seat_ids = np.empty(capacity, np.int8)
        self.tree_capacity = 1 << (capacity - 1).bit_length()
        self.tree = np.zeros(self.tree_capacity * 2, np.float64)

    def __len__(self):
        return self.size

    def _set_priority(self, index, priority):
        node = self.tree_capacity + int(index)
        self.tree[node] = priority ** self.alpha
        while node > 1:
            node //= 2
            self.tree[node] = self.tree[node * 2] + self.tree[node * 2 + 1]

    def add(self, item):
        i = self.position
        self.observations[i] = item.observation
        self.next_observations[i] = item.next_observation
        self.next_masks[i] = item.next_mask
        self.actions[i] = item.action
        self.rewards[i] = item.reward
        self.discounts[i] = item.discount
        self.terminated[i] = item.terminated
        self.truncated[i] = item.truncated
        self.episode_ids[i] = item.episode_id
        self.seat_ids[i] = item.seat_id
        if self.prioritized:
            self._set_priority(i, self.max_priority)
        self.position = (i + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def update_priorities(self, indices, errors):
        if not self.prioritized:
            return
        for index, error in zip(indices, errors):
            priority = float(abs(error)) + 1e-6
            if not np.isfinite(priority) or not 0 <= int(index) < self.size:
                raise ValueError("Invalid replay priority")
            self.max_priority = max(self.max_priority, priority)
            self._set_priority(index, priority)

    def sample(self, batch_size, beta=.4):
        if not self.size or batch_size < 1 or not 0 <= beta <= 1:
            raise ValueError("Invalid replay sample")
        if self.prioritized:
            values = self.rng.random(batch_size) * self.tree[1]
            indices = np.ones(batch_size, dtype=np.int64)
            while indices[0] < self.tree_capacity:
                left = indices * 2
                go_right = values >= self.tree[left]
                values -= np.where(go_right, self.tree[left], 0.)
                indices = left + go_right
            indices -= self.tree_capacity
            probabilities = self.tree[self.tree_capacity + indices] / self.tree[1]
            weights = (self.size * probabilities) ** (-beta)
            weights /= weights.max()
        else:
            indices = self.rng.integers(self.size, size=batch_size)
            weights = np.ones(batch_size)
        return {"observations": self.observations[indices], "actions": self.actions[indices],
                "rewards": self.rewards[indices], "next_observations": self.next_observations[indices],
                "next_masks": self.next_masks[indices], "discounts": self.discounts[indices],
                "done": self.terminated[indices] | self.truncated[indices],
                "weights": weights.astype(np.float32), "indices": indices}

    def state_dict(self):
        names = ("observations", "actions", "rewards", "next_observations", "next_masks", "discounts",
                 "terminated", "truncated", "episode_ids", "seat_ids")
        return {"arrays": {n: getattr(self, n)[:self.size].copy() for n in names},
                "position": self.position, "size": self.size, "tree": self.tree.copy(),
                "max_priority": self.max_priority, "rng": self.rng.bit_generator.state}

    def load_state_dict(self, state):
        if state["size"] > self.capacity or len(state["tree"]) != len(self.tree):
            raise ValueError("Replay capacity mismatch")
        self.position, self.size = state["position"], state["size"]
        for name, values in state["arrays"].items():
            getattr(self, name)[:self.size] = values
        self.tree[:] = state["tree"]
        self.max_priority = state["max_priority"]
        self.rng.bit_generator.state = state["rng"]
