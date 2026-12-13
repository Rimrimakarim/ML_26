from collections import deque
from dataclasses import dataclass, replace
import numpy as np


@dataclass
class Transition:
    observation: np.ndarray
    action: int
    reward: float
    next_observation: np.ndarray
    next_mask: np.ndarray
    terminated: bool
    truncated: bool
    discount: float
    episode_id: int
    seat_id: int


class NStepAccumulator:
    def __init__(self, n=1, gamma=.99):
        if n < 1 or not 0 <= gamma <= 1:
            raise ValueError("Invalid n or gamma")
        self.n, self.gamma = n, gamma
        self.pending = deque()

    def _aggregate(self):
        items = list(self.pending)[:self.n]
        last = items[-1]
        reward = sum(self.gamma ** k * t.reward for k, t in enumerate(items))
        return replace(items[0], reward=reward, next_observation=last.next_observation,
                       next_mask=last.next_mask, terminated=last.terminated, truncated=last.truncated,
                       discount=self.gamma ** len(items))

    def append(self, transition):
        if self.pending and (transition.episode_id, transition.seat_id) != (self.pending[0].episode_id, self.pending[0].seat_id):
            raise ValueError("Cannot cross an episode or seat boundary")
        self.pending.append(transition)
        emitted = []
        if transition.terminated or transition.truncated:
            while self.pending:
                emitted.append(self._aggregate())
                self.pending.popleft()
        elif len(self.pending) >= self.n:
            emitted.append(self._aggregate())
            self.pending.popleft()
        return emitted
