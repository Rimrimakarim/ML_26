from typing import Protocol
import numpy as np


class Agent(Protocol):
    """Policies receive an isolated observation and choose one masked action."""
    def select_action(self, observation: np.ndarray, mask: np.ndarray) -> int:
        ...
