"""A fixed, hashed opponent pool. Policies never change within a match."""
import hashlib
import json
from pathlib import Path
from agents import HeuristicAgent, RandomAgent
from agents.ddqn import DDQNAgent


class FrozenPool:
    def __init__(self, manifest):
        self.path = Path(manifest).resolve()
        self.spec = json.loads(self.path.read_text())
        self.policies, self.weights = [], []
        self.cache = {}
        for entry in self.spec["opponents"]:
            weight = float(entry["weight"])
            if weight <= 0:
                raise ValueError("Pool weights must be positive")
            kind = entry["kind"]
            if kind == "checkpoint":
                path = (self.path.parent / entry["path"]).resolve()
                if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                    raise ValueError("Frozen opponent checksum mismatch")
                policy = DDQNAgent.from_checkpoint(path)
                self.cache[str(path)] = policy
            elif kind in ("random", "greedy", "economic", "competitive"):
                policy = kind
            else:
                raise ValueError("Unsupported pool policy")
            self.policies.append(policy)
            self.weights.append(weight)
        if not self.policies:
            raise ValueError("Opponent pool is empty")

    def sample(self, rng, seed):
        import numpy as np
        policy = self.policies[int(rng.choice(len(self.policies), p=np.asarray(self.weights) / sum(self.weights)))]
        if isinstance(policy, str):
            return RandomAgent(seed) if policy == "random" else HeuristicAgent(policy)
        return policy


def mask_opponents(observation, mode):
    if mode == "full":
        return observation
    if mode != "no-opponents":
        raise ValueError("Unknown observation mode")
    observation = observation.copy()
    observation[49:208] = 0
    return observation


class ObservationAgent:
    def __init__(self, agent, mode="full"):
        self.agent, self.mode = agent, mode

    def select_action(self, observation, mask):
        return self.agent.select_action(mask_opponents(observation, self.mode), mask)
