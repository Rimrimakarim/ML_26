import torch
from torch import nn
from game_engine.observation import OBSERVATION_SIZE
from game_engine.actions import ACTION_COUNT


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(OBSERVATION_SIZE, 256), nn.ReLU(),
                                    nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, ACTION_COUNT))

    def forward(self, observations):
        return self.layers(observations)


def double_dqn_targets(online, target, next_observations, next_masks, rewards, discounts, done):
    """Never run argmax on a terminal all-false mask."""
    with torch.no_grad():
        result = rewards.clone()
        live = ~done
        if live.any():
            masks = next_masks[live]
            if not masks.any(dim=1).all():
                raise ValueError("Nonterminal transition lacks a legal next action")
            actions = online(next_observations[live]).masked_fill(~masks, -torch.inf).argmax(dim=1)
            bootstrap = target(next_observations[live]).gather(1, actions[:, None]).squeeze(1)
            result[live] += discounts[live] * bootstrap
        return result
