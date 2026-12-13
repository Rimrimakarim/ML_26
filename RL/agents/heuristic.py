"""Deterministic baselines using only the player's 397 public/private features.

Frozen weights: prestige=5, bonus=1, deficit=-0.7, noble gain=15;
economic collection targets minimum deficit / (1 + 0.5 * points).
"""
import numpy as np
from game_engine.actions import TAKES


class HeuristicAgent:
    def __init__(self, kind="economic"):
        if kind not in ("greedy", "economic", "competitive"):
            raise ValueError("Unknown heuristic")
        self.kind = kind

    def select_action(self, observation, mask):
        legal = np.flatnonzero(mask)
        if not len(legal):
            raise ValueError("No legal actions")
        o = observation
        tokens, bonuses = o[:6] * 10, o[6:11] * 18
        own_reserves = o[13:49].reshape(3, 12)
        visible = o[208:352].reshape(12, 12)
        nobles = o[352:382].reshape(5, 6)
        cards = np.concatenate((visible, own_reserves))
        costs = cards[:, 6:11] * 7
        deficits = np.maximum(0, costs - bonuses - tokens[:5])
        remaining = np.maximum(0, deficits.sum(axis=1) - tokens[5])
        target_quality = remaining / (1 + cards[:, 0] * 2.5)
        target_quality[cards[:, 11] == 0] = np.inf
        target = int(np.argmin(target_quality))
        needs = deficits[target]
        scored = []
        for action in legal:
            a = int(action)
            value = -100.
            if a < 30:
                colors = TAKES[a] if a < 25 else (a - 25, a - 25)
                gained = np.bincount(colors, minlength=5)
                value = float(np.minimum(gained, needs).sum() * 2 + len(colors) * .2)
                if self.kind == "greedy":
                    value = len(colors) * .3
            elif a < 45:
                idx = a - 30
                card = cards[idx]
                after = bonuses + card[1:6]
                noble_gain = any(n[5] and np.all(after + 1e-4 >= n[:5] * 4) for n in nobles)
                value = 10 + card[0] * 25 + float(noble_gain) * 15
                if self.kind != "greedy":
                    value += 1 / (1 + bonuses[int(np.argmax(card[1:6]))])
            elif a < 57:
                idx = a - 45
                value = -.5 + cards[idx, 0] - remaining[idx] * .7
                if self.kind == "competitive":
                    for k in range(3):
                        opp = o[49 + k * 14:63 + k * 14]
                        due = np.maximum(0, costs[idx] - opp[6:11] * 18 - opp[:5] * 10).sum()
                        if due <= opp[5] * 10 + 1e-4 and opp[11] * 30 + cards[idx, 0] * 5 >= 15:
                            value = 50
            elif 61 <= a < 67:
                color = a - 61
                value = (tokens[color] - needs[color]) if color < 5 else -20
            elif a >= 67:
                value = 100
            scored.append((float(value), -a, a))
        return max(scored)[2]
