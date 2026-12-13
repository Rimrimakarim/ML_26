"""Frozen action schema v1: 72 IDs, white/blue/green/red/black/gold."""
from itertools import combinations
from .models import COLORS

ACTION_COUNT = 72
TAKES = tuple(combinations(range(5), 3)) + tuple(combinations(range(5), 2)) + tuple((i,) for i in range(5))


def describe(action: int) -> str:
    if not 0 <= action < ACTION_COUNT:
        raise ValueError("Action outside schema")
    if action < 25:
        return "take " + ", ".join(COLORS[i] for i in TAKES[action])
    if action < 30:
        return f"take two {COLORS[action - 25]}"
    if action < 42:
        return f"buy visible tier {(action - 30) // 4 + 1} slot {(action - 30) % 4}"
    if action < 45:
        return f"buy reserve slot {action - 42}"
    if action < 57:
        return f"reserve visible tier {(action - 45) // 4 + 1} slot {(action - 45) % 4}"
    if action < 60:
        return f"reserve blind tier {action - 56}"
    if action == 60:
        return "forced pass"
    if action < 67:
        return f"return {COLORS[action - 61]}"
    return f"claim noble slot {action - 67}"
