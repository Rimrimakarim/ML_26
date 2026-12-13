from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path

COLORS = ("white", "blue", "green", "red", "black", "gold")
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Card:
    id: int
    tier: int
    points: int
    bonus: int
    cost: tuple[int, ...]


@dataclass(frozen=True)
class Noble:
    id: int
    points: int
    requirements: tuple[int, ...]


@dataclass
class Player:
    tokens: list[int] = field(default_factory=lambda: [0] * 6)
    bonuses: list[int] = field(default_factory=lambda: [0] * 5)
    score: int = 0
    purchased: list[Card] = field(default_factory=list)
    reserves: list[Card | None] = field(default_factory=lambda: [None] * 3)
    reserve_public: list[bool] = field(default_factory=lambda: [False] * 3)
    nobles: list[Noble] = field(default_factory=list)


@lru_cache(maxsize=1)
def load_data():
    cards = tuple(Card(**{**row, "cost": tuple(row["cost"])})
                  for row in json.loads((DATA_DIR / "cards.json").read_text()))
    nobles = tuple(Noble(**{**row, "requirements": tuple(row["requirements"])})
                   for row in json.loads((DATA_DIR / "nobles.json").read_text()))
    if len(cards) != 90 or len({c.id for c in cards}) != 90:
        raise ValueError("Expected 90 unique development cards")
    if [sum(c.tier == t for c in cards) for t in (1, 2, 3)] != [40, 30, 20]:
        raise ValueError("Invalid tier counts")
    if len(nobles) != 10 or len({n.id for n in nobles}) != 10:
        raise ValueError("Expected 10 unique nobles")
    for c in cards:
        if not (0 <= c.bonus < 5 and 0 <= c.points <= 5 and len(c.cost) == 5
                and all(isinstance(x, int) and 0 <= x <= 7 for x in c.cost)):
            raise ValueError(f"Invalid card {c.id}")
    for n in nobles:
        if n.points != 3 or len(n.requirements) != 5 or any(x not in (0, 3, 4) for x in n.requirements):
            raise ValueError(f"Invalid noble {n.id}")
    return cards, nobles
