"""Explicit action accounting; no hidden information enters a policy."""
from collections import Counter
from game_engine.actions import TAKES


class StrategyMetrics:
    def __init__(self):
        self.counts = Counter()
        self.progression = {}

    def before(self, game, seat, action):
        p = game.players[seat]
        a = int(action)
        c = self.counts
        c["decisions"] += 1
        if game.phase == "primary":
            c["primary_actions"] += 1
            if game.legal_mask(seat)[:10].any():
                c["three_color_opportunities"] += 1
                c["three_color_taken"] += int(a < 10)
        if a < 30:
            c["tokens_received"] += len(TAKES[a]) if a < 25 else 2
        elif a < 45:
            card = game.visible[(a - 30) // 4][(a - 30) % 4] if a < 42 else p.reserves[a - 42]
            spent = sum(game.payment(p, card))
            c["tokens_spent"] += spent
            c["purchase_prestige"] += card.points
            c["purchases"] += 1
            c["zero_cost_purchases"] += int(spent == 0)
            c["bought_reserves"] += int(a >= 42)
        elif a < 60:
            c["reserve_actions"] += 1
            c["tokens_received"] += int(game.bank[5] > 0)
        elif 61 <= a < 67:
            c["tokens_returned"] += 1

    def after(self, game, seat):
        self.progression[str(game.round)] = game.players[seat].bonuses[:]

    def result(self, game, seat):
        c = self.counts
        ratio = lambda n, d: c[n] / c[d] if c[d] else None
        return {"counts": dict(c), "reserve_conversion": ratio("bought_reserves", "reserve_actions"),
                "token_utilization": ratio("tokens_spent", "tokens_received"),
                "three_color_rate_when_available": ratio("three_color_taken", "three_color_opportunities"),
                "card_prestige_per_token_spent": ratio("purchase_prestige", "tokens_spent"),
                "bonuses_by_round": self.progression, "final_bonus_colors": game.players[seat].bonuses[:],
                "final_prestige": game.players[seat].score}


def aggregate_strategy(records):
    counts = Counter()
    for record in records:
        counts.update(record["strategy"]["counts"])
    def ratio(n, d):
        return counts[n] / counts[d] if counts[d] else None
    return {"counts": dict(counts), "reserve_conversion": ratio("bought_reserves", "reserve_actions"),
            "token_utilization": ratio("tokens_spent", "tokens_received"),
            "three_color_rate_when_available": ratio("three_color_taken", "three_color_opportunities"),
            "card_prestige_per_token_spent": ratio("purchase_prestige", "tokens_spent")}
