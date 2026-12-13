from copy import deepcopy
import numbers
import numpy as np
from .models import Player, load_data
from .actions import ACTION_COUNT, TAKES


class Game:
    """Authoritative engine. apply() includes secondary return/noble decisions.

    Internal snapshots contain secrets and must never be sent to other players.
    Completed turns, rather than subdecisions, determine rounds and the cap.
    """

    def __init__(self, seed=0, max_rounds=100, first_player=None, check_invariants=False, player_count=4):
        if not isinstance(player_count, numbers.Integral) or isinstance(player_count, bool) or player_count not in (2, 3, 4):
            raise ValueError("player_count must be 2, 3 or 4")
        if max_rounds < 1:
            raise ValueError("max_rounds must be positive")
        if first_player is not None and first_player not in range(player_count):
            raise ValueError("first_player must be an active seat")
        self.player_count = player_count
        self.max_rounds = max_rounds
        self.fixed_first_player = first_player
        self.check_invariants = check_invariants
        self.reset(seed)

    def reset(self, seed=0):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        cards, nobles = load_data()
        self.decks = [[c for c in cards if c.tier == t] for t in (1, 2, 3)]
        for deck in self.decks:
            self.rng.shuffle(deck)
        self.visible = [[deck.pop() for _ in range(4)] for deck in self.decks]
        order = self.rng.permutation(len(nobles))[:self.player_count + 1]
        self.nobles = [nobles[i] for i in order] + [None] * (4 - self.player_count)
        self.initial_noble_ids = {n.id for n in self.nobles if n}
        self.players = [Player() for _ in range(self.player_count)]
        self.initial_bank = [{2: 4, 3: 5, 4: 7}[self.player_count]] * 5 + [5]
        self.bank = self.initial_bank[:]
        self.first_player = int(self.rng.integers(self.player_count)) if self.fixed_first_player is None else self.fixed_first_player
        self.current_player = self.first_player
        self.phase = "primary"
        self.turns = 0
        self.decisions = 0
        self.final_round = False
        self.terminated = False
        self.truncated = False
        return self.observe(self.current_player)

    @property
    def done(self):
        return self.terminated or self.truncated

    @property
    def round(self):
        return self.turns // self.player_count + 1

    def payment(self, player, card):
        needed = [max(0, card.cost[i] - player.bonuses[i]) for i in range(5)]
        colored = [min(needed[i], player.tokens[i]) for i in range(5)]
        gold = sum(needed) - sum(colored)
        return colored + [gold] if gold <= player.tokens[5] else None

    def eligible_nobles(self):
        bonuses = self.players[self.current_player].bonuses
        return [i for i, n in enumerate(self.nobles) if n is not None
                and all(b >= r for b, r in zip(bonuses, n.requirements))]

    def legal_mask(self, player_id=None):
        mask = np.zeros(ACTION_COUNT, dtype=np.bool_)
        if self.done or (player_id is not None and player_id != self.current_player):
            return mask
        p = self.players[self.current_player]
        if self.phase == "return":
            mask[61:67] = np.asarray(p.tokens) > 0
        elif self.phase == "noble":
            mask[[67 + i for i in self.eligible_nobles()]] = True
        else:
            available = sum(x > 0 for x in self.bank[:5])
            for a, colors in enumerate(TAKES):
                # 2022 English rules permit fewer only if fewer than 3 colors remain.
                mask[a] = (len(colors) == 3 or available < 3) and all(self.bank[c] > 0 for c in colors)
            for i in range(5):
                mask[25 + i] = self.bank[i] >= 4
            can_reserve = any(c is None for c in p.reserves)
            for t in range(3):
                for s in range(4):
                    card = self.visible[t][s]
                    mask[30 + t * 4 + s] = card is not None and self.payment(p, card) is not None
                    mask[45 + t * 4 + s] = card is not None and can_reserve
                mask[57 + t] = bool(self.decks[t]) and can_reserve
            for i, card in enumerate(p.reserves):
                mask[42 + i] = card is not None and self.payment(p, card) is not None
            mask[60] = not mask[:60].any()
        return mask

    def _remove_visible(self, index):
        t, s = divmod(index, 4)
        card = self.visible[t][s]
        self.visible[t][s] = self.decks[t].pop() if self.decks[t] else None
        return card

    def apply(self, action_id):
        if not isinstance(action_id, numbers.Integral) or isinstance(action_id, bool):
            raise ValueError("Action must be an integer ID")
        a = int(action_id)
        if not 0 <= a < ACTION_COUNT or not self.legal_mask()[a]:
            raise ValueError(f"Illegal action {a}, seat={self.current_player}, phase={self.phase}")
        self.decisions += 1
        if self.decisions > self.max_rounds * self.player_count * 6:
            raise RuntimeError("Subdecision safety bound exceeded")
        p = self.players[self.current_player]
        if self.phase == "return":
            c = a - 61
            p.tokens[c] -= 1
            self.bank[c] += 1
            if sum(p.tokens) <= 10:
                self._resolve_nobles()
        elif self.phase == "noble":
            self._claim_noble(a - 67)
            self._finish_turn()
        else:
            if a < 30:
                colors = TAKES[a] if a < 25 else (a - 25, a - 25)
                for c in colors:
                    self.bank[c] -= 1
                    p.tokens[c] += 1
            elif a < 45:
                if a < 42:
                    card = self._remove_visible(a - 30)
                else:
                    slot = a - 42
                    card = p.reserves[slot]
                    p.reserves[slot] = None
                    p.reserve_public[slot] = False
                payment = self.payment(p, card)
                for c, amount in enumerate(payment):
                    p.tokens[c] -= amount
                    self.bank[c] += amount
                p.bonuses[card.bonus] += 1
                p.score += card.points
                p.purchased.append(card)
            elif a < 60:
                slot = p.reserves.index(None)
                p.reserves[slot] = self._remove_visible(a - 45) if a < 57 else self.decks[a - 57].pop()
                p.reserve_public[slot] = a < 57
                if self.bank[5]:
                    self.bank[5] -= 1
                    p.tokens[5] += 1
            if sum(p.tokens) > 10:
                self.phase = "return"
            else:
                self._resolve_nobles()
        if self.check_invariants:
            self.assert_invariants()

    def _claim_noble(self, index):
        p = self.players[self.current_player]
        noble = self.nobles[index]
        p.nobles.append(noble)
        p.score += noble.points
        self.nobles[index] = None

    def _resolve_nobles(self):
        eligible = self.eligible_nobles()
        if len(eligible) > 1:
            self.phase = "noble"
            return
        if eligible:
            self._claim_noble(eligible[0])
        self._finish_turn()

    def _finish_turn(self):
        if self.players[self.current_player].score >= 15:
            self.final_round = True
        self.turns += 1
        self.phase = "primary"
        self.current_player = (self.current_player + 1) % self.player_count
        if self.current_player == self.first_player:
            if self.final_round:
                self.terminated = True
            elif self.turns >= self.max_rounds * self.player_count:
                self.truncated = True

    def result(self):
        if not self.done:
            return None
        keys = [(p.score, -len(p.purchased)) for p in self.players]
        best = max(keys)
        winners = [i for i, k in enumerate(keys) if k == best] if self.terminated else []
        ranks = [1 + sum(k > key for k in keys) + (sum(k == key for k in keys) - 1) / 2 for key in keys]
        return {"winners": winners, "scores": [p.score for p in self.players], "ranks": ranks,
                "turns": self.turns, "terminated": self.terminated, "truncated": self.truncated}

    def observe(self, player_id):
        from .observation import encode
        return encode(self, player_id)

    def snapshot(self):
        """Trusted, in-process snapshot for deterministic replay; includes secrets."""
        return deepcopy(self.__dict__)

    def restore(self, snapshot):
        self.__dict__ = deepcopy(snapshot)
        self.assert_invariants()

    def assert_invariants(self):
        totals = [self.bank[c] + sum(p.tokens[c] for p in self.players) for c in range(6)]
        assert totals == self.initial_bank, totals
        assert all(x >= 0 for x in self.bank)
        cards = [c for d in self.decks for c in d] + [c for row in self.visible for c in row if c]
        nobles = [n for n in self.nobles if n]
        for i, p in enumerate(self.players):
            assert all(x >= 0 for x in p.tokens)
            assert sum(p.tokens) <= (13 if i == self.current_player and self.phase == "return" else 10)
            assert len(p.reserves) == 3
            assert p.bonuses == [sum(c.bonus == color for c in p.purchased) for color in range(5)]
            assert p.score == sum(c.points for c in p.purchased) + sum(n.points for n in p.nobles)
            cards += p.purchased + [c for c in p.reserves if c]
            nobles += p.nobles
        assert len(cards) == 90 and len({c.id for c in cards}) == 90
        assert len(nobles) == self.player_count + 1 and {n.id for n in nobles} == self.initial_noble_ids
