import numpy as np
import pytest
from agents import RandomAgent, HeuristicAgent
from game_engine import Game
from game_engine.models import Card, Noble, load_data
from game_engine.actions import describe, TAKES


def transfer_tokens(game, seat, amounts):
    for color, amount in enumerate(amounts):
        game.bank[color] -= amount
        game.players[seat].tokens[color] += amount


def test_dataset_and_action_schema():
    cards, nobles = load_data()
    assert len(cards) == 90 and len(nobles) == 10
    assert len(set(describe(a) for a in range(72))) == 72
    assert len(TAKES) == 25
    assert TAKES[0] == (0, 1, 2) and TAKES[9] == (2, 3, 4)
    assert TAKES[10] == (0, 1) and TAKES[24] == (4,)
    for t in range(1, 4):
        counts = [sum(c.tier == t and c.bonus == color for c in cards) for color in range(5)]
        assert len(set(counts)) == 1


def test_initial_mask_and_illegal_actions_are_atomic():
    game = Game(10, first_player=0)
    mask = game.legal_mask()
    assert mask.shape == (72,) and mask.dtype == bool
    assert mask[:10].all() and not mask[10:25].any()
    assert mask[25:30].all() and mask[45:60].all()
    assert not mask[60:].any()
    assert not game.legal_mask(1).any()
    before = game.observe(0).copy()
    for action in (-1, 72, 60, 1.5, True):
        with pytest.raises(ValueError):
            game.apply(action)
        np.testing.assert_array_equal(before, game.observe(0))
    assert game.decisions == 0


def test_bank_threshold_shortage_and_returns():
    game = Game(1, first_player=0)
    game.bank = [4, 3, 0, 0, 0, 5]
    mask = game.legal_mask()
    assert mask[25] and not mask[26]
    assert not mask[:10].any() and mask[10] and mask[20] and mask[21]
    assert not mask[22:25].any()
    game = Game(1, first_player=0)
    transfer_tokens(game, 0, [2, 2, 2, 2, 2, 0])
    game.apply(0)
    assert game.phase == "return" and game.current_player == 0
    assert sum(game.players[0].tokens) == 13
    assert not game.legal_mask()[:61].any()
    for a in (61, 62, 63):
        game.apply(a)
    assert game.current_player == 1 and game.phase == "primary"
    assert sum(game.players[0].tokens) == 10
    game.assert_invariants()


@pytest.mark.parametrize("action", range(30))
def test_all_token_action_mappings(action):
    game = Game(1, first_player=0)
    if 10 <= action < 25:
        chosen = TAKES[action]
        # Synthetic bank scarcity fixture exercises each small-draw action ID.
        game.bank[:5] = [7 if i in chosen else 0 for i in range(5)]
    expected = [0] * 6
    colors = TAKES[action] if action < 25 else (action - 25, action - 25)
    for color in colors:
        expected[color] += 1
    game.apply(action)
    assert game.players[0].tokens == expected


@pytest.mark.parametrize("color", range(6))
def test_all_return_action_mappings(color):
    game = Game(1, first_player=0)
    game.phase = "return"
    game.players[0].tokens = [2] * 6
    before = game.bank[color]
    game.apply(61 + color)
    assert game.players[0].tokens[color] == 1
    assert game.bank[color] == before + 1
    assert game.phase == "return"


def test_gold_payment_discounts_and_free_card():
    game = Game(0, first_player=0)
    p = game.players[0]
    card = Card(999, 1, 1, 0, (4, 2, 0, 0, 0))
    p.bonuses = [1, 1, 0, 0, 0]
    p.tokens = [2, 0, 0, 0, 0, 2]
    assert game.payment(p, card) == [2, 0, 0, 0, 0, 2]
    p.tokens[5] = 1
    assert game.payment(p, card) is None
    p.bonuses = [4, 2, 0, 0, 0]
    assert game.payment(p, card) == [0] * 6


@pytest.mark.parametrize("slot", range(12))
def test_visible_reserve_slots_and_replacement(slot):
    game = Game(3, first_player=0)
    t, s = divmod(slot, 4)
    card, next_card = game.visible[t][s], game.decks[t][-1]
    game.apply(45 + slot)
    assert game.players[0].reserves[0] == card
    assert game.players[0].reserve_public[0]
    assert game.visible[t][s] == next_card
    assert game.players[0].tokens[5] == 1
    game.assert_invariants()


@pytest.mark.parametrize("slot", range(12))
def test_visible_buy_slot_payment_and_replacement(slot):
    game = Game(3, first_player=0)
    t, s = divmod(slot, 4)
    card = game.visible[t][s]
    # Synthetic affordability fixture isolates all 12 buy-slot mappings.
    game.players[0].bonuses = [7] * 5
    game.apply(30 + slot)
    assert game.players[0].purchased == [card]
    assert game.visible[t][s] != card


@pytest.mark.parametrize("tier", range(3))
def test_blind_reserve_and_limit(tier):
    game = Game(3, first_player=0)
    card = game.decks[tier][-1]
    game.apply(57 + tier)
    assert game.players[0].reserves[0] == card
    assert not game.players[0].reserve_public[0]
    game.assert_invariants()
    game.current_player = 0
    game.apply(45)
    game.current_player = 0
    game.apply(46)
    game.current_player = 0
    assert not game.legal_mask()[45:60].any()


@pytest.mark.parametrize("slot", range(3))
def test_reserved_buy_slot_remains_stable(slot):
    game = Game(8, first_player=0)
    card = game.decks[0].pop()
    p = game.players[0]
    p.reserves[slot] = card
    p.bonuses = [7] * 5
    game.apply(42 + slot)
    assert p.reserves[slot] is None and p.purchased == [card]


@pytest.mark.parametrize("slot", range(5))
def test_noble_slot_choice_at_most_one(slot):
    game = Game(2, first_player=0)
    game.players[0].bonuses = [4] * 5
    game._resolve_nobles()
    assert game.phase == "noble"
    assert game.legal_mask()[67:72].all()
    noble = game.nobles[slot]
    game.apply(67 + slot)
    assert game.players[0].nobles == [noble]
    assert game.players[0].score == 3 and game.current_player == 1


def test_noble_uses_bonuses_and_single_auto_claim():
    game = Game(2, first_player=0)
    game.nobles = [Noble(99, 3, (4, 0, 0, 0, 0))] + [None] * 4
    game.players[0].tokens[0] = 4
    assert game.eligible_nobles() == []
    game.players[0].bonuses[0] = 4
    game._resolve_nobles()
    assert game.players[0].score == 3 and game.current_player == 1


@pytest.mark.parametrize("first", range(4))
@pytest.mark.parametrize("trigger_offset", range(4))
def test_final_round_seat_fairness(first, trigger_offset):
    game = Game(2, first_player=first)
    game.turns = trigger_offset
    game.current_player = (first + trigger_offset) % 4
    game.players[game.current_player].score = 15
    game._finish_turn()
    while not game.done:
        assert game.current_player != first
        game._finish_turn()
    assert game.turns == 4 and game.terminated and not game.truncated
    assert not game.legal_mask().any()


def test_tiebreak_shared_win_and_artificial_cap():
    game = Game(1, max_rounds=1, first_player=0)
    for _ in range(4):
        game._finish_turn()
    assert game.result()["winners"] == [] and game.truncated
    game.truncated, game.terminated = False, True
    game.players[0].score = game.players[1].score = 15
    game.players[0].purchased = [None] * 3
    game.players[1].purchased = [None] * 2
    assert game.result()["winners"] == [1]
    game.players[0].purchased.pop()
    assert game.result()["winners"] == [0, 1]
    assert game.result()["ranks"][:2] == [1.5, 1.5]


def test_empty_deck_no_gold_and_pass():
    game = Game(1, first_player=0)
    game.decks[0] = []
    game.bank[5] = 0
    card = game.visible[0][0]
    game.apply(45)
    assert game.visible[0][0] is None
    assert game.players[0].reserves[0] == card and game.players[0].tokens[5] == 0
    game.current_player = 0
    game.bank = [0] * 6
    game.visible = [[None] * 4 for _ in range(3)]
    game.decks = [[], [], []]
    game.players[0].reserves = [None] * 3
    assert np.flatnonzero(game.legal_mask()).tolist() == [60]
    game.apply(60)
    assert game.current_player == 1


def test_seeded_replay_and_snapshot():
    game = Game(42)
    clone = Game(3)
    clone.restore(game.snapshot())
    agent = RandomAgent(8)
    for _ in range(80):
        action = agent.select_action(game.observe(game.current_player), game.legal_mask())
        game.apply(action)
        clone.apply(action)
        for seat in range(4):
            np.testing.assert_array_equal(game.observe(seat), clone.observe(seat))
    assert game.turns == clone.turns
    game.assert_invariants()


@pytest.mark.parametrize("kind", ["random", "greedy", "economic", "competitive"])
def test_complete_matches_with_invariants(kind):
    for seed in range(6):
        game = Game(seed, check_invariants=True)
        agent = RandomAgent(seed) if kind == "random" else HeuristicAgent(kind)
        while not game.done:
            seat = game.current_player
            game.apply(agent.select_action(game.observe(seat), game.legal_mask()))
        assert game.turns % 4 == 0
        assert game.result() is not None
        if kind != "random":
            assert game.terminated, "Heuristic matches should finish naturally"
