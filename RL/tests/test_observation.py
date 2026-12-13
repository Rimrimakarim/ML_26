from dataclasses import replace
import numpy as np
from game_engine import Game


def test_exact_shape_finite_and_rotation():
    game = Game(0, first_player=2)
    game.players[3].tokens[0] = 2
    for seat in range(4):
        obs = game.observe(seat)
        assert obs.shape == (397,) and obs.dtype == np.float32
        assert np.isfinite(obs).all()
        assert obs[394] == np.float32(((2 - seat) % 4) / 3)
    assert game.observe(3)[0] == np.float32(.2)
    assert game.observe(2)[49] == np.float32(.2)


def test_hidden_reserve_and_deck_noninterference():
    game = Game(2, first_player=0)
    game.apply(57)
    other_before = game.observe(1).copy()
    own_before = game.observe(0).copy()
    card = game.players[0].reserves[0]
    game.players[0].reserves[0] = replace(card, points=5, bonus=(card.bonus + 1) % 5)
    for deck in game.decks:
        deck.reverse()
    np.testing.assert_array_equal(other_before, game.observe(1))
    assert not np.array_equal(own_before, game.observe(0))
    # Observer 1 sees seat 0 as its third opponent; identity fields stay zero.
    hidden = game.observe(1)[91 + 2 * 39:91 + 2 * 39 + 13]
    np.testing.assert_array_equal(hidden, [0] * 11 + [1, 0])


def test_public_reserve_is_known_and_slots_do_not_shift():
    game = Game(2, first_player=0)
    game.apply(45)
    visible = game.observe(1)[91 + 2 * 39:91 + 2 * 39 + 13]
    assert visible[11] == visible[12] == 1
    assert visible[1:6].sum() == 1
