"""Observation schema v1. No deck order or unknown opponent reserve identities."""
import numpy as np

SCHEMA_VERSION = "splendor-v1"
OBSERVATION_SIZE = 397


def card_features(card, known=True):
    if card is None:
        return [0.] * 12
    if not known:
        return [0.] * 11 + [1.]
    return [card.points / 5] + [float(i == card.bonus) for i in range(5)] + [c / 7 for c in card.cost] + [1.]


def player_features(player):
    return [x / 10 for x in player.tokens] + [x / 18 for x in player.bonuses] + [player.score / 30, len(player.purchased) / 90]


def encode(game, observer):
    if observer not in range(game.player_count):
        raise ValueError("Observer must be an active seat")
    p = game.players[observer]
    opponents = [game.players[(observer + d) % game.player_count] for d in range(1, game.player_count)]
    opponents += [None] * (4 - game.player_count)
    out = player_features(p)
    for card in p.reserves:
        out += card_features(card)
    for opponent in opponents:
        out += (player_features(opponent) + [sum(c is not None for c in opponent.reserves) / 3]) if opponent else [0.] * 14
    for opponent in opponents:
        if opponent is None:
            out += [0.] * 39
            continue
        for card, public in zip(opponent.reserves, opponent.reserve_public):
            out += card_features(card, public) + [float(card is not None and public)]
    for row in game.visible:
        for card in row:
            out += card_features(card)
    for noble in game.nobles:
        out += [r / 4 for r in noble.requirements] + [1.] if noble else [0.] * 6
    out += [x / limit for x, limit in zip(game.bank, [7] * 5 + [5])]
    out += [len(deck) / size for deck, size in zip(game.decks, (40, 30, 20))]
    out += [float(game.phase == phase) for phase in ("primary", "return", "noble")]
    out += [((game.first_player - observer) % game.player_count) / 3, game.round / 100, float(game.final_round)]
    result = np.asarray(out, dtype=np.float32)
    assert result.shape == (OBSERVATION_SIZE,)
    return result
