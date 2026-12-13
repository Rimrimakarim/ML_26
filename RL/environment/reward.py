def terminal_reward(game, seat):
    result = game.result()
    if result is None or result["truncated"] or len(result["winners"]) != 1:
        return 0.
    return 1. if seat in result["winners"] else -1.


def shaping_delta(before, after, kind="dense"):
    if kind == "sparse":
        return 0.
    if kind != "dense":
        raise ValueError("Reward must be sparse or dense")
    return .03 * (after[0] - before[0]) + .01 * (after[1] - before[1])


def potential(game, seat):
    player = game.players[seat]
    threat = max(p.score for i, p in enumerate(game.players) if i != seat)
    return .03 * player.score + .01 * len(player.purchased) - .02 * (threat - player.score)
