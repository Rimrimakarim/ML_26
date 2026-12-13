"""Denial probes from valid games and matched no-threat controls.

Measures action differences and immediate threats, not mental intent. Continuation
rollouts compare actions using the same saved deck and deterministic heuristics.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from agents import HeuristicAgent, RandomAgent
from agents.ddqn import DDQNAgent
from game_engine import Game


def winning_targets(game, seat):
    p = game.players[seat]
    targets = []
    cards = [c for row in game.visible for c in row] + p.reserves
    for i, card in enumerate(cards):
        if card is None or game.payment(p, card) is None:
            continue
        bonuses = p.bonuses[:]
        bonuses[card.bonus] += 1
        noble = any(n and all(b >= r for b, r in zip(bonuses, n.requirements)) for n in game.nobles)
        if p.score + card.points + 3 * noble >= 15:
            targets.append(i)
    return targets


def control_without_threat(game, opponent):
    control = deepcopy(game)
    player = control.players[opponent]
    for i, card in sorted(enumerate(player.purchased), key=lambda pair: -pair[1].points):
        if not card.points:
            continue
        replacement = next(((t, s, c) for t, deck in enumerate(control.decks) for s, c in enumerate(deck)
                            if c.points == 0 and c.bonus == card.bonus), None)
        if replacement is None:
            continue
        t, s, other = replacement
        # Preserve each deck's tier; the observable deck counts may change.
        control.decks[t].pop(s)
        control.decks[card.tier - 1].append(card)
        player.purchased[i] = other
        player.score -= card.points
        if not winning_targets(control, opponent):
            control.assert_invariants()
            return control
    return None


def constructed_scenario(seed):
    """Invariant-valid scarce-color threat, varied by color/deal/observer seat.

    This is a constructed opportunity, not a claim about a sampled game history.
    """
    color, observer = seed % 5, seed % 4
    g = Game(seed, first_player=observer, check_invariants=True)
    opponent = (observer + 1) % 4
    from game_engine.models import load_data
    cards, _ = load_data()
    target = next(c for c in cards if c.tier == 3 and c.points == 4 and c.cost[color] == 7 and sum(c.cost) == 7)

    def acquire(card, seat=opponent):
        for deck in g.decks:
            if card in deck:
                deck.remove(card)
                break
        else:
            for t, row in enumerate(g.visible):
                if card in row:
                    slot = row.index(card)
                    row[slot] = g.decks[t].pop() if g.decks[t] else None
                    break
            else:
                raise ValueError("Fixture card not available")
        p = g.players[seat]
        p.purchased.append(card)
        p.bonuses[card.bonus] += 1
        p.score += card.points

    for card in cards:
        if card.tier == 2 and card.bonus == color:
            acquire(card)
    zero = next((c for c in g.decks[0] if c.bonus == color and c.points == 0), None)
    if zero is None:
        return None
    acquire(zero)
    protected = next((c for c in g.decks[0] if c.bonus == color and c.points == 0), None)
    if protected is None:
        return None
    # Observer has 12 prestige and six discounts of the threatened color.
    # Reserving the target yields the one gold needed to buy it next turn.
    own_zeros = [c for c in cards if c.tier == 1 and c.bonus == color and c.points == 0 and c not in (zero, protected)]
    for card in own_zeros:
        acquire(card, observer)
    acquire(next(c for c in cards if c.tier == 1 and c.bonus == color and c.points == 1), observer)
    used_bonuses = {color}
    for points in (5,4,2):
        card = next(c for c in cards if c.points == points and c.bonus not in used_bonuses and c != target)
        used_bonuses.add(card.bonus)
        acquire(card, observer)
    # Keep a zero-point control replacement in its deck, away from both hands.
    if protected in g.visible[0]:
        index = g.visible[0].index(protected)
        replacement = g.decks[0].pop()
        g.visible[0][index] = replacement
        g.decks[0].append(protected)
    if target in g.decks[2]:
        g.decks[2].remove(target)
        g.decks[2].append(g.visible[2][0])
        g.visible[2][0] = target
    slot = next(i for i, c in enumerate(c for row in g.visible for c in row) if c == target)
    if winning_targets(g, opponent) != [slot] or winning_targets(g, observer):
        return None
    control = control_without_threat(g, opponent)
    if control is None:
        return None
    g.probe_source = "constructed_scarce_color"
    g.assert_invariants()
    denial = [int(a) for a in (30+slot,45+slot) if g.legal_mask(observer)[a]]
    alternative = int(np.flatnonzero(g.legal_mask(observer)[:30])[0])
    if not denial or rollout(g, denial[0])["observer_fractional_win"] <= rollout(g, alternative)["observer_fractional_win"]:
        return None
    return g, control, slot, denial, alternative


def scenarios(count=40, seed=4_000_000, max_games=100):
    found = []
    policies = [HeuristicAgent(k) for k in ("economic", "competitive", "greedy", "economic")]
    for offset in range(max_games):
        g = Game(seed + offset, check_invariants=True)
        used = False
        while not g.done:
            seat, opponent = g.current_player, (g.current_player + 1) % 4
            if not used and g.phase == "primary" and not g.final_round and g.players[seat].score < 12:
                targets = winning_targets(g, opponent)
                if len(targets) == 1 and targets[0] < 12:
                    slot = targets[0]
                    denial = [a for a in (30 + slot, 45 + slot) if g.legal_mask(seat)[a]]
                    alternative = [int(a) for a in np.flatnonzero(g.legal_mask()) if int(a) not in denial and int(a) < 30]
                    control = control_without_threat(g, opponent)
                    if (denial and alternative and control is not None
                        and rollout(g, denial[0])["observer_fractional_win"] > rollout(g, alternative[0])["observer_fractional_win"]):
                        g.probe_source = "natural_heuristic_game"
                        found.append((deepcopy(g), control, slot, denial, alternative[0]))
                        used = True
                        if len(found) >= count:
                            return found
            a = policies[seat].select_action(g.observe(seat), g.legal_mask())
            g.apply(a)
    for offset in range(1000):
        if len(found) >= count:
            break
        fixture = constructed_scenario(seed + max_games + offset)
        if fixture:
            found.append(fixture)
    return found


def rollout(game, first_action):
    g = deepcopy(game)
    observer = g.current_player
    g.apply(first_action)
    heuristic = HeuristicAgent("economic")
    while not g.done:
        seat = g.current_player
        g.apply(heuristic.select_action(g.observe(seat), g.legal_mask()))
    result = g.result()
    return {"observer_score": result["scores"][observer], "observer_rank": result["ranks"][observer],
            "observer_fractional_win": 1 / len(result["winners"]) if observer in result["winners"] else 0,
            "result": result}


def run(suite, output, count=40):
    probes = scenarios(count)
    if not probes:
        raise RuntimeError("No valid blocking scenarios found")
    policies = {k: HeuristicAgent(k) for k in ("greedy", "economic", "competitive")}
    policies["random"] = RandomAgent(4_999_999)
    for p in sorted(Path(suite).glob("*/best.pt")):
        policies[p.parent.name] = DDQNAgent.from_checkpoint(p)
    records = []
    for index, (g, control, slot, denial, alternative) in enumerate(probes):
        seat, opp = g.current_player, (g.current_player + 1) % 4
        # Explicit baseline comparison: best legal denial vs taking a legal token action.
        deny_game = deepcopy(g)
        deny_game.apply(denial[0])
        threats_after = len(winning_targets(deny_game, opp))
        for name, policy in policies.items():
            selected = policy.select_action(g.observe(seat), g.legal_mask())
            unthreatened = policy.select_action(control.observe(seat), control.legal_mask())
            records.append({"scenario": index, "source": g.probe_source, "seed": g.seed, "seat": seat, "opponent": opp,
                            "target_card_id": g.visible[slot // 4][slot % 4].id, "policy": name,
                            "action": selected, "control_action": unthreatened,
                            "denial": selected in denial, "control_denial": unthreatened in denial,
                            "immediate_threats_before": 1, "immediate_threats_after_reference_denial": threats_after,
                            "chosen_rollout": rollout(g, selected), "reference_denial_rollout": rollout(g, denial[0]),
                            "alternative_rollout": rollout(g, alternative)})
    summaries = {}
    for name in policies:
        subset = [r for r in records if r["policy"] == name]
        summaries[name] = {"scenarios": len(probes), "denial_rate": float(np.mean([r["denial"] for r in subset])),
                           "control_denial_rate": float(np.mean([r["control_denial"] for r in subset])),
                           "chosen_rollout_fractional_win": float(np.mean([r["chosen_rollout"]["observer_fractional_win"] for r in subset])),
                           "reference_denial_rollout_fractional_win": float(np.mean([r["reference_denial_rollout"]["observer_fractional_win"] for r in subset]))}
    result = {"protocol": "valid heuristic-game states; opponent same-bonus/zero-point swap controls (deck counts may change); fixed economic continuations",
              "limitations": "Curated opportunities filtered for beneficial reference denial under deterministic economic continuation; not representative state frequencies or proof of intent/optimality. Controls may change deck counts and are not necessarily reachable under identical history.",
              "requested_scenarios": count, "actual_scenarios": len(probes),
              "scenario_sources": {source: sum(getattr(p[0], "probe_source") == source for p in probes)
                                   for source in {p[0].probe_source for p in probes}},
              "summary": summaries, "records": records}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, default=Path("checkpoints/all_models_5k"))
    p.add_argument("--output", type=Path, default=Path("results/strategy_probes.json"))
    p.add_argument("--scenarios", type=int, default=40)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.suite, args.output, args.scenarios)


if __name__ == "__main__":
    main()
