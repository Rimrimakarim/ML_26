"""Local, text-only four-seat demo using the shared engine."""
import argparse
import numpy as np
from agents import HeuristicAgent, RandomAgent
from game_engine import Game
from game_engine.actions import describe
from game_engine.models import COLORS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--human-seat", type=int, choices=range(4))
    parser.add_argument("--opponent", choices=["random", "greedy", "economic", "competitive"], default="economic")
    args = parser.parse_args()
    game = Game(args.seed, check_invariants=True)
    agents = [RandomAgent(args.seed + i) if args.opponent == "random" else HeuristicAgent(args.opponent) for i in range(4)]
    while not game.done:
        seat = game.current_player
        mask = game.legal_mask()
        if seat == args.human_seat:
            print("\nBank", dict(zip(COLORS, game.bank)))
            print("Players", [(p.score, p.tokens, p.bonuses) for p in game.players])
            print("Visible cards (tier/slot/id/points/bonus/cost)")
            for t, row in enumerate(game.visible):
                for s, c in enumerate(row):
                    if c:
                        print(t + 1, s, c.id, c.points, COLORS[c.bonus], c.cost)
            print("Your reserves", game.players[seat].reserves)
            print("Nobles", game.nobles)
            print("Round", game.round, "phase", game.phase)
            for a in np.flatnonzero(mask):
                print(int(a), describe(int(a)))
            try:
                action = int(input("Action ID: "))
                if not 0 <= action < 72 or not mask[action]:
                    continue
            except ValueError:
                continue
        else:
            action = agents[seat].select_action(game.observe(seat), mask)
        print(f"seat {seat}: {describe(action)}")
        game.apply(action)
    print(game.result())


if __name__ == "__main__":
    main()
