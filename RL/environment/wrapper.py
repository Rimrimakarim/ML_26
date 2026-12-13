"""Single learner decision wrapper, with fixed opponents throughout each match."""
import numpy as np
from agents import RandomAgent, HeuristicAgent
from game_engine import Game
from .reward import terminal_reward, shaping_delta, potential


class SplendorEnv:
    def __init__(self, opponent="random", reward="dense", max_rounds=100, check_invariants=False,
                 opponent_pool=None, observation_mode="full", gamma=.99):
        if reward not in ("dense", "sparse", "potential"):
            raise ValueError("Unsupported reward")
        if opponent not in ("random", "greedy", "economic", "competitive", "mixed", "population"):
            raise ValueError("Unsupported opponents")
        self.opponent_kind = opponent
        self.reward_kind = reward
        self.max_rounds = max_rounds
        self.check_invariants = check_invariants
        from rl.self_play import FrozenPool
        self.pool = FrozenPool(opponent_pool) if opponent_pool else None
        if opponent == "population" and self.pool is None:
            raise ValueError("Population opponents require a frozen manifest")
        if observation_mode not in ("full", "no-opponents"):
            raise ValueError("Unsupported observation mode")
        self.observation_mode, self.gamma = observation_mode, gamma

    def observe(self):
        from rl.self_play import mask_opponents
        return mask_opponents(self.game.observe(self.seat), self.observation_mode)

    def reset(self, seed=0, seat=None):
        rng = np.random.default_rng(seed)
        self.seat = int(rng.integers(4)) if seat is None else seat
        if self.seat not in range(4):
            raise ValueError("Seat must be 0..3")
        self.game = Game(seed, self.max_rounds, check_invariants=self.check_invariants)
        self.opponents = []
        for i in range(4):
            kind = self.opponent_kind
            if kind == "population":
                self.opponents.append(self.pool.sample(rng, seed * 4 + i))
                continue
            if kind == "mixed":
                kind = str(rng.choice(["random", "greedy", "economic", "competitive"]))
            self.opponents.append(RandomAgent(seed * 4 + i) if kind == "random" else HeuristicAgent(kind))
        self._opponent_turns()
        if self.game.done:
            raise RuntimeError("Episode ended before learner's first decision")
        return self.observe(), self._info()

    def _opponent_turns(self):
        while not self.game.done and self.game.current_player != self.seat:
            player = self.game.current_player
            self.game.apply(self.opponents[player].select_action(self.game.observe(player), self.game.legal_mask(player)))

    def _info(self):
        return {"mask": self.game.legal_mask(self.seat), "seat": self.seat, "turns": self.game.turns,
                "decisions": self.game.decisions, "result": self.game.result()}

    def step(self, action):
        if self.game.done or self.game.current_player != self.seat:
            raise ValueError("No learner decision available")
        p = self.game.players[self.seat]
        before = p.score, len(p.purchased)
        phi_before = potential(self.game, self.seat) if self.reward_kind == "potential" else 0
        self.game.apply(action)
        self._opponent_turns()
        p = self.game.players[self.seat]
        shaping = (self.gamma * (0 if self.game.done else potential(self.game, self.seat)) - phi_before
                   if self.reward_kind == "potential" else shaping_delta(before, (p.score, len(p.purchased)), self.reward_kind))
        terminal = terminal_reward(self.game, self.seat)
        info = self._info()
        info.update(terminal_reward=terminal, shaping_reward=shaping)
        return self.observe(), terminal + shaping, self.game.terminated, self.game.truncated, info
