from dataclasses import replace
import numpy as np
import pytest
import torch
from agents.ddqn import DDQNAgent
from environment import SplendorEnv
from environment.reward import terminal_reward
from game_engine import Game
from rl.network import double_dqn_targets
from rl.nstep import Transition, NStepAccumulator
from rl.replay import ReplayBuffer

torch.set_num_threads(1)


def item(reward=0., terminated=False, truncated=False, episode=0, seat=0):
    return Transition(np.zeros(397, np.float32), 0, reward, np.ones(397, np.float32),
                      np.ones(72, bool) if not (terminated or truncated) else np.zeros(72, bool),
                      terminated, truncated, .9, episode, seat)


def test_nstep_numeric_terminal_and_truncation_flush():
    accumulator = NStepAccumulator(3, .9)
    assert accumulator.append(item(1)) == []
    assert accumulator.append(item(2)) == []
    out = accumulator.append(item(3))
    assert out[0].reward == pytest.approx(5.23)
    assert out[0].discount == pytest.approx(.729)
    out = accumulator.append(item(4, terminated=True))
    assert [t.reward for t in out] == pytest.approx([2 + .9 * 3 + .81 * 4, 3 + .9 * 4, 4])
    assert all(t.terminated for t in out) and not accumulator.pending
    assert accumulator.append(item(7, truncated=True))[0].truncated


def test_nstep_rejects_cross_seat_and_episode():
    accumulator = NStepAccumulator(3)
    accumulator.append(item())
    with pytest.raises(ValueError):
        accumulator.append(item(seat=1))
    with pytest.raises(ValueError):
        accumulator.append(item(episode=1))


@pytest.mark.parametrize("prioritized", [False, True])
def test_replay_wraparound_serialization_and_finite_update(prioritized):
    replay = ReplayBuffer(8, seed=7, prioritized=prioritized)
    for i in range(20):
        replay.add(item(i, terminated=i % 2 == 0))
    assert len(replay) == 8 and replay.position == 4
    assert sorted(replay.rewards.tolist()) == list(range(12, 20))
    saved = replay.state_dict()
    clone = ReplayBuffer(8, seed=9, prioritized=prioritized)
    clone.load_state_dict(saved)
    batch = replay.sample(8)
    assert (batch["weights"] > 0).all() and (batch["weights"] <= 1).all()
    np.testing.assert_array_equal(batch["indices"], clone.sample(8)["indices"])
    agent = DDQNAgent(seed=1, target_sync=1)
    loss, errors = agent.learn(batch)
    assert np.isfinite(loss) and np.isfinite(errors).all()
    replay.update_priorities(batch["indices"], errors)
    assert agent.updates == 1
    for a, b in zip(agent.online.parameters(), agent.target.parameters()):
        torch.testing.assert_close(a, b)
    assert all(p.grad is None for p in agent.target.parameters())


def test_per_distribution_and_importance_weights():
    replay = ReplayBuffer(4, seed=1, prioritized=True, alpha=1.)
    for _ in range(4):
        replay.add(item())
    replay.update_priorities([0, 1, 2, 3], [1, 1, 1, 17])
    batch = replay.sample(10000, beta=1.)
    assert .82 < np.mean(batch["indices"] == 3) < .88
    assert replay.tree[1] == pytest.approx(20.000004)
    assert batch["weights"][batch["indices"] == 3].mean() == pytest.approx(1 / 17, rel=1e-5)
    replay.add(item())
    assert replay.tree[replay.tree_capacity] == pytest.approx(replay.max_priority)


def test_double_dqn_online_selects_target_evaluates_and_masks():
    class Fixed(torch.nn.Module):
        def __init__(self, values):
            super().__init__()
            self.values = torch.tensor(values, dtype=torch.float32)

        def forward(self, x):
            return self.values.expand(len(x), -1)
    online = Fixed([3, 4, 999])
    target = Fixed([100, 2, 999])
    result = double_dqn_targets(online, target, torch.zeros(2, 397),
                               torch.tensor([[True, True, False], [False, False, False]]),
                               torch.tensor([1., -1.]), torch.tensor([.9, .9]), torch.tensor([False, True]))
    torch.testing.assert_close(result, torch.tensor([2.8, -1.]))


def test_exploration_and_exploitation_obey_mask():
    agent = DDQNAgent(1)
    mask = np.zeros(72, bool)
    mask[66] = True
    for epsilon in (0., 1.):
        assert agent.select_action(np.zeros(397, np.float32), mask, epsilon) == 66
    with pytest.raises(ValueError):
        agent.select_action(np.zeros(397, np.float32), np.zeros(72, bool))


def test_wrapper_same_learner_rewards_and_terminal_masks():
    env = SplendorEnv("economic", max_rounds=100, check_invariants=True)
    from agents import HeuristicAgent
    agent = HeuristicAgent()
    obs, info = env.reset(10, seat=2)
    reward_sum = shaping = terminal = 0.
    while not env.game.done:
        assert info["seat"] == 2 and env.game.current_player == 2
        obs, reward, terminated, truncated, info = env.step(agent.select_action(obs, info["mask"]))
        reward_sum += reward
        shaping += info["shaping_reward"]
        terminal += info["terminal_reward"]
    assert env.game.terminated
    assert not info["mask"].any()
    p = env.game.players[2]
    assert shaping == pytest.approx(.03 * p.score + .01 * len(p.purchased))
    assert terminal == terminal_reward(env.game, 2)
    assert reward_sum == pytest.approx(shaping + terminal)


def test_terminal_attribution_when_other_seat_finishes():
    game = Game(0, first_player=0)
    game.current_player, game.turns = 3, 3
    game.players[0].score = 15
    game.players[1].score = 16
    game.final_round = True
    game._finish_turn()
    assert terminal_reward(game, 1) == 1
    assert terminal_reward(game, 0) == -1
    game.terminated, game.truncated = False, True
    assert all(terminal_reward(game, i) == 0 for i in range(4))


def test_checkpoint_identical_inference(tmp_path):
    from game_engine.observation import SCHEMA_VERSION
    from rl.trainer import TrainConfig
    from dataclasses import asdict
    agent = DDQNAgent(3)
    path = tmp_path / "agent.pt"
    torch.save({"schema": SCHEMA_VERSION, "agent": agent.state_dict(), "config": asdict(TrainConfig(seed=3))}, path)
    clone = DDQNAgent.from_checkpoint(path)
    obs = np.arange(397, dtype=np.float32) / 397
    with torch.no_grad():
        torch.testing.assert_close(agent.online(torch.tensor(obs)), clone.online(torch.tensor(obs)), rtol=0, atol=0)
