from collections import Counter
import hashlib
import json
import numpy as np
import pytest
from agents import HeuristicAgent
from environment import SplendorEnv
from environment.reward import potential
from experiments.evaluate import evaluate
from experiments.human_results import summarize
from rl.self_play import FrozenPool


def test_potential_reward_telescopes_to_terminal_and_ablates_only_opponents():
    env = SplendorEnv(reward="potential", max_rounds=3, observation_mode="no-opponents", gamma=.9)
    obs, info = env.reset(30, seat=0)
    initial = potential(env.game, env.seat)
    assert np.all(obs[49:208] == 0)
    discounted, exponent = 0., 0
    while not env.game.done:
        action = HeuristicAgent("economic").select_action(obs, info["mask"])
        obs, _, _, _, info = env.step(action)
        discounted += .9 ** exponent * info["shaping_reward"]
        exponent += 1
    assert discounted == pytest.approx(-initial)
    assert np.all(obs[49:208] == 0)
    assert info["terminal_reward"] == 0


def test_frozen_pool_hash_and_fixed_policies(tmp_path):
    path = tmp_path / "pool.json"
    path.write_text(json.dumps({"opponents": [{"kind": "economic", "weight": 1}]}))
    env = SplendorEnv(opponent="population", opponent_pool=path, max_rounds=3)
    env.reset(seed=42)
    identities = [id(p) for p in env.opponents]
    while not env.game.done:
        env.step(int(np.flatnonzero(env.game.legal_mask())[0]))
    assert identities == [id(p) for p in env.opponents]
    checkpoint = tmp_path / "bad.pt"
    checkpoint.write_bytes(b"corrupted")
    path.write_text(json.dumps({"opponents": [{"kind": "checkpoint", "weight": 1, "path": "bad.pt", "sha256": "0" * 64}]}))
    with pytest.raises(ValueError, match="checksum"):
        FrozenPool(path)


def test_diagnostics_conserve_received_tokens():
    summary, records = evaluate(HeuristicAgent("economic"), games=4, seed=123, max_rounds=8, diagnostics=True)
    assert summary["illegal_actions"] == 0
    assert summary["seat_counts"] == {"0": 1, "1": 1, "2": 1, "3": 1}
    for r in records:
        c = Counter(r["strategy"]["counts"])
        assert c["tokens_received"] - c["tokens_spent"] - c["tokens_returned"] >= 0
        assert 0 <= (r["strategy"]["reserve_conversion"] or 0) <= 1
        assert 0 <= (r["strategy"]["token_utilization"] or 0) <= 1


def test_no_human_results_are_invented_and_automation_is_excluded(tmp_path):
    result = summarize(tmp_path / "missing", tmp_path / "out.json")
    assert result["completed_human_games"] == 0 and result["ai_fractional_win_rate"] is None
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "automated.jsonl").write_text(json.dumps({"event": "game_started", "automated": True}) + "\n" +
        json.dumps({"event": "game_finished"}) + "\n")
    result = summarize(log_dir, tmp_path / "out.json")
    assert result["excluded"][0]["reason"] == "automated QA"


def test_constructed_blocking_probe_is_valid_and_beneficial():
    from experiments.strategy_tests import constructed_scenario, rollout, winning_targets
    scenario = next(s for seed in range(4_000_100, 4_000_200) if (s := constructed_scenario(seed)) is not None)
    game, control, slot, denial, alternative = scenario
    observer = game.current_player
    opponent = (observer + 1) % 4
    game.assert_invariants()
    control.assert_invariants()
    assert winning_targets(game, opponent) == [slot]
    assert not winning_targets(control, opponent)
    assert not winning_targets(game, observer)
    np.testing.assert_array_equal(game.legal_mask(observer), control.legal_mask(observer))
    assert rollout(game, denial[0])["observer_fractional_win"] > rollout(game, alternative)["observer_fractional_win"]
