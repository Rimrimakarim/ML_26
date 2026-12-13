import asyncio
import numpy as np
import pytest
from agents import HeuristicAgent
from backend.rooms import RoomManager
from backend.schemas import Action
from game_engine import Game


@pytest.mark.parametrize("count,bank,nobles", [(2,4,3),(3,5,4),(4,7,5)])
def test_setup_complete_matches_and_fixed_observation(count, bank, nobles):
    for seed in range(3):
        game = Game(seed, player_count=count, check_invariants=True)
        assert len(game.players) == count and game.bank == [bank]*5 + [5]
        assert sum(n is not None for n in game.nobles) == nobles
        for seat in range(count):
            obs = game.observe(seat)
            assert obs.shape == (397,) and np.isfinite(obs).all()
            for absent in range(count - 1, 3):
                assert not obs[49 + absent * 14:63 + absent * 14].any()
                assert not obs[91 + absent * 39:130 + absent * 39].any()
        with pytest.raises(ValueError):
            game.observe(count)
        agent = HeuristicAgent("economic")
        while not game.done:
            actor = game.current_player
            game.apply(agent.select_action(game.observe(actor), game.legal_mask(actor)))
        assert game.terminated and not game.truncated
        assert game.turns % count == 0
        assert len(game.result()["scores"]) == count
        assert all(i < count for i in game.result()["winners"])


@pytest.mark.parametrize("count", [2, 3, 4])
def test_round_cap_is_full_active_round(count):
    g = Game(3, player_count=count, max_rounds=1, first_player=count - 1, check_invariants=True)
    while not g.done:
        g.apply(int(np.flatnonzero(g.legal_mask())[0]))
    assert g.truncated and g.turns == count and not g.result()["winners"]


@pytest.mark.parametrize("humans", [1,2,3])
def test_web_room_always_has_exactly_one_ai_and_finishes(humans, tmp_path):
    policy = HeuristicAgent("economic")
    manager = RoomManager(policy, {"id":"test", "sha256":"0"*64}, tmp_path, automated=True)
    room, owner = manager.create(humans)
    for _ in range(humans-1):
        manager.join(room)
    assert room.ai_seats == (room.ai_seat,)
    with pytest.raises(Exception, match="penuh"):
        manager.join(room)
    for seat in room.humans.values():
        seat.ready = seat.consent = True
        seat.socket = object()
    manager.start(room, owner)
    while not room.game.done:
        asyncio.run(manager.run_ai(room))
        if room.game.done:
            break
        actor = room.game.current_player
        assert actor in room.humans
        action = policy.select_action(room.game.observe(actor), room.game.legal_mask(actor))
        manager.action(room, room.humans[actor], Action(action_id=int(action), state_version=room.version, request_id=f"r{room.version}"))
    assert room.game.terminated
    state = manager.state(room, owner.seat)
    assert len(state["players"]) == humans+1 and sum(s["ai"] for s in state["lobby"]) == 1
    assert not next(e for e in room.log if e["event"] == "game_finished")["eligible_for_human_evaluation"]
