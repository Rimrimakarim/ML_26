from contextlib import ExitStack
import asyncio
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from agents import HeuristicAgent
from backend.main import create_app
from backend.rooms import RoomError, RoomManager
from backend.schemas import Action


MODEL = {"id": "test-economic", "sha256": "0" * 64, "frozen": True, "epsilon": 0}


def setup_room(tmp_path):
    manager = RoomManager(HeuristicAgent("economic"), MODEL, tmp_path)
    room, owner = manager.create()
    seats = [owner, manager.join(room), manager.join(room)]
    for s in seats:
        s.ready = s.consent = True
        s.socket = object()
    manager.start(room, owner)
    return manager, room, seats


def test_private_reserves_and_no_deck_order(tmp_path):
    m, r, seats = setup_room(tmp_path)
    g = r.game
    actor = g.current_player
    m.apply(r, actor, 57)
    own = m.state(r, actor)
    other = m.state(r, (actor + 1) % 4)
    assert own["players"][actor]["reserves"][0]["id"] is not None
    assert other["players"][actor]["reserves"][0] == {"hidden": True}
    raw = json.dumps(other)
    assert '"decks"' not in raw and '"token"' not in raw and '"seed"' not in raw
    assert "reserves" in raw
    assert all("card_id" not in e for e in r.log)


def test_complete_game_duplicate_stale_wrong_turn_and_logs(tmp_path):
    m, r, seats = setup_room(tmp_path)
    asyncio.run(m.run_ai(r))
    seat = r.humans[r.game.current_player]
    legal = int(np.flatnonzero(r.game.legal_mask())[0])
    for request, code in [(Action(action_id=legal, state_version=r.version - 1, request_id="stale"), "stale_state")]:
        with pytest.raises(RoomError, match="Papan") as exc:
            m.action(r, seat, request)
        assert exc.value.code == code
    wrong = next(s for s in seats if s.seat != seat.seat)
    with pytest.raises(RoomError) as exc:
        m.action(r, wrong, Action(action_id=legal, state_version=r.version, request_id="wrong"))
    assert exc.value.code == "wrong_turn"
    with pytest.raises(RoomError) as exc:
        m.action(r, seat, Action(action_id=60, state_version=r.version, request_id="illegal"))
    assert exc.value.code == "illegal_action"
    request = Action(action_id=legal, state_version=r.version, request_id="once")
    m.action(r, seat, request)
    version = r.version
    with pytest.raises(RoomError) as exc:
        m.action(r, seat, request)
    assert exc.value.code == "duplicate_request" and r.version == version
    policy = HeuristicAgent("economic")
    while not r.game.done:
        asyncio.run(m.run_ai(r))
        if r.game.done:
            break
        actor = r.game.current_player
        a = policy.select_action(r.game.observe(actor), r.game.legal_mask(actor))
        m.action(r, r.humans[actor], Action(action_id=int(a), state_version=r.version, request_id=f"a{r.version}"))
    records = [json.loads(x) for x in r.log_path.read_text().splitlines()]
    assert records[-1]["event"] in ("game_finished", "ai_action_completed")
    finished = next(x for x in records if x["event"] == "game_finished")
    assert finished["result"]["terminated"] and not finished["result"]["truncated"]
    assert finished["eligible_for_human_evaluation"]
    # This test uses bots; its temporary files never enter human results.
    assert not any(s.token in r.log_path.read_text() for s in seats)


def test_disconnect_pause_and_ai_failure(tmp_path):
    m, r, seats = setup_room(tmp_path)
    seats[0].socket = None
    old = r.game.decisions
    asyncio.run(m.run_ai(r))
    assert r.paused and r.game.decisions == old
    seats[0].socket = object()
    r.game.current_player = r.ai_seat
    class Broken:
        def select_action(self, *args):
            raise RuntimeError("inference failed")
    m.agent = Broken()
    asyncio.run(m.run_ai(r))
    assert r.paused and r.ai_failure == "RuntimeError"
    assert r.log[-1]["eligible_for_human_evaluation"] is False


def test_http_websockets_auth_ready_reconnect_and_validation(tmp_path):
    app = create_app(HeuristicAgent("economic"), MODEL, tmp_path)
    with TestClient(app) as client, ExitStack() as stack:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["model"] == MODEL
        assert client.get("/health").json()["automated_qa"] is False
        first = client.post("/rooms", json={"human_count": 3}).json()
        code = first["room"]
        credentials = [first] + [client.post(f"/rooms/{code}/join").json() for _ in range(2)]
        assert client.post(f"/rooms/{code}/join").status_code == 409
        assert client.get(f"/rooms/{code}/state").status_code == 401
        sockets = []
        for c in credentials:
            ws = stack.enter_context(client.websocket_connect(f"/ws/{code}"))
            ws.send_json({"token": c["token"]})
            assert ws.receive_json()["state"]["you"] == c["seat"]
            sockets.append(ws)
            headers = {"Authorization": f"Bearer {c['token']}"}
            assert client.post(f"/rooms/{code}/ready", headers=headers, json={"ready": True, "consent": False}).status_code == 409
            assert client.post(f"/rooms/{code}/ready", headers=headers, json={"ready": True, "consent": True}).status_code == 200
        headers = {"Authorization": f"Bearer {first['token']}"}
        assert client.post(f"/rooms/{code}/start", headers=headers).status_code == 200
        assert client.post(f"/rooms/{code}/actions", headers=headers,
                           json={"action_id": True, "state_version": 0, "request_id": "bad"}).status_code == 422
        # Replacing a connection must not let its finally block disconnect the new socket.
        with client.websocket_connect(f"/ws/{code}") as replacement:
            replacement.send_json({"token": first["token"]})
            snapshot = replacement.receive_json()["state"]
            assert snapshot["lobby"][first["seat"]]["connected"]
        snapshot = client.get(f"/rooms/{code}/state", headers=headers).json()
        assert snapshot["paused"] and not snapshot["legal_actions"]
        with client.websocket_connect(f"/ws/{code}") as replacement:
            replacement.send_json({"token": first["token"]})
            assert not replacement.receive_json()["state"]["paused"]
