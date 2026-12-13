import asyncio
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import time
from game_engine import Game
from game_engine.actions import describe


class RoomError(Exception):
    def __init__(self, code, message, status=409):
        self.code, self.message, self.status = code, message, status
        super().__init__(message)


def card_view(card):
    return asdict(card) if card is not None else None


@dataclass
class Seat:
    seat: int
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    ready: bool = False
    consent: bool = False
    experience: str = "unspecified"
    socket: object = None
    requests: set = field(default_factory=set)


@dataclass
class Room:
    code: str
    ai_seat: int
    seed: int
    owner: int
    humans: dict = field(default_factory=dict)
    game: Game | None = None
    version: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    log: list = field(default_factory=list)
    ai_failure: str | None = None
    started_at: float | None = None
    match_id: str | None = None
    log_path: Path | None = None
    human_count: int = 3
    ai_seats: tuple = ()

    @property
    def paused(self):
        return self.game is not None and not self.game.done and (
            len(self.humans) != self.human_count or any(s.socket is None for s in self.humans.values()) or self.ai_failure is not None)


class RoomManager:
    def __init__(self, agent, model, log_dir="results/human_matches", max_rooms=256, automated=False):
        self.agent, self.model = agent, model
        self.log_dir, self.max_rooms = Path(log_dir), max_rooms
        self.rooms = {}
        self.automated = automated

    def create(self, human_count=3):
        if human_count not in (1, 2, 3):
            raise RoomError("invalid_player_count", "Pilih satu, dua, atau tiga pemain manusia.", 422)
        if len(self.rooms) >= self.max_rooms:
            raise RoomError("capacity", "Server penuh; mulai ulang setelah menyimpan hasil.", 503)
        while (code := secrets.token_hex(4).upper()) in self.rooms:
            pass
        ai_seat = secrets.randbelow(human_count + 1)
        ai_seats = (ai_seat,)
        owner = next(i for i in range(human_count + 1) if i != ai_seat)
        seat = Seat(owner)
        room = Room(code, ai_seat, secrets.randbits(31), owner, {owner: seat})
        room.human_count, room.ai_seats = human_count, ai_seats
        self.rooms[code] = room
        return room, seat

    def get(self, code):
        try:
            return self.rooms[code.upper()]
        except KeyError:
            raise RoomError("room_missing", "Ruang tidak ditemukan.", 404)

    def authenticate(self, room, token):
        for seat in room.humans.values():
            if token and secrets.compare_digest(seat.token, token):
                return seat
        raise RoomError("unauthorized", "Kredensial kursi tidak valid.", 401)

    def join(self, room):
        if room.game is not None or len(room.humans) >= room.human_count:
            raise RoomError("room_full", "Ruang penuh atau pertandingan sudah dimulai.")
        index = next(i for i in range(room.human_count + 1) if i != room.ai_seat and i not in room.humans)
        seat = Seat(index)
        room.humans[index] = seat
        room.version += 1
        return seat

    def record(self, room, event, **values):
        entry = {"event": event, "at": datetime.now(timezone.utc).isoformat(), **values}
        room.log.append(entry)
        if room.log_path:
            with room.log_path.open("a") as handle:
                handle.write(json.dumps(entry) + "\n")

    def start(self, room, seat):
        if seat.seat != room.owner:
            raise RoomError("owner_only", "Hanya pembuat ruang yang dapat memulai.", 403)
        if room.game is not None:
            raise RoomError("already_started", "Pertandingan sudah dimulai.")
        if len(room.humans) != room.human_count or not all(s.ready and s.consent and s.socket for s in room.humans.values()):
            raise RoomError("not_ready", f"{room.human_count} pemain manusia harus tersambung, menyetujui pencatatan, dan siap.")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        room.match_id = secrets.token_hex(16)
        room.log_path = self.log_dir / f"{room.match_id}.jsonl"
        room.game = Game(room.seed, check_invariants=True, player_count=room.human_count + 1)
        room.started_at = time.monotonic()
        room.version += 1
        self.record(room, "game_started", match_id=room.match_id, seed=room.seed, model=self.model,
                    ai_seat=room.ai_seat, ai_seats=room.ai_seats, human_count=room.human_count,
                    first_player=room.game.first_player,
                    participants=[{"seat": s.seat, "experience": s.experience, "consent": s.consent}
                                  for s in room.humans.values()],
                    evaluation_kind="automated_qa" if self.automated else "human_demo", automated=self.automated)

    def apply(self, room, actor, action):
        game = room.game
        before = time.perf_counter()
        game.apply(action)
        room.version += 1
        self.record(room, "action", seat=actor, action_id=int(action), description=describe(int(action)),
                    state_version=room.version, turns=game.turns, phase=game.phase,
                    apply_ms=(time.perf_counter() - before) * 1000)
        if game.done:
            self.record(room, "game_finished", result=game.result(), model=self.model,
                        elapsed_seconds=time.monotonic() - room.started_at,
                        eligible_for_human_evaluation=room.ai_failure is None and not self.automated)

    def action(self, room, seat, request):
        if request.request_id in seat.requests:
            raise RoomError("duplicate_request", "Aksi ini sudah dikirim.")
        if len(seat.requests) >= 10000:
            raise RoomError("request_limit", "Batas permintaan kursi tercapai.", 429)
        seat.requests.add(request.request_id)
        if room.game is None or room.game.done:
            raise RoomError("not_playing", "Tidak ada pertandingan aktif.")
        if room.paused:
            raise RoomError("paused", "Pertandingan dijeda; semua pemain harus tersambung.")
        if request.state_version != room.version:
            raise RoomError("stale_state", "Papan telah berubah; gunakan keadaan terbaru.")
        if room.game.current_player != seat.seat:
            raise RoomError("wrong_turn", "Belum giliranmu.")
        if not room.game.legal_mask(seat.seat)[request.action_id]:
            raise RoomError("illegal_action", "Aksi tidak diizinkan pada fase ini.")
        self.apply(room, seat.seat, request.action_id)

    async def run_ai(self, room):
        for _ in range(8):
            if room.game is None or room.game.done or room.paused or room.game.current_player != room.ai_seat:
                return
            try:
                before = time.perf_counter()
                actor = room.game.current_player
                action = self.agent.select_action(room.game.observe(actor), room.game.legal_mask(actor))
                latency = (time.perf_counter() - before) * 1000
                self.apply(room, actor, action)
                self.record(room, "ai_action_completed", seat=actor, action_id=int(action), inference_ms=latency)
            except Exception as exc:
                room.ai_failure = type(exc).__name__
                room.version += 1
                self.record(room, "ai_failure", error=room.ai_failure, eligible_for_human_evaluation=False)
                return
        room.ai_failure = "subdecision_bound"
        room.version += 1
        self.record(room, "ai_failure", error=room.ai_failure, eligible_for_human_evaluation=False)

    def state(self, room, observer):
        game = room.game
        state = {"room": room.code, "state_version": room.version, "you": observer, "owner": room.owner,
                 "ai_seat": room.ai_seat, "ai_seats": list(room.ai_seats), "human_count": room.human_count,
                 "player_count": room.human_count + 1,
                 "model": self.model, "started": game is not None,
                 "paused": room.paused, "ai_failure": room.ai_failure, "match_id": room.match_id,
                 "lobby": [{"seat": i, "ai": i in room.ai_seats, "joined": i in room.ai_seats or i in room.humans,
                            "connected": i in room.ai_seats or (i in room.humans and room.humans[i].socket is not None),
                            "ready": i in room.ai_seats or (i in room.humans and room.humans[i].ready)} for i in range(room.human_count + 1)],
                 "log": [{k: v for k, v in e.items() if k in ("event", "seat", "action_id", "description", "state_version")}
                         for e in room.log[-40:]], "result": None, "legal_actions": []}
        if game is None:
            return state
        players = []
        for i, p in enumerate(game.players):
            reserves = [card_view(c) if i == observer or public else {"hidden": True} if c else None
                        for c, public in zip(p.reserves, p.reserve_public)]
            players.append({"seat": i, "tokens": p.tokens[:], "bonuses": p.bonuses[:], "score": p.score,
                            "purchased_count": len(p.purchased), "reserves": reserves,
                            "nobles": [card_view(n) for n in p.nobles]})
        state.update(players=players, visible=[[card_view(c) for c in row] for row in game.visible],
                     nobles=[card_view(n) for n in game.nobles], bank=game.bank[:],
                     deck_counts=[len(d) for d in game.decks], current_player=game.current_player,
                     first_player=game.first_player, phase=game.phase, round=game.round,
                     final_round=game.final_round, result=game.result(),
                     legal_actions=[{"id": int(a), "label": describe(int(a))}
                                    for a in game.legal_mask(observer).nonzero()[0]] if not room.paused else [])
        return state

    async def broadcast(self, room, event="state_updated"):
        for seat in list(room.humans.values()):
            if seat.socket is not None:
                try:
                    await seat.socket.send_json({"event": event, "state": self.state(room, seat.seat)})
                except Exception:
                    seat.socket = None
                    room.version += 1
