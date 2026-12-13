import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from urllib.parse import urlparse
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from .inference import ROOT, load_selected
from .rooms import RoomError, RoomManager
from .schemas import Action, Ready, CreateRoom


def create_app(agent=None, model=None, log_dir=None):
    @asynccontextmanager
    async def lifespan(app):
        chosen_agent, chosen_model = (agent, model) if agent is not None else load_selected(os.getenv("SPLENDOR_CHECKPOINT"))
        app.state.rooms = RoomManager(chosen_agent, chosen_model, log_dir or os.getenv("SPLENDOR_MATCH_LOGS", "results/human_matches"),
                                     automated=os.getenv("SPLENDOR_AUTOMATED_QA") == "1")
        yield

    app = FastAPI(title="Splendor RL Arena", lifespan=lifespan)

    @app.exception_handler(RoomError)
    async def room_error(_, exc):
        return JSONResponse({"error": exc.code, "message": exc.message}, status_code=exc.status)

    def auth(request, code):
        manager = request.app.state.rooms
        room = manager.get(code)
        header = request.headers.get("authorization", "")
        token = header[7:] if header.startswith("Bearer ") else ""
        return manager, room, manager.authenticate(room, token)

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; connect-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        return response

    @app.get("/health")
    async def health(request: Request):
        return {"status": "ok", "model": request.app.state.rooms.model,
                "automated_qa": request.app.state.rooms.automated}

    @app.post("/rooms")
    async def create(request: Request, values: CreateRoom | None = None):
        room, seat = request.app.state.rooms.create(values.human_count if values else 1)
        return {"room": room.code, "seat": seat.seat, "token": seat.token}

    @app.post("/rooms/{code}/join")
    async def join(code: str, request: Request):
        manager = request.app.state.rooms
        room = manager.get(code)
        async with room.lock:
            seat = manager.join(room)
            await manager.broadcast(room, "player_joined")
        return {"room": room.code, "seat": seat.seat, "token": seat.token}

    @app.get("/rooms/{code}/state")
    async def state(code: str, request: Request):
        manager, room, seat = auth(request, code)
        return manager.state(room, seat.seat)

    @app.post("/rooms/{code}/ready")
    async def ready(code: str, values: Ready, request: Request):
        manager, room, seat = auth(request, code)
        async with room.lock:
            if room.game is not None:
                raise RoomError("already_started", "Pertandingan sudah dimulai.")
            if values.ready and not values.consent:
                raise RoomError("consent_required", "Setujui pencatatan anonim sebelum siap.")
            seat.ready, seat.consent, seat.experience = values.ready, values.consent, values.experience
            room.version += 1
            await manager.broadcast(room, "player_ready")
            return manager.state(room, seat.seat)

    @app.post("/rooms/{code}/start")
    async def start(code: str, request: Request):
        manager, room, seat = auth(request, code)
        async with room.lock:
            manager.start(room, seat)
            await manager.run_ai(room)
            await manager.broadcast(room, "game_started")
            return manager.state(room, seat.seat)

    @app.post("/rooms/{code}/actions")
    async def action(code: str, values: Action, request: Request):
        manager, room, seat = auth(request, code)
        async with room.lock:
            manager.action(room, seat, values)
            await manager.run_ai(room)
            await manager.broadcast(room, "game_finished" if room.game.done else "state_updated")
            return manager.state(room, seat.seat)

    @app.get("/matches/{match_id}")
    async def match(match_id: str, request: Request):
        manager = request.app.state.rooms
        room = next((r for r in manager.rooms.values() if r.match_id == match_id), None)
        if room is None:
            raise RoomError("match_missing", "Pertandingan tidak ditemukan.", 404)
        _, _, seat = auth(request, room.code)
        return {"match_id": match_id, "model": manager.model, "result": room.game.result(),
                "ai_failure": room.ai_failure}

    @app.websocket("/ws/{code}")
    async def websocket(ws: WebSocket, code: str):
        origin = ws.headers.get("origin")
        if origin and urlparse(origin).netloc != ws.headers.get("host"):
            await ws.close(code=1008)
            return
        await ws.accept()
        room = seat = None
        manager = ws.app.state.rooms
        try:
            initial = await asyncio.wait_for(ws.receive_json(), timeout=10)
            room = manager.get(code)
            seat = manager.authenticate(room, initial.get("token", ""))
            async with room.lock:
                old = seat.socket
                seat.socket = ws
                if old is not None:
                    await old.close(code=4001)
                room.version += 1
                if room.game and not room.game.done:
                    manager.record(room, "player_reconnected", seat=seat.seat)
                await manager.run_ai(room)
                await manager.broadcast(room, "state_updated")
            while True:
                message = await ws.receive_json()
                try:
                    async with room.lock:
                        if seat.socket is not ws:
                            break
                        if message.get("event") == "action_requested":
                            manager.action(room, seat, Action.model_validate(message.get("payload")))
                            await manager.run_ai(room)
                            await manager.broadcast(room, "game_finished" if room.game.done else "state_updated")
                        elif message.get("event") == "ping":
                            await ws.send_json({"event": "state_updated", "state": manager.state(room, seat.seat)})
                        else:
                            raise RoomError("unknown_event", "Event tidak dikenal.")
                except (RoomError, ValidationError) as exc:
                    await ws.send_json({"event": "action_rejected", "error": getattr(exc, "code", "invalid_request"),
                                        "message": getattr(exc, "message", "Format aksi tidak valid."),
                                        "state": manager.state(room, seat.seat)})
        except (RoomError, asyncio.TimeoutError, ValueError, TypeError, AttributeError):
            await ws.close(code=1008)
        except WebSocketDisconnect:
            pass
        finally:
            if room and seat:
                async with room.lock:
                    if seat.socket is ws:
                        seat.socket = None
                        room.version += 1
                        if room.game and not room.game.done:
                            manager.record(room, "player_disconnected", seat=seat.seat)
                        await manager.broadcast(room, "player_disconnected")

    app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
    return app


app = create_app()
