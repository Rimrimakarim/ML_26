"""Three isolated browser contexts complete an automated QA match via the UI.

Run against `python -m backend --automated-qa --port 8765`. Never human evidence.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import httpx
from playwright.sync_api import sync_playwright
from agents import HeuristicAgent
from game_engine.observation import card_features
from game_engine.models import Card
from game_engine.actions import TAKES


def choose_action(page, action):
    """Choose actual tokens/cards on the board, then confirm the resulting action."""
    if action < 30:
        selected = TAKES[action] if action < 25 else (action - 25, action - 25)
        for color in selected:
            page.locator(f'[data-bank-color="{color}"]').click()
    elif action < 42 or 45 <= action < 57:
        index = action - (30 if action < 42 else 45)
        tier, slot = divmod(index, 4)
        page.locator(f'[data-card-key="market-{tier}-{slot}"]').click()
        page.locator("#choose-buy" if action < 42 else "#choose-reserve").click()
    elif action < 45:
        page.locator(f'[data-card-key="reserve-{action-42}"]').click()
        page.locator("#choose-buy").click()
    elif action < 60:
        page.locator(f'[data-deck-tier="{action-57}"]').click()
        page.locator("#choose-reserve").click()
    elif action < 67 and action != 60:
        page.locator(f'[data-hand-color="{action-61}"]').click()
    elif action >= 67:
        page.locator(f'[data-noble-slot="{action-67}"]').click()
        page.locator("#choose-noble").click()
    confirm = page.locator("#confirm-turn")
    assert confirm.get_attribute("data-action-id") == str(action)
    assert confirm.is_enabled(), page.locator("#draft-hint").inner_text()
    confirm.click()


def observation(s, seat):
    # Encode only the redacted state visible to this browser.
    p = s["players"][seat]
    o = np.zeros(397, dtype=np.float32)
    def player_features(player):
        return [x / 10 for x in player["tokens"]] + [x / 18 for x in player["bonuses"]] + [player["score"] / 30, player["purchased_count"] / 90]
    def features(card):
        return card_features(Card(**card)) if card and not card.get("hidden") else [0.] * 12
    o[:13] = player_features(p)
    o[13:49] = [x for c in p["reserves"] for x in features(c)]
    for k in range(len(s["players"]) - 1):
        other = s["players"][(seat + k + 1) % len(s["players"])]
        o[49 + k * 14:63 + k * 14] = player_features(other) + [sum(c is not None for c in other["reserves"]) / 3]
    o[208:352] = [x for row in s["visible"] for c in row for x in features(c)]
    o[352:382] = [x for n in s["nobles"] for x in ([r / 4 for r in n["requirements"]] + [1.] if n else [0.] * 6)]
    return o


def run(url, output, human_count=3):
    if not httpx.get(url.rstrip("/") + "/health").json().get("automated_qa"):
        raise RuntimeError("Browser automation requires a --automated-qa server; human-log servers are refused")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        # Playwright's wait_for_function uses eval internally; this is a test-only
        # browser override. The production server retains its strict CSP.
        contexts = [browser.new_context(viewport={"width": 1440, "height": 1000}, bypass_csp=True) for _ in range(human_count)]
        pages = [c.new_page() for c in contexts]
        for page in pages:
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
        pages[0].screenshot(path=str(output / "welcome.png"), full_page=True)
        pages[0].locator("#player-count").select_option(str(human_count + 1))
        pages[0].get_by_role("button", name="Buat ruang privat").click()
        pages[0].wait_for_function("state !== null && socket.readyState === WebSocket.OPEN")
        code = pages[0].locator("#room-title").inner_text()
        for page in pages[1:]:
            page.locator("#room-code").fill(code)
            page.get_by_role("button", name="Gabung", exact=True).click()
            page.wait_for_function("state !== null && socket.readyState === WebSocket.OPEN")
        for page in pages:
            page.locator("#consent").check()
            page.get_by_role("button", name="Saya siap", exact=True).click()
            page.wait_for_function("state.lobby.find(p => p.seat === state.you).ready")
        pages[0].screenshot(path=str(output / "lobby.png"), full_page=True)
        pages[0].locator("#start").click()
        for page in pages:
            page.wait_for_function("state.started")
        initial = pages[0].evaluate("state")
        assert initial["player_count"] == len(initial["players"]) == human_count + 1
        assert sum(p["ai"] for p in initial["lobby"]) == 1
        pages[0].screenshot(path=str(output / "board_desktop.png"), full_page=True)
        by_seat = {page.evaluate("state.you"): page for page in pages}
        seat_to_reload = list(by_seat)[-1]
        by_seat[seat_to_reload].reload()
        by_seat[seat_to_reload].wait_for_function("state !== null && state.started && !state.paused")
        pages[0].wait_for_function("!state.paused")
        policy = HeuristicAgent("economic")
        actions = 0
        for _ in range(2500):
            pages[0].wait_for_function("state.result || (!state.paused && state.current_player !== state.ai_seat)")
            shared = pages[0].evaluate("state")
            if shared["result"]:
                break
            actor = shared["current_player"]
            page = by_seat[actor]
            page.wait_for_function("v => state.state_version >= v && !pending", arg=shared["state_version"])
            current = page.evaluate("state")
            mask = np.zeros(72, dtype=np.bool_)
            mask[[a["id"] for a in current["legal_actions"]]] = True
            action = policy.select_action(observation(current, actor), mask)
            version = current["state_version"]
            choose_action(page, action)
            page.wait_for_function("v => state.state_version > v && !pending", arg=version)
            actions += 1
            if actions == 15:
                page.set_viewport_size({"width": 390, "height": 844})
                page.screenshot(path=str(output / "board_mobile.png"), full_page=True)
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Mobile layout overflows"
                page.set_viewport_size({"width": 1440, "height": 1000})
        else:
            raise RuntimeError("Browser game exceeded decision safety bound")
        final = pages[0].evaluate("state")
        assert final["result"]["terminated"] and not final["result"]["truncated"]
        token_totals = [final["bank"][c] + sum(p["tokens"][c] for p in final["players"]) for c in range(6)]
        noble_total = sum(n is not None for n in final["nobles"]) + sum(len(p["nobles"]) for p in final["players"])
        assert token_totals == [{2:4,3:5,4:7}[len(final["players"])]]*5 + [5]
        assert noble_total == len(final["players"]) + 1
        pages[0].screenshot(path=str(output / "result.png"), full_page=True)
        assert not errors, errors
        review = {"status": "passed", "automated": True, "human_evaluation": False,
                  "isolated_browser_contexts": len(contexts), "player_count": len(final["players"]),
                  "ai_count": sum(p["ai"] for p in final["lobby"]),
                  "token_supply_totals": token_totals, "noble_supply_total": noble_total,
                  "human_seats_driven_by": "economic heuristic via UI clicks",
                  "interaction": "direct bank-token/card/deck choices, preview, explicit confirmation",
                  "checkpoint": final["model"], "result": final["result"], "human_seat_ui_actions": actions,
                  "reload_reconnect": "passed", "mobile_horizontal_overflow": False, "page_errors": errors,
                  "match_id": final["match_id"]}
        (output / "review.json").write_text(json.dumps(review, indent=2) + "\n")
        print(json.dumps(review, indent=2))
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", default="results/browser_review")
    parser.add_argument("--human-count", type=int, choices=[1, 2, 3], default=3)
    args = parser.parse_args()
    run(args.url, args.output, args.human_count)
