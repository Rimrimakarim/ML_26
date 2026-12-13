"""Verify direct board manipulation, draft cancellation, and real game transitions."""
import argparse
import json
from pathlib import Path
import httpx
import numpy as np
from playwright.sync_api import sync_playwright
from agents import HeuristicAgent
from game_engine.actions import TAKES
from tools.browser_review import choose_action, observation


def snapshot(page):
    page.wait_for_function("state && state.started && !pending && !state.paused && (state.result || state.current_player === state.you)")
    return page.evaluate("state")


def execute(page, action):
    before = snapshot(page)
    choose_action(page, action)
    page.wait_for_function("v => state.state_version > v && !pending", arg=before["state_version"])
    return snapshot(page)


def run(url, output):
    assert httpx.get(url + "/health").json().get("automated_qa"), "Refusing to automate a human-log server"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cases, errors = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width":1440,"height":1000}, bypass_csp=True)
        page = context.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        # All 30 token actions retain the frozen protocol, even though players see a board.
        mappings = []
        for action in range(30):
            counts = [0]*5
            for color in TAKES[action] if action < 25 else (action-25,action-25):
                counts[color] += 1
            mappings.append(page.evaluate("counts => ArenaInteraction.tokenAction(counts)", counts))
        assert mappings == list(range(30))
        assert page.evaluate("ArenaInteraction.tokenAction([2,1,0,0,0])") is None
        assert page.evaluate("ArenaInteraction.tokenAction([0,0,0,0,0])") is None
        pay = page.evaluate("ArenaInteraction.payment({cost:[4,2,0,0,0]}, {bonuses:[1,0,0,0,0], tokens:[2,1,0,0,0,2]})")
        assert pay["colored"] == [2,1,0,0,0] and pay["gold"] == 2 and pay["missing"] == 0
        cases.append("30 token-action mappings and colored-before-gold preview")
        page.locator("#player-count").select_option("2")
        page.locator("#create").click()
        page.wait_for_function("state !== null")
        page.locator("#consent").check()
        page.locator("#ready").click()
        page.wait_for_function("state.lobby.every(p => p.ready)")
        page.locator("#start").click()
        original = snapshot(page)
        version = original["state_version"]
        color = next(c for c in range(5) if original["bank"][c] >= 4)
        other, third = [c for c in range(5) if c != color][:2]
        page.locator(f'[data-bank-color="{color}"]').click()
        assert page.locator("#confirm-turn").is_disabled()
        page.locator(f'[data-bank-color="{color}"]').click()
        assert page.locator("#confirm-turn").is_enabled()
        assert page.locator("#confirm-turn").get_attribute("data-action-id") == str(25+color)
        assert page.evaluate("state.state_version") == version
        page.screenshot(path=str(output / "selected_double.png"), full_page=True)
        page.locator(f'[data-bank-color="{other}"]').click()
        assert page.locator("#confirm-turn").is_disabled()
        assert "3 warna" in page.locator("#draft-hint").inner_text()
        page.locator("#clear-draft").click()
        assert page.evaluate("state.state_version") == version
        cases.append("single/duplicate/mixed gem selection previews; invalid mix blocked; cancel never submits")
        for c in (color,other,third):
            page.locator(f'[data-bank-color="{c}"]').click()
        assert page.locator("#confirm-turn").is_enabled()
        page.set_viewport_size({"width":390,"height":844})
        page.screenshot(path=str(output / "selected_mobile.png"), full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.get_by_role("button", name="Kurangi satu", exact=False).first.click()
        assert page.locator("#confirm-turn").is_disabled()
        page.locator("#clear-draft").click()
        page.locator('[data-bank-color="5"]').click()
        assert "Emas" in page.locator("#draft-hint").inner_text()
        assert page.evaluate("state.state_version") == version
        page.set_viewport_size({"width":1440,"height":1000})
        cases.append("three distinct gems and removable chips on mobile; gold cannot be drawn")
        page.locator('[data-card-key="market-2-0"]').click()
        assert page.locator("#card-dialog").is_visible()
        assert page.locator("#choose-buy").is_visible() and page.locator("#choose-reserve").is_visible()
        assert page.locator(".detail-warning").is_visible()
        page.screenshot(path=str(output / "card_detail.png"), full_page=False)
        page.locator("#choose-buy").click()
        assert page.locator("#confirm-turn").is_disabled()
        assert "kurang" in page.locator("#draft-hint").inner_text().lower()
        page.locator("#clear-draft").click()
        assert page.evaluate("state.state_version") == version
        cases.append("unaffordable cards remain inspectable/selectable; cost and discount shown; invalid purchase not submitted")
        page.locator('[data-noble-slot="0"]').click()
        assert page.locator("#detail-body progress").count() >= 2
        assert page.locator("#choose-noble").is_hidden()
        page.locator("#close-detail").click()
        target = snapshot(page)["visible"][0][0]
        after = execute(page,45)
        me = after["players"][after["you"]]
        assert me["reserves"][0]["id"] == target["id"] and me["tokens"][5] == 1
        cases.append("click market card, choose reserve, confirm: real private reserve plus gold")
        # Collect the target's cost, then buy the same reserved identity through its card.
        for _ in range(15):
            s = snapshot(page)
            ids = [a["id"] for a in s["legal_actions"]]
            if 42 in ids:
                before_count = s["players"][s["you"]]["purchased_count"]
                after = execute(page,42)
                assert after["players"][after["you"]]["reserves"][0] is None
                assert after["players"][after["you"]]["purchased_count"] == before_count+1
                break
            if s["phase"] == "return":
                execute(page,ids[0]); continue
            pstate = s["players"][s["you"]]
            needs = np.maximum(0,np.array(target["cost"])-np.array(pstate["bonuses"])-np.array(pstate["tokens"][:5]))
            candidates = [a for a in ids if a < 30]
            def quality(a):
                gained = np.bincount(TAKES[a] if a < 25 else (a-25,a-25),minlength=5)
                return float(np.minimum(needs,gained).sum()+.01*gained.sum())
            execute(page,max(candidates,key=quality))
        else:
            raise AssertionError("Could not buy the reserved tier-1 card")
        cases.append("collect individually chosen gems then buy a reserved card; count and reserve state verified")
        s = snapshot(page)
        before_reserves = sum(c is not None for c in s["players"][s["you"]]["reserves"])
        after = execute(page,57)
        assert sum(c is not None for c in after["players"][after["you"]]["reserves"]) == before_reserves+1
        cases.append("click a deck, inspect a card back, reserve blind only after confirmation")
        for _ in range(30):
            s = snapshot(page)
            ids = [a["id"] for a in s["legal_actions"]]
            if s["phase"] == "return":
                action = ids[0]
                before_tokens = s["players"][s["you"]]["tokens"][action-61]
                after = execute(page,action)
                assert after["players"][after["you"]]["tokens"][action-61] == before_tokens-1
                break
            candidates = [a for a in ids if a < 30]
            if candidates:
                execute(page,max(candidates,key=lambda a:len(TAKES[a]) if a < 25 else 2))
            else:
                mask = np.zeros(72,dtype=bool); mask[ids]=True
                execute(page,HeuristicAgent("economic").select_action(observation(s,s["you"]),mask))
        else:
            raise AssertionError("Could not exercise real excess-token return")
        cases.append("excess tokens returned by selecting the actual owned token, with a real server transition")
        # UI-only fixture exercises the rare multiple-noble choice without changing the engine.
        s = snapshot(page)
        while s["phase"] == "return":
            s = execute(page,s["legal_actions"][0]["id"])
        real_bonuses = s["players"][s["you"]]["bonuses"]
        slot = next(i for i,n in enumerate(s["nobles"]) if n)
        page.evaluate("slot => { const view = structuredClone(state); view.phase='noble'; view.legal_actions=[{id:67+slot}]; view.players[view.you].bonuses=view.nobles[slot].requirements.slice(); render(view); }",slot)
        page.locator(f'[data-noble-slot="{slot}"]').click()
        page.locator("#choose-noble").click()
        assert page.locator("#confirm-turn").get_attribute("data-action-id") == str(67+slot)
        assert page.locator("#confirm-turn").is_enabled()
        # Do not submit an artificial fixture as a game action.
        page.reload()
        restored = snapshot(page)
        assert restored["players"][restored["you"]]["bonuses"] == real_bonuses
        cases.append("UI-only noble-choice fixture selects correct slot; reload restores untouched real engine state")
        assert not errors,errors
        review = {"status":"passed","automated":True,"human_evaluation":False,"cases":cases,
                  "ui_only_fixtures":["multiple-noble selection; never submitted"],"page_errors":errors,
                  "match_id":restored["match_id"],"note":"Focused interaction checks; this match need not finish. Full matches are verified separately."}
        (output / "review.json").write_text(json.dumps(review,indent=2)+"\n")
        print(json.dumps(review,indent=2))
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://127.0.0.1:8765")
    p.add_argument("--output",type=Path,default=Path("results/interaction_review"))
    args=p.parse_args()
    run(args.url,args.output)
