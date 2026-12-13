"""Verify finished study artifacts and produce a durable QA summary."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
from environment import SplendorEnv

ROOT = Path(__file__).resolve().parents[1]


def main():
    suites = [ROOT / "checkpoints/controlled_100k_3seeds", ROOT / "checkpoints/population_100k_seed45"]
    suites += sorted((ROOT / "checkpoints").glob("ablation_*_100k_seed45"))
    assert len(suites) == 6
    counts = {}
    for suite in suites:
        state = json.loads((suite / "suite.json").read_text())
        assert state["status"] == "complete", (suite, state["status"])
        for run in state["runs"]:
            assert run["status"] == "complete"
            folder = suite / run["name"]
            config = json.loads((folder / "config.json").read_text())
            summary = json.loads((folder / "summary.json").read_text())
            assert 100000 <= summary["decisions"] <= 100000 + config["max_rounds"] * 6
            assert summary["mean_loss"] is not None and np.isfinite(summary["mean_loss"])
            test = json.loads((folder / "test.json").read_text())
            assert test["checkpoint_sha256"] == hashlib.sha256((folder / "best.pt").read_bytes()).hexdigest()
            assert test["summary"]["games"] == len(test["matches"]) == 1000
            assert test["summary"]["seat_counts"] == {str(i):250 for i in range(4)}
            assert not any(m["truncated"] and m["winners"] for m in test["matches"])
        counts[suite.name] = len(state["runs"])
    assert counts["controlled_100k_3seeds"] == 12
    tournament = list((ROOT / "results/tournament").glob("*__*.json"))
    assert len(tournament) == 48, len(tournament)
    for file in tournament:
        result = json.loads(file.read_text())
        assert result["summary"]["games"] == len(result["matches"]) == 1000
        assert result["summary"]["illegal_actions"] == 0
    probes = json.loads((ROOT / "results/strategy_probes.json").read_text())
    assert probes["actual_scenarios"] == probes["requested_scenarios"] == 40
    assert sum(probes["scenario_sources"].values()) == 40
    browser = {}
    for players in (2,3,4):
        path = ROOT / f"results/interactive_board_{players}players/review.json"
        if not path.exists():
            path = ROOT / f"results/browser_review_{players}players/review.json"
        result = json.loads(path.read_text())
        assert result["status"] == "passed" and result["player_count"] == players and result["ai_count"] == 1
        assert result["token_supply_totals"] == [{2:4,3:5,4:7}[players]]*5 + [5]
        assert result["noble_supply_total"] == players+1
        assert not result["page_errors"] and not result["mobile_horizontal_overflow"]
        assert result["result"]["terminated"] and not result["result"]["truncated"]
        browser[str(players)] = {"status":"passed", "one_ai":True, "turns":result["result"]["turns"],
                                 "interaction":result.get("interaction","original action controls")}
    interaction_path = ROOT / "results/interaction_review/review.json"
    interaction = json.loads(interaction_path.read_text()) if interaction_path.exists() else None
    if interaction:
        assert interaction["status"] == "passed" and not interaction["page_errors"]
    # The old 100-game replay contains the first original four-player observation.
    state = torch.load(ROOT / "checkpoints/smoke_m1/last.pt", weights_only=False, map_location="cpu")
    arrays = state["replay"]["arrays"]
    assert int(arrays["episode_ids"][0]) == 0
    config = state["config"]
    env = SplendorEnv(config["opponent"], config["reward"], config["max_rounds"])
    observation, _ = env.reset(config["seed"])
    np.testing.assert_array_equal(observation, arrays["observations"][0])
    selected = json.loads((ROOT / "checkpoints/controlled_100k_3seeds/selected_model.json").read_text())
    served = json.loads((ROOT / "checkpoints/all_models_5k/selected_model.json").read_text())
    selected_path = ROOT / "checkpoints/controlled_100k_3seeds" / Path(selected["checkpoint"]).parent.name / "best.pt"
    served_path = ROOT / "checkpoints/all_models_5k" / Path(served["checkpoint"]).parent.name / "best.pt"
    selected_weights = torch.load(selected_path, weights_only=False, map_location="cpu")["agent"]["online"]
    served_weights = torch.load(served_path, weights_only=False, map_location="cpu")["agent"]["online"]
    for name, weights in selected_weights.items():
        torch.testing.assert_close(weights, served_weights[name], rtol=0, atol=0)
    junit = ET.parse(ROOT / "results/qa/pytest.xml").getroot()
    cases = junit.findall(".//testcase")
    assert cases and not junit.findall(".//failure") and not junit.findall(".//error")
    summary = {"test_cases":len(cases), "test_failures":0, "study_runs":counts,
               "tournament_combinations":48, "tournament_games":48000, "strategy_probes":40,
               "browser_modes":browser, "original_four_player_observation_matches_historical_replay":True,
               "serving_policy_weights_match_final_validation_selected_policy":True,
               "direct_board_interaction_checks":len(interaction["cases"]) if interaction else 0,
               "human_study":"deferred by user; no synthetic human evidence"}
    (ROOT / "docs/qa_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
