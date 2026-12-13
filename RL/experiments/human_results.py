"""Summarize consenting completed human games; never fill missing observations."""
import argparse
import json
from pathlib import Path


def summarize(log_dir, output):
    included, excluded = [], []
    for path in sorted(Path(log_dir).glob("*.jsonl")):
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        start = next((e for e in events if e["event"] == "game_started"), None)
        end = next((e for e in events if e["event"] == "game_finished"), None)
        reason = None
        if start is None or end is None:
            reason = "incomplete"
        elif start.get("automated", True):
            reason = "automated QA"
        elif (len(start.get("participants", [])) != start.get("human_count", 3)
              or not all(p.get("consent") for p in start["participants"])):
            reason = "missing consenting humans"
        elif not end.get("eligible_for_human_evaluation", False) or any(e["event"] == "ai_failure" for e in events):
            reason = "AI failure or ineligible"
        elif end["result"]["truncated"]:
            reason = "round cap"
        if reason:
            excluded.append({"file": path.name, "reason": reason})
            continue
        seat = start["ai_seat"]
        winners = end["result"]["winners"]
        included.append({"match_id": start["match_id"], "ai_seat": seat, "model": start["model"],
                         "player_count": start.get("human_count", 3) + 1,
                         "ai_fractional_win": 1 / len(winners) if seat in winners else 0.,
                         "ai_rank": end["result"]["ranks"][seat], "result": end["result"]})
    count = len(included)
    groups = {}
    for match in included:
        key = f"{match['player_count']}players:{match['model']['sha256']}"
        groups.setdefault(key, []).append(match)
    grouped = {key: {"games": len(rows), "ai_fractional_win_rate": sum(r["ai_fractional_win"] for r in rows) / len(rows)}
               for key, rows in groups.items()}
    value = {"completed_human_games": count, "status": "observed" if count else "not_observed_deferred_by_user",
             "ai_fractional_win_rate": next(iter(grouped.values()))["ai_fractional_win_rate"] if len(grouped) == 1 else None,
             "groups_by_player_count_and_model": grouped,
             "interpretation": "Exploratory demo only; no human-level claim. Bots/browser automation are excluded.",
             "matches": included, "excluded": excluded}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(value, indent=2))
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", type=Path, default=Path("results/human_matches"))
    p.add_argument("--output", type=Path, default=Path("results/human_summary.json"))
    args = p.parse_args()
    summarize(args.logs, args.output)


if __name__ == "__main__":
    main()
