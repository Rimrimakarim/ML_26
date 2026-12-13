"""Read-only summary of the completion studies and evaluation artifacts."""
import csv
import json
from pathlib import Path


def main():
    for pattern in ("controlled_100k_3seeds", "population_100k_seed45", "ablation_*_100k_seed45"):
        for folder in sorted(Path("checkpoints").glob(pattern)):
            path = folder / "suite.json"
            if not path.exists():
                continue
            s = json.loads(path.read_text())
            complete = sum(r["status"] == "complete" for r in s["runs"])
            print(f"{folder.name}: {s['status']} ({complete}/{len(s['runs'])} complete)")
            for r in s["runs"]:
                if r["status"] not in ("pending", "complete"):
                    log = folder / r["name"] / "training.csv"
                    if log.exists():
                        with log.open(newline="") as f:
                            rows = list(csv.DictReader(f))
                        if rows:
                            last = rows[-1]
                            print(f"  {r['name']}: {r['status']}, episode {last['episode']}, decisions {last['decisions']}")
    tournament = Path("results/tournament/tournament.csv")
    if tournament.exists():
        with tournament.open() as f:
            rows = list(csv.DictReader(f))
        print(f"Tournament: {len(rows)}/48 combinations complete")
    for name in ("strategy_probes.json", "browser_review/review.json", "human_summary.json"):
        p = Path("results") / name
        if p.exists():
            value = json.loads(p.read_text())
            print(f"{name}: " + str(value.get("status", value.get("actual_scenarios", "present"))))


if __name__ == "__main__":
    main()
