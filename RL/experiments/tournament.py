"""Frozen T1–T6 tournament, with identical deals/seats for all policies."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
import torch
from agents import RandomAgent, HeuristicAgent
from agents.ddqn import DDQNAgent
from .evaluate import evaluate


def evaluate_job(job):
    torch.set_num_threads(1)
    name, opponent, checkpoint, path, identity, heldout_pool = job
    path = Path(path)
    if path.exists():
        result = json.loads(path.read_text())
        if result.get("identity") != identity:
            raise ValueError(f"Evaluation settings changed: {path}")
    else:
        seed, games = identity["seed"], identity["games"]
        agent = DDQNAgent.from_checkpoint(checkpoint) if checkpoint else RandomAgent(seed) if name == "random" else HeuristicAgent(name)
        summary, matches = evaluate(agent, games, seed, opponent, 100, heldout_pool, diagnostics=True)
        result = {"identity": identity, "summary": summary, "matches": matches}
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(path)
    s = result["summary"]
    row = {"policy": name, "opponents": opponent, **{k: s[k] for k in (
        "games", "fractional_win_rate", "unique_win_rate", "mean_rank", "mean_score", "mean_score_gap",
        "truncation_rate", "inference_ms_p95", "illegal_actions")}, **s["strategy"]}
    row.pop("counts")
    return row


def tournament(suite, output, games=1000, seed=3_000_000, heldout_pool=None, workers=1):
    if workers not in (1,2,3,4):
        raise ValueError("workers must be between one and four")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    models = {p.parent.name: p for p in sorted(Path(suite).glob("*/best.pt"))}
    policies = ["random", "greedy", "economic", "competitive", *models]
    opponents = ["random", "greedy", "economic", "competitive", "mixed"]
    if heldout_pool:
        opponents.append("population")
    jobs = []
    for name in policies:
        for opponent in opponents:
            path = output / f"{name}__{opponent}.json"
            checkpoint = models.get(name)
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None
            identity = {"policy": name, "checkpoint_sha256": digest, "seed": seed, "games": games,
                        "opponent": opponent, "heldout_pool_sha256": hashlib.sha256(Path(heldout_pool).read_bytes()).hexdigest() if opponent == "population" else None}
            jobs.append((name, opponent, checkpoint, path, identity, heldout_pool))
    rows = []
    def collect(result_iterator):
        for row in result_iterator:
            rows.append(row)
            rows.sort(key=lambda r: (policies.index(r["policy"]), opponents.index(r["opponents"])))
            print(f"{row['policy']} vs {row['opponents']}: {row['fractional_win_rate']:.3f}", flush=True)
            path = output / "tournament.csv"
            temp = path.with_suffix(".csv.tmp")
            with temp.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temp.replace(path)
    with (output / ".tournament.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if workers == 1:
            collect(map(evaluate_job, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = [pool.submit(evaluate_job, job) for job in jobs]
                collect(f.result() for f in as_completed(futures))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, default=Path("checkpoints/all_models_5k"))
    p.add_argument("--output", type=Path, default=Path("results/tournament"))
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--seed", type=int, default=3_000_000)
    p.add_argument("--heldout-pool", type=Path)
    p.add_argument("--workers", type=int, choices=[1,2,3,4], default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    tournament(args.suite, args.output, args.games, args.seed, args.heldout_pool, args.workers)


if __name__ == "__main__":
    main()
