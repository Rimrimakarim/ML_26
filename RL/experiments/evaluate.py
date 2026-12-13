import argparse
import json
from pathlib import Path
import time
import numpy as np
from agents import RandomAgent, HeuristicAgent
from agents.ddqn import DDQNAgent
from environment import SplendorEnv
from experiments.metrics import StrategyMetrics, aggregate_strategy


def evaluate(agent, games=100, seed=1_000_000, opponent="mixed", max_rounds=100, opponent_pool=None, diagnostics=False):
    if games < 1:
        raise ValueError("games must be positive")
    env = SplendorEnv(opponent=opponent, max_rounds=max_rounds, opponent_pool=opponent_pool)
    records, latencies = [], []
    start = time.perf_counter()
    for i in range(games):
        observation, info = env.reset(seed + i // 4, seat=i % 4)
        tracker = StrategyMetrics() if diagnostics else None
        done = False
        while not done:
            before = time.perf_counter()
            action = agent.select_action(observation, info["mask"])
            latencies.append((time.perf_counter() - before) * 1000)
            if tracker:
                tracker.before(env.game, env.seat, action)
            observation, _, terminated, truncated, info = env.step(action)
            if tracker:
                tracker.after(env.game, env.seat)
            done = terminated or truncated
        result, seat = info["result"], info["seat"]
        winners = result["winners"]
        records.append({"seed": seed + i // 4, "seat": seat, **result,
                        "unique_win": len(winners) == 1 and seat in winners,
                        "fractional_win": 1 / len(winners) if seat in winners else 0.,
                        "rank": result["ranks"][seat], "score": result["scores"][seat],
                        "score_gap": result["scores"][seat] - max(v for j, v in enumerate(result["scores"]) if j != seat)})
        if tracker:
            records[-1]["strategy"] = tracker.result(env.game, env.seat)
    rate = float(np.mean([r["fractional_win"] for r in records]))
    # Cluster bootstrap by deal seed (each cluster contains up to four seat rotations).
    grouped = {}
    for r in records:
        grouped.setdefault(r["seed"], []).append(r["fractional_win"])
    clusters = list(grouped.values())
    rng = np.random.default_rng(seed + 9_999_999)
    boot = [np.mean([x for j in rng.integers(len(clusters), size=len(clusters)) for x in clusters[j]]) for _ in range(1000)]
    wins = [r["turns"] / 4 for r in records if r["unique_win"]]
    summary = {"games": games, "seed": seed, "opponents": opponent, "fractional_win_rate": rate,
               "fractional_win_ci95_cluster_bootstrap": np.quantile(boot, [.025, .975]).tolist(),
               "unique_win_rate": float(np.mean([r["unique_win"] for r in records])),
               "mean_rank": float(np.mean([r["rank"] for r in records])),
               "mean_score": float(np.mean([r["score"] for r in records])),
               "mean_score_gap": float(np.mean([r["score_gap"] for r in records])),
               "truncation_rate": float(np.mean([r["truncated"] for r in records])),
               "mean_rounds": float(np.mean([r["turns"] / 4 for r in records])),
               "rounds_to_win": float(np.mean(wins)) if wins else None,
               "inference_ms_p50": float(np.percentile(latencies, 50)),
               "inference_ms_p95": float(np.percentile(latencies, 95)),
               "elapsed_seconds": time.perf_counter() - start,
               "seat_counts": {str(i): sum(r["seat"] == i for r in records) for i in range(4)}}
    if diagnostics:
        summary["strategy"] = aggregate_strategy(records)
    summary["illegal_actions"] = 0  # Invalid selection raises; incomplete evaluations never produce this summary.
    return summary, records


def main():
    parser = argparse.ArgumentParser(description="Frozen, seat-rotated evaluation; never trains.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--agent", choices=["random", "greedy", "economic", "competitive"])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2_000_000)
    parser.add_argument("--opponent", choices=["random", "greedy", "economic", "competitive", "mixed", "population"], default="mixed")
    parser.add_argument("--opponent-pool")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--max-rounds", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    agent = DDQNAgent.from_checkpoint(args.checkpoint) if args.checkpoint else RandomAgent(args.seed) if args.agent == "random" else HeuristicAgent(args.agent)
    summary, records = evaluate(agent, args.games, args.seed, args.opponent, args.max_rounds, args.opponent_pool, args.diagnostics)
    summary["checkpoint"] = str(args.checkpoint) if args.checkpoint else None
    summary["agent"] = args.agent or "ddqn"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps({"summary": summary, "matches": records}, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
