from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
from contextlib import contextmanager
import signal
import threading
import time
import numpy as np
import torch
from agents.ddqn import DDQNAgent
from environment import SplendorEnv
from game_engine.observation import SCHEMA_VERSION
from .replay import ReplayBuffer
from .nstep import NStepAccumulator, Transition


@dataclass
class TrainConfig:
    model: str = "ddqn"
    episodes: int = 1000
    seed: int = 42
    n_step: int = 1
    prioritized: bool = False
    gamma: float = .99
    learning_rate: float = .00025
    batch_size: int = 128
    replay_capacity: int = 100_000
    warmup: int = 2000
    train_frequency: int = 4
    target_sync: int = 1000
    epsilon_steps: int = 100_000
    alpha: float = .6
    beta: float = .4
    opponent: str = "random"
    reward: str = "dense"
    max_rounds: int = 100
    eval_every: int = 500
    eval_games: int = 100
    max_decisions: int | None = None
    device: str = "cpu"
    threads: int = 1
    save_replay: bool = False
    check_invariants: bool = False
    checkpoint_every: int = 100
    opponent_pool: str | None = None
    observation_mode: str = "full"


@contextmanager
def graceful_stop():
    """Finish the current episode on SIGINT/SIGTERM, then save a resumable state."""
    requested = threading.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: requested.set())
    try:
        yield requested
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def reconcile_logs(output, next_episode):
    """Discard rows newer than the checkpoint when recovering after a crash."""
    csv_path = output / "training.csv"
    if csv_path.exists():
        with csv_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = [r for r in reader if int(r["episode"]) <= next_episode]
        if fields:
            temporary = csv_path.with_suffix(".csv.tmp")
            with temporary.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(csv_path)
    path = output / "validation.jsonl"
    if path.exists():
        rows = [r for line in path.read_text().splitlines() if line
                for r in [json.loads(line)] if r["episode"] <= next_episode]
        temporary = path.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(json.dumps(r) + "\n" for r in rows))
        temporary.replace(path)


def train(config, output, resume=None):
    from experiments.evaluate import evaluate
    if min(config.episodes, config.n_step, config.batch_size, config.replay_capacity, config.train_frequency,
           config.target_sync, config.epsilon_steps, config.eval_every, config.eval_games,
           config.threads, config.checkpoint_every) < 1:
        raise ValueError("Training counts must be positive")
    if config.warmup < 0 or max(config.batch_size, config.warmup) > config.replay_capacity:
        raise ValueError("Invalid replay warmup or batch size")
    if config.max_decisions is not None and config.max_decisions < 1:
        raise ValueError("max_decisions must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists() and resume is None:
        raise ValueError("Run already exists; use --resume or choose a new output directory")
    torch.set_num_threads(config.threads)
    agent = DDQNAgent(config.seed, config.device, config.learning_rate, config.target_sync)
    agent.observation_mode = config.observation_mode
    replay = ReplayBuffer(config.replay_capacity, config.seed, config.prioritized, config.alpha)
    env = SplendorEnv(config.opponent, config.reward, config.max_rounds, config.check_invariants,
                      config.opponent_pool, config.observation_mode, config.gamma)
    start_episode, decisions, best_score = 0, 0, -np.inf
    resumed_exactly = True
    if resume:
        state = torch.load(resume, map_location=config.device, weights_only=False)
        if state["schema"] != SCHEMA_VERSION:
            raise ValueError("Resume schema mismatch")
        allowed_changes = {"episodes", "max_decisions", "device", "threads", "save_replay", "checkpoint_every"}
        for key, value in state["config"].items():
            if key not in allowed_changes and asdict(config)[key] != value:
                raise ValueError(f"Resume changes experiment setting: {key}")
        agent.load_state_dict(state["agent"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start_episode, decisions, best_score = state["next_episode"], state["decisions"], state["best_score"]
        resumed_exactly = "replay" in state
        if resumed_exactly:
            replay.load_state_dict(state["replay"])
    if config.max_decisions is not None and decisions >= config.max_decisions:
        raise ValueError("Checkpoint already reached the requested decision budget")
    if start_episode >= config.episodes:
        raise ValueError("Checkpoint already reached the requested episode budget")
    if resume:
        reconcile_logs(output, start_episode)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    started = time.perf_counter()
    initial_decisions, initial_updates = decisions, agent.updates
    completed, capped, losses, validation_seconds = 0, 0, [], 0.
    stop_reason = "episodes"
    fields = ["episode", "decisions", "optimizer_steps", "seat", "reward", "terminal_reward", "shaping_reward",
              "score", "fractional_win", "rank", "turns", "truncated", "epsilon", "loss", "seconds"]

    def save(name, next_episode):
        include_replay = config.save_replay and name == "last.pt"
        state = {"schema": SCHEMA_VERSION, "config": asdict(config), "agent": agent.state_dict(),
                 "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 "next_episode": next_episode, "decisions": decisions, "best_score": best_score,
                 "exact_resume": include_replay, "model_id": output.name}
        if include_replay:
            state["replay"] = replay.state_dict()
        temporary = output / (name + ".tmp")
        torch.save(state, temporary)
        temporary.replace(output / name)

    log_path = output / "training.csv"
    with graceful_stop() as stop, log_path.open("a" if resume else "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if handle.tell() == 0:
            writer.writeheader()
        for episode in range(start_episode, config.episodes):
            accumulator = NStepAccumulator(config.n_step, config.gamma)
            obs, info = env.reset(config.seed + episode)
            total_reward, terminal_total, shaping_total = 0., 0., 0.
            episode_start = time.perf_counter()
            episode_losses = []
            done = False
            while not done:
                epsilon = 1 - .95 * min(1., decisions / config.epsilon_steps)
                action = agent.select_action(obs, info["mask"], epsilon)
                nxt, reward, terminated, truncated, next_info = env.step(action)
                transition = Transition(obs, action, reward, nxt, next_info["mask"], terminated, truncated,
                                        config.gamma, episode, env.seat)
                for item in accumulator.append(transition):
                    replay.add(item)
                decisions += 1
                if len(replay) >= max(config.batch_size, config.warmup) and decisions % config.train_frequency == 0:
                    beta = config.beta + (1 - config.beta) * min(1., decisions / config.epsilon_steps)
                    batch = replay.sample(config.batch_size, beta)
                    loss, errors = agent.learn(batch)
                    replay.update_priorities(batch["indices"], errors)
                    episode_losses.append(loss)
                total_reward += reward
                terminal_total += next_info["terminal_reward"]
                shaping_total += next_info["shaping_reward"]
                obs, info = nxt, next_info
                done = terminated or truncated
            result = info["result"]
            winners = result["winners"]
            completed += 1
            capped += int(result["truncated"])
            losses += episode_losses
            writer.writerow(dict(episode=episode + 1, decisions=decisions, optimizer_steps=agent.updates,
                                 seat=env.seat, reward=total_reward, terminal_reward=terminal_total,
                                 shaping_reward=shaping_total, score=result["scores"][env.seat],
                                 fractional_win=1 / len(winners) if env.seat in winners else 0.,
                                 rank=result["ranks"][env.seat], turns=result["turns"], truncated=result["truncated"],
                                 epsilon=epsilon, loss=np.mean(episode_losses) if episode_losses else "",
                                 seconds=time.perf_counter() - episode_start))
            handle.flush()
            budget_reached = config.max_decisions is not None and decisions >= config.max_decisions
            should_validate = (episode + 1) % config.eval_every == 0 or episode + 1 == config.episodes or budget_reached
            if should_validate and not stop.is_set():
                val_start = time.perf_counter()
                summary, _ = evaluate(agent, config.eval_games, 1_000_000, "mixed", config.max_rounds)
                validation_seconds += time.perf_counter() - val_start
                summary.update(episode=episode + 1, decisions=decisions, optimizer_steps=agent.updates)
                with (output / "validation.jsonl").open("a") as f:
                    f.write(json.dumps(summary) + "\n")
                if summary["fractional_win_rate"] > best_score:
                    best_score = summary["fractional_win_rate"]
                    save("best.pt", episode + 1)
                save("last.pt", episode + 1)
                print(f"episode={episode + 1} decisions={decisions} updates={agent.updates} "
                      f"validation_fractional_win={summary['fractional_win_rate']:.3f}", flush=True)
            elif (episode + 1) % config.checkpoint_every == 0 or stop.is_set():
                save("last.pt", episode + 1)
            if (episode + 1) % 10 == 0 or stop.is_set():
                print(f"episode={episode + 1} decisions={decisions} updates={agent.updates}", flush=True)
            if stop.is_set():
                stop_reason = "interrupted"
                print("Stop requested; current episode completed and last.pt saved.", flush=True)
                break
            if budget_reached:
                stop_reason = "decision_budget"
                break
    elapsed = time.perf_counter() - started
    summary = {"completed_episodes_this_invocation": completed, "decisions": decisions,
               "completed_episodes_total": start_episode + completed, "stop_reason": stop_reason,
               "optimizer_steps": agent.updates, "replay_size": len(replay), "elapsed_seconds": elapsed,
               "training_seconds": elapsed - validation_seconds,
               "training_episodes_per_second": completed / max(elapsed - validation_seconds, 1e-9),
               "training_decisions_per_second": (decisions - initial_decisions) / max(elapsed - validation_seconds, 1e-9),
               "training_updates_per_second": (agent.updates - initial_updates) / max(elapsed - validation_seconds, 1e-9),
               "mean_loss": float(np.mean(losses)) if losses else None,
               "truncation_rate": capped / completed if completed else None,
               "best_validation_fractional_win_rate": best_score if np.isfinite(best_score) else None,
               "resumed_with_replay": resumed_exactly if resume else None,
               "device": str(agent.device), "torch_version": torch.__version__, "numpy_version": np.__version__}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary
