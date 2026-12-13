"""Sequential M1–M4 runner. Repeat the same command to resume the queue."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("ddqn", "ddqn-per", "ddqn-nstep", "ddqn-per-nstep")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--episodes", type=int, default=5000, help="Total episodes per model and seed")
    p.add_argument("--output", type=Path, default=Path("checkpoints/all_models_5k"))
    p.add_argument("--opponent", choices=["random", "greedy", "economic", "competitive", "mixed", "population"], default="mixed")
    p.add_argument("--opponent-pool")
    p.add_argument("--observation-mode", choices=["full", "no-opponents"], default="full")
    p.add_argument("--reward", choices=["sparse", "dense", "potential"], default="dense")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    for name, default in [("batch-size", 128), ("replay-capacity", 100000), ("warmup", 2000),
                          ("epsilon-steps", 100000), ("train-frequency", 4), ("target-sync", 1000),
                          ("checkpoint-every", 100), ("eval-every", 500), ("eval-games", 100),
                          ("test-games", 1000), ("max-rounds", 100), ("threads", 1)]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--max-decisions", type=int, help="Optional per-run limit, checked at episode boundaries")
    p.add_argument("--jobs", type=int, choices=[1, 2, 3, 4], default=1, help="Independent per-run processes; default sequential")
    p.add_argument("--background", action="store_true", help="Detach the queue and write suite.log")
    p.add_argument("--status", action="store_true", help="Print queue state without starting training")
    p.add_argument("--stop", action="store_true", help="Ask a running queue to save and stop after its current episode")
    return p


def training_command(args, model, seed, folder, resume=False):
    command = [sys.executable, "-u", "-m", "experiments.train", "--model", model,
               "--seed", str(seed), "--episodes", str(args.episodes), "--output", str(folder),
               "--opponent", args.opponent, "--reward", args.reward, "--device", args.device, "--save-replay"]
    for name in ("batch_size", "replay_capacity", "warmup", "epsilon_steps", "train_frequency", "target_sync",
                 "checkpoint_every", "eval_every", "eval_games", "max_rounds", "threads", "max_decisions"):
        value = getattr(args, name)
        if value is not None:
            command.extend(["--" + name.replace("_", "-"), str(value)])
    if resume:
        command.extend(["--resume", str(folder / "last.pt")])
    if args.opponent_pool:
        command.extend(["--opponent-pool", args.opponent_pool])
    if args.observation_mode != "full":
        command.extend(["--observation-mode", args.observation_mode])
    return command


def print_status(output):
    path = output / "suite.json"
    if not path.exists():
        print(f"No suite state at {path}")
        return
    state = json.loads(path.read_text())
    print(f"Queue: {state['status']} | PID {state.get('pid')} | updated {state['updated_at']}")
    for run in state["runs"]:
        print(f"  {run['name']}: {run['status']}")
        log = output / run["name"] / "training.csv"
        if log.exists():
            with log.open(newline="") as handle:
                latest = None
                for latest in csv.DictReader(handle):
                    pass
            if latest:
                print(f"    episode={latest['episode']} decisions={latest['decisions']} "
                      f"updates={latest['optimizer_steps']} epsilon={float(latest['epsilon']):.3f}")
    print(f"Log: {output / 'suite.log'}")
    if (output / "comparison.csv").exists():
        print(f"Results: {output / 'comparison.csv'}")


def comparison(output, runs):
    rows, candidates = [], []
    for run in runs:
        folder = output / run["name"]
        summary_path, test_path = folder / "summary.json", folder / "test.json"
        if not summary_path.exists() or not test_path.exists():
            continue
        training, test = json.loads(summary_path.read_text()), json.loads(test_path.read_text())["summary"]
        rows.append({"model": run["model"], "seed": run["seed"],
                     "episodes": training["completed_episodes_total"], "decisions": training["decisions"],
                     "optimizer_steps": training["optimizer_steps"],
                     "best_validation_fractional_win_rate": training["best_validation_fractional_win_rate"],
                     **{k: test[k] for k in ("games", "fractional_win_rate", "unique_win_rate", "mean_rank",
                                             "mean_score", "mean_score_gap", "truncation_rate", "inference_ms_p95")}})
        records = [json.loads(line) for line in (folder / "validation.jsonl").read_text().splitlines() if line]
        # Trainer selects the earliest highest validation win rate. Never select on final test.
        validation = max(records, key=lambda r: r["fractional_win_rate"])
        candidates.append((validation["fractional_win_rate"], -validation["mean_rank"],
                           validation["mean_score_gap"], -validation["inference_ms_p95"], run, validation))
    if rows:
        path = output / "comparison.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
        # Stable ordering avoids comparing dicts if all numerical selection fields tie.
        winner = max(candidates, key=lambda c: c[:4])
        write_json(output / "selected_model.json", {
            "selected_using": "validation only; final test excluded",
            "model": winner[4]["model"], "seed": winner[4]["seed"],
            "checkpoint": str(output / winner[4]["name"] / "best.pt"), "validation": winner[5],
            "completed_runs": len(rows), "planned_runs": len(runs), "provisional": len(rows) != len(runs)})


def run_suite(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # File lock is released by the OS on crash; a stale lock file is harmless.
    with (output / ".suite.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This queue is already running. Use --status to inspect it.")
        settings = {k: v for k, v in vars(args).items() if k not in ("output", "background", "status", "stop", "jobs")}
        plan_path = output / "plan.json"
        if plan_path.exists():
            old_settings = {"opponent_pool": None, "observation_mode": "full", **json.loads(plan_path.read_text())}
            if old_settings != settings:
                raise SystemExit("Queue settings differ from plan.json. Repeat its settings or use another output directory.")
        write_json(plan_path, settings)
        runs = [{"name": f"{model}_seed{seed}", "model": model, "seed": seed, "status": "pending"}
                for seed in args.seeds for model in args.models]
        state = {"status": "running", "pid": os.getpid(), "python": sys.executable,
                 "runs": runs, "updated_at": timestamp()}
        active = None
        interrupted = False
        started_at = time.time()

        def stop(*_):
            nonlocal interrupted
            interrupted = True
            if active is not None and active.poll() is None:
                active.send_signal(signal.SIGINT)

        previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}

        def persist():
            state["updated_at"] = timestamp()
            write_json(output / "suite.json", state)

        def check_stop_file():
            path = output / "stop_request.json"
            if path.exists() and not interrupted and json.loads(path.read_text())["time"] >= started_at:
                stop()

        def execute(command, log_path):
            nonlocal active
            with log_path.open("a") as log:
                log.write(f"\n[{timestamp()}] {command!r}\n")
                log.flush()
                active = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                persist()
                while True:
                    check_stop_file()
                    try:
                        returncode = active.wait(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                active = None
            if returncode != 0 and not interrupted:
                raise RuntimeError(f"Child process exited {returncode}; see {log_path}")

        try:
            persist()
            for run in runs:
                check_stop_file()
                if interrupted:
                    break
                folder = output / run["name"]
                folder.mkdir(exist_ok=True)
                summary_path = folder / "summary.json"
                summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
                complete = summary.get("completed_episodes_total", 0) >= args.episodes or (
                    args.max_decisions is not None and summary.get("decisions", 0) >= args.max_decisions)
                if not complete:
                    run["status"] = "training"
                    persist()
                    print(f"[{timestamp()}] Training {run['name']} -> {args.episodes} episodes", flush=True)
                    execute(training_command(args, run["model"], run["seed"], folder,
                                             resume=(folder / "last.pt").exists()), folder / "terminal.log")
                    if interrupted:
                        run["status"] = "paused"
                        break
                    summary = json.loads(summary_path.read_text())
                    if summary.get("stop_reason") == "interrupted":
                        run["status"] = "paused"
                        interrupted = True
                        break
                run["status"] = "evaluating"
                persist()
                checkpoint = folder / "best.pt"
                if not checkpoint.exists():
                    raise RuntimeError(f"Missing validation-selected checkpoint: {checkpoint}")
                checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                test_path = folder / "test.json"
                test = json.loads(test_path.read_text()) if test_path.exists() else {}
                if test.get("checkpoint_sha256") != checksum:
                    print(f"[{timestamp()}] Final test {run['name']} ({args.test_games} games)", flush=True)
                    execute([sys.executable, "-u", "-m", "experiments.evaluate", "--checkpoint", str(checkpoint),
                             "--games", str(args.test_games), "--seed", "2000000", "--opponent", "mixed",
                             "--max-rounds", str(args.max_rounds), "--output", str(test_path)], folder / "evaluation.log")
                    if interrupted:
                        run["status"] = "paused"
                        break
                    test = json.loads(test_path.read_text())
                    test["checkpoint_sha256"] = checksum
                    write_json(test_path, test)
                run["status"] = "complete"
                comparison(output, runs)
                persist()
                print(f"[{timestamp()}] Completed {run['name']}: "
                      f"test fractional win={test['summary']['fractional_win_rate']:.3f}", flush=True)
            state["status"] = "paused" if interrupted else "complete"
            persist()
        except Exception as error:
            state["status"] = "failed"
            state["error"] = str(error)
            for run in runs:
                if run["status"] in ("training", "evaluating"):
                    run["status"] = "failed"
            persist()
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        print_status(output)


def main():
    args = parser().parse_args()
    if args.stop:
        if not (args.output / "suite.json").exists():
            raise SystemExit("No queue found at this output directory")
        write_json(args.output / "stop_request.json", {"time": time.time(), "requested_at": timestamp()})
        print("Stop requested. The active training episode will finish and last.pt will be saved.")
        return
    if args.status:
        print_status(args.output.resolve())
        return
    if len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("Models and seeds must not contain duplicates")
    counts = (args.episodes, args.batch_size, args.replay_capacity, args.epsilon_steps,
              args.train_frequency, args.target_sync, args.checkpoint_every, args.eval_every,
              args.eval_games, args.test_games, args.max_rounds, args.threads)
    if min(counts) < 1 or args.warmup < 0 or max(args.batch_size, args.warmup) > args.replay_capacity:
        raise SystemExit("Invalid training counts or replay size")
    if args.max_decisions is not None and args.max_decisions < 1:
        raise SystemExit("max-decisions must be positive")
    args.output = args.output.resolve()
    if args.background:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "suite.log").open("a") as log:
            command = [sys.executable, "-u", "-m", "experiments.train_all"] + [a for a in sys.argv[1:] if a != "--background"]
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        time.sleep(.2)
        if child.poll() not in (None, 0):
            raise SystemExit(f"Queue failed to launch; see {args.output / 'suite.log'}")
        write_json(args.output / "launcher.json", {"pid": child.pid, "python": sys.executable, "started_at": timestamp()})
        print(f"Started queue PID {child.pid}; log: {args.output / 'suite.log'}")
        return
    if args.jobs == 1:
        run_suite(args)
    else:
        from experiments.parallel_suite import run_parallel
        run_parallel(args)


if __name__ == "__main__":
    main()
