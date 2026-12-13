"""Bounded independent training processes; identical per-run commands and resume."""
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .train_all import ROOT, comparison, print_status, timestamp, training_command, write_json


def run_parallel(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".suite.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This queue is already running. Use --status to inspect it.")
        settings = {k: v for k, v in vars(args).items() if k not in ("output", "background", "status", "stop", "jobs")}
        plan_path = output / "plan.json"
        if plan_path.exists():
            old = {"opponent_pool": None, "observation_mode": "full", **json.loads(plan_path.read_text())}
            if old != settings:
                raise SystemExit("Queue settings differ from plan.json; use another output directory.")
        write_json(plan_path, settings)
        runs = [{"name": f"{model}_seed{seed}", "model": model, "seed": seed, "status": "pending"}
                for seed in args.seeds for model in args.models]
        state = {"status": "running", "pid": os.getpid(), "python": sys.executable,
                 "runs": runs, "jobs": args.jobs, "updated_at": timestamp()}
        active, pending = {}, list(runs)
        interrupted = False
        started = time.time()

        def persist():
            state["updated_at"] = timestamp()
            write_json(output / "suite.json", state)

        def stop(*_):
            nonlocal interrupted
            interrupted = True
            for task in list(active.values()):
                if task["process"].poll() is None:
                    task["process"].send_signal(signal.SIGINT)

        previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}

        def launch(run, command, phase, filename, checksum=None):
            folder = output / run["name"]
            handle = (folder / filename).open("a")
            handle.write(f"\n[{timestamp()}] {command!r}\n")
            handle.flush()
            try:
                process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
            except BaseException:
                handle.close()
                raise
            run["status"] = phase
            active[run["name"]] = {"run": run, "phase": phase, "process": process, "log": handle, "checksum": checksum}
            if interrupted and process.poll() is None:
                process.send_signal(signal.SIGINT)
            print(f"[{timestamp()}] {phase}: {run['name']}", flush=True)
            persist()

        def advance(run):
            folder = output / run["name"]
            folder.mkdir(exist_ok=True)
            path = folder / "summary.json"
            summary = json.loads(path.read_text()) if path.exists() else {}
            complete = summary.get("completed_episodes_total", 0) >= args.episodes or (
                args.max_decisions is not None and summary.get("decisions", 0) >= args.max_decisions)
            if not complete:
                launch(run, training_command(args, run["model"], run["seed"], folder, (folder / "last.pt").exists()), "training", "terminal.log")
                return
            checkpoint = folder / "best.pt"
            if not checkpoint.exists():
                raise RuntimeError(f"Missing validation-selected checkpoint: {checkpoint}")
            checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            test_path = folder / "test.json"
            test = json.loads(test_path.read_text()) if test_path.exists() else {}
            if test.get("checkpoint_sha256") != checksum:
                command = [sys.executable, "-u", "-m", "experiments.evaluate", "--checkpoint", str(checkpoint),
                           "--games", str(args.test_games), "--seed", "2000000", "--opponent", "mixed",
                           "--max-rounds", str(args.max_rounds), "--output", str(test_path)]
                launch(run, command, "evaluating", "evaluation.log", checksum)
                return
            run["status"] = "complete"
            comparison(output, runs)
            persist()
            print(f"[{timestamp()}] complete: {run['name']}", flush=True)

        try:
            persist()
            while pending or active:
                stop_file = output / "stop_request.json"
                if stop_file.exists() and not interrupted and json.loads(stop_file.read_text())["time"] >= started:
                    stop()
                while pending and len(active) < args.jobs and not interrupted:
                    advance(pending.pop(0))
                if interrupted and not active:
                    break
                for name, task in list(active.items()):
                    returncode = task["process"].poll()
                    if returncode is None:
                        continue
                    task["log"].close()
                    active.pop(name)
                    run = task["run"]
                    if interrupted:
                        run["status"] = "paused"
                        persist()
                        continue
                    if returncode:
                        run["status"] = "failed"
                        raise RuntimeError(f"{name} {task['phase']} exited {returncode}; inspect its log")
                    if task["phase"] == "evaluating":
                        path = output / name / "test.json"
                        test = json.loads(path.read_text())
                        test["checkpoint_sha256"] = task["checksum"]
                        write_json(path, test)
                    advance(run)
                if active:
                    time.sleep(.25)
            state["status"] = "paused" if interrupted else "complete"
            persist()
        except BaseException as error:
            stop()
            for task in active.values():
                task["process"].wait()
                task["log"].close()
                task["run"]["status"] = "paused"
            state["status"], state["error"] = "failed", str(error)
            persist()
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        print_status(output)
