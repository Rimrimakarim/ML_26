from pathlib import Path
import json
import torch
from experiments.train_all import parser, run_suite
from experiments.parallel_suite import run_parallel


def test_parallel_queue_matches_serial_weights_and_skips_finished_runs(tmp_path):
    args = parser().parse_args(["--models", "ddqn", "ddqn-per-nstep", "--episodes", "2", "--seeds", "7",
                                "--batch-size", "4", "--replay-capacity", "64", "--warmup", "4",
                                "--max-rounds", "3", "--eval-every", "2", "--eval-games", "4", "--test-games", "4"])
    args.output = tmp_path / "serial"
    run_suite(args)
    args.output, args.jobs = tmp_path / "parallel", 2
    run_parallel(args)
    state = json.loads((args.output / "suite.json").read_text())
    assert state["status"] == "complete" and all(r["status"] == "complete" for r in state["runs"])
    for model in args.models:
        serial = torch.load(tmp_path / "serial" / f"{model}_seed7/last.pt", weights_only=False)
        parallel_path = args.output / f"{model}_seed7/last.pt"
        parallel = torch.load(parallel_path, weights_only=False)
        for key, weights in serial["agent"]["online"].items():
            torch.testing.assert_close(weights, parallel["agent"]["online"][key], rtol=0, atol=0)
    modified = parallel_path.stat().st_mtime_ns
    run_parallel(args)
    assert parallel_path.stat().st_mtime_ns == modified
