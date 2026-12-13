from dataclasses import replace
import csv
import json
import signal
import torch
from rl.trainer import TrainConfig, train, graceful_stop


def test_exact_episode_boundary_resume_with_per_and_nstep(tmp_path):
    config = TrainConfig(model="ddqn-per-nstep", episodes=4, n_step=3, prioritized=True,
                         batch_size=4, replay_capacity=64, warmup=4, max_rounds=4,
                         eval_every=2, eval_games=4, save_replay=True)
    full_path, resumed_path = tmp_path / "full", tmp_path / "resumed"
    train(config, full_path)
    train(replace(config, episodes=2), resumed_path)
    # Simulate a crash after logging a newer episode, before its checkpoint.
    log = resumed_path / "training.csv"
    with log.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    with log.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writerow({**rows[-1], "episode": 999})
    with (resumed_path / "validation.jsonl").open("a") as handle:
        handle.write(json.dumps({"episode": 999, "fractional_win_rate": 1.}) + "\n")
    summary = train(config, resumed_path, resume=resumed_path / "last.pt")
    assert summary["resumed_with_replay"]
    with log.open(newline="") as handle:
        assert [int(r["episode"]) for r in csv.DictReader(handle)] == [1, 2, 3, 4]
    assert all(json.loads(line)["episode"] <= 4 for line in (resumed_path / "validation.jsonl").read_text().splitlines())
    full = torch.load(full_path / "last.pt", weights_only=False)
    resumed = torch.load(resumed_path / "last.pt", weights_only=False)
    assert full["decisions"] == resumed["decisions"]
    assert full["agent"]["updates"] == resumed["agent"]["updates"]
    assert full["replay"]["position"] == resumed["replay"]["position"]
    for name, weights in full["agent"]["online"].items():
        torch.testing.assert_close(weights, resumed["agent"]["online"][name], rtol=0, atol=0)


def test_graceful_stop_restores_signal_handlers():
    previous = signal.getsignal(signal.SIGINT)
    with graceful_stop() as stop:
        signal.raise_signal(signal.SIGINT)
        assert stop.is_set()
    assert signal.getsignal(signal.SIGINT) == previous


def test_all_model_commands_share_experiment_settings(tmp_path):
    from experiments.train_all import parser, MODELS, training_command
    args = parser().parse_args([])
    for model in MODELS:
        command = training_command(args, model, 42, tmp_path / model)
        assert command[command.index("--episodes") + 1] == "5000"
        assert command[command.index("--opponent") + 1] == "mixed"
        assert command[command.index("--warmup") + 1] == "2000"
        assert command[command.index("--seed") + 1] == "42"
        assert "--save-replay" in command
