import argparse
from pathlib import Path
from rl.trainer import TrainConfig, train


def main():
    p = argparse.ArgumentParser(description="M1–M4 masked DDQN. Decision caps stop at episode boundaries.")
    p.add_argument("--model", choices=["ddqn", "ddqn-per", "ddqn-nstep", "ddqn-per-nstep"], default="ddqn")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-step", type=int)
    p.add_argument("--opponent", choices=["random", "greedy", "economic", "competitive", "mixed", "population"], default="random")
    p.add_argument("--opponent-pool")
    p.add_argument("--observation-mode", choices=["full", "no-opponents"], default="full")
    p.add_argument("--reward", choices=["dense", "sparse", "potential"], default="dense")
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", default="cpu", help="cpu, cuda, or auto")
    p.add_argument("--save-replay", action="store_true")
    p.add_argument("--check-invariants", action="store_true")
    for name, default in [("batch-size", 128), ("replay-capacity", 100000), ("warmup", 2000),
                          ("epsilon-steps", 100000), ("train-frequency", 4), ("target-sync", 1000),
                          ("eval-every", 500), ("eval-games", 100), ("max-rounds", 100),
                          ("threads", 1), ("checkpoint-every", 100)]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--max-decisions", type=int)
    args = p.parse_args()
    values = vars(args).copy()
    if args.device == "auto":
        import torch
        values["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    output, resume = values.pop("output"), values.pop("resume")
    values["n_step"] = args.n_step if args.n_step is not None else 3 if "nstep" in args.model else 1
    values["prioritized"] = "per" in args.model
    config = TrainConfig(**values)
    train(config, output or Path("checkpoints") / f"{args.model}_seed{args.seed}", resume)


if __name__ == "__main__":
    main()
