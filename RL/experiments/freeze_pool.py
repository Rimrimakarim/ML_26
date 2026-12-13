"""Freeze non-validation-selected training endpoints into a reproducible pool."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def freeze(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    # Only last.pt endpoints enter the pool. Held-out M4 never enters training.
    for role, model in [("training", "ddqn"), ("heldout", "ddqn-per-nstep")]:
        origin = source / f"{model}_seed42" / "last.pt"
        target = output / f"{role}.pt"
        if not target.exists():
            state = torch.load(origin, weights_only=False, map_location="cpu")
            state.pop("replay", None)
            state["exact_resume"] = False
            torch.save(state, target)
        entries.append({"role": role, "kind": "checkpoint", "path": target.name,
                        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "weight": 1,
                        "source": str(origin), "source_selection": "last training endpoint; never validation best"})
    heuristics = [{"kind": k, "weight": w} for k, w in zip(("random", "greedy", "economic", "competitive"), (.1, .15, .15, .2))]
    for role in ("training", "heldout"):
        checkpoint = next(e for e in entries if e["role"] == role)
        spec = {"version": 1, "role": role, "frozen": True,
                "opponents": [*heuristics, {**checkpoint, "weight": .4}] if role == "training" else [checkpoint]}
        path = output / f"{role}.json"
        if path.exists() and json.loads(path.read_text()) != spec:
            raise ValueError("Pool manifest already exists with different contents")
        path.write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(entries, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("checkpoints/all_models_5k"))
    p.add_argument("--output", type=Path, default=Path("checkpoints/frozen_pool"))
    args = p.parse_args()
    freeze(args.source, args.output)


if __name__ == "__main__":
    main()
