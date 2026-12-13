import hashlib
import json
from pathlib import Path
import torch
from agents.ddqn import DDQNAgent

ROOT = Path(__file__).resolve().parents[1]


def load_selected(path=None):
    selection = ROOT / "checkpoints/all_models_5k/selected_model.json"
    if path is None:
        chosen = json.loads(selection.read_text())
        if chosen.get("provisional", True):
            raise ValueError("Selected model is still provisional")
        # Resolve relative to the project so copied projects remain portable.
        path = ROOT / "checkpoints/all_models_5k" / Path(chosen["checkpoint"]).parent.name / "best.pt"
    path = Path(path)
    torch.set_num_threads(1)
    agent = DDQNAgent.from_checkpoint(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return agent, {"id": path.parent.name, "sha256": digest, "frozen": True, "epsilon": 0}
