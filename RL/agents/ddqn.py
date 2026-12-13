from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from game_engine.observation import SCHEMA_VERSION
from rl.network import QNetwork, double_dqn_targets


class DDQNAgent:
    def __init__(self, seed=0, device="cpu", learning_rate=.00025, target_sync=1000):
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.online = QNetwork().to(self.device)
        self.target = deepcopy(self.online).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.target_sync = target_sync
        self.updates = 0

    def select_action(self, observation, mask, epsilon=0.):
        if getattr(self, "observation_mode", "full") != "full":
            from rl.self_play import mask_opponents
            observation = mask_opponents(observation, self.observation_mode)
        legal = np.flatnonzero(mask)
        if not len(legal):
            raise ValueError("Cannot select an action without a legal move")
        if epsilon and self.rng.random() < epsilon:
            return int(self.rng.choice(legal))
        self.online.eval()
        with torch.no_grad():
            obs = torch.as_tensor(observation, device=self.device).unsqueeze(0)
            q = self.online(obs)[0]
            q = q.masked_fill(~torch.as_tensor(mask, device=self.device), -torch.inf)
            return int(q.argmax().item())

    def learn(self, batch):
        self.online.train()
        tensors = {k: torch.as_tensor(v, device=self.device) for k, v in batch.items() if k != "indices"}
        target = double_dqn_targets(self.online, self.target, tensors["next_observations"],
                                     tensors["next_masks"], tensors["rewards"], tensors["discounts"], tensors["done"])
        predicted = self.online(tensors["observations"]).gather(1, tensors["actions"][:, None]).squeeze(1)
        errors = target - predicted
        loss = (F.smooth_l1_loss(predicted, target, reduction="none") * tensors["weights"]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite DDQN loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10., error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item()), errors.detach().cpu().numpy()

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        state = torch.load(path, map_location=device, weights_only=False)
        if state.get("schema") != SCHEMA_VERSION:
            raise ValueError("Checkpoint observation/action schema mismatch")
        config = state["config"]
        agent = cls(config["seed"], device, config["learning_rate"], config["target_sync"])
        agent.load_state_dict(state["agent"])
        agent.observation_mode = config.get("observation_mode", "full")
        agent.online.eval()
        return agent

    def state_dict(self):
        return {"online": self.online.state_dict(), "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(), "updates": self.updates,
                "rng": self.rng.bit_generator.state}

    def load_state_dict(self, state):
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
        self.rng.bit_generator.state = state["rng"]
