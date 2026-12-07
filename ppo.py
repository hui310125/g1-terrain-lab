"""On-policy residual PPO for G1 navigation. Uses the same Passage.run as BC."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from walk import Course, Passage, ROOT, load_gait


PERIOD = 10  # Hold the residual for ten 50 Hz navigation decisions.
SCALE = np.array([.24, .16, .22], dtype=np.float32)
LOW = np.array([0., -.35, -.4], dtype=np.float32)
HIGH = np.array([.58, .35, .4], dtype=np.float32)
TRAIN_START, TEST_START = 10000, 90000


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(5, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh())
        self.actor = nn.Linear(32, 3)
        self.critic = nn.Linear(32, 1)
        self.log_std = nn.Parameter(torch.full((3,), -.65))
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, obs):
        h = self.encoder(obs)
        return Normal(self.actor(h), self.log_std.clamp(-2, .5).exp()), self.critic(h).squeeze(-1)


class Navigator:
    """Create one per episode. The BC command keeps updating at 50 Hz."""
    def __init__(self, base, network, explore=False):
        self.base = base
        self.network = network
        self.explore = explore
        self.tick = 0
        self.samples = []

    @torch.inference_mode()
    def __call__(self, obs):
        if self.tick % PERIOD == 0:
            dist, value = self.network(torch.from_numpy(obs))
            latent = dist.sample() if self.explore else dist.mean
            self.delta = SCALE * torch.tanh(latent).numpy()
            if self.explore:
                self.samples.append((obs.copy(), latent.numpy(), dist.log_prob(latent).sum().item(), value.item()))
        self.tick += 1
        return np.clip(self.base(obs) + self.delta, LOW, HIGH)


def episode_batch(nav, result, gate_x):
    observations, actions, log_probs, values = map(np.asarray, zip(*nav.samples))
    # gate_dx = gate_x - base_x. Adjacent decisions give the actual displacement.
    x = gate_x - observations[:, 0]
    rewards = 2 * np.diff(np.r_[x, result["final_x_m"]])
    duration = np.minimum(PERIOD, nav.tick - np.arange(len(x)) * PERIOD)
    rewards -= .001 * duration
    rewards[-1] += 5. if result["success"] else -5.
    # The deadline is part of the task. All endings, including timeout, are terminal.
    advantages = np.empty_like(rewards)
    gae, next_value = 0., 0.
    for i in reversed(range(len(rewards))):
        td_error = rewards[i] + .99 * next_value - values[i]
        gae = td_error + .99 * .95 * gae
        advantages[i], next_value = gae, values[i]
    return (observations, actions, log_probs, advantages, advantages + values), rewards.sum()


def update(network, optimizer, episodes):
    obs, actions, old_logp, advantages, targets = [
        torch.from_numpy(np.concatenate(field)).float() for field in zip(*episodes)
    ]
    advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    losses = []
    for _ in range(5):
        for idx in torch.randperm(len(obs)).split(64):
            dist, value = network(obs[idx])
            ratio = (dist.log_prob(actions[idx]).sum(-1) - old_logp[idx]).exp()
            clipped = ratio.clamp(.8, 1.2) * advantages[idx]
            actor_loss = -torch.minimum(ratio * advantages[idx], clipped).mean()
            value_loss = (value - targets[idx]).square().mean()
            loss = actor_loss + .5 * value_loss - .002 * dist.entropy().sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), .5)
            optimizer.step()
            losses.append((actor_loss.item(), value_loss.item()))
    return np.mean(losses, axis=0)


def train(output):
    from lab import load_nav
    output.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects results if the command is accidentally launched twice.
    with (output / "training.csv").open("x", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(["update", "seed_first", "seed_last", "decisions", "successes", "mean_return", "policy_loss", "value_loss"])
        torch.manual_seed(17)
        task, gait, base = Passage(), load_gait(), load_nav(ROOT / "evidence")
        network = ActorCritic()
        optimizer = torch.optim.Adam(network.parameters(), lr=.0008)
        for iteration in range(20):
            episodes, returns = [], []
            successes = 0
            first = TRAIN_START + 8 * iteration
            for seed in range(first, first + 8):
                course = Course.sample(seed)
                if seed % 4:
                    mu = np.random.default_rng(seed + 50000).uniform(.035, .065)
                    course = replace(course, friction=mu)
                nav = Navigator(base, network, explore=True)
                result, _ = task.run(gait, nav, seed, course=course)
                batch, score = episode_batch(nav, result, task.gate_x)
                episodes.append(batch)
                returns.append(score)
                successes += int(result["success"])
            losses = update(network, optimizer, episodes)
            writer.writerow([iteration + 1, first, first + 7, sum(len(b[0]) for b in episodes),
                             successes, np.mean(returns), *losses])
            log.flush()
            print(f"update {iteration+1:02d}/20: {successes}/8, return {np.mean(returns):.2f}", flush=True)
        torch.save(network.state_dict(), output / "residual.pt")


def load_network(path):
    network = ActorCritic().eval()
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return network


def evaluate(output):
    from lab import load_nav, write_rows
    task, gait, base = Passage(), load_gait(), load_nav(ROOT / "evidence")
    network = load_network(output / "residual.pt")
    rows = []
    for surface in ("slick", "nominal"):
        for seed in range(TEST_START, TEST_START + 24):
            course = Course.sample(seed)
            if surface == "slick":
                course = replace(course, friction=.045)
            for name in ("bc", "bc_ppo"):
                nav = base if name == "bc" else Navigator(base, network)
                result, _ = task.run(gait, nav, seed, course=course)
                rows.append(dict(surface=surface, policy=name, **result))
        print(f"Completed paired {surface} trials.", flush=True)
    write_rows(output / "paired.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "eval"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "ppo")
    args = parser.parse_args()
    {"train": train, "eval": evaluate}[args.mode](args.output)
