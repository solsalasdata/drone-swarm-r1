"""MAPPO with Centralized Training and Decentralized Execution (CTDE).

- Shared actor (parameter sharing): each drone acts solely on its local observation.
- Centralized critic: estimates value from global state concatenated with the drone's
  local observation during training; discarded at execution time.
- Setting `critic="local"` yields IPPO (decentralized critic ablation).

Reference: Yu et al. (2022), "The Surprising Effectiveness of PPO in Cooperative
Multi-Agent Games".
"""

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .core import N_ACTIONS, GridSwarm, ScenarioConfig


def mlp(inp: int, out: int, hidden: int = 128) -> nn.Sequential:
    """Build a 3-layer Tanh MLP matching the browser simulator's neural policy format."""
    return nn.Sequential(
        nn.Linear(inp, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out),
    )


class Actor(nn.Module):
    """Categorical policy network over the 5 discrete grid actions."""

    def __init__(self, obs_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = mlp(obs_dim, N_ACTIONS, hidden)

    def forward(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=self.net(obs))


class Critic(nn.Module):
    """Value network consuming either `[obs, global_state]` (MAPPO) or `obs` (IPPO)."""

    def __init__(self, inp_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = mlp(inp_dim, 1, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeezed: torch.Tensor = self.net(x).squeeze(-1)
        return squeezed


@dataclass
class MAPPOConfig:
    """Hyperparameters for MAPPO / IPPO training."""

    critic: str = "central"  # "central" (MAPPO/CTDE) | "local" (IPPO)
    n_envs: int = 16
    rollout: int = 64
    total_steps: int = 800_000  # environment steps (not agent-steps)
    lr: float = 5e-4
    gamma: float = 0.98
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 6
    minibatches: int = 4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    seed: int = 0


OBS_FLAGS = ("global_hint", "comm", "memory")


class MAPPO:
    """Multi-Agent PPO trainer with parameter-shared actor and central or local critic.

    Optional `sampler(rng, progress) -> ScenarioConfig` selects a scenario per training
    episode (curriculum / mixed-scenario training). Every sampled scenario must share
    `obs_dim` and padded `state_dim` with `scenario` and have at most `n_max` drones.
    """

    def __init__(
        self,
        scenario: ScenarioConfig,
        cfg: MAPPOConfig,
        sampler: Callable[[Any, float], ScenarioConfig] | None = None,
    ) -> None:
        self.sc = scenario
        self.cfg = cfg
        self.sampler = sampler
        torch.manual_seed(cfg.seed)
        self.actor = Actor(scenario.obs_dim, cfg.hidden)
        crit_in = scenario.obs_dim + (scenario.state_dim if cfg.critic == "central" else 0)
        self.critic = Critic(crit_in, cfg.hidden)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=cfg.lr)

    # ------------------------------------------------------------- utilities
    def _critic_in(self, obs: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Assemble critic input from `obs: (..., n, obs_dim)` and `state: (..., state_dim)`."""
        if self.cfg.critic == "local":
            return obs
        st = np.broadcast_to(state[..., None, :], obs.shape[:-1] + state.shape[-1:])
        return np.concatenate([obs, st], axis=-1)

    def _observe(self, sim: GridSwarm) -> tuple[np.ndarray, np.ndarray]:
        n_max = self.n_max
        o = np.zeros((n_max, self.sc.obs_dim), np.float32)
        o[: sim.n] = np.stack([sim.observe(i) for i in range(sim.n)])
        return o, sim.global_state()

    @property
    def n_max(self) -> int:
        return max(self.sc.n_agents, self.sc.pad_agents)

    def _new_episode(self, sim: GridSwarm, rng: np.random.Generator, progress: float) -> None:
        if self.sampler is not None:
            cfg = self.sampler(rng, progress)
            assert cfg.obs_dim == self.sc.obs_dim and cfg.state_dim == self.sc.state_dim and cfg.n_agents <= self.n_max
            sim.cfg, sim.n = cfg, cfg.n_agents
        sim.reset()

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Sample or greedily select actions from a batch of local observations."""
        dist = self.actor(torch.as_tensor(obs, dtype=torch.float32))
        a = dist.probs.argmax(-1) if deterministic else dist.sample()
        return np.asarray(a.numpy())

    # -------------------------------------------------------------- training
    def train(
        self,
        log_path: str | Path | None = None,
        verbose: bool = True,
    ) -> list[tuple[int, float, float, float, float]]:
        """Run on-policy rollouts and PPO updates; optionally write a training-curve CSV."""
        c, sc = self.cfg, self.sc
        E, T, N = c.n_envs, c.rollout, self.n_max
        rng = np.random.default_rng(c.seed)
        sims = [GridSwarm(sc, seed=int(rng.integers(2**31))) for _ in range(E)]
        for s in sims:
            self._new_episode(s, rng, 0.0)
        obs = np.zeros((E, N, sc.obs_dim), np.float32)
        state = np.zeros((E, sc.state_dim), np.float32)
        for e, s in enumerate(sims):
            obs[e], state[e] = self._observe(s)

        log: list[tuple[int, float, float, float, float]] = []
        ep_stats = []
        steps, it, t0 = 0, 0, time.time()
        first_critic_layer = self.critic.net[0]
        assert isinstance(first_critic_layer, nn.Linear)
        critic_in_dim = first_critic_layer.in_features
        while steps < c.total_steps:
            B_obs = np.zeros((T, E, N, sc.obs_dim), np.float32)
            B_cin = np.zeros((T, E, N, critic_in_dim), np.float32)
            B_act = np.zeros((T, E, N), np.int64)
            B_logp = np.zeros((T, E, N), np.float32)
            B_val = np.zeros((T, E, N), np.float32)
            B_rew = np.zeros((T, E, N), np.float32)
            B_active = np.zeros((T, E, N), bool)
            B_cont = np.zeros((T, E, N), np.float32)  # 1 if agent trajectory continues at t+1

            for t in range(T):
                active = np.zeros((E, N), bool)
                for e, s in enumerate(sims):
                    active[e, : s.n] = ~s.reached
                cin = self._critic_in(obs, state)
                with torch.no_grad():
                    dist = self.actor(torch.as_tensor(obs))
                    a = dist.sample()
                    logp = dist.log_prob(a).numpy()
                    v = self.critic(torch.as_tensor(cin)).numpy()
                a = a.numpy()
                B_obs[t], B_cin[t], B_act[t], B_logp[t], B_val[t], B_active[t] = obs, cin, a, logp, v, active
                for e, s in enumerate(sims):
                    n_e = s.n
                    r, _ = s.step(a[e, :n_e])
                    done, trunc = s.all_reached, s.timeout and not s.all_reached
                    still = np.zeros(N, bool)
                    still[:n_e] = ~s.reached
                    B_rew[t, e, :n_e] = r
                    o2, st2 = self._observe(s)
                    if done or trunc:
                        if trunc:  # bootstrap value for unfinished agents on time-limit truncation
                            with torch.no_grad():
                                cin2 = self._critic_in(o2[None], st2[None])[0]
                                v2 = self.critic(torch.as_tensor(cin2)).numpy()
                            B_rew[t, e] += c.gamma * v2 * still
                        B_cont[t, e] = 0.0
                        ep_stats.append((s.all_reached, s.collisions.sum(), s.t, s.reached.mean()))
                        self._new_episode(s, rng, steps / c.total_steps)
                        o2, st2 = self._observe(s)
                    else:
                        B_cont[t, e] = still.astype(np.float32)
                    obs[e], state[e] = o2, st2
            steps += T * E

            # GAE (next value = same agent's value at t+1 while its trajectory continues)
            with torch.no_grad():
                next_v = self.critic(torch.as_tensor(self._critic_in(obs, state))).numpy()
            adv = np.zeros((T, E, N), np.float32)
            gae = np.zeros((E, N), np.float32)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else B_val[t + 1]
                delta = B_rew[t] + c.gamma * nv * B_cont[t] - B_val[t]
                gae = delta + c.gamma * c.lam * B_cont[t] * gae
                gae = gae * B_active[t]
                adv[t] = gae
            ret = adv + B_val

            m = B_active.reshape(-1)
            f_obs = torch.as_tensor(B_obs.reshape(-1, sc.obs_dim)[m])
            f_cin = torch.as_tensor(B_cin.reshape(-1, B_cin.shape[-1])[m])
            f_act = torch.as_tensor(B_act.reshape(-1)[m])
            f_logp = torch.as_tensor(B_logp.reshape(-1)[m])
            f_adv = torch.as_tensor(adv.reshape(-1)[m])
            f_ret = torch.as_tensor(ret.reshape(-1)[m])
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
            idx = np.arange(len(f_act))
            for _ in range(c.epochs):
                rng.shuffle(idx)
                for chunk in np.array_split(idx, c.minibatches):
                    j = torch.as_tensor(chunk)
                    a_ = f_adv[j]
                    dist = self.actor(f_obs[j])
                    ratio = torch.exp(dist.log_prob(f_act[j]) - f_logp[j])
                    pg = -torch.min(ratio * a_, torch.clamp(ratio, 1 - c.clip, 1 + c.clip) * a_).mean()
                    vl = ((self.critic(f_cin[j]) - f_ret[j]) ** 2).mean()
                    loss = pg + c.vf_coef * vl - c.ent_coef * dist.entropy().mean()
                    self.opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(self.actor.parameters()) + list(self.critic.parameters()), c.max_grad_norm
                    )
                    self.opt.step()

            it += 1
            if ep_stats:
                recent = np.array(ep_stats[-200:], dtype=float)
                row = (
                    steps,
                    float(recent[:, 0].mean()),
                    float(recent[:, 3].mean()),
                    float(recent[:, 1].mean()),
                    float(recent[:, 2].mean()),
                )
                log.append(row)
                if verbose and it % 10 == 0:
                    print(
                        f"[{steps:>8d} pasos | {time.time() - t0:5.0f}s] éxito equipo={row[1]:.2f} "
                        f"drones en meta={row[2]:.2f} colisiones={row[3]:.2f} duración={row[4]:.1f}",
                        flush=True,
                    )
        if log_path:
            out_log = Path(log_path)
            out_log.parent.mkdir(parents=True, exist_ok=True)
            with out_log.open("w", encoding="utf-8") as f:
                f.write("pasos,exito_equipo,fraccion_en_meta,colisiones,duracion\n")
                f.writelines(
                    ",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + "\n" for r in log
                )
        return log

    # --------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        """Save actor, critic, config, and observation metadata to a `.pt` checkpoint."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "cfg": asdict(self.cfg),
                "obs_dim": self.sc.obs_dim,
                "scenario": self.sc.name,
                "obs_flags": {k: bool(getattr(self.sc, k)) for k in OBS_FLAGS},
            },
            out_path,
        )

    @staticmethod
    def load_actor(path: str | Path, with_flags: bool = False) -> Any:
        """Load the decentralized actor network in eval mode from a `.pt` checkpoint."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        actor = Actor(ck["obs_dim"], ck["cfg"]["hidden"])
        actor.load_state_dict(ck["actor"])
        actor.eval()
        return (actor, ck.get("obs_flags")) if with_flags else actor


class MAPPOPolicy:
    """Decentralized execution wrapper: applies the shared actor to each drone's local observation."""

    def __init__(self, path: str | Path, deterministic: bool = True) -> None:
        self.actor, self.flags = MAPPO.load_actor(path, with_flags=True)
        self.deterministic = deterministic
        self.obs_len = next(self.actor.parameters()).shape[1]

    def reset(self) -> None:
        pass

    def act_all(self, sim: GridSwarm) -> np.ndarray:
        return self.predict_actions(self.observe_all(sim))

    def observe_all(self, sim: GridSwarm) -> np.ndarray:
        if self.flags is not None:
            kw = {"hint": self.flags["global_hint"], "comm": self.flags["comm"], "memory": self.flags["memory"]}
        else:  # legacy checkpoints: infer global_hint from input dimension
            kw = {"hint": self.obs_len > sim.cfg.with_(global_hint=False, comm=False).obs_dim, "comm": False}
        return np.stack([sim.observe(i, **kw) for i in range(sim.n)])

    @torch.no_grad()
    def predict_actions(self, obs: np.ndarray) -> np.ndarray:
        dist = self.actor(torch.as_tensor(obs))
        chosen = dist.probs.argmax(-1) if self.deterministic else dist.sample()
        return np.asarray(chosen.numpy())
