"""Four-agent, two-timescale voltage control. Run './run.sh --help'.

The two actor pairs train with centralized critics and execute locally.
See README.md for usage and the assumptions behind the input data.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import savemat
from torch import nn

from environment import FeederEnv
from misc import gumbel_softmax, onehot_from_logits, seed_all, soft_update
from OPFnew1 import BOOK, DT_HOURS, FAST_PER_SLOW, N_SLOW, SLOTS, Parameter

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    lr_actor: float = 0.001
    lr_critic: float = 0.001
    gamma: float = 0.99
    tau: float = 0.005
    slow_capacity: int = 50
    slow_batch: int = 10
    fast_capacity: int = 1000
    fast_batch: int = 64
    temperature: float = 1.0
    grad_clip: float = 0.5
    actor_penalty: float = 0.001
    device: str = "cpu"


class MLP(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 90)
        self.fc2 = nn.Linear(90, 22)
        self.out = nn.Linear(22, n_out)
        for layer in [self.fc1, self.fc2, self.out]:
            nn.init.normal_(layer.weight, std=0.1)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.out(F.relu(self.fc2(F.relu(self.fc1(x)))))


class ActorNetC(MLP):
    def forward(self, x):
        return torch.tanh(super().forward(x))


class ActorNetD(MLP):
    """Unnormalized logits for OLTC or capacitor bank choices."""


class CriticNet(MLP):
    def __init__(self, n_state, n_action):
        super().__init__(n_state + n_action, 1)

    def forward(self, state, action):
        return super().forward(torch.cat([state, action], dim=-1))


class Replay:
    """One aligned transition for both agents of a given timescale."""

    def __init__(self, capacity, n_state, n_action):
        self.capacity = capacity
        self.sizes = (n_state, n_action, 1, n_state, 1)
        self.buffer = np.zeros((capacity, sum(self.sizes)), dtype=np.float32)
        self.count = 0

    def add(self, state, action, reward, next_state, done):
        self.buffer[self.count % self.capacity] = np.concatenate(
            (*state, action, [reward], *next_state, [float(done)])
        )
        self.count += 1

    def draw(self, batch, device):
        indices = np.random.randint(min(self.count, self.capacity), size=batch)
        return torch.from_numpy(self.buffer[indices]).to(device).split(self.sizes, dim=1)


class MADDPG:
    """A pair of independent actors, with one action-value function per actor."""

    def __init__(self, state_dim, action_dim, names, slow, cfg, par):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.names = names
        self.slow = slow
        self.cfg = cfg
        self.device = cfg.device
        self.capacity = cfg.slow_capacity if slow else cfg.fast_capacity
        self.batch = cfg.slow_batch if slow else cfg.fast_batch
        self.replay = Replay(self.capacity, sum(state_dim), sum(action_dim))
        actor = ActorNetD if slow else ActorNetC
        self.actors = nn.ModuleList([actor(s, a) for s, a in zip(state_dim, action_dim)]).to(
            self.device
        )
        self.critics = nn.ModuleList([CriticNet(sum(state_dim), sum(action_dim)) for _ in names]).to(
            self.device
        )
        self.target_a = deepcopy(self.actors).requires_grad_(False)
        self.target_c = deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actors.parameters(), lr=cfg.lr_actor)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=cfg.lr_critic)
        self.ratio = torch.tensor(
            par.emax / (par.pmax * DT_HOURS), dtype=torch.float32, device=self.device
        )
        self.n_updates = 0

    def _sample(self, logits):
        return gumbel_softmax(logits, self.cfg.temperature, hard=True)

    @torch.no_grad()
    def act(self, state, explore=False):
        preds = [actor(torch.as_tensor(x, device=self.device)) for actor, x in zip(self.actors, state)]
        if self.slow:
            pair = [self._sample(a) if explore else onehot_from_logits(a) for a in preds]
            return torch.cat(pair).cpu().numpy()
        actions = torch.cat(preds).cpu().numpy()
        if explore:
            sigma = max(0.999 ** max(0, self.replay.count - self.capacity), 0.02)
            actions = np.clip(actions + np.random.normal(0, sigma, actions.shape), -1.0, 1.0)
        return actions

    def _realizable(self, a, s, k):
        # At a battery boundary both the executed and critic-evaluated power
        # must reflect the same kW and kWh constraints.
        if not self.slow and k == 0:
            e, lo, hi = s[:, -12:].chunk(3, dim=1)
            return torch.minimum(torch.maximum(a, (lo - e) * self.ratio), (hi - e) * self.ratio)
        return a

    def observe(self, state, a, r, next_state, done):
        self.replay.add(state, a, r, next_state, done)
        if self.replay.count >= self.capacity:
            return self.learn()

    def learn(self):
        s, a, r, nxt, done = self.replay.draw(self.batch, self.device)
        obs = s.split(self.state_dim, dim=1)
        future = nxt.split(self.state_dim, dim=1)
        with torch.no_grad():
            na = [net(st) for net, st in zip(self.target_a, future)]
            na = [
                onehot_from_logits(x) if self.slow else self._realizable(x, future[i], i)
                for i, x in enumerate(na)
            ]
            all_next = torch.cat(na, dim=1)
            targets = [r + self.cfg.gamma * (1 - done) * net(nxt, all_next) for net in self.target_c]
        # Both critics use a synchronized joint sample. No bootstrapping past midnight.
        self.critic_opt.zero_grad(set_to_none=True)
        lc = [F.mse_loss(net(s, a), targets[i]) for i, net in enumerate(self.critics)]
        sum(lc).backward()
        for m in self.critics:
            nn.utils.clip_grad_norm_(m.parameters(), self.cfg.grad_clip, error_if_nonfinite=True)
        self.critic_opt.step()

        self.actor_opt.zero_grad(set_to_none=True)
        self.critics.requires_grad_(False)
        outputs = [net(st) for net, st in zip(self.actors, obs)]
        sampled = [
            self._sample(z) if self.slow else self._realizable(z, obs[i], i)
            for i, z in enumerate(outputs)
        ]
        others = (
            [onehot_from_logits(z.detach()) for z in outputs]
            if self.slow
            else [z.detach() for z in sampled]
        )
        la = []
        for i, net in enumerate(self.critics):
            joint = list(others)
            joint[i] = sampled[i]
            v = net(s, torch.cat(joint, dim=1))
            la.append(-v.mean() + self.cfg.actor_penalty * outputs[i].square().mean())
        sum(la).backward()
        for m in self.actors:
            nn.utils.clip_grad_norm_(m.parameters(), self.cfg.grad_clip, error_if_nonfinite=True)
        self.actor_opt.step()
        self.critics.requires_grad_(True)
        soft_update(self.target_a, self.actors, self.cfg.tau)
        soft_update(self.target_c, self.critics, self.cfg.tau)
        self.n_updates += 1
        return [float(x.detach()) for x in (*lc, *la)]

    def state(self, full=False):
        data = {
            "actors": self.actors.state_dict(),
            "critics": self.critics.state_dict(),
            "updates": self.n_updates,
            "count": self.replay.count,
        }
        if full:
            data.update(
                target_a=self.target_a.state_dict(),
                target_c=self.target_c.state_dict(),
                actor_opt=self.actor_opt.state_dict(),
                critic_opt=self.critic_opt.state_dict(),
                replay=torch.from_numpy(self.replay.buffer),
            )
        return data

    def restore(self, d, full=False):
        self.actors.load_state_dict(d["actors"])
        self.critics.load_state_dict(d["critics"])
        self.n_updates = d["updates"]
        self.replay.count = d["count"]
        if full:
            for field in ("target_a", "target_c", "actor_opt", "critic_opt"):
                getattr(self, field).load_state_dict(d[field])
            self.replay.buffer[:] = d["replay"].cpu().numpy()


class Policy:
    def __init__(self, env, config):
        self.config = config
        self.slow = MADDPG(env.slow_dims, (17, 16), ("OLTC", "CB"), True, config, env.par)
        self.fast = MADDPG(env.fast_dims, (4, 12), ("ESS", "PV"), False, config, env.par)
        self.data_hash = env.par.sha256

    def save(self, path, episode, seed, score, full=False, extra=None):
        state = {
            "config": asdict(self.config),
            "data_hash": self.data_hash,
            "episode": episode,
            "seed": seed,
            "validation": score,
            "slow": self.slow.state(full),
            "fast": self.fast.state(full),
        }
        if full:
            ns = np.random.get_state()
            state.update(
                np_state=(ns[0], torch.from_numpy(ns[1].astype(np.int64)), *ns[2:]),
                torch_state=torch.get_rng_state(),
                extra=extra,
            )
        tmp = Path(path).with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path, env, full=False):
        x = torch.load(path, map_location="cpu", weights_only=True)
        if x["data_hash"] != env.par.sha256:
            raise ValueError("Checkpoint and data differ. Use the same workbook and settings.")
        if full and "extra" not in x:
            raise ValueError("Full training state is available only in resume.pt.")
        # Older MADDPG checkpoints may include extra descriptive keys.
        cfg = Settings(**{k: x["config"][k] for k in Settings.__dataclass_fields__})
        p = cls(env, cfg)
        p.slow.restore(x["slow"], full)
        p.fast.restore(x["fast"], full)
        if full:
            ns = x["np_state"]
            np.random.set_state((ns[0], ns[1].numpy().astype("uint32"), *ns[2:]))
            torch.set_rng_state(x["torch_state"])
        return p, x


def simulate(env, src, policy=None, train=False, *, fixed=None):
    """One 24 h rollout. With no policy the baseline is tap=0, CB/PV-Q/ESS=0."""
    if train and (policy is None or fixed is not None):
        raise ValueError("Training requires a policy.")
    slow_s = env.reset(src)
    zslow = tuple(np.zeros_like(x) for x in slow_s)
    zfast = tuple(np.zeros(n, dtype=np.float32) for n in env.fast_dims)
    fast_pending = None
    volt = np.empty((SLOTS, env.par.N_bus))
    energy = np.empty((SLOTS + 1, 4))
    energy[0] = env.energy
    pk = np.empty((SLOTS, 4))
    qk = np.empty((SLOTS, 12))
    rew = np.empty(SLOTS)
    taps = np.empty(N_SLOW, dtype=int)
    bits = np.empty((N_SLOW, 4), dtype=int)
    lslow = []
    lfast = []
    decision_s = 0.0
    for T in range(N_SLOW):
        if policy is not None:
            start = time.perf_counter()
            sa = policy.slow.act(slow_s, explore=train)
            oi, ci = np.argmax(sa[:17]), np.argmax(sa[17:])
            decision_s += time.perf_counter() - start
        elif fixed is not None:
            oi, ci = fixed["tap"][T] + 8, fixed["cb_idx"][T]
        else:
            oi, ci = 8, 0
        env.start_block(oi, ci)
        taps[T], bits[T] = env.tap, env.cb
        for t in range(FAST_PER_SLOW):
            j = env.t
            if policy is not None:
                obs = env.fast_state()
                # Delay insertion until the real next observation is known,
                # including the new OLTC/CB at an interval boundary.
                if train and fast_pending is not None:
                    loss = policy.fast.observe(*fast_pending, obs, False)
                    if loss is not None:
                        lfast.append(loss)
                start = time.perf_counter()
                fa = policy.fast.act(obs, explore=train)
                decision_s += time.perf_counter() - start
            else:
                fa = fixed["fast"][j] if fixed is not None else np.zeros(16)
            st = env.step(fa)
            volt[j], pk[j], qk[j], rew[j], energy[j + 1] = (
                st.voltage,
                st.p_kw,
                st.q_kvar,
                st.reward,
                st.energy,
            )
            if train:
                fast_pending = (obs, st.action, st.reward)
                if env.t == SLOTS:
                    loss = policy.fast.observe(*fast_pending, zfast, True)
                    if loss is not None:
                        lfast.append(loss)
        done = env.t == SLOTS
        if policy is not None:
            nxt = zslow if done else env.slow_state()
            if train:
                loss = policy.slow.observe(
                    slow_s, sa, rew[env.t - FAST_PER_SLOW : env.t].sum(), nxt, done
                )
                if loss is not None:
                    lslow.append(loss)
            slow_s = nxt
    if env.t != SLOTS or not np.isfinite(volt).all():
        raise RuntimeError("Incomplete or nonfinite episode")
    return {
        "voltage": volt,
        "energy_kwh": energy,
        "ess_kw": pk,
        "pv_kvar": qk,
        "tap": taps,
        "cb": bits,
        "reward": rew,
        "decision_s": decision_s,
        "slow_loss": lslow,
        "fast_loss": lfast,
    }


def score(env, policy):
    return float(
        np.mean([simulate(env, d, policy)["reward"].sum() for d in env.par.groups["validation"]])
    )


def train_model(env, cfg, out, episodes, seed, eval_every, resume=False, tensorboard=False):
    if min(episodes, eval_every) < 1:
        raise ValueError("Use positive episodes and validation interval.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "resume.pt"
    flow = type(env.solver).__name__
    csv_file = out / "training.csv"
    if resume:
        policy, d = Policy.load(path, env, True)
        if (
            seed != d["seed"]
            or cfg != policy.config
            or eval_every != d["extra"]["eval_every"]
            or flow != d["extra"].get("flow", "RadialAC")
        ):
            raise ValueError("Resume with matching seed, policy, power flow and validation interval.")
        best = d["extra"]["best"]
        start = d["episode"]
        histories = d["extra"]["history"]
        if episodes < start:
            raise ValueError("--episodes is the total target, not a count to add.")
    else:
        if any((out / f).exists() for f in ("resume.pt", "best.pt", "last.pt", "training.csv")):
            raise FileExistsError(f"Existing results at {out}. Use --resume or choose a new --out.")
        policy = Policy(env, cfg)
        start = 0
        histories = []
        best = -float("inf")
    writer = None
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(out / "tb"), purge_step=start + 1 if resume else None)
    start_wall = time.perf_counter()
    print(f"Training {episodes} episodes; seed {seed}; data {env.par.sha256[:12]}; {out}", flush=True)
    for ep in range(start + 1, episodes + 1):
        source = int(np.random.choice(env.par.groups["train"]))
        res = simulate(env, source, policy, True)
        r = res["reward"]
        row = {
            "episode": ep,
            "day0": source,
            "reward": float(r.sum()),
            "min_v": float(res["voltage"].min()),
            "max_v": float(res["voltage"].max()),
            "rmse": float(np.sqrt(-r.mean() / env.par.N_bus)),
            "slow_updates": policy.slow.n_updates,
            "fast_updates": policy.fast.n_updates,
        }
        for which in ("slow", "fast"):
            pair = getattr(policy, which)
            losses = res[which + "_loss"]
            for label, val in zip(
                (
                    "critic_" + pair.names[0],
                    "critic_" + pair.names[1],
                    "actor_" + pair.names[0],
                    "actor_" + pair.names[1],
                ),
                np.mean(losses, axis=0) if losses else [None] * 4,
            ):
                row[label] = float(val) if val is not None else None
        # A temporary, off-schedule stopping point cannot change model selection
        # if we later resume the same trajectory.
        scheduled = ep == 1 or ep % eval_every == 0
        assess = scheduled or ep == episodes
        value = score(env, policy) if assess else None
        row["validation"] = value if scheduled else None
        histories.append(row)
        if writer:
            for name, x in row.items():
                if x is not None:
                    writer.add_scalar(name, x, ep)
        with csv_file.open("w" if ep == start + 1 else "a", newline="", encoding="utf8") as fh:
            log = csv.DictWriter(fh, fieldnames=row.keys())
            if ep == start + 1:
                log.writeheader()
                log.writerows(histories)
            else:
                log.writerow(row)
        if assess:
            if scheduled and value > best:
                best = value
                policy.save(out / "best.pt", ep, seed, value)
            policy.save(
                path,
                ep,
                seed,
                value,
                True,
                {"history": histories, "best": best, "eval_every": eval_every, "flow": flow},
            )
            print(
                f"ep {ep:3d} train {row['reward']:8.3f} val {value:8.3f} best {best:8.3f}"
                f" updates {policy.slow.n_updates}/{policy.fast.n_updates} wall {time.perf_counter() - start_wall:.1f}s",
                flush=True,
            )
        if ep == episodes:
            policy.save(out / "last.pt", ep, seed, value)
    if writer:
        writer.close()
    savemat(
        out / "MADDPG_train.mat",
        {
            "reward": np.array([h["reward"] for h in histories]),
            "validation": np.array(
                [h["validation"] if h["validation"] is not None else np.nan for h in histories]
            ),
            "day0": np.array([h["day0"] for h in histories]),
        },
    )
    settings = {
        "seed": seed,
        "episodes": episodes,
        "eval_every": eval_every,
        "config": asdict(cfg),
        "flow": flow,
        "train_days": env.par.groups["train"],
        "validation_days": env.par.groups["validation"],
        "data_hash": env.par.sha256,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf8")
    return policy


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("train", "test"), default="train")
    ap.add_argument(
        "--flow",
        choices=("ac", "gurobi"),
        default="ac",
        help="AC sweep or iterated Gurobi branch balances",
    )
    ap.add_argument("--data", default=BOOK, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--eval-out", type=Path, help="Separate destination for test files")
    ap.add_argument("--episodes", default=300, type=int)
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tensorboard", action="store_true")
    ap.add_argument("--checkpoint", choices=("best", "last"), default="best")
    ap.add_argument(
        "--test-all", action="store_true", help="Also evaluate all independent held-out days"
    )
    ap.add_argument("--train-only", action="store_true", help="Skip evaluation on test data")
    a = ap.parse_args()
    if min(a.episodes, a.eval_every) < 1:
        ap.error("Episodes and validation frequency must be positive.")
    if a.mode == "test" and (a.train_only or a.resume):
        ap.error("Use --mode train with --resume or --train-only.")
    if a.train_only and a.test_all:
        ap.error("Choose --train-only or --test-all.")
    seed_all(a.seed)
    cfg = Settings()
    out = a.out or ROOT / "runs" / (f"seed{a.seed}" if a.mode == "test" else f"train_seed{a.seed}")
    par = Parameter(a.data)
    if a.flow == "gurobi":
        from gurobi_flow import GurobiDistFlow

        solver = GurobiDistFlow(par)
        print("Official Gurobi", solver.gp.gurobi.version(), "| iterated DistFlow")
        if a.eval_out is None:
            a.eval_out = out / f"eval_{a.checkpoint}_gurobi"
    else:
        solver = nullcontext(par.net)
    with solver as backend:
        env = FeederEnv(par, backend)
        if a.mode == "train":
            train_model(env, cfg, out, a.episodes, a.seed, a.eval_every, a.resume, a.tensorboard)
            if a.train_only:
                return
        from evaluate import evaluate

        evaluate(env, out, a.checkpoint, a.test_all, dest=a.eval_out)


if __name__ == "__main__":
    main()
