"""30-minute OLTC/CB decisions and six 5-minute ESS/PV decisions per block."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from OPFnew1 import DT_HOURS, FAST_PER_SLOW, SLOTS, Parameter

CB_BITS = ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1).astype(np.int64)


@dataclass
class Transition:
    voltage: np.ndarray
    reward: float
    action: np.ndarray
    p_kw: np.ndarray
    q_kvar: np.ndarray
    energy: np.ndarray


class FeederEnv:
    def __init__(self, par: Parameter, solver=None):
        self.par = par
        self.solver = par.net if solver is None else solver
        self.slow_dims = (par.N_bus + 1, par.N_bus + par.N_CBs)
        self.fast_dims = (par.N_bus + 3 * par.N_store, par.N_bus)
        self.charge_limit = DT_HOURS * par.pmax
        self.initialized = False

    def reset(self, src):
        self.day = self.par.day(src)
        self.energy = self.par.e0.copy()
        self.tap = 0
        self.cb = CB_BITS[0]
        self.t = 0
        self.block = -1
        self.initialized = True
        return self.slow_state()

    def slow_state(self):
        if not self.initialized or self.t >= SLOTS or self.t % FAST_PER_SLOW:
            raise RuntimeError("Slow observation only at a 30-minute boundary.")
        avg = self.day.avg_p[self.t // FAST_PER_SLOW]
        # Mean net active power, before the ESS action, in feeder p.u.
        return (
            np.append(avg, self.tap / 8).astype(np.float32),
            np.concatenate((avg, self.cb)).astype(np.float32),
        )

    def start_block(self, oltc_idx, cb_idx):
        if (
            not self.initialized
            or self.t >= SLOTS
            or self.t % FAST_PER_SLOW
            or self.block == self.t // FAST_PER_SLOW
        ):
            raise RuntimeError("Repeated or mistimed slow action")
        if not (
            0 <= oltc_idx <= 16
            and 0 <= cb_idx <= 15
            and int(oltc_idx) == oltc_idx
            and int(cb_idx) == cb_idx
        ):
            raise ValueError("Invalid discrete action")
        self.block = self.t // FAST_PER_SLOW
        self.tap = int(oltc_idx) - 8
        self.cb = CB_BITS[int(cb_idx)]
        self.cb_q = self.cb * self.par.cb_q

    def _before_fast(self):
        if not self.initialized or self.t >= SLOTS or self.block != self.t // FAST_PER_SLOW:
            raise RuntimeError("Missing slow action or day ended")
        q = self.day.q[self.t].copy()
        q[self.par.cb_bus] -= self.cb_q
        return self.day.p[self.t], q

    def fast_state(self):
        p, q = self._before_fast()
        # Observation is the pre-control flow under the current tap and CB,
        # following EnvPV.reset in the source. No future time slots included.
        v = self.solver.solve(p, q, self.tap)
        u = ((v - 1.0) / 0.05).astype(np.float32)
        e = self.par.emax
        return (
            np.concatenate((u, self.energy / e, self.par.emin / e, self.par.emax / e)).astype(
                np.float32
            ),
            u,
        )

    def step(self, a):
        p, q = self._before_fast()
        a = np.asarray(a, dtype=float)
        if a.shape != (self.par.N_store + self.par.N_gen,) or not np.isfinite(a).all():
            raise ValueError("Expected 4 battery and 12 PV finite controls")
        a = np.clip(a, -1.0, 1.0)
        # Positive = charge. Power in kW, energy in kWh, and dt=1/12 hour.
        ne = np.clip(self.energy + self.charge_limit * a[:4], self.par.emin, self.par.emax)
        a[:4] = (ne - self.energy) / self.charge_limit
        pk = a[:4] * self.par.pmax
        qpv = a[4:] * self.day.qmax[self.t]
        p = p.copy()
        p[self.par.ess_bus] += pk / self.par.base
        q[self.par.pv_bus] -= qpv
        voltage = self.solver.solve(p, q, self.tap)
        reward = -float(np.square(voltage - 1.0).sum())
        self.energy = ne
        self.t += 1
        return Transition(voltage, reward, a.astype(np.float32), pk, qpv * self.par.base, ne)
