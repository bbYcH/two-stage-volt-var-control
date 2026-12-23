"""Gurobi branch-flow cross-checks for fixed actions on the full feeder.

solve() uses an iterated linear system of branch balances and voltage drops.
No Gurobi installation is required for ordinary AC training or testing.
"""

from __future__ import annotations

from importlib import metadata, util
from pathlib import Path

import numpy as np

from OPFnew1 import TAP_STEP, Parameter


def official_api():
    try:
        dist = metadata.distribution("gurobipy")
    except metadata.PackageNotFoundError as e:
        raise ImportError(
            "Gurobi validation needs the official gurobipy distribution. See README.md."
        ) from e
    spec = util.find_spec("gurobipy")
    if (
        spec is None
        or not spec.origin
        or Path(spec.origin).resolve().parent != Path(dist.locate_file("gurobipy")).resolve()
    ):
        raise ImportError(
            "The selected gurobipy import does not match the installed gurobipy distribution."
        )
    import gurobipy as gp

    return gp


class GurobiDistFlow:
    def __init__(self, par):
        self.par = par
        self.net = par.net
        gp = self.gp = official_api()
        self._env = gp.Env(empty=True)
        self._env.setParam("OutputFlag", 0)
        self._env.setParam("Threads", 1)
        self._env.start()
        self.model = m = gp.Model("fixed_controls", env=self._env)
        m.Params.FeasibilityTol = 1e-9
        m.Params.Method = 1
        n = self.net.n
        self.child = np.arange(1, n)
        self.parent = self.net.parent[1:]
        self.r = self.net.z[1:].real
        self.x = self.net.z[1:].imag
        # P,Q are sending-end branch powers. Squared voltages U and currents l.
        P = m.addVars(range(1, n), lb=-gp.GRB.INFINITY, name="P")
        Q = m.addVars(range(1, n), lb=-gp.GRB.INFINITY, name="Q")
        U = m.addVars(n, lb=0, name="U")
        self.variables = [*P.values(), *Q.values(), *U.values()]
        self.rows = []
        for f in (P, Q):
            for b in self.child:
                self.rows.append(
                    m.addConstr(f[b] - gp.quicksum(f[c] for c in self.net.children[b]) == 0.0)
                )
        for b in self.child:
            z = self.net.z[b]
            self.rows.append(
                m.addConstr(U[b] - U[self.net.parent[b]] + 2 * z.real * P[b] + 2 * z.imag * Q[b] == 0.0)
            )
        self.rows.append(m.addConstr(U[0] == 1.0))
        m.update()
        self.iterations = 0

    def close(self):
        self.model.dispose()
        self._env.dispose()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def solve(self, p, q, tap=0):
        m = self.model
        ell = np.zeros(len(self.child))
        for k in range(100):
            rhs = np.concatenate(
                (
                    p[1:] + self.r * ell,
                    q[1:] + self.x * ell,
                    (self.r**2 + self.x**2) * ell,
                    [(1 + TAP_STEP * tap) ** 2],
                )
            )
            m.setAttr("RHS", self.rows, rhs.tolist())
            m.optimize()
            if m.Status != self.gp.GRB.OPTIMAL:
                raise ArithmeticError(f"Gurobi status {m.Status} at iteration {k}")
            sol = np.array(m.getAttr("X", self.variables))
            n = self.net.n - 1
            P, Q, U = sol[:n], sol[n : 2 * n], sol[2 * n :]
            if np.min(U) <= 0:
                raise ArithmeticError("Nonpositive voltage square")
            new = (P**2 + Q**2) / U[self.parent]
            if np.max(np.abs(new - ell)) < 1.0e-8:
                self.iterations = k + 1
                self.last_gap = float(np.max(np.abs(U[self.parent] * ell - P**2 - Q**2)))
                return np.sqrt(U)
            ell = new
        raise ArithmeticError("Gurobi branch-flow iteration did not converge")


if __name__ == "__main__":
    par = Parameter()
    with GurobiDistFlow(par) as model:
        print("Gurobi", model.gp.gurobi.version(), "buses", par.N_bus)
        for day, slot, tap in [(3, 217, 0), (275, 145, 0), (271, 124, 3)]:
            d = par.day(day)
            p, q = d.p[slot], d.q[slot]
            u = par.net.solve(p, q, tap)
            v = model.solve(p, q, tap)
            print(f"day={day} slot={slot} iterated equality error {abs(v - u).max():.2e}")
