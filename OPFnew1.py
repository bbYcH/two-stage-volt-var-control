"""Single-phase balanced radial AC power flow for the reconstructed feeder.

Loads are positive. AC branches are series R+jX, no shunts. The iterative
sweep enforces the physical current equality instead of relaxing it.
See gurobi_flow.py for the independent branch-flow solution.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openpyxl

BOOK = Path(__file__).resolve().parent / "data" / "123nodedata2.xlsx"
SPLITS = {0: "train", 1: "clear", 2: "variable", 3: "validation", 4: "other_test"}
HEADERS = {
    "Line": ["id0", "from0", "to0", "status", "r_pu", "x_pu"],
    "Bus": ["bus0", "P_pu", "Q_pu", "paper_bus", "source_excel_bus"],
    "Sub": ["id0", "bus0", "Smax_pu", "base_kVA", "base_kV"],
    "Gen": ["id0", "bus0", "S_pu", "profile0", "peak_fraction"],
    "Day": ["step0", "load_fraction", "pv_fraction", "source_day0", "slot0", "split"],
    "CBs": ["id0", "bus0", "Q_pu"],
    "Store": ["id0", "bus0", "Emin_pu_h", "Emax_pu_h", "Pmax_pu", "E0_pu_h"],
}

try:
    from numba import njit
except ImportError:  # Optional. Unaccelerated sweeps are slower but numerically identical.

    def njit(**kw):
        return lambda f: f


TAP_STEP = 0.1 / 16
DT_HOURS = 5 / 60
SLOTS = 288
FAST_PER_SLOW = 6
N_SLOW = SLOTS // FAST_PER_SLOW


class Excel_tool:
    def read_excel(self, filename):
        wb = openpyxl.load_workbook(filename, read_only=True, data_only=True)
        try:
            sheets = []
            for name, header in HEADERS.items():
                it = wb[name].values
                if list(next(it)) != header:
                    raise ValueError(f"Unexpected columns in {name}. Expected {header}")
                a = np.array(list(it), dtype=np.float64)
                if a.ndim != 2 or a.shape[1] != len(header) or not np.isfinite(a).all():
                    raise ValueError(f"Missing or non-numeric data in {name}")
                np.testing.assert_array_equal(a[:, 0], np.arange(a.shape[0]))
                sheets.append(a)
        finally:
            wb.close()
        return sheets


@dataclass
class Day:
    source: int
    split: str
    load: np.ndarray
    pv: np.ndarray
    p: np.ndarray  # net active load, before battery action
    q: np.ndarray  # reactive load, before CB and inverter actions
    pg: np.ndarray  # actual PV active power
    qmax: np.ndarray  # inverter reactive-power limit
    avg_p: np.ndarray  # 30-minute net active load for all buses


class Parameter:
    """Load and validate the seven worksheet data contract once per process."""

    def __init__(self, filename=BOOK):
        self.filename = Path(filename)
        self.Line, self.Bus, self.Sub, self.Gen, self.Day, self.CBs, self.Store = (
            Excel_tool().read_excel(filename)
        )
        # XLSX contains volatile ZIP creation timestamps. Fingerprint numeric values,
        # not packaging metadata, so rebuilding the same data preserves checkpoint support.
        logical = hashlib.sha256()
        for table in (self.Line, self.Bus, self.Sub, self.Gen, self.Day, self.CBs, self.Store):
            logical.update(np.array(table.shape, dtype="<i8").tobytes())
            logical.update(np.round(table, 12).astype("<f8").tobytes())
        self.sha256 = logical.hexdigest()
        self.N_bus = len(self.Bus)
        self.N_line = len(self.Line)
        self.N_sub = len(self.Sub)
        self.N_gen = len(self.Gen)
        self.N_store = len(self.Store)
        self.N_CBs = len(self.CBs)
        self.N_time = len(self.Day)
        if (self.N_bus, self.N_line, self.N_sub, self.N_gen, self.N_CBs, self.N_store) != (
            123,
            122,
            1,
            12,
            4,
            4,
        ):
            raise ValueError("Expected 123 buses, 1 OLTC, 12 PVs, 4 CBs and 4 ESSs.")
        if self.Sub[0, 1] != 0 or np.any(self.Line[:, 3] != 1):
            raise ValueError("The substation must be at bus index 0 and all listed lines closed.")
        if np.any(self.Gen[:, 3] != 0) or (self.Gen[:, 4] <= 0).any() or (self.Gen[:, 4] > 1).any():
            raise ValueError("The 12 inverters use one common PV profile with peak in (0,1].")
        if (
            np.any(self.Store[:, 3] <= self.Store[:, 2])
            or np.any(self.Store[:, 4] <= 0)
            or np.any(self.Store[:, 2] < 0)
        ):
            raise ValueError("Invalid battery bounds.")
        if any(
            (x < 0).any() for x in (self.Bus[:, 1:3], self.Gen[:, 2], self.CBs[:, 2], self.Day[:, 1:3])
        ):
            raise ValueError("Negative base load, capacity or profile.")
        self.base = float(self.Sub[0, 3])
        self.base_kv = float(self.Sub[0, 4])
        if self.base <= 0 or self.base_kv <= 0:
            raise ValueError("Invalid base units.")
        self.pv_bus, self.cb_bus, self.ess_bus = [
            a[:, 1].astype(int) for a in (self.Gen, self.CBs, self.Store)
        ]
        for a, b in zip((self.Gen, self.CBs, self.Store), (self.pv_bus, self.cb_bus, self.ess_bus)):
            if (
                not np.array_equal(a[:, 1], b)
                or min(b) < 0
                or max(b) >= self.N_bus
                or len(np.unique(b)) != len(b)
            ):
                raise ValueError("Device indices out of range or repeated")
        self.emin, self.emax, self.pmax, self.e0 = self.Store[:, 2:6].T.copy() * self.base  # kWh, kW
        if np.any(self.e0 < self.emin) or np.any(self.e0 > self.emax):
            raise ValueError("Invalid initial energy.")
        self.gen_s = self.Gen[:, 2].copy()
        self.cb_q = self.CBs[:, 2].copy()
        self.net = RadialAC(self.Line)
        self.groups = {name: [] for name in SPLITS.values()}
        if self.N_time % SLOTS or np.any(self.Day[:, 2] > 1):
            raise ValueError("Invalid day length or PV normalization")
        self.by_source = {}
        for block in self.Day.reshape(-1, SLOTS, self.Day.shape[1]):
            src, code = int(block[0, 3]), int(block[0, 5])
            if (
                src < 0
                or code not in SPLITS
                or src in self.by_source
                or (block[:, 3] != src).any()
                or (block[:, 5] != code).any()
            ):
                raise ValueError("A source day is reused or crosses splits")
            np.testing.assert_array_equal(block[:, 4], np.arange(SLOTS))
            self.groups[SPLITS[code]].append(src)
            self.by_source[src] = block
        if any(not self.groups[k] for k in ("train", "validation", "clear", "variable")):
            raise ValueError("Need separate training, validation and demonstration days")
        self._cache = {}

    def day(self, src: int):
        src = int(src)
        if src not in self._cache:
            d = self.by_source[src]
            ld, solar = d[:, 1].copy(), d[:, 2].copy()
            pg = solar[:, None] * (self.gen_s * self.Gen[:, 4])
            p = ld[:, None] * self.Bus[:, 1]
            q = ld[:, None] * self.Bus[:, 2]
            p[:, self.pv_bus] -= pg
            qmax = np.sqrt(np.maximum(0.0, self.gen_s**2 - pg**2))
            avg = p.reshape(N_SLOW, FAST_PER_SLOW, self.N_bus).mean(axis=1)
            self._cache[src] = Day(src, SPLITS[int(d[0, 5])], ld, solar, p, q, pg, qmax, avg)
        return self._cache[src]


@njit(cache=True)
def _sweep(p, q, slack, parent, order, z, tol, max_iter):
    n = len(p)
    v = np.full(n, slack + 0j, dtype=np.complex128)
    i = np.empty(n, dtype=np.complex128)
    for k in range(max_iter):
        for u in range(n):
            i[u] = ((p[u] + 1j * q[u]) / v[u]).conjugate()
        for ix in range(n - 1, 0, -1):
            u = order[ix]
            i[parent[u]] += i[u]
        residual = 0.0
        for ix in range(1, n):
            u = order[ix]
            new_v = v[parent[u]] - z[u] * i[u]
            residual = max(residual, abs(v[u] - new_v))
            v[u] = new_v
        if residual <= tol:
            return v, i, k + 1
    return v, i, 0


class RadialAC:
    """Index the branch feeding each bus by the receiving bus's index."""

    def __init__(self, lines):
        n = self.n = len(lines) + 1
        parent = self.parent = np.full(n, -1, dtype=np.int64)
        z = self.z = np.zeros(n, np.complex128)
        children = self.children = [[] for _ in range(n)]
        for row in lines:
            a, b = map(int, row[1:3])
            if row[1] != a or row[2] != b or not 0 <= a < n or not 1 <= b < n or parent[b] != -1:
                raise ValueError("Invalid line or duplicate parent")
            if row[4] <= 0 or row[5] < 0:
                raise ValueError("Invalid series impedance")
            parent[b] = a
            z[b] = complex(*row[4:6])
            children[a].append(b)
        queue = deque([0])
        order = []
        while queue:
            a = queue.popleft()
            order.append(a)
            queue.extend(children[a])
        if len(order) != n:
            raise ValueError("Non-radial or disconnected feeder")
        self.order = np.array(order, dtype=np.int64)

    def phasors(self, p, q, tap):
        if not -8 <= tap <= 8 or int(tap) != tap:
            raise ValueError(f"Invalid OLTC tap {tap}")
        if p.shape != (self.n,) or q.shape != p.shape:
            raise ValueError("Power vector shape mismatch")
        v, i, k = _sweep(p, q, 1.0 + TAP_STEP * tap, self.parent, self.order, self.z, 1e-11, 100)
        if k == 0 or not np.isfinite(v).all() or not np.isfinite(i).all():
            raise ArithmeticError(f"AC sweep failed for tap={tap}, load={p.sum()} p.u.")
        return v, i, k

    def solve(self, p, q, tap=0):
        return np.abs(self.phasors(p, q, tap)[0])


def main_function(Para, hour, tp=0):
    """Uncontrolled base case for the given zero-based 5-minute row, with optional tap."""
    row = Para.Day[hour]
    p = Para.Bus[:, 1] * row[1]
    p[Para.pv_bus] -= Para.gen_s * Para.Gen[:, 4] * row[2]
    return Para.net.solve(p, Para.Bus[:, 2] * row[1], tp).reshape(-1, 1)


if __name__ == "__main__":
    par = Parameter()
    for key in ("clear", "variable"):
        d = par.day(par.groups[key][0])
        u = np.array([par.net.solve(p, q) for p, q in zip(d.p, d.q)])
        print(f"{key}, day {d.source}: V=[{u.min():.6f}, {u.max():.6f}] p.u.")
