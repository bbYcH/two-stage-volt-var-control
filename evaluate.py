"""Deterministic out-of-sample evaluation on actual, independent Ausgrid days."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat

from maddpg2 import Policy, simulate
from OPFnew1 import DT_HOURS, FAST_PER_SLOW, SLOTS


def write_csv(path, rows):
    path = Path(path)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_rollout(par, day, r):
    """Independent checks for action feasibility, energy accounting and the reward."""
    lo, hi = par.emin, par.emax
    E = r["energy_kwh"]
    P = r["ess_kw"]
    Q = r["pv_kvar"]
    if not (
        r["voltage"].shape == (SLOTS, par.N_bus)
        and r["cb"].shape == (48, 4)
        and r["tap"].shape == (48,)
        and r["reward"].shape == (SLOTS,)
        and E.shape == (SLOTS + 1, 4)
        and Q.shape == (SLOTS, 12)
        and P.shape == (SLOTS, 4)
    ):
        raise AssertionError("Partial trajectory")
    if any(
        not np.isfinite(r[k]).all()
        for k in ["energy_kwh", "ess_kw", "pv_kvar", "tap", "cb", "voltage", "reward"]
    ):
        raise ArithmeticError("Nonfinite result")
    np.testing.assert_allclose(E[0], par.e0, atol=1.0e-10)
    np.testing.assert_allclose(np.diff(E, axis=0), P * DT_HOURS, atol=1.0e-10, rtol=0)
    np.testing.assert_allclose(-np.square(r["voltage"] - 1).sum(axis=1), r["reward"], atol=1.0e-12)
    if (E > hi + 1e-8).any() or (E < lo - 1e-8).any() or (np.abs(P) > par.pmax + 1e-8).any():
        raise AssertionError("ESS limit")
    if (np.hypot(day.pg * par.base, Q) > par.gen_s * par.base + 1e-7).any():
        raise AssertionError("PV apparent-power limit")
    if not np.isin(r["tap"], np.arange(-8, 9)).all() or not np.isin(r["cb"], [0, 1]).all():
        raise AssertionError("Invalid slow action")


def metrics(res):
    v = res["voltage"]
    violation = (v < 0.95 - 1e-9) | (v > 1.05 + 1e-9)
    return {
        "rmse": float(np.sqrt(np.mean((v - 1.0) ** 2))),
        "mae": float(np.abs(v - 1.0).mean()),
        "min_v": float(v.min()),
        "max_v": float(v.max()),
        "violation_count": int(violation.sum()),
        "violation_pct": float(100 * violation.mean()),
        "bad_intervals": int(violation.any(axis=1).sum()),
        "reward": float(res["reward"].sum()),
        "ess_throughput_kwh": float(np.abs(res["ess_kw"]).sum() * DT_HOURS),
        "end_energy_kwh": float(res["energy_kwh"][-1].sum()),
        "tap_moves": int(np.abs(np.diff(res["tap"], prepend=0)).sum()),
        "cb_switches": int(np.abs(np.diff(res["cb"], axis=0, prepend=np.zeros((1, 4)))).sum()),
        "inference_ms": float(res["decision_s"] * 1000),
    }


def summarize(rows):
    base = np.array([r["baseline_rmse"] for r in rows])
    ctrl = np.array([r["control_rmse"] for r in rows])
    out = {
        "days": len(rows),
        "time_steps": len(rows) * SLOTS,
        "bus_samples": len(rows) * SLOTS * 123,
        "days_improved": int((ctrl < base).sum()),
    }
    for k in ("baseline", "control"):
        a = np.array([r[k + "_rmse"] for r in rows])
        count = sum(r[k + "_violation_count"] for r in rows)
        out[k] = {
            "rmse": float(np.sqrt(np.mean(a * a))),
            "mean_daily_rmse": float(np.mean(a)),
            "mae": float(np.mean([r[k + "_mae"] for r in rows])),
            "min_v": min(r[k + "_min_v"] for r in rows),
            "max_v": max(r[k + "_max_v"] for r in rows),
            "violation_count": count,
            "violation_pct": 100 * count / out["bus_samples"],
            "mean_reward": float(np.mean([r[k + "_reward"] for r in rows])),
            "mean_ess_throughput_kwh": float(np.mean([r[k + "_ess_throughput_kwh"] for r in rows])),
            "mean_end_energy_kwh": float(np.mean([r[k + "_end_energy_kwh"] for r in rows])),
            "mean_inference_ms": float(np.mean([r[k + "_inference_ms"] for r in rows])),
        }
    out["rmse_drop_pct"] = 100 * (1 - out["control"]["rmse"] / out["baseline"]["rmse"])
    return out


def save_day(folder, par, d, base, r):
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        key: r[key] for key in ("voltage", "energy_kwh", "ess_kw", "pv_kvar", "tap", "cb", "reward")
    }
    payload.update(
        uncontrolled=base["voltage"],
        pv_kw=d.pg * par.base,
        load_kw=d.load * par.Bus[:, 1].sum() * par.base,
        pv_fraction=d.pv,
        day0=d.source,
    )
    np.savez_compressed(folder / (d.split + ".npz"), **payload)
    # Compatible with the original MATLAB output orientation (bus by time).
    savemat(
        folder / (d.split + ".mat"),
        {
            "vol_test": r["voltage"].T,
            "vol_no_control": base["voltage"].T,
            "rOLTC": r["reward"].reshape(48, 6).sum(axis=1)[:, None],
            "rCB": r["reward"].reshape(48, 6).sum(axis=1)[:, None],
            "rPV": r["reward"][:, None],
            "rStore": r["reward"][:, None],
            "rsum": r["reward"].sum(),
            "actionOLTC": r["tap"][None, :],
            "actionCB": r["cb"].T,
            "ess_kW": r["ess_kw"].T,
            "energy_kWh": r["energy_kwh"].T,
            "Qpv_kvar": r["pv_kvar"].T,
            "Ppv_kW": d.pg.T * par.base,
        },
        do_compression=True,
    )
    fields = [
        "slot0",
        "hhmm",
        "net_load_kW",
        "gross_load_kW",
        "pv_kW",
        "tap",
        "reward",
        "vmin",
        "vmax",
        "v2",
        "v113",
        "v123",
        "no_control_v2",
        "no_control_v113",
        "no_control_v123",
        *[f"CB_{n + 1}" for n in par.cb_bus],
        *[f"ESS_{n + 1}_kW" for n in par.ess_bus],
        *[f"E_after_{n + 1}_kWh" for n in par.ess_bus],
        *[f"Qpv_{n + 1}_kvar" for n in par.pv_bus],
    ]
    with (folder / (d.split + ".csv")).open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(fields)
        for t in range(SLOTS):
            b = t // FAST_PER_SLOW
            v = r["voltage"][t]
            w.writerow(
                [
                    t,
                    f"{t // 12:02d}:{(t % 12) * 5:02d}",
                    d.p[t].sum() * par.base,
                    payload["load_kw"][t],
                    payload["pv_kw"][t].sum(),
                    r["tap"][b],
                    r["reward"][t],
                    v.min(),
                    v.max(),
                    *v[[1, 112, 122]],
                    *base["voltage"][t, [1, 112, 122]],
                    *r["cb"][b],
                    *r["ess_kw"][t],
                    *r["energy_kwh"][t + 1],
                    *r["pv_kvar"][t],
                ]
            )


def evaluate(env, out, checkpoint="best", test_all=False, dest=None):
    out = Path(out)
    par = env.par
    policy, state = Policy.load(out / (checkpoint + ".pt"), env)
    record = {"episode": state["episode"], "seed": state["seed"], "validation": state["validation"]}
    dest = Path(dest) if dest is not None else out / ("eval_" + checkpoint)
    dest.mkdir(exist_ok=True, parents=True)
    groups = ["clear", "variable"] + (["other_test"] if test_all else [])
    sources = [src for name in groups for src in par.groups[name]]
    rows = []
    for src in sources:
        d = par.day(src)
        base = simulate(env, src)
        r = simulate(env, src, policy)
        verify_rollout(par, d, r)
        verify_rollout(par, d, base)
        m0, m1 = metrics(base), metrics(r)
        rows.append(
            dict(
                day0=src,
                split=d.split,
                rmse_drop_pct=100 * (1 - m1["rmse"] / m0["rmse"]),
                **{"baseline_" + k: v for k, v in m0.items()},
                **{"control_" + k: v for k, v in m1.items()},
            )
        )
        if d.split != "other_test":
            save_day(dest, par, d, base, r)
            print(
                f"{checkpoint} {d.split} (day {src}) | RMSE {m0['rmse']:.6f} -> {m1['rmse']:.6f},"
                f" violations {m0['violation_count']} -> {m1['violation_count']}",
                flush=True,
            )
    suffix = "all" if test_all else "examples"
    summary = {
        **record,
        "workbook_values": par.sha256,
        "flow": type(env.solver).__name__,
        **summarize(rows),
    }
    write_csv(dest / f"daily_{suffix}.csv", rows)
    (dest / f"metrics_{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(
        f"{out.name} {checkpoint} | {len(rows)} days, lower RMSE on {summary['days_improved']},"
        f" pooled reduction {summary['rmse_drop_pct']:.2f}%",
        flush=True,
    )
    return summary
