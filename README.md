# Two-Stage Volt/VAR Control

[中文说明](README.zh-CN.md) · [Reproduce the results](#reproduce-the-results) · [Daily metrics](runs/train_seed0/eval_all/daily_all.csv) · [Training log](runs/train_seed0/training.csv)

**Four MADDPG agents** coordinate voltage regulation on a reconstructed **123-bus radial feeder**. Every 30 minutes, two agents set the transformer tap and capacitor banks. With those settings held fixed, two more agents dispatch battery active power and PV inverter reactive power every 5 minutes. Both stages minimize voltage deviations from 1.0 p.u.

## Results on 95 held-out days

The supplied [checkpoint](runs/train_seed0/best.pt) reduced pooled voltage RMSE by **82.01%** in simulation. It lowered daily RMSE on **95 of 95 days**. The uncontrolled feeder crossed the lower voltage limit on 87 days. All controlled samples stayed within the evaluation band.

![Daily voltage RMSE and daily minimum voltage for source days 270 to 364. The controlled minimum stays above 0.98 p.u. throughout.](docs/held-out-days.png)

| Metric | No control | Two-stage MADDPG |
| --- | ---: | ---: |
| Voltage RMSE (p.u.) | 0.028622 | **0.005149** |
| Mean absolute error (p.u.) | 0.022752 | **0.004165** |
| Minimum / maximum voltage (p.u.) | 0.88759 / 1.02030 | 0.98224 / 1.01901 |
| Samples outside 0.95–1.05 p.u. | 275,356 (8.18%) | **0 (0.00%)** |
| Mean daily battery throughput (kWh) | 0 | 2,626.09 |
| Mean aggregate battery energy at day end (kWh) | 1,200 | 1,106.05 |

**Comparison protocol.** Both cases use identical load and PV active-power profiles. The baseline fixes the tap at zero, leaves all capacitors off, and sets battery power and inverter reactive power to zero. RMSE pools all 95 × 288 × 123 = 3,365,280 bus-time samples relative to 1.0 p.u. The [summary](runs/train_seed0/eval_all/metrics_all.json) also reports mean daily RMSE, which weights daily errors after taking the square root.

**Scope.** These results describe one seed and one simulated feeder. The slow agents observe the mean net demand of the upcoming six slots, computed from the recorded profiles. Online operation would require a forecast. Batteries reset each day, and the reward has no switching cost, cycling cost or terminal energy target. The observed voltage range is an empirical result, with no hard voltage guarantee.

## Reproduce the results

Use Python 3.12 in a fresh environment. The commands below run on CPU with the supplied weights. [requirements.txt](requirements.txt) pins the packages used for this evaluation. The original training versions are recorded in [settings.json](runs/train_seed0/settings.json).

```bash
git clone https://github.com/bbYcH/two-stage-volt-var-control.git
cd two-stage-volt-var-control
python -m pip install -r requirements.txt
python maddpg2.py --mode test --out runs/train_seed0 --checkpoint best --test-all --eval-out runs/reproduced
```

Expected summary with the default AC solver

```text
train_seed0 best | 95 days, lower RMSE on 95, pooled reduction 82.01%
```

- Compare `runs/reproduced/metrics_all.json` and `daily_all.csv` with the [reference export](runs/train_seed0/eval_all). Inference timings depend on the machine.
- Omit `--test-all` to run only the clear and variable days. The [archived examples](runs/train_seed0/eval_best) contain 288-step traces for each day. Voltage matrices use time × bus in NPZ and bus × time in MAT.
- Keep `--out runs/train_seed0` explicit. Test mode otherwise loads a different checkpoint from `runs/seed0`. Use a fresh `--eval-out` to preserve prior exports.

## Control model

The [environment](environment.py) advances through 48 half-hour blocks per episode. Within each block, the solver first computes voltages under the selected tap and capacitor states. The fast agents observe these voltages, apply a feasible dispatch, then receive a reward from a second power flow. This sequence repeats for all six slots.

| Stage | Actor | Observation | Output |
| --- | --- | --- | --- |
| 30 min | On-load tap changer (OLTC) | 123 mean net loads + previous tap | 17 positions, −8 to +8 |
| 30 min | Capacitor banks (CB) | 123 mean net loads + 4 previous switch states | 16 patterns for 4 × 40 kvar |
| 5 min | Energy storage (ESS) | 123 voltage features + 4 energies and 8 bounds | 4 active-power commands, ±100 kW each |
| 5 min | PV inverters | 123 voltage features | 12 reactive-power commands, 3.8 MVA total rating |

The slack voltage changes by 0.00625 p.u. per tap. Fast observations scale the pre-dispatch deviation by 0.05 p.u. Each battery starts at 300 kWh with a 0–600 kWh range. Positive battery power charges the device. The environment clips energy to its bounds and recovers the executed power from the energy change. Each inverter uses only the reactive capability left by its active output.

$$
E_{j,t+1}=E_{j,t}+P^{\mathrm{ESS}}_{j,t}\Delta t,\qquad
\Delta t=\tfrac{1}{12}\,\mathrm{h},\qquad
\left(P^{\mathrm{PV}}_{j,t}\right)^2+\left(Q^{\mathrm{PV}}_{j,t}\right)^2\le S_j^2
$$

Both fast agents share the negative squared voltage error. The slow agents receive its sum over the block, so both time scales optimize the same voltage target.

$$
r_t=-\sum_{i=1}^{123}\left(|V_{i,t}|-1\right)^2,\qquad
R_k=\sum_{s=0}^{5}r_{6k+s}
$$

### Learning and model selection

[Multi-agent deep deterministic policy gradient (MADDPG)](maddpg2.py) runs separately at each time scale. Each pair has two actors, two critics and one shared replay buffer. Each critic sees both agents’ observations and actions in its pair. Actors run independently at inference and use feeder-wide features.

- **Discrete actions** use hard Gumbel–Softmax during training and argmax at evaluation. **Continuous actions** use tanh outputs with decaying Gaussian exploration. The battery critic evaluates the same feasible power projection used by the environment.
- **Transitions** span real control boundaries. The trainer waits for the next slow decision before storing the last fast transition of a block. Both pairs stop bootstrapping at midnight.
- **Networks** use ReLU layers of width 90 and 22, Adam at 0.001, discount 0.99 and target update rate 0.005. Slow and fast replay capacities are 50 and 1,000, with batches of 10 and 64.
- **Selection** uses mean daily return over four validation days at episode 1 and every 10 episodes. Episode 60 scored highest in the 300-episode seed-0 run.

## Train a new policy

Use a new directory to keep the reference run intact. The second command resumes from `resume.pt` and extends the run to 400 total episodes.

```bash
python maddpg2.py --mode train --out runs/experiment --seed 0 --episodes 300 --eval-every 10
python maddpg2.py --mode train --out runs/experiment --seed 0 --episodes 400 --eval-every 10 --resume
```

Use `--train-only` to skip the final example evaluation. Resume with the same workbook, seed, solver, settings and validation schedule. The loader checks the fingerprint of the numeric workbook contents against the checkpoint.

## Feeder, data and verification

[123nodedata2.xlsx](data/123nodedata2.xlsx) defines the network and 109 daily profiles in seven sheets. `Line`, `Bus` and `Sub` specify 122 branches, 123 buses and a 100 kVA / 4.16 kV base. `Gen`, `CBs` and `Store` describe the devices. `Day` assigns 10 days to training, 4 to validation and 95 to testing. Test day IDs run from 270 to 364, including clear day 275 and variable day 271. All inverters share one normalized PV profile.

| Component | Role |
| --- | --- |
| [OPFnew1.py](OPFnew1.py) | Validates the workbook and solves a balanced single-phase AC feeder with series impedances using backward/forward sweeps. |
| [evaluate.py](evaluate.py) | Checks trajectory dimensions, finite values, energy balance, device limits and rewards before exporting metrics. |
| [gurobi_flow.py](gurobi_flow.py) | Cross-checks fixed controls through iterated branch-flow equations. Optional `--flow gurobi` requires `gurobipy` and a working license. |
| [misc.py](misc.py) | Sets seeds and implements discrete sampling and target-network updates. |
| [docs/plot_results.py](docs/plot_results.py) | Regenerates the figure from the archived daily CSV with `python docs/plot_results.py` after installing Matplotlib. |
