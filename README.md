# Two-Stage Volt/VAR Control

[中文说明](README.zh-CN.md) · [Mathematical model](#mathematical-model) · [Reproduce the results](#reproduce-the-results) · [Daily metrics](runs/train_seed0/eval_all/daily_all.csv) · [Training log](runs/train_seed0/training.csv)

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

## Mathematical model

Each day has 48 half-hour blocks $T=1,\ldots,48$. Each block contains six slots $t=1,\ldots,6$ of duration $\Delta t=1/12\ \mathrm{h}$. Let $V_i(T,t)$ denote voltage magnitude at bus $i$ in p.u. The equations below suppress $(T,t)$ for quantities evaluated in the same slot.

The [slow agents](environment.py#L43) observe the mean net active demand at each bus over the block and hold their actions for six slots. At each slot, the [fast agents](environment.py#L80) observe voltage deviations scaled by 0.05 p.u. after applying the slow settings. A second power flow evaluates the battery and inverter dispatch and supplies the voltages used for the reward.

| Stage | Actor | Observation | Output |
| --- | --- | --- | --- |
| 30 min | On-load tap changer (OLTC) | 123 mean net loads + previous tap | 17 positions, −8 to +8 |
| 30 min | Capacitor banks (CB) | 123 mean net loads + 4 previous switch states | 16 patterns for 4 × 40 kvar |
| 5 min | Energy storage (ESS) | 123 voltage features + 4 energies and 8 bounds | 4 active-power commands, ±100 kW each |
| 5 min | PV inverters | 123 voltage features | 12 reactive-power commands, 3.8 MVA total rating |

### 1. On-load tap changer (OLTC)

The [tap position](OPFnew1.py#L228) $n_T$ sets the slack-bus voltage magnitude. The 17 positions span 0.95–1.05 p.u. in equal steps, with 1.0 p.u. at the neutral tap.

```math
\begin{aligned}
V_0(T) &= 1+n_T\,\frac{1.05-0.95}{8-(-8)}
       = 1+0.00625\,n_T && \text{(1a)} \\
n_T &\in \{-8,-7,\ldots,7,8\} && \text{(1b)}
\end{aligned}
```

### 2. Capacitor banks (CB)

Each bank injects its 40 kvar rating when $b_i(T)=1$ and zero when $b_i(T)=0$. The [capacitor agent](environment.py#L53) selects one of 16 patterns for the four switches.

```math
Q_i^{\mathrm{CB}}(T)=b_i(T)\,\bar Q_i^{\mathrm{CB}},
\qquad b_i(T)\in\{0,1\} \qquad \text{(2)}
```

### 3. PV inverters

The [solar profile](OPFnew1.py#L164) fixes active output $P_i^{\mathrm{PV}}$. As active output approaches the inverter rating $S_i^{\mathrm{PV}}$, less reactive capacity remains for voltage regulation. Positive actions inject reactive power and negative actions absorb it.

```math
\begin{aligned}
Q_i^{\mathrm{PV}} &= a_i^{\mathrm{PV}}\,\bar Q_i^{\mathrm{PV}},
\qquad a_i^{\mathrm{PV}}\in[-1,1] && \text{(3a)} \\
\bar Q_i^{\mathrm{PV}} &= \sqrt{\left(S_i^{\mathrm{PV}}\right)^2-
\left(P_i^{\mathrm{PV}}\right)^2} && \text{(3b)}
\end{aligned}
```

### 4. Energy storage systems (ESS)

Each battery can charge or discharge at up to 100 kW. It starts each day at 300 kWh within a 0–600 kWh range. Positive power charges the battery. The stored energy changes from $E_i$ to $E_i^+$ over a slot and carries over across block boundaries. The final energy is free at the end of the day.

```math
\begin{aligned}
E_i^{\min} &\le E_i \le E_i^{\max} && \text{(4a)} \\
P_i^{\mathrm{ESS}} &= a_i^{\mathrm{ESS}} P_i^{\max},
\qquad a_i^{\mathrm{ESS}}\in[-1,1] && \text{(4b)} \\
E_i^+ &= E_i+P_i^{\mathrm{ESS}}\,\Delta t && \text{(4c)}
\end{aligned}
```

The [environment](environment.py#L94) predicts the energy that would result from the requested normalized action $\hat a_i$ and limits the executed action to the available capacity. The [critic](maddpg2.py#L142) applies the same power bounds when evaluating battery actions.

```math
\hat E_i^+ = E_i+\hat a_i P_i^{\max}\Delta t,\qquad \hat a_i\in[-1,1]
```

```math
a_i^{\mathrm{ESS}} =
\begin{cases}
\dfrac{E_i^{\max}-E_i}{P_i^{\max}\Delta t} & \hat E_i^+ > E_i^{\max} \\[6pt]
\dfrac{E_i^{\min}-E_i}{P_i^{\max}\Delta t} & \hat E_i^+ < E_i^{\min} \\[6pt]
\hat a_i & \text{otherwise}
\end{cases}
\qquad \text{(4d)}
```

For example, a battery at 598 kWh would reach 606.33 kWh if it charged at 100 kW for five minutes. Only 2 kWh of headroom remains. Equation (4d) reduces the action to 0.24, so the battery charges at 24 kW and ends the slot at exactly 600 kWh.

### 5. Voltage control problem and branch flows

**Objective.** The four agents form a joint policy $\pi$ that seeks to minimize the expected daily sum of squared voltage deviations over load and PV scenarios. The set $\mathcal N$ contains all 123 buses. The feasible set $\mathcal F_{\mathrm{dev}}$ constrains the action sequence $\mathbf a$ and energy trajectory $\mathbf E$ through (1)–(4), the initial energy and the six-slot hold on slow actions.

```math
\begin{aligned}
\min_{\pi}\quad & \mathbb{E}\!\left[
\sum_{T=1}^{48}\sum_{t=1}^{6}\sum_{i\in\mathcal N}
\left(V_i(T,t)-1\right)^2\right] && \text{(5a)} \\
\text{s.t.}\quad &(\mathbf a,\mathbf E)\in\mathcal F_{\mathrm{dev}} && \text{(5b)}
\end{aligned}
```

**Radial AC power flow.** Equations (5c)–(5h) apply in every slot. Orient each branch from parent $i$ to child $j$ and let $\mathcal C(j)$ denote the children of $j$. The sending-end flows $P_{ij},Q_{ij}$ and the series resistance and reactance $r_{ij},x_{ij}$ are in per unit.

The branch equations use squared voltage magnitude $U_i=V_i^2$ and squared current magnitude $\ell_{ij}=|I_{ij}|^2$. The slack boundary is $U_0=V_0(T)^2$. Equation (5f) uses the sending-end voltage $U_i$.

```math
\begin{aligned}
P_{ij} &= p_j + \sum_{k\in\mathcal C(j)} P_{jk} + r_{ij}\ell_{ij} && \text{(5c)} \\
Q_{ij} &= q_j + \sum_{k\in\mathcal C(j)} Q_{jk} + x_{ij}\ell_{ij} && \text{(5d)} \\
U_j &= U_i-2(r_{ij}P_{ij}+x_{ij}Q_{ij})
+(r_{ij}^2+x_{ij}^2)\ell_{ij} && \text{(5e)} \\
P_{ij}^2+Q_{ij}^2 &= U_i\ell_{ij} && \text{(5f)}
\end{aligned}
```

**Net demand.** Positive demand means consumption. Superscript $\mathrm{L}$ denotes load, and terms for absent devices are zero. Dividing kW and kvar by $S_{\mathrm{base}}=100\ \mathrm{kVA}$ gives the per-unit demands $p_j,q_j$. Charging raises active demand, while inverter and capacitor injections reduce reactive demand.

```math
\begin{aligned}
p_j &= \frac{P_j^{\mathrm{L}}-P_j^{\mathrm{PV}}+P_j^{\mathrm{ESS}}}{S_{\mathrm{base}}} && \text{(5g)} \\[4pt]
q_j &= \frac{Q_j^{\mathrm{L}}-Q_j^{\mathrm{PV}}-Q_j^{\mathrm{CB}}}{S_{\mathrm{base}}} && \text{(5h)}
\end{aligned}
```

The [backward/forward sweep](OPFnew1.py#L180) solves the AC power flow for fixed controls. The optional [Gurobi implementation](gurobi_flow.py#L85) iterates the branch equations as an independent check. MADDPG learns the controls without a guarantee of global optimality.

### From voltage error to reward

The [rollout loop](maddpg2.py#L278) negates the per-slot squared error in (5a) to obtain the shared fast reward. The slow pair receives the sum of the six rewards in its block.

```math
r_{T,t}=-\sum_{i\in\mathcal N}\left(V_i(T,t)-1\right)^2,
\qquad R_T=\sum_{t=1}^{6}r_{T,t}
```

Summing the undiscounted block rewards over one day recovers the voltage RMSE reported by the [evaluator](evaluate.py#L56). The discount factor used in critic updates does not enter this metric.

```math
\mathrm{RMSE}_{\mathrm{day}}
=\sqrt{\frac{-\sum_{T=1}^{48}R_T}{48\cdot6\cdot123}}
```

## Learning and model selection

[Multi-agent deep deterministic policy gradient (MADDPG)](maddpg2.py) runs separately at each time scale. Each pair has two actors, two critics and one shared replay buffer. Each critic sees both agents’ observations and actions in its pair. Actors run independently at inference and use feeder-wide features.

- **Discrete actions** use hard Gumbel–Softmax during training and argmax at evaluation. **Continuous actions** use tanh outputs with decaying Gaussian exploration. The battery critic evaluates the same feasible power projection used by the environment.
- **Transitions** span real control boundaries. The trainer waits for the next slow decision before storing the last fast transition of a block. Both pairs stop bootstrapping at midnight.
- **Networks** use ReLU layers of width 90 and 22, Adam at 0.001, discount 0.99 and target update rate 0.005. Slow and fast replay capacities are 50 and 1,000, with batches of 10 and 64.
- **Selection** uses mean daily return over four validation days at episode 1 and every 10 episodes. Episode 60 scored highest in the 300-episode seed-0 run.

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

## Train a new policy

Use a new directory to keep the reference run intact. The second command resumes from `resume.pt` and extends the run to 400 total episodes.

```bash
python maddpg2.py --mode train --out runs/experiment --seed 0 --episodes 300 --eval-every 10
python maddpg2.py --mode train --out runs/experiment --seed 0 --episodes 400 --eval-every 10 --resume
```

Use `--train-only` to skip the final example evaluation. Resume with the same workbook, seed, solver, settings and validation schedule. The loader checks the fingerprint of the numeric workbook contents against the checkpoint.

## Feeder, data and verification

**Residential load and PV generation.** We used the **July 2011–June 2012** records from *Ausgrid Solar Home Electricity Data*. The dataset covers 300 households in and around Sydney, Australia. We interpolated the half-hourly load and PV generation profiles to **5-minute intervals** to match the fast control step, yielding 288 time steps per day. [Ratnam et al.](https://doi.org/10.1080/14786451.2015.1100196) describe the original dataset.

[123nodedata2.xlsx](data/123nodedata2.xlsx) defines the network and 109 daily profiles in seven sheets. `Line`, `Bus` and `Sub` specify 122 branches, 123 buses and a 100 kVA / 4.16 kV base. `Gen`, `CBs` and `Store` describe the devices. `Day` assigns 10 days to training, 4 to validation and 95 to testing. Test day IDs run from 270 to 364, including clear day 275 and variable day 271. All inverters share one normalized PV profile.

| Component | Role |
| --- | --- |
| [OPFnew1.py](OPFnew1.py) | Validates the workbook and solves a balanced single-phase AC feeder with series impedances using backward/forward sweeps. |
| [evaluate.py](evaluate.py) | Checks trajectory dimensions, finite values, energy balance, device limits and rewards before exporting metrics. |
| [gurobi_flow.py](gurobi_flow.py) | Cross-checks fixed controls through iterated branch-flow equations. Optional `--flow gurobi` requires `gurobipy` and a working license. |
| [misc.py](misc.py) | Sets seeds and implements discrete sampling and target-network updates. |
| [docs/plot_results.py](docs/plot_results.py) | Regenerates the figure from the archived daily CSV with `python docs/plot_results.py` after installing Matplotlib. |
