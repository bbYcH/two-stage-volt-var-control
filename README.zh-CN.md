# 两阶段配电网电压与无功控制

[English](README.md) · [数学建模](#数学建模) · [复现实验](#复现实验) · [逐日指标](runs/train_seed0/eval_all/daily_all.csv) · [训练记录](runs/train_seed0/training.csv)

在重构的 **123 节点径向配电网**上，4 个 MADDPG 智能体按设备响应速度分成两组。每 30 分钟，慢层决定有载调压变压器的档位和电容器组的投切状态。在这半小时内，快层每 5 分钟调节一次储能有功和光伏逆变器无功，共执行 6 次。两层都以减小节点电压相对 1.0 p.u. 的偏差为目标。

## 95 个独立测试日的结果

使用仓库中的[模型权重](runs/train_seed0/best.pt)，95 个测试日的电压均方根误差（RMSE）逐日均有下降。合并所有节点和时刻后，**RMSE 降低了 82.01%**。无控制时有 87 天出现欠电压，控制后所有采样点都在 0.95–1.05 p.u. 内。

![横轴为原始日编号，橙色为无控制，绿色为两阶段控制。上图为逐日电压 RMSE，下图为每日最低电压，虚线标出 0.95 p.u. 下限。](docs/held-out-days.png)

| 指标 | 无控制 | 两阶段 MADDPG |
| --- | ---: | ---: |
| 电压 RMSE（p.u.） | 0.028622 | **0.005149** |
| 电压平均绝对误差（p.u.） | 0.022752 | **0.004165** |
| 最低 / 最高电压（p.u.） | 0.88759 / 1.02030 | 0.98224 / 1.01901 |
| 越限采样点数及占比 | 275,356（8.18%） | **0（0.00%）** |
| 储能日均充放电总量（kWh） | 0 | 2,626.09 |
| 日末储能总电量的均值（kWh） | 1,200 | 1,106.05 |

**对照条件**　两组共用相同的负荷和光伏有功曲线。无控制组的变压器档位置零，电容器全部断开，储能有功与逆变器无功均为零。合并 RMSE 先汇总 95 × 288 × 123 = 3,365,280 个节点时刻的电压偏差平方，再对均值开方。[指标汇总](runs/train_seed0/eval_all/metrics_all.json)另列了逐日 RMSE 的算术平均值。

**解释范围**　结果来自单个随机种子和一条仿真馈线。慢层直接使用当前半小时内 6 个采样点的净负荷均值，在线运行需要相应预测。储能每日重置，奖励未计入设备切换及电池循环成本，也未约束日末电量。电压上下限用于事后统计，零越限只描述本次测试表现。

## 数学建模

一天划分为 48 个半小时段 $T=1,\ldots,48$。每段包含 6 个快控制时隙 $t=1,\ldots,6$，步长 $\Delta t=1/12\ \mathrm{h}$。以下用 $V_i(T,t)$ 表示节点 $i$ 的电压幅值（p.u.）。为便于阅读，同一时隙内的公式省略 $(T,t)$，仅保留慢层动作的时段下标。

[慢层](environment.py#L43)根据各节点在当前半小时内的平均净有功负荷选择档位和投切组合，随后保持 6 步。[快层](environment.py#L80)每步先用这组慢层动作计算潮流，将调节前的电压偏差除以 0.05 作为输入。储能和逆变器执行动作后，环境再次计算潮流，用调节后的电压计算奖励。

| 时间尺度 | 智能体 | 观测量 | 动作 |
| --- | --- | --- | --- |
| 30 分钟 | 有载调压变压器（OLTC） | 123 个节点的平均净有功负荷及上一档位 | −8 至 +8，共 17 档 |
| 30 分钟 | 电容器组（CB） | 123 个节点的平均净有功负荷及上一时段的 4 个开关状态 | 4 组 40 kvar 电容器，共 16 种组合 |
| 5 分钟 | 储能（ESS） | 123 个电压特征、4 个电量和 8 个电量边界 | 4 台储能的有功功率，每台 ±100 kW |
| 5 分钟 | 光伏逆变器（PV） | 123 个电压特征 | 12 路无功功率，总额定容量 3.8 MVA |

### 1. 有载调压变压器（OLTC）

[分接头档位](OPFnew1.py#L228) $n_T$ 决定平衡节点的电压幅值。17 个档位等间隔覆盖 0.95–1.05 p.u.，零档对应 1.0 p.u.。

```math
\begin{aligned}
V_0(T) &= 1+n_T\,\frac{1.05-0.95}{8-(-8)}
       = 1+0.00625\,n_T && \text{(1a)} \\
n_T &\in \{-8,-7,\ldots,7,8\} && \text{(1b)}
\end{aligned}
```

### 2. 电容器组（CB）

每组电容器的额定无功为 40 kvar。 $b_i(T)=1$ 表示投入， $b_i(T)=0$ 表示切除。[电容器智能体](environment.py#L53)在 16 种组合中选择一种，同时控制 4 个开关。

```math
Q_i^{\mathrm{CB}}(T)=b_i(T)\,\bar Q_i^{\mathrm{CB}},
\qquad b_i(T)\in\{0,1\} \qquad \text{(2)}
```

### 3. 光伏逆变器（PV）

[光伏曲线](OPFnew1.py#L164)给出当前有功出力 $P_i^{\mathrm{PV}}$。在额定视在功率 $S_i^{\mathrm{PV}}$ 固定时，有功出力越高，可用于调压的无功容量越小。动作取正表示向电网注入无功，取负表示吸收无功。

```math
\begin{aligned}
Q_i^{\mathrm{PV}} &= a_i^{\mathrm{PV}}\,\bar Q_i^{\mathrm{PV}},
\qquad a_i^{\mathrm{PV}}\in[-1,1] && \text{(3a)} \\
\bar Q_i^{\mathrm{PV}} &= \sqrt{\left(S_i^{\mathrm{PV}}\right)^2-
\left(P_i^{\mathrm{PV}}\right)^2} && \text{(3b)}
\end{aligned}
```

### 4. 储能系统（ESS）

每台储能的充放电功率上限为 100 kW，电量范围为 0–600 kWh，日初电量为 300 kWh。充电功率取正，放电取负。 $E_i$ 和 $E_i^+$ 分别为时隙开始和结束时的电量。段末电量传递到下一时段，日末不要求回到初值。

```math
\begin{aligned}
E_i^{\min} &\le E_i \le E_i^{\max} && \text{(4a)} \\
P_i^{\mathrm{ESS}} &= a_i^{\mathrm{ESS}} P_i^{\max},
\qquad a_i^{\mathrm{ESS}}\in[-1,1] && \text{(4b)} \\
E_i^+ &= E_i+P_i^{\mathrm{ESS}}\,\Delta t && \text{(4c)}
\end{aligned}
```

[环境](environment.py#L94)先根据策略请求的归一化动作 $\hat a_i$ 预测下一步电量，再按剩余容量修正动作。[价值网络](maddpg2.py#L142)也按相同的功率边界评估动作。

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

例如，电量为 598 kWh 时，若请求以 100 kW 充电 5 分钟，电量将达到 606.33 kWh。此时只剩 2 kWh 可充，式（4d）将动作修正为 0.24，实际充电功率为 24 kW，时隙结束时恰好达到 600 kWh。

### 5. 最优电压控制与支路潮流

**控制目标**　四个智能体组成联合策略 $\pi$。目标是最小化不同负荷与光伏场景下的期望日累计电压偏差平方和。节点集合 $\mathcal N$ 包含全部 123 个节点。 $\mathcal F_{\mathrm{dev}}$ 由式（1）–（4）、初始电量及慢层动作保持条件定义，约束动作序列 $\mathbf a$ 和电量轨迹 $\mathbf E$。

```math
\begin{aligned}
\min_{\pi}\quad & \mathbb{E}\!\left[
\sum_{T=1}^{48}\sum_{t=1}^{6}\sum_{i\in\mathcal N}
\left(V_i(T,t)-1\right)^2\right] && \text{(5a)} \\
\text{s.t.}\quad &(\mathbf a,\mathbf E)\in\mathcal F_{\mathrm{dev}} && \text{(5b)}
\end{aligned}
```

**径向交流潮流**　每个时隙还须满足式（5c）–（5h）。对由上游节点 $i$ 指向下游节点 $j$ 的支路， $\mathcal C(j)$ 为 $j$ 的子节点集合。 $P_{ij},Q_{ij}$ 为支路首端有功和无功， $r_{ij},x_{ij}$ 为支路电阻和电抗，均采用标幺值。

潮流方程使用电压幅值平方 $U_i=V_i^2$ 和电流幅值平方 $\ell_{ij}=|I_{ij}|^2$。根节点边界为 $U_0=V_0(T)^2$。式（5f）使用支路首端的 $U_i$。

```math
\begin{aligned}
P_{ij} &= p_j + \sum_{k\in\mathcal C(j)} P_{jk} + r_{ij}\ell_{ij} && \text{(5c)} \\
Q_{ij} &= q_j + \sum_{k\in\mathcal C(j)} Q_{jk} + x_{ij}\ell_{ij} && \text{(5d)} \\
U_j &= U_i-2(r_{ij}P_{ij}+x_{ij}Q_{ij})
+(r_{ij}^2+x_{ij}^2)\ell_{ij} && \text{(5e)} \\
P_{ij}^2+Q_{ij}^2 &= U_i\ell_{ij} && \text{(5f)}
\end{aligned}
```

**节点净负荷**　以用电为正。节点负荷用上标 $\mathrm{L}$ 表示，未安装的设备对应功率取零。有功（kW）和无功（kvar）除以基准容量 $S_{\mathrm{base}}=100\ \mathrm{kVA}$，得到标幺净负荷 $p_j,q_j$。储能充电增加有功需求，光伏无功注入和电容器投入降低无功需求。

```math
\begin{aligned}
p_j &= \frac{P_j^{\mathrm{L}}-P_j^{\mathrm{PV}}+P_j^{\mathrm{ESS}}}{S_{\mathrm{base}}} && \text{(5g)} \\[4pt]
q_j &= \frac{Q_j^{\mathrm{L}}-Q_j^{\mathrm{PV}}-Q_j^{\mathrm{CB}}}{S_{\mathrm{base}}} && \text{(5h)}
\end{aligned}
```

默认的[前推回代法](OPFnew1.py#L180)计算给定动作下的交流潮流。可选的 [Gurobi 实现](gurobi_flow.py#L85)通过迭代求解支路方程复核潮流。设备动作由 MADDPG 给出，训练结果没有全局最优性保证。

### 从目标函数到训练奖励

[仿真循环](maddpg2.py#L278)将式（5a）中每个时隙的电压偏差平方和取负，作为两个快层智能体的共享奖励。慢层智能体共享本时段内 6 步奖励之和。

```math
r_{T,t}=-\sum_{i\in\mathcal N}\left(V_i(T,t)-1\right)^2,
\qquad R_T=\sum_{t=1}^{6}r_{T,t}
```

对同一天的完整轨迹，用未折扣的慢层奖励就能还原[评估脚本](evaluate.py#L56)报告的电压 RMSE。训练中用于更新价值网络的折扣因子不参与该指标计算。

```math
\mathrm{RMSE}_{\mathrm{day}}
=\sqrt{\frac{-\sum_{T=1}^{48}R_T}{48\cdot6\cdot123}}
```

## 多智能体训练与选模

[训练脚本](maddpg2.py)为两个时间尺度各建立一组 MADDPG。每组包含两个独立的策略网络、两个价值网络和一个共享经验回放池。每个价值网络使用同组智能体的联合观测和动作。推理时，各策略独立输出动作，输入仍依赖全网信息。

- **动作采样**　慢层训练时用硬 Gumbel–Softmax，评估时取最大得分对应的动作。快层用 tanh 并在训练时加入衰减的高斯噪声。储能价值网络与仿真环境采用一致的功率可行域。
- **跨时段衔接**　每个半小时的最后一条快层经验等到下一次慢层决策完成后再写入，以便使用真实的下一步观测。日末两层都停止自举。
- **网络配置**　两层 ReLU 隐藏层宽度为 90、22。Adam 学习率 0.001，折扣因子 0.99，目标网络软更新系数 0.005。慢层和快层回放池容量分别为 50、1,000，批量大小分别为 10、64。
- **模型选择**　使用 4 个验证日的平均日回报，从第 1 回合和之后每 10 回合的候选模型中选取最高分。种子 0 的 300 回合训练在第 60 回合得到最佳验证分数。

## 复现实验

建议在独立的 Python 3.12 环境中用 CPU 运行。[依赖清单](requirements.txt)对应本次评估环境，原始训练的版本及参数见 [settings.json](runs/train_seed0/settings.json)。

```bash
git clone https://github.com/bbYcH/two-stage-volt-var-control.git
cd two-stage-volt-var-control
python -m pip install -r requirements.txt
python maddpg2.py --mode test --out runs/train_seed0 --checkpoint best --test-all --eval-out runs/reproduced
```

使用默认交流潮流求解器时，终端末行应为

```text
train_seed0 best | 95 days, lower RMSE on 95, pooled reduction 82.01%
```

- 复算结果写入 `runs/reproduced/`。可将 `metrics_all.json` 和 `daily_all.csv` 与[完整测试记录](runs/train_seed0/eval_all)比对。不同设备的推理耗时会有差异。
- 去掉 `--test-all` 可快速测试晴天（编号 275）和光伏波动日（编号 271）。[原始示例](runs/train_seed0/eval_best)保存了两天各 288 步的控制轨迹。NPZ 电压矩阵按“时刻 × 节点”排列，MAT 文件按“节点 × 时刻”排列。
- 显式指定 `--out runs/train_seed0`。测试模式默认会加载 `runs/seed0` 中的另一份权重。将 `--eval-out` 指向新目录可保留已有导出文件。

## 训练与续训

用新目录保存实验结果。第二条命令从 `resume.pt` 恢复，将总训练回合数增加至 400。

```bash
python maddpg2.py --mode train --out runs/experiment --seed 0 --episodes 300 --eval-every 10
python maddpg2.py --mode train --out runs/experiment --seed 0 --episodes 400 --eval-every 10 --resume
```

可加入 `--train-only` 跳过训练后的示例评估。续训时需保持工作簿、随机种子、求解器、训练参数和验证间隔一致。程序加载权重时会校验工作簿数值内容的指纹。

## 数据与校验

**住宅负荷与光伏发电数据**　项目采用 *Ausgrid Solar Home Electricity Data* 中 **2011 年 7 月至 2012 年 6 月** 的记录，覆盖澳大利亚悉尼及周边地区的 300 户住宅。原始数据每 30 分钟采集一次。为匹配快层控制步长，项目将负荷和光伏发电曲线插值至 **5 分钟** 分辨率，每天共 288 个时隙。原始数据集详见 [Ratnam 等人的论文](https://doi.org/10.1080/14786451.2015.1100196)。

[数据工作簿](data/123nodedata2.xlsx)共 7 张表。`Line`、`Bus` 和 `Sub` 定义 122 条支路、123 个节点和 100 kVA / 4.16 kV 基准值。`Gen`、`CBs` 和 `Store` 定义设备参数，12 台逆变器共用一条归一化光伏曲线。`Day` 将 109 天分成 10 个训练日、4 个验证日和 95 个测试日，测试日编号为 270–364。

| 文件 | 功能 |
| --- | --- |
| [OPFnew1.py](OPFnew1.py) | 校验工作簿，对仅含串联阻抗的平衡单相等值馈线执行前推回代交流潮流计算。 |
| [evaluate.py](evaluate.py) | 导出结果前校验轨迹维度、数值有效性、储能平衡、设备约束与奖励。 |
| [gurobi_flow.py](gurobi_flow.py) | 对固定动作迭代求解支路潮流方程，供独立复核。可选的 `--flow gurobi` 需要 `gurobipy` 与可用许可。 |
| [misc.py](misc.py) | 设置随机种子，完成离散动作采样和目标网络软更新。 |
| [docs/plot_results.py](docs/plot_results.py) | 安装 Matplotlib 后，运行 `python docs/plot_results.py` 可由逐日 CSV 重新生成上图。 |
