# MD_ANA 分析逻辑、图表生成原理与数据合理性判别指南

本文档系统说明 `MD_ANA` 后处理分析工具（`analyze_md.py`）中每一张图表的计算公式与生成逻辑、MSD 线性区判别的文献规范、跨体系对比分析方法，以及如何判断模拟与统计数据是否合理。

---

## 一、输出文件总览

运行 `analyze_md.py` 后，输出目录包含以下核心内容：

| 文件 / 目录 | 说明 |
|---|---|
| `res.out` | 关键指标汇总与数据合理性自动诊断报告（同时在终端屏幕打印） |
| `analysis_report.md` | 完整 Markdown 报告（含能量、NVT 平稳性、MSD、RDF、停留时间、化学配位转移与螯合剂锁定分析） |
| `summary.json` | 机器可读的结构化 JSON 指标汇总（便于批量脚本跨体系对比） |
| `tables/*.csv` | 各曲线原始数值表（`energy_timeseries.csv`, `msd_curves.csv`, `rdf_curves.csv`, `cn_evolution.csv`, `residence_acf.csv`, `coordination_groups.csv`） |
| `figures/01_energy_evolution.png` | 能量、温度及热力学量随时间演化图 |
| `figures/02_msd_diffusion.png` | 0–T 全滞后 MSD、双对数标度、局部斜率 $\beta(\Delta t)$ 线性区诊断与非高斯参数图 |
| `figures/03_rdf_cn.png` & `03b_rdf_time_evolution.png` | 径向分布函数 $g(r)$、累积配位数 $CN(r)$ 及分时段演化图 |
| `figures/04_residence_solvation.png` | 间歇/连续停留时间自相关 $C_I(t)$ / $C_C(t)$、配位数 $CN(t)$ 与 SSIP/CIP/AGG 构型演化图 |
| `figures/05_coordination_transfer.png` | Mn/Li 第一壳层化学官能团组成、Jaccard 壳层保留度 $J(t)$ 与 NVT 前后半段平稳性对比图 |
| `figures/06_chelator_mn_locking.png` | 含 N 螯合剂分子对 Mn 的配位齿数、Mn–螯合剂质心距及迁移率（被螯合 Mn / 游离 Mn / 螯合剂 COM / Li）对比图 |

---

## 二、核心概念辨析：MSD 中的“滞后时间 $\Delta t$”与“模拟时间 $t$”

在 MD 后处理中，一个最常见的误解是认为“只拟合 `0–250 ps`（或 `0–375 ps`）就丢弃了 `250–500 ps` 的轨迹数据”。**事实并非如此**：

1. **所有 0–500 ps 的 NVT 帧都被完整使用**：
   多时间原点平均（Multiple Time Origins，通过 FFT 精确计算）的定义为：
   $$\text{MSD}(\Delta t) = \frac{1}{N_{\text{ion}}(N_T - m)} \sum_{i=1}^{N_{\text{ion}}} \sum_{k=0}^{N_T - 1 - m} \left|\mathbf{r}_i(t_k + \Delta t) - \mathbf{r}_i(t_k)\right|^2$$
   其中 $\Delta t = m \cdot \delta t$ 是**时间间隔（滞后时间，lag time）**而非模拟时刻 $t$。例如在 500 ps 轨迹中计算 $\Delta t = 100\text{ ps}$ 的 MSD 时，程序对 $t_0 \in [0, 400]\text{ ps}$ 之间的**全部 800 个时间原点**取平均——250–500 ps 的所有原子位移都充分参与了统计。
2. **为什么尾部大滞后区（$\Delta t \to T$）噪声剧烈？**
   当 $\Delta t = 490\text{ ps}$ 时，500 ps 轨迹里只剩下 `10 ps` 的时间原点可以平均（$\Delta t = 500\text{ ps}$ 时仅剩 1 个原点），统计样本量骤降导致曲线末端剧烈抖动甚至反常飙升。
3. **国际文献与主流软件的标准做法**：
   - **Maginn 等人（2018, *Living Journal of Computational Molecular Science*, 1(1), 6324）**《平衡分子动力学计算输运性质最佳实践指南》明确指出：应使用全轨迹多时间原点计算 MSD，通过双对数图 $\ln\text{MSD}$ vs $\ln\Delta t$ 寻找斜率 $\beta \approx 1$ 的“中间线性区（middle linear regime）”进行 Einstein 拟合，并剔除高噪声的末端长滞后区。
   - **GROMACS `gmx msd`** 同样在全轨迹上做多时间原点平均（明确注明横轴为滞后时间而非模拟时刻），并采用按时间原点数量加权的最小二乘拟合。
4. **`MD_ANA` 的实现策略**：
   - **双端截断拟合（去头去尾）**：
     - **去掉前段 `0–0.10T`**（如 500 ps 跳过前 50 ps，可用 `--fit-min-lag-frac` 调整）：排除弹道区与笼内高频热振动/局域快松弛，避免把初始陡升误拟合为虚高的扩散系数。
     - **去掉尾段 `> 0.50T`**（如 500 ps 截断至 250 ps，可用 `--fit-max-lag-frac` 调整）：排除时间原点不足导致的随机飙升或下降噪尾。
   - **数据与绘图控制**：`msd_curves.csv` 仍完整保存 `0–T` 全部原始数据；`02_msd_diffusion.png` 默认展示统计可靠的 `0–0.5T` 区间并在 `0–0.1T` 加灰色屏蔽带标明排除前段（如需查看全段噪尾可传 `--plot-max-lag-frac 1.0`）。

---

## 三、每张图的生成逻辑与解读方法

### 1. `01_energy_evolution.png`（能量与热力学演化）
- **生成逻辑**：优先读取轨迹同目录的 `prod_timeseries.csv` / `timeseries.csv`；若缺失则回退读取轨迹每帧势能与温度。对恒定 NVT 体系自动隐藏无波动的平直密度/体积面板，并在标题注明固定 $\rho$ 与 $V$。
- **判读要点**：检查势能与温度是否围绕均值平稳振荡、无单调下降趋势；若加了 `--equil-skip-frac`，图中虚线标出正式统计起点。

### 2. `02_msd_diffusion.png`（MSD、线性区判别与扩散系数）
- **子图 (a) 线性 MSD 与 Einstein 拟合**：
  - 依据 3D Einstein 关系 $\text{MSD}(\Delta t) = 6 D \Delta t + c$ 拟合扩散系数 $D$（单位换算：$1\ \text{Å}^2/\text{ps} = 10^{-4}\ \text{cm}^2/\text{s}$）。
  - 同时叠加 **含 N 螯合剂质心（Chelator COM）** 的 MSD，直接对比螯合剂与 Mn/Li 的迁移快慢。
- **子图 (b) 双对数 MSD**：与参考虚线 `Slope = 1 (Fickian)` 对比，直观观察曲线斜率是否平行于 1。
- **子图 (c) 局部对数斜率 $\beta(\Delta t) = \frac{d\ln\text{MSD}}{d\ln\Delta t}$**：
  - **线性区判别核心依据**：绿色高亮带 `0.85–1.15` 为 Fickian 线性扩散区；`0.40–0.85` 为亚扩散（`subdiffusive`）；`< 0.40` 为溶剂化笼局域振动（`caged`）。
- **子图 (d) 非高斯参数 $\alpha_2(t) = \frac{3\langle r^4(t)\rangle}{5\langle r^2(t)\rangle^2} - 1$**：
  - $\alpha_2 \approx 0$ 表示均匀高斯扩散；出现明显正峰说明存在动力学异质性（少数离子发生跳跃，其余离子被困在笼内）。

### 3. `03_rdf_cn.png` & `03b_rdf_time_evolution.png`（径向分布函数与配位数）
- **生成逻辑**：采用最小镜像约定（MIC）统计各原子对距离直方图，计算 $g(r)$ 及球壳积分配位数 $CN(r) = 4\pi \rho_B \int_0^r g(r') r'^2 dr'$。自动识别第一峰 $r_{\text{peak}}$ 与第一谷 $r_{\text{min}}$（并自动作为停留时间分析的第一配位壳层截断半径）。
- **分时段演化 (`03b`)**：将轨迹均分为 4 段分别计算 $g(r)$；若 4 条曲线高度重合，说明局部配位结构已充分平衡。

### 4. `04_residence_solvation.png`（停留时间与溶剂化构型）
- **子图 (a) 间歇自相关 $C_I(t)$**：允许配体短暂离开后重新回到同一中心离子，反映溶剂化壳层的整体解离/扩散弛豫寿命 $\langle\tau_I\rangle$。
- **子图 (b) 连续自相关 $C_C(t)$**：一旦配体离开超过 `grace_frames`（默认 1 帧，用于滤除热抖动）即视为断开，反映单次配位键的连续寿命 $\langle\tau_C\rangle$。
- **KWW 拟合保护**：对衰减充分的曲线采用拉伸指数 $C(t)=\exp[-(t/\tau)^\beta]$ 拟合平均寿命 $\langle\tau\rangle = (\tau/\beta)\Gamma(1/\beta)$；若在 $0.5T$ 末端存活率仍 $C > 0.85$，自动标记为**锁定态 `> T_max`**，避免无意义的发散外推。
- **子图 (c)(d)**：各配位对 $CN(t)$ 及 SSIP（0 个 F）/ CIP+AGG（$\ge 1$ 个 F）随时间演化（叠加滑动均值消除千帧毛刺）。

### 5. `05_coordination_transfer.png`（化学官能团配位与转移演化）
- **生成逻辑**：自动从第 0 帧构建非金属共价键拓扑，识别出所有分子及官能团（如 `O(COO-)`, `O(carb C=O)`, `O(C-OH)`, `O(C-O-C)`, `F(PF6-)`, `N(CCC)` 等）。
- **子图 (a)(b)**：Mn 与 Li 周围各化学官能团配位数随时间演化，虚线标出 $T/2$ 分界。
- **子图 (c) Jaccard 壳层相似度 $J(t) = \frac{|S(0)\cap S(t)|}{|S(0)\cup S(t)|}$**：直接量化配位转移程度（$J \approx 1$ 表示壳层锁定未转移；$J$ 持续下降表示发生了真实配体替换）。
- **子图 (d) 前半段 vs 后半段对比**：直观检验 NVT 前后半段配位环境是否已趋于稳定。

### 6. `06_chelator_mn_locking.png`（含 N 螯合剂对 Mn 的锁定与自身迁移）
- **生成逻辑**：自动识别所有含 N 螯合剂分子（如 `C7H8N1O6`），重建完整分子并计算其去周期质心（COM）轨迹，同时追踪每个 Mn 离子与每个螯合剂分子的全部供体原子（N + O）配位齿数。
- **子图 (a)**：逐个 Mn 离子的螯合配位齿数随时间演化（单齿/双齿/四齿螯合）。
- **子图 (b)**：Mn 与其初始主螯合剂质心距 $|r_{\text{Mn}}(t) - r_{\text{Chel,COM}}(t)|$；若曲线平稳无阶跃，直接证明该螯合剂持续锁定 Mn、未发生解离或转移。
- **子图 (c)(d)**：将 **被螯合 Mn**、**未被螯合 Mn**、**螯合剂 COM（全部/结合态/游离态）**、**Li⁺** 的 MSD 与 RMSD 放在同一坐标系对比，直接回答“螯合剂自身迁移能力如何”及“是否有效限制了 Mn 移动”。

---

## 四、如何进行跨体系 / 跨条件对比分析

推荐直接对比不同体系的 `res.out` 与 `summary.json`，按以下 4 个维度展开：

1. **有无螯合剂（如 Base vs ADD01）对比**：
   - 看 `06_chelator_mn_locking.png` 与 `res.out` 第 5 节：被螯合 Mn 的 `RMSD@0.5T` 与 `D` 是否显著低于无添加剂体系或游离 Mn；初始螯合保留率是否接近 `100%`。
   - 看 `04_residence_solvation.png`：添加剂是否改变了 Li⁺ 的 `SSIP / CIP+AGG` 比例（如减少 `Li-F` 配对、促进 Li⁺ 解离）而不牺牲 Li⁺ 迁移率。
2. **前后半段平稳性对比（检验平衡是否充分）**：
   - 看 `res.out` 第 2 节与 `05_coordination_transfer.png` 子图 (d)：若前后半段能量差 $> 0.005\ \text{eV/atom}$ 或总 CN 漂移 $> 0.15$，使用 `--equil-skip-frac 0.3` 或 `0.5` 剔除前段弛豫后重新对比。
3. **不同温度（如 298 K vs 380 K vs 450 K）对比**：
   - 室温聚合物体系在 500 ps 内通常处于 `caged` 区；建议在 380–450 K 获得 $\beta \approx 1$ 的真实 Fickian $D(T)$，再按 Arrhenius 关系 $\ln D = \ln D_0 - E_a/(k_B T)$ 外推至 298 K 并提取迁移活化能 $E_a$。

---

## 五、数据合理性自检标准（绿灯 / 黄灯 / 红灯）

| 检查项 | 绿灯（数据合理可靠） | 黄灯（可用但需注明局限） | 红灯（数据异常，需排查模拟或参数） |
|---|---|---|---|
| **势能与温度** | 前后半段 $\|\Delta E/\text{atom}\| < 0.005\ \text{eV}$，$\|T - T_{\text{target}}\| < 5\ \text{K}$ | 势能轻微漂移（0.005–0.015 eV/atom），需跳过前段重算 | 势能持续大幅下降或突跳、温度失控、共价键断裂 |
| **MSD 扩散区** | 拟合区 $\beta \in [0.85, 1.15]$、$R^2 \ge 0.90$、$\text{RMSD} \ge 2\ \text{Å}$ | $\beta \in [0.40, 0.85]$（亚扩散）或 $\text{RMSD} < 1\ \text{Å}$（笼效应）：此时 $D$ 仅作表观上限 | 未去除质心漂移导致整体飘移、拟合落入 450–500 ps 单原点噪尾出现负斜率或虚高 $D$ |
| **RDF 结构** | 第一峰尖锐、第一谷明确、$g(r\to\infty)\to 1.0$、分时段曲线重合 | 第一谷较浅需手动指定 `--cutoffs` | $r < 1.2\ \text{Å}$ 出现异常重叠峰（结构碰撞/爆炸）或 $g(r)$ 远偏离 1 |
| **停留时间 $C(t)$** | 在 $0.5T$ 内衰减至 $< 0.5$，KWW 拟合 $R^2 > 0.95$ | $C(0.5T) > 0.85$（强配位锁定态）：应报告下界 `> 0.5T`，不可强行外推 | 滞后曲线在 $0.5T$ 前出现大幅反常回升，或帧间隔过大导致丢失快交换 |
| **帧数与时间戳** | 时间步均匀递增、无重复帧 | 存在重复第 0 帧（脚本已自动去重） | 帧数 $< 20$ 或总时长 $< 10\ \text{ps}$ 却试图拟合扩散系数 |
