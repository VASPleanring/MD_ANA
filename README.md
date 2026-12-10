# MD_ANA — 聚合物/电解质分子动力学模拟与后处理分析工具

## ⚡ 最常用默认使用方式（3 步上手）

所有模拟（21 步平衡、零场成品 MD、外加电场 MD）与后处理分析参数均统一放在 **`config.yaml`** 中管理：

```bash
# 1. 进入你的体系目录，复制全局配置文件
cp /home03/alywin/CMC_XYZ_build/MD_ANA-main/config.yaml ./my_case.yaml

# 2. 按需修改 my_case.yaml（通常只需改 work_dir、input_xyz、gpu 和 stages 开关）
#    - 默认: equil=true, prod=true, analyze_prod=true, efield=false
#    - 若已有平衡结构（如 final_equilibrated.xyz），直接填 paths.work_dir 与 paths.input_xyz，
#      将 stages.equil 设为 false、stages.efield 设为 true 即可，bonds.json 会自动识别生成，
#      MD 结束后自动保存末帧快照（final_prod.xyz / final_efield.xyz）

# 3. 一键启动全流程（自动后台运行并写日志）
bash /home03/alywin/CMC_XYZ_build/MD_ANA-main/run_equil21_fast.sh my_case.yaml
```

常用单步快捷调用（无需改动 YAML 开关）：
```bash
# 仅预览将执行的全部命令（不实际运行）
bash /home03/alywin/CMC_XYZ_build/MD_ANA-main/run_equil21_fast.sh my_case.yaml --dry-run

# 已有 21 步平衡末帧，仅跑外加电场 MD + 漂移/迁移率自动分析
bash /home03/alywin/CMC_XYZ_build/MD_ANA-main/run_equil21_fast.sh my_case.yaml --only efield,analyze_efield

# 已有轨迹，仅跑后处理分析（自动输出 figures/、tables/、local_clusters/ 5Å PBC 局域结构、analysis_report.md 与 res.out）
/home03/alywin2/software/conda/cjh01/bin/python /home03/alywin/CMC_XYZ_build/MD_ANA-main/analyze_md.py \
  --traj prod_nvt_500ps/prod_traj.extxyz --outdir prod_nvt_500ps/analysis
```


> **详细图表生成逻辑、MSD 线性区判别规范、跨体系对比方法与数据合理性自检清单**，请参阅 [`ANALYSIS_GUIDE.md`](ANALYSIS_GUIDE.md)。

针对基于 ASE + MACE 的 21 步压缩/平衡与成品 MD 工作流（`equil21_fast.py` / `accel.py`）设计的模块化后处理与时间演化分析工具，适配含 `Mn` / `Li` / `Na` / `PF6⁻` / 聚合物基体的体系（如 `PSfinal_equilibrated.xyz`）。

## 核心分析功能

1. **能量与热力学演化 (`md_ana/energy.py`)**
   - 直接读取 `equil21_fast.py` 输出的 `timeseries.csv`（或轨迹帧内能量/晶胞信息）。
   - 计算势能（总能与单原子能）、温度、密度、压力、体积及键守卫最大比值 `bond_max_ratio` 的滑动平均与尾部线性漂移率，辅助判断体系是否收敛。
2. **Mn / Li 均方位移 (MSD) 与扩散动力学 (`md_ana/msd.py`)**
   - 支持恒容 NVT 与变胞 NPT 轨迹的分数坐标精确 PBC 解包裹，默认扣除体系质心漂移。
   - 基于 FFT 的 $O(T\log T)$ 多起点时间平均 MSD 计算，输出总 MSD 与各向分量。
   - 爱因斯坦关系线性拟合扩散系数 $D$（$\text{\AA}^2/\text{ps}$ 与 $\text{cm}^2/\text{s}$）、逐离子标准误、双对数扩散指数 $\beta = d\ln\text{MSD}/d\ln t$、滑动窗口有效扩散系数 $D_{\text{eff}}(t)$、非高斯参数 $\alpha_2(t)$、自 van Hove 分布 $G_s(r,t)$ 及 Nernst-Einstein 离子电导率估算。
3. **径向分布函数 (RDF) 与配位数分时段演化 (`md_ana/rdf.py`)**
   - 精确最小镜像（MIC）计算 `Mn-O`、`Mn-F`、`Mn-N`、`Li-O`、`Li-F`、`Li-N`、`Li-Li`、`Mn-Li` 等原子对的 $g(r)$ 与积分配位数 $CN(r)$。
   - 自动识别第一峰位 $r_{\text{peak}}$、第一谷位 $r_{\min}$ 及第一配位壳层配位数，并按时间分段输出 $g(r, t)$ 演化曲线。
4. **Mn / Li 停留时间与溶剂化壳层演化 (`md_ana/residence.py`)**
   - 计算间歇型 $C_I(t)$ 与连续型 $C_C(t)$（支持 `--grace-frames` 容忍热抖动）配位停留时间自相关函数。
   - KWW 拉伸指数拟合 $C(t) = \exp(-(t/\tau_{\text{KWW}})^\beta)$，给出平均弛豫时间 $\langle\tau\rangle$、数值积分时间 $\tau_{\text{int}}$、直接驻留时长统计与配体交换速率。
   - 沿时间追踪 $CN(t)$ 以及溶剂化构型比例演化（SSIP / CIP / AGG）。
5. **PBC 局域溶剂化结构抓取 (`md_ana/clusters.py`)**
   - 考虑三维周期性边界条件（最小镜像 MIC），默认抓取全部 `Mn` 周围 `5.0 Å` 与全部 `Li` 周围 `5.0 Å` 的局域团簇，默认开启完整分子提取（`whole_small_mol_max_atoms: 30`，≤30 原子分子如 `PF6-`/碳酸酯/小螯合剂 100% 完整并经共价键 BFS 解包裹不断键，高分子自动补全接触环与配位官能团；设 `-1` 可提取全部大分子），统一导出到 `<outdir>/local_clusters/`（含 `clusters_summary.csv` 清单）。
6. **一键输出报告、数据表与出版级图表 (`md_ana/plotting.py`, `md_ana/cli.py`)**
   - 自动生成 `analysis_report.md`、`summary.json`、`tables/*.csv` 与 `figures/*.png`。

## 目录结构

```text
MD_ANA/
├── equil21_fast.py             # 21 步压缩/平衡 MD 工作流 (ASE + MACE)
├── accel.py                    # 加速计算器与键守卫模块
├── PSfinal_equilibrated.xyz    # 示例平衡末帧结构 (1477 原子: Mn/Li/Na/PF6/聚合物)
├── analyze_md.py               # 顶层命令行分析入口
├── md_ana/                     # 后处理分析核心包
│   ├── io.py                   # 纯 NumPy extxyz 解析 + ASE .traj 兼容 + NPT PBC 解包裹
│   ├── energy.py               # 能量与热力学收敛分析
│   ├── msd.py                  # FFT MSD、扩散系数、D(t)、α2(t) 与 van Hove 分析
│   ├── rdf.py                  # RDF、积分配位数与分时段演化
│   ├── residence.py            # 停留时间 C_I(t)/C_C(t)、KWW 拟合与溶剂化构型演化
│   ├── plotting.py             # 多面板可视化绘图
│   └── cli.py                  # 命令行与 Markdown/JSON/CSV 报告生成
└── examples/
    └── test_synthetic_demo.py  # 基于 PSfinal_equilibrated.xyz 的端到端自检脚本
```

## 依赖环境

基础分析（含 `.xyz` / `.extxyz` 与 `timeseries.csv`）仅需：
```bash
pip install numpy scipy pandas matplotlib
```
如需直接读取 ASE `.traj` 文件，可额外安装 `ase`（`equil21_fast.py` 运行环境已自带）。

## 快速使用

### 1. 分析成品多帧轨迹 + `equil21_fast.py` 热力学日志
```bash
python analyze_md.py \
  --traj production.xyz \
  --timeseries 21step_out/timeseries.csv \
  --dt-frame-ps 1.0 \
  --species Mn,Li,Na \
  --outdir md_analysis_out
```

### 2. 直接分析 `equil21_fast.py` 输出目录（自动读取 `step_*.xyz` 与 `timeseries.csv`）
```bash
python analyze_md.py --traj 21step_out --outdir md_analysis_out
```

### 3. 对单帧结构做配位壳层与 RDF 静态表征（示例）
```bash
python analyze_md.py --traj PSfinal_equilibrated.xyz --outdir single_frame_out
```

### 4. 运行端到端自检测试
```bash
python examples/test_synthetic_demo.py
```


### 5. 从 21 步平衡末帧续跑成品 MD（导出多帧轨迹用于 MSD 与停留时间分析）
```bash
python run_prod_md.py \
  --equil-dir /path/to/21step_out \
  --outdir prod_nvt_500ps \
  --ensemble NVT --temp 298 --duration-ps 500 --dump-ps 0.5 --gpu 0
```
跑完后直接对 `prod_nvt_500ps/prod_traj.extxyz` 与 `prod_nvt_500ps/prod_timeseries.csv` 运行 `analyze_md.py`。

### 6. 一键导出目录诊断信息（便于反馈与排查）
```bash
python diagnose_dir.py /path/to/21step_out --out diagnostic_feedback.txt
```

## 常用参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--traj` | 必填 | 轨迹文件（`.xyz`/`.extxyz`/`.traj`）或 `equil21_fast.py` 输出目录 |
| `--timeseries` | `None` | `equil21_fast.py` 生成的 `timeseries.csv` 路径 |
| `--dt-frame-ps` | `1.0` | 相邻轨迹帧的时间间隔（ps，轨迹含时间戳时自动优先读取） |
| `--species` | `Mn,Li,Na` | 计算 MSD 与扩散系数的目标物种 |
| `--rdf-pairs` | `Mn-O,Mn-F,...` | 自定义 RDF 原子对 |
| `--residence-pairs` | `Mn-O,Mn-F,Mn-N,Li-O,Li-F,Li-N` | 停留时间分析的配位对 |
| `--cutoffs` | 自动取 RDF 第一谷 | 手动覆盖配位截断半径，如 `Mn-O:2.75,Li-O:2.65` |
| `--msd-fit-frac` | `0.2 0.7` | 爱因斯坦关系线性拟合区间比例 |
| `--grace-frames` | `1` | 连续停留时间允许短暂断开的帧数（过滤热振动） |
| `--time-blocks` | `4` | RDF 分时段演化的时间块数 |
| `--msd-windows` | `5` | 滑动窗口有效扩散系数 $D(t)$ 的窗口数 |


### 7. 外加恒定电场非平衡分子动力学（`run_efield_md.py`）的物理与高效实现方案

在机器学习势（MACE + GPUD3）框架下施加外电场（NEMD），核心通过零开销 ASE 约束 **`ElectricFieldBias`** 实现（取代外层 Calculator 包装），兼顾物理严谨性与接近零场 MD 的计算速度：

1. **电场强度与方向定义**
   - 支持通过模拟盒轴向电势差 `--voltage-V`（默认 `1.0 V`，自动按 $E = V / L_{\text{axis}}$ 换算为 V/Å；如 $L_z \approx 26.24\text{ Å}$ 时 $|E| \approx 0.0381\text{ V/Å} = 3.81\text{ MV/cm}$）或直接通过 `--efield`（V/Å）指定匀强场强。
   - 默认方向 `--axis=-z`（自上而下，正离子顺电场向 $-z$ 漂移）；支持 `--ramp-ps`（默认 `20 ps`）从 `0` 线性爬坡加载至目标场强，避免 $t=0$ 阶跃冲击。

2. **电荷分配方案（方案 A 为默认）**
   - **方案 A（`--charge-mode neutral`，推荐默认）**：给阳离子赋形式电荷（默认 `Li:+1, Na:+1, Mn:+2`），并基于共价半径拓扑自动识别体系中的游离阴离子（`PF6-`、`BF4-`、`FSI-`、`TFSI-` 等）及聚合物/螯合剂去质子化基团（`-COO-`、`-POx-`、`-SOx-`），严格保证体系总电荷 $\sum_i q_i = 0$。多原子阴离子/基团内部按**原子质量加权**分配电荷，使团簇各原子获得相同加速度，避免在共价键上引入虚假内部拉伸应力。
   - **电荷缩放因子（`--charge-scale`）**：默认 `1.0`；可设为 `0.8` 等有效电荷缩放系数以近似凝聚态电解质中的电子极化屏蔽效应。
   - **方案 B（`--charge-mode cations_balanced`，备选）**：仅给阳离子赋电，依靠下述净外力零化抵消质心漂移。

3. **力项处理（PBC 安全 + 零质心加速）**
   - 在基础势函数（`FastMACE + GPUD3 + BondGuard`）的原子受力 $\mathbf{F}_i^{\text{base}}$ 之上，叠加匀强静电力：
     $$\mathbf{F}_i^{\text{tot}} = \mathbf{F}_i^{\text{base}} + \mathbf{F}_i^{\text{ext}}, \qquad \mathbf{F}_i^{\text{ext}} = q_i \mathbf{E}(t) - \frac{m_i}{M_{\text{tot}}} \sum_j q_j \mathbf{E}(t)$$
   - ASE 单位制中 $1\text{ e} \times 1\text{ V/Å} = 1\text{ eV/Å}$，无需额外换算因子。
   - 第二项为质量加权净外力零化兜底，确保每一步严格满足 $\sum_i \mathbf{F}_i^{\text{ext}} = \mathbf{0}$（即使在浮点误差或方案 B 下也不会引起整个模拟盒质心加速漂移）。

4. **能量项与外力做功处理（周期性边界条件约束）**
   - **势能项不叠加 $-q_i \mathbf{E}\cdot\mathbf{r}_i$**：在三维周期性边界条件（3D PBC）下，原子坐标 $\mathbf{r}_i$ 跨越盒子边界折叠会产生 $\pm q_i E L$ 的非物理势能跳变，外匀强电场在 3D PBC 环面上本身是非保守外力场。因此 `ElectricFieldBias` 仅修正受力，保持输出势能 `energy = E_base`（纯 MACE + GPUD3 体系内能，不含虚假边界跳变，可直接用于能量平稳性监测）。
   - **外力做功单独路径积分记录**：每步沿最小镜像解包裹位移 $d\mathbf{r}_i^{\text{mic}}$ 累积外电场做功 $W_{\text{ext}}(t) = \sum \mathbf{F}_i^{\text{ext}} \cdot d\mathbf{r}_i^{\text{mic}}$，记录在 `efield_timeseries.csv` 的 `W_ext_eV` 列中；由此产生的焦耳热由低阻尼 Langevin NVT 控温器（推荐 `--friction 0.002~0.005 /fs`，既能及时散热又不过度阻尼离子漂移）耗散。

5. **高效实现细节（与零场 MD 基本等速）**
   - **零开销 `ElectricFieldBias` 约束**：启动时预计算单位外力矩阵 `f_ext_unit`（`N×3`），每步仅在 `adjust_forces()` 中执行一次原地加法 `forces += f_ext_unit * scale`（约 `3 μs/步`），且爬坡阶段仅更新标量 `scale`，**不调用 `calc.reset()`**，彻底消除重算 GPU 前向传播与外层 `atoms.copy()` 开销。
   - **低频观察器与 TF32 加速**：观察器按 `gcd(dump_steps, log_steps)` 触发而非每步回调，且 `float32` 默认开启 Ampere/Hopper **TF32**（`--no-tf32` 可关闭）。
   - **免依赖 `equil_outdir` 与末帧快照**：支持直接传入 `--input /path/to/struct.xyz`（或 `config.yaml` 中设置 `paths.work_dir` + `paths.input_xyz`），若未提供 `bonds.json` 则自动基于共价半径拓扑生成并保存到 `<outdir>/bonds.json`；`run_prod_md.py` 与 `run_efield_md.py` 结束后均自动保存末帧快照 `final_prod.xyz` / `final_efield.xyz`。

6. **快速调用与自动漂移/迁移率分析**
   ```bash
   # 推荐通过全局 config.yaml 启动（直接指定 work_dir + input_xyz，stages.equil: false, stages.efield: true）
   bash /path/to/MD_ANA-main/run_equil21_fast.sh efield_1V.yaml

   # 或单独运行（直接传 xyz，自动生成 bonds.json 并在结束时保存 final_efield.xyz）
   python run_efield_md.py \
     --input /path/to/final_equilibrated.xyz \
     --outdir efield_1V_500ps \
     --voltage-V 1.0 --axis=-z --ramp-ps 20 \
     --charge-mode neutral --charge-scale 1.0 \
     --temp 298 --duration-ps 500 --dump-ps 0.5 --friction 0.002 --gpu 0
   ```
   跑完后直接运行 `analyze_md.py` 会自动读取 `efield_meta.json`，生成 `07_efield_drift_mobility.png`、`tables/efield_drift.csv` 并在 `res.out` 中汇报各物种漂移位移 $\langle\Delta r_\parallel(t)\rangle$、漂移速度 $v_d$、电泳迁移率 $\mu = v_d / E$ 与信噪比 SNR。
