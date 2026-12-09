# MD_ANA — 聚合物/电解质分子动力学模拟与后处理分析工具

## ⚡ 最常用默认使用方式（3 步上手）

所有模拟（21 步平衡、零场成品 MD、外加电场 MD）与后处理分析参数均统一放在 **`config.yaml`** 中管理：

```bash
# 1. 进入你的体系目录，复制全局配置文件
cp /home03/alywin/CMC_XYZ_build/MD_ANA-main/config.yaml ./my_case.yaml

# 2. 按需修改 my_case.yaml（通常只需改 input_xyz、gpu 和 stages 开关）
#    - 默认: equil=true, prod=true, analyze_prod=true, efield=false
#    - 若要加跑外加电场 MD，将 stages.efield 改为 true（默认 1.0 V, -z 方向, 方案 A 自动电中性）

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


### 7. 外加恒定电场非平衡分子动力学（`run_efield_md.py`）与漂移/迁移率分析
```bash
python run_efield_md.py \
  --equil-dir /path/to/21step_out \
  --outdir efield_1V_500ps \
  --voltage-V 1.0 --axis -z \
  --charge-mode neutral --charge-scale 1.0 \
  --temp 298 --duration-ps 500 --dump-ps 0.5 --gpu 0
```
- **电荷分配**：默认 `--charge-mode neutral`（方案 A）给 `Li:+1, Na:+1, Mn:+2` 赋正电荷，并基于共价拓扑自动识别 `PF6-`、羧酸根 `-COO-`、膦酸/磷酸根 `-POx-` 等阴离子基团保持严格电中性（$\sum q_i = 0$）；可通过 `--charge-scale 0.8` 启用有效电荷缩放因子近似电子极化屏蔽。
- **自动后处理**：跑完后直接运行 `python analyze_md.py --traj efield_1V_500ps/efield_traj.extxyz --outdir efield_1V_500ps/analysis`，脚本会自动读取同目录 `efield_meta.json`，生成 `07_efield_drift_mobility.png`、`tables/efield_drift.csv` 并在 `res.out` 中汇报各物种的漂移位移 $\langle\Delta r_\parallel(t)\rangle$、漂移速度 $v_d$、电泳迁移率 $\mu$ 与信噪比 SNR。
