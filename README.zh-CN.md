# aanm-torch

**简体中文** | [English](README.md)

[![PyPI](https://img.shields.io/pypi/v/aanm-torch.svg)](https://pypi.org/project/aanm-torch/) [![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](LICENSE)

**aanm-torch** 是用 **PyTorch** 重写的**各向异性网络模型(ANM)**与**正则模式分析(NMA)**工具包。核心是 ProDy **自适应 ANM**(AANM,`calcAdaptiveANM`)形变管线的忠实移植:给定同一蛋白或核酸的两个构象,沿最软的集体模式把一个形变到另一个,把构象转变路径或 morph 轨迹写成多模型 PDB。支持蛋白质、DNA/RNA 及混合复合物,靠稀疏特征求解做到约 **2 万个残基**,可在 CUDA、Apple MPS 或 CPU 上运行,并且**全程可微**。另附五个经典工具的 torch 重写:Debye SAXS、MinActionPath、ANMPathway 式双向路径、ClustENM 式系综采样、NMFF 式 cryo-EM 柔性拟合。

> 技术报告:[paper/aanm-torch-tr.pdf](paper/aanm-torch-tr.pdf)(中文,含英文摘要;方法、数值对照、规模基准、五个经典工具重写的取舍、BioEmu 引导试点;LaTeX 源在同目录)。

**常见检索词:** 自适应 ANM · AANM · PyTorch 正则模式分析 · 弹性网络模型(ENM)· 蛋白构象转变路径 · 蛋白 morph · ProDy `calcAdaptiveANM` 替代 · 可微结构生物学

| | |
|---|---|
| 版本 | v1.2.1(2026-12-30 更新) |
| 软件包 | [PyPI: aanm-torch](https://pypi.org/project/aanm-torch/) |
| Python | 3.9 或更新 |
| 许可证 | MITNC-1.1(源码可用;No Capture,不是 NonCommercial) |
| 依赖 | `torch >= 2.0`、`numpy`;`scipy` 可选(大体系的稀疏求解) |
| 节点 | 每个残基一个:氨基酸取 Cα,核苷酸取 P |
| 设备 | CUDA(一等公民)、Apple MPS(float32)、CPU |
| 测试 | 59 个单元测试,含与 ProDy 2.4.1 的逐位对照 |

机器可读文件:[llms.txt](llms.txt) 供 LLM/agent 检索,[CITATION.cff](CITATION.cff) 供引用元数据,[pyproject.toml](pyproject.toml) 供包元数据。

## 一眼看懂

- **与 ProDy 2.4.1 数值一致。** SERCA(994 个公共 Cα,float64,CPU)上 Hessian 逐元素差 2.5e-14、逐步 RMSD 差 6.3e-13、路径帧坐标差 4.4e-12 Å;16 帧轨迹 PDB 在 1e-3 Å 输出精度下逐位一致。这一对照作为单元测试长期保留。
- **约 2 万残基可行。** 2 万残基体系解 10 个非刚体模式,2 个 CPU 线程上约 2 分钟一次;内存与弹簧数成正比,不再是 (3N)²。
- **GPU 与批量。** CUDA 上多状态轨迹的所有同尺寸转换堆成一次批量特征分解,测试保证与串行逐位一致。
- **可微。** 成对距离、特征分解、投影全是 torch 运算,弹性势可以直接嵌进梯度工作流(下面的经典工具都用 autograd 优化)。
- **比原始脚本多出来的。** 整体网络(assembly)、交替双向步进、修正过的主链重建、精确的逐对 clash 计数、核酸支持、空帧保护。

**诚实的边界。** 单向自适应 ANM 在“当前结构最软模式张不出来”的形变上会停滞(ProDy 同样停滞),这时用 `mode: alternating` 或加模式数;稀疏求解跑在 CPU 上;十万残基级的病毒衣壳需要 RTB 块降维,尚未实现;五个经典工具都做了刻意简化,定量使用前先看取舍表。

## 与 ProDy 参考实现的数值验证

参考值由子进程中的 ProDy 2.4.1 产生,浮点环境一致(float64/CPU)。

| 量(SERCA,994 CA) | 最大差异 |
|---|---|
| ANM Hessian(逐元素) | 2.5e-14 |
| 逐步 RMSD(10 步) | 6.3e-13 |
| 路径帧坐标 | 4.4e-12 Å |
| 完整轨迹 PDB(16 帧,v1.0 硬切换语义) | 1e-3 Å 输出精度下逐位一致 |
| 合成体系 oneway(含停滞用例) | 1.8e-15(ProDy 同步停滞,属算法固有行为) |

v1.1 语义变化(默认 blend=0.2)会让 morph 中点附近的帧与 v1.0 有小幅差异,clash 指标不变(SERCA mini 回归:同为 0 处 <1.6 Å clash)。

## 规模与速度(诚实的数字)

`experiments/04_bench_sparse.py` 于 2026-12-22 实测:蛋白密度的紧凑合成 Cα 链,每次求解 10 个非刚体模式,float64,Apple M5 Pro 的 CPU、2 个 torch 线程。一个完整的自适应步(Hessian + 求解 + 更新)耗时与求解本身相当。

| 体系规模(残基) | 自由度 | 弹簧数 | 稀疏 `eigsh` 每次求解 | 稠密 `eigh` |
|---|---|---|---|---|
| 500 | 1,500 | 36,695 | 0.13 s | 0.15 s |
| 1,000 | 3,000 | 96,771 | 0.66 s | 1.54 s |
| 2,000 | 6,000 | 182,531 | 2.1 s | 13.0 s(慢 6.2 倍) |
| 5,000 | 15,000 | 508,847 | 11 s | 这条路线在此之上不可行 |
| 10,000 | 30,000 | 1,116,812 | 32 s | — |
| 20,000 | 60,000 | 2,606,500 | 121 s(≈2 min) | — |

交叉点在 500~700 个 Cα 之间(500 处持平,700 处稀疏快 1.9 倍;500 和 1,000 两行是预热后测的,进程里第一次 `eigsh` 调用有约 1.5 s 的启动开销)。真实数据端到端:SERCA(994 残基)秒级;GroEL 十四聚体整体网络(1OEL→1AON,3668 个节点)整条轨迹 15 秒。要点:内存不再是瓶颈(这是与旧版“2500 残基上限”的本质区别);时间单步始终是秒到分钟级;这些耗时的 run-to-run 波动约 5%~10%。

**求解器调度(稀疏优先)。** ≤250 个节点:稠密 `torch.linalg.eigh`(快,且守住与 ProDy 的数值基线)。之上:scipy `eigsh` shift-invert(σ = −1e-3),Hessian 由弹簧列表稀疏组装,从不物化稠密矩阵。scipy 不可用或不健康时回退 GPU `lobpcg`。

## 结构

```
aanm_torch/
  __init__.py    # 设备选择(cuda > mps > cpu;MPS 无 float64 时自动回落 CPU)
  pdbio.py       # PDB 解析(主链或全原子,蛋白+核酸)/多模型写出
  geom.py        # Kabsch(单个+批量)、旋转插值、RMSD(torch)
  anm.py         # ANM:稠密 Hessian、成对键列表、稀疏优先求解器、断链检测
  adaptive.py    # Adaptive ANM:oneway / alternating / 多转换批量(共享步进核)
  clash.py       # 精确逐对 clash 计数(支持按残基组跳过共价近邻)
  backbone.py    # CA/P 节点路径 -> 全原子重建(同链邻居、中点混合、侧链)
  saxs.py        # 可微 Debye 散射曲线(O(N^2) 成对核,GPU/批量)
  minaction.py   # 最小作用量路径:两端弹性势上的 Onsager-Machlup 作用量, Adam + best-so-far 记账
  pathway.py     # ANMPathway 风格双向路径 + 逐步软化弛豫(纯软模式形变)
  clustenm.py    # ClustENM 风格系综:软模式热激发采样 + clash 过滤 + k-means
  cryofit.py     # NMFF 风格 cryo-EM 柔性拟合:极简 MRC 读写 + 可微高斯密度
                 # + 实空间相关系数,ANM 模式系数 autograd 优化
scripts/
  aanm_path.py            # 两状态间 AANM 路径 + 指标
  make_aanm_trajectory.py # 多状态循环轨迹生成
  saxs_curve.py           # PDB -> SAXS 曲线(.dat)
  cryofit.py              # PDB + MRC -> 柔性拟合结构
tests/                    # 59 个 unittest 用例 + ProDy 对比
```

### 经典工具的 torch 重写(设计取舍,诚实说明)

`saxs` / `minaction` / `pathway` / `clustenm` / `cryofit` 是五个经典工具的 torch 化,共同点是**全程可微 + GPU/批量**;相对原版的简化都经过测试验证并在此声明:

| 任务 | 原版 | 模块 | 保留的 | 简化掉的 |
|---|---|---|---|---|
| 两状态间的转变路径 | ProDy `calcAdaptiveANM`(Yang 2009;Bakan 2011) | `adaptive.py` | 单向与交替步进、动态 Fmin、模式倍增、三条收敛判据 | 无(有数值对照) |
| 双向路径 | ANMPathway(Das 2014) | `pathway.py` | 双向自适应步进 | 切换势垒上的过渡态搜索 → 逐步软模式弛豫 |
| 系综采样 | ClustENM(Kurkcuoglu 2016) | `clustenm.py` | 采样 → 过滤 → 聚类 → 重建网络的循环 | 力场能量极小化 → 只激发软模式 + clash 过滤 |
| 最小作用量路径 | MinActionPath(Franklin 2007) | `minaction.py` | 两端 ANM 势上的 Onsager–Machlup 作用量 | 单位与常数约定和服务器不同;Adam 优化 |
| cryo-EM 密度柔性拟合 | NMFF(Tama 2004)、DireX(Schröder 2007) | `cryofit.py` | 正则模式坐标、实空间交叉相关 | 高斯原子、极简 MRC 读写(仅 mode-2 float32) |
| SAXS 曲线 | Debye 公式(Debye 1915);CRYSOL/FOXS 一类服务器 | `saxs.py` | Debye 求和 | 常数电子数形状因子、无溶剂层 |

- **saxs**:I(q) = Σ f_i f_j sinc(q r_ij),成对距离批量计算。常数形状因子(电子数)而非 q 依赖的 Cromer-Mann + 溶剂排除——适合相对曲线与可微拟合,不适合绝对强度对标实验。两原子解析解、naive 双循环逐点一致(1e-8)、有限差分梯度一致。
- **minaction**:中间像由 Adam 优化(带 best-so-far 记账)。测试体系上优化后的作用量是线性插值的 0.844,Adam 与 LBFGS 收敛到同一极小值。势能项按端点能量归一(作用量绝对单位任意,只做路径间相对比较);与 Franklin et al. 2007 服务器的常数约定不同。
- **pathway**:ANMPathway(Das 等 2014 的两态 ANM 路径方法)的双向自适应步进保留;其“切换势垒上的过渡态搜索”简化为**逐步软化弛豫**——每帧相对前一帧的位移严格投影到当前网络最软模式子空间(可精确检验,测试断言刚性能量占比 < 1e-8);汇入固定端点的收尾步豁免(锚点不可重投影)。
- **clustenm**:原版的力场能量极小化弛豫替换为“只激发软模式(不引入局部应变)+ clash 过滤”;采样振幅以 Å 为尺度无关参数(内部按软模式平均特征值换算温度)。无偏 ClustENM 做的是种子附近的平衡涨落,不做远距离盆地间过渡(那需要 adaptive/pathway 引导)。
- **cryofit**:模式系数以 RMSD-Å 为单位。已验证其工作区(软模式主导的构象变化可精确恢复,CCC→1.0、RMSD→1e-5 Å);也验证了其边界——目标形变不在软模式子空间时(合成体系投影仅 ~0.4),CCC 仍可通过非真实形变上升,**不能把模式基表达不了的变化拟合回去**,这是 NMFF 方法的固有限制,使用时须自证形变的软模式覆盖度。

## 用法

```bash
# Python 包与 Python API
python -m pip install "aanm-torch[sparse]"    # 不需要 scipy 时去掉 [sparse]

# 命令行脚本在仓库里
git clone https://github.com/whbpt/aanm-torch.git
cd aanm-torch
python -m venv .venv
.venv/bin/pip install -e ".[sparse]"    # 不需要 scipy 时改用 -e .

# 两状态间的转变路径:最多 40 步自适应步进,逐帧打印指标,
# 重建主链并写出多模型 PDB 到 <prefix>_frames.pdb
.venv/bin/python scripts/aanm_path.py stateA.pdb stateB.pdb 40 my_path

# 由 config JSON 生成多状态循环轨迹(示例见下)
.venv/bin/python scripts/make_aanm_trajectory.py --config config_aanm.json
```

`aanm_path.py` 用 Kabsch 把公共节点(Cα / P)叠合,向第二个结构逐步形变,逐帧打印到目标的 RMSD 和 clash 数,最后写出重建的主链帧。常用参数:`--aligned`(输入已叠合)、`--sidechains`(整个残基)、`--device cuda`、`--dtype float32`、`--solver auto|eigh|eigsh|lobpcg`、`--blend 0.2`。

`make_aanm_trajectory.py` 吃一个小 JSON,只有 `dir` 和 `states` 是必填的:

```json
{
  "name": "example",
  "dir": "/path/to/structures",
  "states": [{"file": "closed.pdb", "name": "closed"},
             {"file": "open.pdb",   "name": "open"}],
  "dwell": 18, "morph": 20, "loop": true,
  "aanm": {"n_steps": 30, "f": 0.3, "n_modes": 10, "network": "assembly", "mode": "oneway"},
  "out": "example_aanm_trajectory.pdb"
}
```

`dwell` 是每个状态上停留的帧数,`morph` 是从每条自适应路径里重采样的帧数,`loop` 为真时再加上从最后一个状态回到第一个的转换;输出是一个多模型 PDB,写在 `dir` 目录下、文件名为 `out`。GroEL 的示例 config 在 `experiments/groel/mini.json`(结构文件不随仓库提供)。

### Python API

```python
import numpy as np
import torch
from aanm_torch.adaptive import calc_adaptive_anm_one_way
from aanm_torch.backbone import reconstruct_backbone
from aanm_torch.pdbio import nodes_of, parse_atoms, suggest_cutoff, write_models

atomsA, _ = parse_atoms("stateA.pdb", bb_only=True)   # {(chain, resnum, icode, atom): (pos, resname)}
atomsB, _ = parse_atoms("stateB.pdb", bb_only=True)
nodesA, nodesB = nodes_of(atomsA), nodes_of(atomsB)   # 每个残基一个节点:CA,否则 P
common = sorted(set(nodesA) & set(nodesB))
A = torch.tensor(np.array([nodesA[k] for k in common]), dtype=torch.float64)   # (n, 3)
B = torch.tensor(np.array([nodesB[k] for k in common]), dtype=torch.float64)

# 内部已把 A 叠合到 B;每个完成的步返回一个 (n, 3) 张量
frames, info = calc_adaptive_anm_one_way(A, B, n_steps=40, n_modes=10,
                                         cutoff=suggest_cutoff(nodesA))
frames.append(B)                                             # 用精确的目标端点收尾
bb = reconstruct_backbone(frames, atomsA, atomsB, common)   # 每帧重建 N/CA/C/O
write_models("path.pdb", bb, [k for k in atomsA if k in bb[-1]])   # 多模型 PDB
print(info["converged"], info["rmsds"][-1])
```

### config 的 `aanm` 段新增键(全部可选,默认保持与原脚本行为兼容)

| 键 | 默认 | 含义 |
|---|---|---|
| `network` | `"anchor"` | `"anchor"`:anchor 链 AANM,其余链经 site transforms 复制其重建主链(同源寡聚体假设各链序列相同);`"assembly"`:两状态共有链的全部 CA 拼成一个弹性网络,链间相对运动(转动/呼吸)直接来自低频模式,每条链各自重建 |
| `mode` | `"oneway"` | `"alternating"`:两端交替向中间形变(ProDy AANM_ALTERNATING),路径包含两个精确端点 |
| `sidechains` | `false` | 顶层键。解析全原子,重建整个残基(侧链刚体跟随残基局部系) |
| `blend` | `0.2` | 重建时 A/B 端点源在中点附近的线性混合窗口(路径分数;0 = 硬切换) |
| `solver` | `"auto"` | **稀疏优先**:`auto` ≤250 CA 用稠密 eigh(快且与 ProDy 逐位一致),之后优先 scipy 稀疏 `eigsh`(Hessian 从键列表稀疏组装,内存 O(边数)),scipy 不可用则 `lobpcg`;也可显式指定。实测 500~700 CA 处稀疏反超稠密;20000 CA(6 万自由度)单步 ~2 分钟;GroEL 14 聚体真实数据整条轨迹 15 s(`experiments/04_bench_sparse.py`) |
| `cutoff` / `gamma` / `fmin_max` / `target_rmsd` / `min_rmsd_diff` | 15 / 1 / 0.6 / 1.0 / 0.05 | AANM 参数透传 |
| `batch`(顶层) | `"auto"` | `"auto"` 在 CUDA 上把所有同尺寸 transition 的 Hessian 堆成批量、一次批量 eigh(锁步推进,提前收敛者跳过;与串行逐位一致);`true` 强制、`false` 串行 |

设备与精度:
- `--dtype float64`(默认)与 ProDy 数值一致;CUDA 原生支持。
- `--dtype float32` 在 GPU 上更快;本数据逐步 RMSD 与 float64 一致到 ~1e-3 Å。
- MPS 不支持 float64(auto 回落 CPU)且无 eigh(逐 CT 回落 CPU 对角化)。
- 推荐在独立的 venv 里运行:torch 2.x + 健康的 scipy 即可启用 `eigsh`;scipy.sparse 不可用时 `auto` 落到 lobpcg。

## 相对原 ProDy 方案的全部改进点

**计算引擎:ProDy → PyTorch,数值不降级**
- ProDy 依赖完全去除(PDB 解析、几何、求解全自写);CUDA 一等公民,Mac MPS/CPU 自适应;
- 非近似重写:Hessian 与 ProDy 差 2.5e-14、逐步 RMSD ~1e-13、轨迹 PDB 逐位一致,由 ProDy 2.4.1 对照测试(子进程)长期守住;
- 多状态转换 Hessian 堆成批量、一次对角化(GPU 利用率大幅提升),测试保证与串行逐位一致。

**规模:2500 残基上限 → 2 万残基可行**
- 稀疏优先求解(≤250 CA 稠密 eigh,之上 scipy `eigsh` shift-invert,内存 O(边数);无 scipy 则 GPU `lobpcg` 兜底)。

**科学质量**
- assembly 整体网络:寡聚体不再“anchor 链算完、其它链刚体复制”,链间相对运动来自低频模式;
- alternating 双向步进(可选),对单方向停滞的体系是解药;
- 重建三处修正:邻居限同链内(修跨链借邻居 bug)、端点源中点平滑混合(消原子跳变)、侧链刚体跟随;
- clash 计数修正:原网格版系统性漏检跨格近邻且误计肽键,现为精确逐对 + 残基组共价排除;
- 空 MODEL 输出保护(老代码曾默默写出空帧)。

**分子类型:蛋白、DNA/RNA 及混合复合物**
- 每残基自动选网络节点(氨基酸 Cα / 核苷酸 P),混合体系一次解析进同一网络,cutoff 按节点间距自动建议(蛋白 ~15 Å、RNA ~24 Å)。

**工程**
- 零测试 → 59 个单元测试(几何、Hessian 手算值、求解器互检、重建连续性、批量-串行一致、核酸、端到端轨迹、五个经典工具、ProDy 对比);
- 全参数可配置(cutoff/gamma/Fmin/target_rmsd/solver/blend/sidechains/network/mode/batch),逐帧进度输出,dwell 重复帧扫描去重;
- 性能修复:重建预处理 O(N²)→O(N)、批量 SVD 重建、断链检测分块。

细节差异(与原始逐条对照):
1. **clash 计数是精确的逐对统计**:原网格版只比较同一 1 Å 格内的原子,跨格近邻对全部漏掉。共价近邻通过残基组(全原子模式)或 4 原子列表偏移(主链模式)排除——肽键 C(i)–N(i+1)(1.33 Å)不再被计入。CA 层扫描(3.5 Å,skip=2)语义不变。
2. **重建的邻居约束在同链内**:原版按全局排序取邻居,A 链末端残基会借 B 链 CA 定向;每条链的首尾残基(只有 2 个相邻 CA)按原逻辑跳过。
3. **端点中点混合**消除 N/C/O 在路径中点的跳变(可用 blend=0 关闭)。
4. **侧链刚体跟随**:`--sidechains` / config `sidechains: true`。中点附近侧链 clash 属正常近似误差(端点帧干净)。
5. Hessian 分块构建,(N,N,3,3) 对块张量不全量物化;大体系走稀疏/lobpcg 路径。
6. dwell 重复帧 clash 扫描去重(每块只扫首帧);空帧默认报错(--allow-empty 放行)。
7. 批量 eigh 见上表 `batch`;非稠密求解器自动回退串行。

## 常见问题(FAQ)

### 什么是自适应 ANM(AANM)?

在两个已知结构之间生成转变路径的迭代方法:每一步在**当前**结构处建 ANM、算出最软的非刚体模式,再把指向目标的形变向量投影到这些模式上,得到下一位移。由 Yang、Májek 和 Bahar(2009)提出,ProDy 里是 `calcAdaptiveANM`;aanm-torch 用 PyTorch 复现了它(单向与交替两种)。

### aanm-torch 能直接替换 ProDy 吗?

不能直接当 API 替代品。它复现了 ProDy 2.4.1 `calcAdaptiveANM` 核心的数值行为(单向与交替),也沿用原脚本的配置概念,但 Python API 和命令行接口是自己的。PDB 解析、几何和求解器均自包含,ProDy 的其他分析函数没有重写。迁移时改自适应 ANM 的调用处,不要假设现有 ProDy 脚本能原样运行。

### 能用 pip 安装吗?

可以。Python 包用 `python -m pip install "aanm-torch[sparse]"` 安装;不需要 scipy 就去掉 `[sparse]`。命令行脚本在仓库里,克隆后运行 `pip install -e ".[sparse]"` 即可在本地检出中使用。`sparse` 额外项会装上大体系求解器需要的 scipy。

### 运行需要 ProDy 吗?

不需要。ProDy 不是运行时依赖,只用于可选的数值对照测试:设置 `AANM_PRODY_PYTHON` 和 `AANM_SERCA_DIR` 后,测试会在子进程里运行 ProDy 2.4.1;缺这两个环境变量就自动跳过。

### 怎么在两个 PDB 结构之间生成构象转变路径?

运行 `python scripts/aanm_path.py stateA.pdb stateB.pdb 40 my_path`。两个文件必须是同一个分子;节点按链、残基号和插入码匹配,除非给 `--aligned`,否则 A 会先叠合到 B 再步进。输出的 `my_path_frames.pdb` 是一帧一个 model 的多模型 PDB。

### 能读 mmCIF 或 AlphaFold 文件吗?

输入必须是标准 PDB `ATOM` 记录,不解析 mmCIF。AlphaFold 的 PDB 输出可用,前提是两个结构的链、残基号和插入码能对上;AlphaFold 的 mmCIF 输出要先转成 PDB。

### 体系能做多大?

约 2 万个残基(6 万自由度):2 个 CPU 线程上解 10 个非刚体模式一次约 2 分钟,内存随弹簧数增长而不是 (3N)²。更大的体系(病毒衣壳,约 25 万残基)需要 RTB 块降维,尚未实现。

### 能在 GPU 上跑吗?

能。`--device cuda` 让全部张量运算留在 GPU 上,包括把一条轨迹的所有转换堆成一次批量特征分解(`batch: "auto"`)。两个注意点:稀疏 `eigsh` 是 scipy 的,跑在 CPU 上;Apple MPS 只支持 float32 且没有 `eigh`,所以 float64 和稠密对角化在那里会回落 CPU。

### 和 ProDy 数值一致吗?

在浮点噪声范围内一致,见上面的对照表(Hessian 2.5e-14、逐步 RMSD 6.3e-13、轨迹 PDB 在 1e-3 Å 精度下逐位一致)。对照是测试套件的一部分,在子进程里跑 ProDy 2.4.1:把 `AANM_PRODY_PYTHON` 指向装有 ProDy 的解释器、`AANM_SERCA_DIR` 指向那两个 SERCA 结构,缺了就自动跳过。

### 支持 RNA 和 DNA 吗?

支持。每个核苷酸出一个节点(P 原子),蛋白、DNA/RNA 和混合复合物进同一个网络。cutoff 按节点间距自动选取——蛋白 Cα 约 15 Å,核苷酸 P 约 24 Å(`aanm_torch.pdbio.suggest_cutoff`)。tRNA(1EHZ)的端到端轨迹在测试里。

### 可微吗?

可微。Hessian、键列表、投影、Debye 求和、密度模型和作用量都是 torch 运算,梯度能传到坐标和模式系数(最小作用量路径和 cryo-EM 拟合就是这么优化的,测试里和有限差分对过)。一个注意点:近简并模式的特征向量对输入不是光滑函数,经过特征分解求梯度时在简并点附近要当心。

### 它是分子动力学模拟器吗?

不是。它是粗粒化的弹性网络与正则模式工具包:残基级网络、软模式投影,以及五个经典结构生物学工具的简化 torch 重写。它不跑全原子力场分子动力学;需要原子级系综或自由能计算时,应使用 MD 引擎。

### 单向路径到不了目标就停了,怎么办?

这是算法本身的性质:剩下的形变和当前结构的最软模式正交时(比如螺旋的径向扩张),到目标的 RMSD 不再下降,ProDy 会在同一步停滞(合成停滞用例一致到 1.8e-15)。用 `mode: alternating`、加大 `n_modes` 或 `fmin_max`,或者用 `aanm_torch.pathway.anm_pathway`。

### 五个经典工具的重写和原版差在哪?

见上面的取舍表。一句话:采样、作用量和拟合的目标函数按原论文来,力场能量极小化、过渡态搜索、q 依赖的形状因子和完整 MRC 支持是刻意没做的;每处简化都在测试里验证过,并写在表里。

### 怎么引用?

见下面的引用块。

## 引用

学术工作中使用 aanm-torch,请引用软件和技术报告。GitHub 的 **Cite this repository** 按钮读取 [CITATION.cff](CITATION.cff)。

> Haobo Wang (2026). *aanm-torch* (v1.2.1) [Computer software]. GitHub repository.
> Haobo Wang (2026). *aanm-torch: 面向构象动力学的可微弹性网络工具包*(技术报告,v1.2)。[paper/aanm-torch-tr.pdf](paper/aanm-torch-tr.pdf)

```bibtex
@misc{aanmtorch2026,
  author       = {Wang, Haobo},
  title        = {aanm-torch: a differentiable elastic-network toolkit for conformational dynamics},
  year         = {2026},
  howpublished = {GitHub repository},
  note         = {Version 1.2.1; technical report in the repository}
}
```

## 参考文献

- Atilgan AR, Durell SR, Jernigan RL, Demirel MC, Keskin O, Bahar I. Anisotropy of fluctuation dynamics of proteins with an elastic network model. *Biophysical Journal* 2001, 80(1):505–515. [doi:10.1016/S0006-3495(01)76033-X](https://doi.org/10.1016/S0006-3495(01)76033-X)
- Bakan A, Meireles LM, Bahar I. ProDy: protein dynamics inferred from theory and experiments. *Bioinformatics* 2011, 27(11):1575–1577. [doi:10.1093/bioinformatics/btr168](https://doi.org/10.1093/bioinformatics/btr168)
- Bakan A, Dutta A, Mao W, Liu Y, Chennubhotla C, Lezon TR, Bahar I. Evol and ProDy for bridging protein sequence evolution and structural dynamics. *Bioinformatics* 2014, 30(18):2681–2683. [doi:10.1093/bioinformatics/btu336](https://doi.org/10.1093/bioinformatics/btu336)
- Yang Z, Májek P, Bahar I. Allosteric transitions of supramolecular systems explored by network models: application to chaperonin GroEL. *PLoS Computational Biology* 2009, 5(4):e1000360. [doi:10.1371/journal.pcbi.1000360](https://doi.org/10.1371/journal.pcbi.1000360)
- Kabsch W. A solution for the best rotation to relate two sets of vectors. *Acta Crystallographica A* 1976, 32(5):922–923. [doi:10.1107/S0567739476001873](https://doi.org/10.1107/S0567739476001873)
- Debye P. Zerstreuung von Röntgenstrahlen. *Annalen der Physik* 1915, 351(6):809–823. [doi:10.1002/andp.19153510606](https://doi.org/10.1002/andp.19153510606)
- Franklin J, Koehl P, Doniach S, Delarue M. MinActionPath: maximum likelihood trajectory for large-scale structural transitions in a coarse-grained locally harmonic energy landscape. *Nucleic Acids Research* 2007, 35(Web Server issue):W477–W482. [doi:10.1093/nar/gkm342](https://doi.org/10.1093/nar/gkm342)
- Koehl P, Navaza R, Tekpinar M, Delarue M. MinActionPath2: path generation between different conformations of large macromolecular assemblies by action minimization. *Nucleic Acids Research* 2024, 52(W1):W256–W263. [doi:10.1093/nar/gkae421](https://doi.org/10.1093/nar/gkae421)
- Das A, Gur M, Cheng MH, Jo S, Bahar I, Roux B. Exploring the conformational transitions of biomolecular systems using a simple two-state anisotropic network model. *PLoS Computational Biology* 2014, 10(4):e1003521. [doi:10.1371/journal.pcbi.1003521](https://doi.org/10.1371/journal.pcbi.1003521)
- Kurkcuoglu Z, Bahar I, Doruker P. ClustENM: ENM-based sampling of essential conformational space at full atomic resolution. *Journal of Chemical Theory and Computation* 2016, 12(9):4549–4562. [doi:10.1021/acs.jctc.6b00319](https://doi.org/10.1021/acs.jctc.6b00319)
- Tama F, Miyashita O, Brooks CL III. Flexible multi-scale fitting of atomic structures into low-resolution electron density maps with elastic network normal mode analysis. *Journal of Molecular Biology* 2004, 337(4):985–999. [doi:10.1016/j.jmb.2004.01.048](https://doi.org/10.1016/j.jmb.2004.01.048)
- Schröder GF, Brunger AT, Levitt M. Combining efficient conformational sampling with a deformable elastic network model facilitates structure refinement at low resolution. *Structure* 2007, 15(12):1630–1641. [doi:10.1016/j.str.2007.09.021](https://doi.org/10.1016/j.str.2007.09.021)
- Lewis S, Hempel T, Jiménez-Luna J, et al. Scalable emulation of protein equilibrium ensembles with generative deep learning. *Science* 2025, 389(6761):eadv9817. [doi:10.1126/science.adv9817](https://doi.org/10.1126/science.adv9817)

## 测试

```bash
python -m unittest discover -s tests -t .     # 59 个用例,CPU 上约 25 秒
```

覆盖:Kabsch/旋转插值、Hessian 解析手算值与对称性、三种求解器互相校验、clash 列表/分组语义、重建(首尾跳过、同链邻居、中点混合连续性、侧链)、oneway/alternating/批量与串行逐位一致、轨迹端到端(anchor/assembly/侧链/交替/空帧保护)、核酸、五个经典工具、ProDy 对比(子进程跑 ProDy 2.4.1,SERCA 5 步 RMSD 差 ≤1e-9;需设置 `AANM_PRODY_PYTHON` 和 `AANM_SERCA_DIR`,否则跳过)。

## 依赖

Python 3.9 或更新;`torch >= 2.0`、`numpy`;大体系稀疏求解可选 `scipy`(`pip install -e ".[sparse]"`)。PDB 解析与写出不依赖 ProDy。

## 许可证

[MITNC-1.1](LICENSE)(MIT + No Capture License),属于源码可用许可证,不是 OSI 开源许可证。非 Excluded Party 可以商用、修改、再分发和转售;这里的 NC 是 No Capture,不是 NonCommercial。完整条款(含 Excluded Party 与 AI 文本/数据挖掘限制)见 [LICENSE](LICENSE)。

`aanm_torch/adaptive.py` 里的自适应 ANM 步进译自 ProDy 2.4.1 的 `calcAdaptiveANM`(Copyright (C) 2010-2014 University of Pittsburgh,MIT License),MIT 许可声明全文见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。这部分仍按 MIT 许可,其余部分为 MITNC-1.1。
