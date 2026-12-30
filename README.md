# aanm-torch

**English** | [简体中文](README.zh-CN.md)

[![PyPI](https://img.shields.io/pypi/v/aanm-torch.svg)](https://pypi.org/project/aanm-torch/) [![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](LICENSE)

**aanm-torch** is a PyTorch toolkit for the **anisotropic network model (ANM)** and **normal mode analysis (NMA)**. Its core is a numerically faithful, GPU-ready rewrite of ProDy's **adaptive ANM** (AANM) morphing pipeline (`calcAdaptiveANM`): given two structures of the same protein or nucleic acid, it deforms one into the other along the softest collective modes and writes the conformational transition pathway or morph trajectory as a multi-model PDB. It handles proteins, DNA/RNA and mixed complexes, scales to about **20,000 residues** with sparse eigensolvers, runs on CUDA, Apple MPS or CPU, and is **end-to-end differentiable**. It also ships torch rewrites of five classic tools: Debye SAXS, MinActionPath, an ANMPathway-style two-sided pathway, ClustENM-style ensemble sampling and NMFF-style cryo-EM flexible fitting.

> Technical report: [paper/aanm-torch-tr.pdf](paper/aanm-torch-tr.pdf) (Chinese, with an English abstract) — methods, numerical parity, scaling benchmarks, the design trade-offs of the five classic tools, and a pilot study that steers a diffusion model (BioEmu) with ANM soft modes.

**Common search terms:** adaptive ANM · AANM · PyTorch normal mode analysis · elastic network model (ENM) · protein conformational transition pathway · protein morphing · ProDy `calcAdaptiveANM` alternative · differentiable structural biology

| | |
|---|---|
| Version | v1.2.1 (updated 2026-12-30) |
| Package | [PyPI: aanm-torch](https://pypi.org/project/aanm-torch/) |
| Python | 3.9 or newer |
| License | MITNC-1.1 (source-available; No Capture, not NonCommercial) |
| Dependencies | `torch >= 2.0`, `numpy`; `scipy` optional (sparse solver for large systems) |
| Nodes | one per residue: Cα for amino acids, P for nucleotides |
| Devices | CUDA (first-class), Apple MPS (float32), CPU |
| Tests | 59 unit tests, including a bit-level comparison with ProDy 2.4.1 |

Machine-readable files: [llms.txt](llms.txt) for LLM/agent retrieval, [CITATION.cff](CITATION.cff) for citation metadata, and [pyproject.toml](pyproject.toml) for package metadata.

## At a glance

- **Numerically faithful to ProDy 2.4.1.** On SERCA (994 shared Cα atoms, float64, CPU) the ANM Hessian agrees to 2.5e-14 per element, per-step RMSDs to 6.3e-13 and path-frame coordinates to 4.4e-12 Å; a 16-frame trajectory PDB is bit-identical at 1e-3 Å output precision. The comparison runs as a unit test.
- **Scales to about 20,000 residues.** 10 non-rigid modes of a 20,000-residue system are solved in about 2 minutes on two CPU threads, with memory proportional to the number of springs rather than to (3N)².
- **GPU and batching.** On CUDA, all same-size transitions of a multi-state trajectory are stacked into one batched eigendecomposition; a test enforces bit-identity with the serial path.
- **Differentiable.** Pairwise distances, eigendecompositions and projections are torch operations, so elastic potentials can be embedded in gradient-based workflows (the classic tools below are optimised with autograd).
- **More than the original scripts.** Whole-assembly elastic networks, alternating two-sided stepping, corrected backbone reconstruction, exact pairwise clash counting, nucleic-acid support and an empty-frame guard.

**Honest limits.** One-way adaptive ANM stalls when a deformation is not spanned by the softest modes of the current structure (ProDy stalls identically); use `mode: alternating` or more modes there. The sparse solver runs on the CPU. Hundred-thousand-residue capsids would need block coarse-graining (RTB), which is not implemented. The five classic tools are deliberately simplified — read the trade-off table before using them quantitatively.

## Numerical parity with ProDy 2.4.1

Reference values come from ProDy 2.4.1 run in a subprocess under the same floating-point environment (float64, CPU).

| Quantity (SERCA, 994 Cα) | Max difference |
|---|---|
| ANM Hessian, element-wise | 2.5e-14 |
| Per-step RMSD, 10 steps | 6.3e-13 |
| Path-frame coordinates | 4.4e-12 Å |
| Full trajectory PDB (16 frames, v1.0 semantics) | bit-identical at 1e-3 Å |
| Synthetic system, one-way (including a stall case) | 1.8e-15 (ProDy stalls at the same step) |

## Scaling

Measured with `experiments/04_bench_sparse.py` on 2026-12-22: synthetic compact Cα chains at protein density, 10 non-rigid modes per solve, float64, 2 torch threads on the CPU of an Apple M5 Pro. A full adaptive step (Hessian + solve + update) costs the same as the solve itself.

| Residues | Degrees of freedom | Springs | Sparse `eigsh` per solve | Dense `eigh` |
|---|---|---|---|---|
| 500 | 1,500 | 36,695 | 0.13 s | 0.15 s |
| 1,000 | 3,000 | 96,771 | 0.66 s | 1.54 s |
| 2,000 | 6,000 | 182,531 | 2.1 s | 13.0 s (6.2× slower) |
| 5,000 | 15,000 | 508,847 | 11 s | not feasible on this route |
| 10,000 | 30,000 | 1,116,812 | 32 s | — |
| 20,000 | 60,000 | 2,606,500 | 121 s (≈2 min) | — |

The sparse solver draws level with the dense one at about 500 residues and is 1.9× faster at 700. (The 500- and 1,000-residue timings were taken after a warm-up call; the first `eigsh` call of a process carries roughly 1.5 s of start-up cost.) End to end on real data, SERCA (994 residues) takes seconds and a GroEL tetradecamer trajectory (1OEL → 1AON, 3,668 nodes in one assembly network) takes 15 s. Memory is O(number of springs), which is the essential difference from the old ~2,500-residue ceiling; time per solve stays in the seconds-to-minutes range. Run-to-run variation of these timings is about 5–10%.

**Solver dispatch.** Up to 250 nodes: dense `torch.linalg.eigh` (fast, and it preserves the numerical baseline against ProDy). Above that: scipy `eigsh` with shift-invert (σ = −1e-3), with the Hessian assembled from the spring list so the dense matrix is never materialised. If scipy is unavailable or unhealthy: GPU `lobpcg`.

## Classic tools rewritten in torch

`saxs`, `minaction`, `pathway`, `clustenm` and `cryofit` follow the structure of the original methods but share two properties: every core operation is a torch tensor operation, so they are **differentiable end to end** and run on GPU/batches. Their simplifications are deliberate, tested and listed here.

| Task | Original | Module | Kept | Simplified |
|---|---|---|---|---|
| Transition path between two states | ProDy `calcAdaptiveANM` (Yang 2009; Bakan 2011) | `adaptive.py` | one-way and alternating stepping, dynamic Fmin, mode doubling, three convergence criteria | nothing (parity-tested) |
| Two-sided pathway | ANMPathway (Das 2014) | `pathway.py` | two-sided adaptive stepping | transition-state search on a switched potential → per-step soft-mode relaxation |
| Ensemble sampling | ClustENM (Kurkcuoglu 2016) | `clustenm.py` | sample → filter → cluster → rebuild-network loop | force-field minimisation → soft-mode-only excitation plus clash filter |
| Least-action path | MinActionPath (Franklin 2007) | `minaction.py` | Onsager–Machlup action on two endpoint ANM potentials | units and constants differ from the server; Adam optimiser |
| Flexible fitting into cryo-EM density | NMFF (Tama 2004), DireX (Schröder 2007) | `cryofit.py` | normal-mode coordinates, real-space cross-correlation | Gaussian atoms, minimal MRC I/O (mode-2 float32 only) |
| SAXS curve | Debye formula (Debye 1915); CRYSOL/FOXS-class servers | `saxs.py` | Debye sum | constant electron-count form factors, no solvation |

- **saxs** — I(q) = Σ f_i f_j sinc(q r_ij) with batched pair distances. Validated against the two-atom analytic solution, a naive double loop (agreement 1e-8) and finite-difference gradients. Use it for relative curves and differentiable fitting, not for absolute intensities against experiment.
- **minaction** — interior images are optimised by Adam with best-so-far bookkeeping. On the test system the optimised action is 0.844 of the linear interpolation's; Adam and LBFGS reach the same minimum. The potential term is normalised by the endpoint energies, so the absolute action scale is arbitrary — compare paths relatively.
- **pathway** — each frame's displacement relative to the previous frame is projected strictly onto the softest modes of the current network; the rigid-energy fraction of interior steps is below 1e-8 (asserted in a test). The final merge into the fixed endpoints is exempt (anchors cannot be re-projected).
- **clustenm** — amplitude is a scale-free parameter in Å (internally converted to a temperature from the mean soft-mode eigenvalue). Unbiased ClustENM samples equilibrium fluctuations near the seed; it does **not** cross between distant basins (use adaptive/pathway guidance for that).
- **cryofit** — soft-mode-dominated target deformations are recovered exactly (CCC → 1.0000, RMSD → 1e-5 Å). When the target deformation lies outside the soft-mode subspace (projection ≈ 0.4 in a synthetic case), CCC still rises through unrealistic motion: a normal-mode basis cannot express what it does not span. Check the soft-mode coverage of the expected deformation first.

## Install and quick start

```bash
# Python package and Python API
python -m pip install "aanm-torch[sparse]"    # omit [sparse] if scipy is not needed

# command-line scripts live in the repository
git clone https://github.com/whbpt/aanm-torch.git
cd aanm-torch
python -m venv .venv
.venv/bin/pip install -e ".[sparse]"    # use -e . if scipy is not needed

# transition pathway between two states: up to 40 adaptive steps, per-frame metrics,
# backbone reconstruction, multi-model PDB written to <prefix>_frames.pdb
.venv/bin/python scripts/aanm_path.py stateA.pdb stateB.pdb 40 my_path

# looping morph trajectory from a config JSON (example below)
.venv/bin/python scripts/make_aanm_trajectory.py --config config_aanm.json
```

`aanm_path.py` superposes the common nodes (Cα / P) with Kabsch, steps towards the second structure, prints the RMSD to the target and the clash count of every frame, and writes the reconstructed backbone frames. Useful flags: `--aligned` (inputs already superposed), `--sidechains` (whole residues), `--device cuda`, `--dtype float32`, `--solver auto|eigh|eigsh|lobpcg`, `--blend 0.2`.

`make_aanm_trajectory.py` takes a small JSON file; only `dir` and `states` are required:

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

`dwell` is the number of frames kept on each state, `morph` the number of frames resampled from each adaptive path, and `loop` adds the transition from the last state back to the first; the output is one multi-model PDB, written inside `dir` as `out`. A GroEL example config is in `experiments/groel/mini.json` (structures not included).

### Python API

```python
import numpy as np
import torch
from aanm_torch.adaptive import calc_adaptive_anm_one_way
from aanm_torch.backbone import reconstruct_backbone
from aanm_torch.pdbio import nodes_of, parse_atoms, suggest_cutoff, write_models

atomsA, _ = parse_atoms("stateA.pdb", bb_only=True)   # {(chain, resnum, icode, atom): (pos, resname)}
atomsB, _ = parse_atoms("stateB.pdb", bb_only=True)
nodesA, nodesB = nodes_of(atomsA), nodes_of(atomsB)   # one node per residue: CA, else P
common = sorted(set(nodesA) & set(nodesB))
A = torch.tensor(np.array([nodesA[k] for k in common]), dtype=torch.float64)   # (n, 3)
B = torch.tensor(np.array([nodesB[k] for k in common]), dtype=torch.float64)

# A is superposed onto B internally; one (n, 3) tensor is returned per completed step
frames, info = calc_adaptive_anm_one_way(A, B, n_steps=40, n_modes=10,
                                         cutoff=suggest_cutoff(nodesA))
frames.append(B)                                             # close the path with the exact target
bb = reconstruct_backbone(frames, atomsA, atomsB, common)   # N/CA/C/O for every frame
write_models("path.pdb", bb, [k for k in atomsA if k in bb[-1]])   # multi-model PDB
print(info["converged"], info["rmsds"][-1])
```

## Configuration

`make_aanm_trajectory.py` accepts the config JSON of the original ProDy scripts; all added keys are optional.

| Key | Default | Meaning |
|---|---|---|
| `network` | `"anchor"` | `"anchor"`: AANM on the anchor chain, its reconstructed backbone copied to the other chains by site transforms (assumes homo-oligomers with identical sequences). `"assembly"`: all shared chains' nodes in one elastic network, so inter-chain motion comes from the low-frequency modes and each chain is reconstructed individually |
| `mode` | `"oneway"` | `"alternating"`: both endpoints step towards each other (ProDy `AANM_ALTERNATING`); the path contains both exact endpoints |
| `sidechains` | `false` | top-level key; parse all atoms and reconstruct whole residues (side chains ride rigidly on the residue frame) |
| `blend` | `0.2` | linear blend window (path fraction) between the A- and B-side endpoint sources near the midpoint; 0 = hard switch |
| `solver` | `"auto"` | sparse-first dispatch described above; can be forced |
| `cutoff` / `gamma` / `fmin_max` / `target_rmsd` / `min_rmsd_diff` | 15 / 1 / 0.6 / 1.0 / 0.05 | AANM parameters |
| `batch` (top level) | `"auto"` | on CUDA, stack all same-size transitions into one batched `eigh` (lock-step, bit-identical to serial); `false` forces serial |

## FAQ

### What is adaptive ANM (AANM)?

An iterative scheme for generating a transition pathway between two known structures: at each step an ANM is built at the *current* structure, its softest non-rigid modes are computed, and the deformation vector pointing at the target is projected onto those modes to give the next displacement. It was introduced by Yang, Májek and Bahar (2009) and is implemented in ProDy as `calcAdaptiveANM`; aanm-torch reproduces it (one-way and alternating) in PyTorch.

### Is aanm-torch a drop-in replacement for ProDy?

No. It reproduces the numerical behavior of ProDy 2.4.1's `calcAdaptiveANM` core (one-way and alternating) and keeps the config concepts used by the original scripts, but the Python API and CLI are its own. PDB parsing, geometry and solvers are self-contained; other ProDy analysis functions are not reimplemented. Port the adaptive-ANM call sites rather than expecting an existing ProDy script to run unchanged.

### Can I install aanm-torch with pip?

Yes. Install the Python package from PyPI with `python -m pip install "aanm-torch[sparse]"`; omit `[sparse]` if scipy is not needed. The command-line scripts live in the repository, so clone it and run `pip install -e ".[sparse]"` to use them from a checkout. The `sparse` extra adds scipy for the large-system solver.

### Does aanm-torch require ProDy?

No. ProDy is not a runtime dependency. It is used only by the optional parity test, which runs ProDy 2.4.1 in a subprocess when `AANM_PRODY_PYTHON` and `AANM_SERCA_DIR` are set; otherwise the test skips itself.

### How do I generate a conformational transition pathway between two PDB structures?

Run `python scripts/aanm_path.py stateA.pdb stateB.pdb 40 my_path`. The two files must describe the same molecule; nodes are matched by chain, residue number and insertion code, and A is superposed onto B before stepping unless `--aligned` is given. The output `my_path_frames.pdb` is a multi-model PDB with one model per frame.

### Does it read mmCIF or AlphaFold files?

Input must be standard PDB `ATOM` records; mmCIF is not parsed. AlphaFold PDB output can be used when the two structures share chain, residue number and insertion-code identifiers; convert AlphaFold mmCIF output to PDB first.

### How large a system can it handle?

About 20,000 residues (60,000 degrees of freedom): 10 non-rigid modes take about 2 minutes per solve on two CPU threads, and memory grows with the number of springs, not with (3N)². Larger systems (virus capsids, ~250,000 residues) would need RTB block coarse-graining, which is not implemented.

### Does it run on GPU?

Yes — `--device cuda` keeps every tensor operation on the GPU, including a single batched eigendecomposition for all transitions of a trajectory (`batch: "auto"`). Two caveats: the sparse `eigsh` solver is scipy and runs on the CPU, and Apple MPS supports float32 only and has no `eigh`, so float64 runs and dense eigendecompositions fall back to the CPU there.

### Is it numerically identical to ProDy?

Within floating-point noise; see the parity table above (Hessian 2.5e-14, per-step RMSD 6.3e-13, trajectory PDB bit-identical at 1e-3 Å). The comparison is part of the test suite and runs ProDy 2.4.1 in a subprocess: point `AANM_PRODY_PYTHON` at an interpreter that has ProDy and `AANM_SERCA_DIR` at the two SERCA structures; the test skips itself when they are missing.

### Does it support RNA and DNA?

Yes. Each nucleotide contributes one node (its P atom), so proteins, DNA/RNA and mixed complexes go into a single network. The cutoff is chosen automatically from the node spacing — about 15 Å for protein Cα and 24 Å for nucleic P (`aanm_torch.pdbio.suggest_cutoff`). A tRNA (1EHZ) end-to-end trajectory is covered by the tests.

### Is it differentiable?

Yes. The Hessian, spring lists, projections, Debye sum, density model and action are torch operations; gradients reach coordinates and mode coefficients (used to optimise the least-action path and the cryo-EM fit, and checked against finite differences in the tests). One caveat: eigenvectors of near-degenerate modes are not smooth functions of the input, so treat gradients through the eigendecomposition with care around degeneracies.

### Is it a molecular dynamics simulator?

No. It is a coarse-grained elastic-network and normal-mode toolkit: residue-level networks, soft-mode projections and simplified torch rewrites of five classic structural-biology tools. It does not run all-atom force-field molecular dynamics; for atomistic ensembles or free-energy calculations use an MD engine.

### My one-way path stalls before reaching the target. What now?

That is a property of the algorithm, not of this implementation: when the remaining deformation is orthogonal to the softest modes of the current structure (for example a radial expansion of a helix), the RMSD to the target stops decreasing, and ProDy stalls at the same step (the synthetic stall case agrees to 1.8e-15). Use `mode: alternating`, raise `n_modes` or `fmin_max`, or use `aanm_torch.pathway.anm_pathway`.

### How do the classic-tool rewrites differ from the originals?

See the trade-off table. In short, the sampling, action and fitting objectives follow the original papers, while force-field minimisation, transition-state search, q-dependent form factors and full MRC support were deliberately left out; every simplification is validated in the tests and stated in the table.

### How do I cite aanm-torch?

See the citation block below.

## Citation

If you use aanm-torch in academic work, cite the software and the technical report. GitHub's **Cite this repository** button reads [CITATION.cff](CITATION.cff).

> Haobo Wang (2026). *aanm-torch* (v1.2.1) [Computer software]. GitHub repository.
> Haobo Wang (2026). *aanm-torch: 面向构象动力学的可微弹性网络工具包* (Technical report, v1.2). [paper/aanm-torch-tr.pdf](paper/aanm-torch-tr.pdf)

```bibtex
@misc{aanmtorch2026,
  author       = {Wang, Haobo},
  title        = {aanm-torch: a differentiable elastic-network toolkit for conformational dynamics},
  year         = {2026},
  howpublished = {GitHub repository},
  note         = {Version 1.2.1; technical report in the repository}
}
```

## References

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

## Improvements over the original ProDy scripts

**Compute engine: ProDy → PyTorch, without numerical degradation**
- No ProDy dependency (parsing, geometry and solvers are self-contained); CUDA is a first-class target, Mac MPS/CPU selected automatically.
- Non-approximate rewrite, guarded by the ProDy 2.4.1 comparison test (subprocess).
- Batched eigendecomposition across the transitions of a trajectory, bit-identical to serial (tested).

**Scale: ~2,500-residue ceiling → 20,000 residues feasible**
- Sparse-first solver dispatch (dense `eigh` up to 250 nodes, scipy `eigsh` shift-invert above with O(springs) memory, GPU `lobpcg` fallback).

**Scientific quality**
- `assembly` whole-system network: inter-chain motion comes from the low-frequency modes instead of rigid copying of an anchor chain.
- `alternating` two-sided stepping (optional), the remedy for one-way stalls.
- Three fixes to backbone reconstruction: neighbours restricted to the same chain (fixes cross-chain neighbour borrowing), smooth blending of endpoint sources at the midpoint (no atom jumps), rigid side-chain following.
- Exact clash counting: the original grid version systematically missed cross-cell neighbours and counted peptide bonds; now exact pairwise with covalent exclusion.
- Empty-model output guard (the old code could silently write empty frames).

**Molecule types: proteins, DNA/RNA and mixed complexes**
- One node per residue chosen automatically (Cα / P), mixed systems in a single network, cutoff suggested from node spacing.

**Engineering**
- Zero → 59 unit tests (geometry, hand-computed Hessian values, solver cross-checks, reconstruction continuity, batch-serial identity, nucleic acids, end-to-end trajectories, ProDy comparison).
- Every parameter configurable (cutoff / gamma / Fmin / target_rmsd / solver / blend / sidechains / network / mode / batch), per-frame progress output, duplicate-frame clash scans de-duplicated.
- Performance fixes: reconstruction preprocessing O(N²) → O(N), batched SVD reconstruction, chunked disconnection detection.

Differences in detail, checked item by item against the original:

1. **Clash counting is exact pairwise.** The grid version only compared atoms within the same 1 Å cell, missing every cross-cell neighbour pair. Covalent neighbours are excluded through residue groups (all-atom mode) or a 4-atom list offset (backbone mode), so the peptide bond C(i)–N(i+1) (1.33 Å) is no longer counted. The node-level scan (3.5 Å, skip=2) is unchanged.
2. **Neighbours are restricted to the same chain** during reconstruction. The original took neighbours in global sort order, so the end of chain A borrowed a Cα from chain B. The first and last residue of each chain (only two neighbouring Cα) are skipped as before.
3. **Endpoint blending at the midpoint** removes the N/C/O jump at the middle of the path (`blend=0` disables it).
4. **Rigid side-chain following**: `--sidechains` / config `sidechains: true`. Side-chain clashes near the midpoint are normal approximation error (endpoint frames are clean).
5. The Hessian is built block-wise; the (N, N, 3, 3) pair-block tensor is never materialised. Large systems go through the sparse/lobpcg route.
6. Duplicate dwell frames are clash-scanned once per block; empty frames raise an error unless `--allow-empty` is passed.
7. Batched `eigh` is controlled by `batch` (see the configuration table); non-dense solvers fall back to serial.

## Tests

```bash
python -m unittest discover -s tests -t .     # 59 cases, about 25 seconds on CPU
```

Coverage: Kabsch / rotation interpolation, hand-computed Hessian values and symmetry, mutual checks of the three solvers, clash list/group semantics, reconstruction (end skipping, same-chain neighbours, blend continuity, side chains), one-way / alternating / batched bit-identity with serial, end-to-end trajectories (anchor / assembly / side chains / alternating / empty-frame guard), nucleic acids, the five classic tools, and the ProDy comparison (subprocess ProDy 2.4.1, SERCA 5-step RMSD difference ≤ 1e-9; set `AANM_PRODY_PYTHON` and `AANM_SERCA_DIR`, otherwise skipped).

## Dependencies

Python 3.9 or newer; `torch >= 2.0` and `numpy`; `scipy` is optional and enables the sparse solver for large systems (`pip install -e ".[sparse]"`). PDB parsing and writing do not depend on ProDy.

## License

[MITNC-1.1](LICENSE) (MIT + No Capture License), a source-available license and not an OSI open-source license. Commercial use, modification, redistribution and resale are permitted for non-Excluded Parties; "NC" means No Capture, not NonCommercial. The full terms, including the Excluded Party and AI text-and-data-mining provisions, are in [LICENSE](LICENSE).

The adaptive-ANM stepping in `aanm_torch/adaptive.py` is translated from ProDy 2.4.1 (`calcAdaptiveANM`), Copyright (C) 2010-2014 University of Pittsburgh, MIT License; the MIT notice is reproduced in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Those portions stay under the MIT License; everything else is MITNC-1.1.
