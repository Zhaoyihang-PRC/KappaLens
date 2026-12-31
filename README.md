# KappaLens

**Auditable, separately runnable lattice and electronic transport analysis**

KappaLens is a Python command-line postprocessor for comparing how selected
atom groups participate in thermal transport. It reads existing Phono3py
conductivity results, exported molecular-dynamics heat currents, and spectral
data. The independent `electrons` module evaluates electronic Boltzmann
transport from supplied bands, velocities and lifetimes. KappaLens does **not**
run a force calculator, fit an interatomic potential, or
claim that a material has a unique “conductivity owned by each atom.”

This repository is a public **demo**. Its two toy systems, atom maps, current
traces, spectra, and optional HDF5 files are generated deterministically by
`examples/demo/generate_demo.py`. They are synthetic and have no material
identity or physical interpretation. No research structures, measurements,
trajectories, manuscripts, or server configuration are included.

## What it computes

| Command | Input | Output | Interpretation |
| --- | --- | --- | --- |
| `modes` | Phono3py `kappa-*.hdf5`, phonon HDF5 or identity-cell FC2, atom-group map | Mode-by-mode weights and projected intraband conductivity | Group character of heat-carrying phonon eigenvectors |
| `gk` | Time series of total and group heat currents | All ordered group correlation integrals and block standard errors | Green–Kubo contribution under a stated energy/virial partition |
| `dsf` | Dynasor NPZ or spectrum CSV | Damped-oscillator peak position, width, fit quality | Spectral diagnostic; not a conductivity |
| `compare` | Completed summaries for multiple systems | Component tables and pairwise differences | Like-for-like comparison within one method |
| `electron-export` | Legacy VASP `EIGENVAL`, `GROUPVEC`, `KPOINTS`, `SYMMETRY`, `POSCAR` | Checked full-mesh state table with stable IDs | Format conversion, no transport calculation |
| `electrons` | Explicit electronic states and one lifetime source | Full `σ`, `S`, `κₑ` tensors, carrier scan, diagnostics | Independent-band Boltzmann RTA |
| `renorm` | VASP `vaspout.h5` electron–phonon gap data | Version and shape checks; gap-versus-temperature CSV and Markdown report | Read-only band-gap renormalization, independent of transport |
| `thermoelectric` | Completed `electrons` and `modes` or `gk` summaries | `κₑ + κₗ`, power factor, conditional `ZT` | Joined only after matching temperature, direction and normalization |

The group names are user-defined: `framework`/`pendant`, `mainchain`/
`sidechain`, `linker`/`guest`, or another exhaustive partition. Each atom in a
phonon primitive cell belongs to exactly one group. A Green–Kubo current may
instead use an explicit `heat_current_groups` list without a phonon atom map.

### Scientific scope

- `modes` applies to a periodic crystal with matching Phono3py conductivity
  and eigenvectors ([1](#ref-1), [2](#ref-2)). It projects **intraband**
  `mode_kappa`; a Wigner or other interband term is outside this projection
  ([3](#ref-3), [4](#ref-4)). The program verifies that `mode_kappa`
  reconstructs the source `kappa` before reporting group results.
- `gk` can be used for ordered or disordered MD systems **if** the potential,
  per-atom energy/stress convention, heat current, trajectory, and volume have
  been validated. Its group cross terms are retained: for groups A and B,
  `AA + AB + BA + BB` reconstructs the total current correlation. Green–Kubo
  theory and atom-level correlation breakdown motivate this analysis
  ([5](#ref-5), [6](#ref-6), [7](#ref-7)); group attribution still depends on
  the chosen microscopic current convention ([8](#ref-8), [9](#ref-9),
  [10](#ref-10)).
- `dsf` fits a chosen positive, isolated spectral peak from dynamical spectra
  ([12](#ref-12)). The reported `gamma` uses the displayed frequency unit and
  is a fit parameter, not automatically a lifetime or thermal conductivity.
- A finite isolated molecule does not have the bulk conductivity tensor used
  here. A vacuum-containing 2D cell requires an explicit sheet/thickness
  normalization before comparing its reported W/(m·K) to other systems
  ([13](#ref-13)).
- `electrons` reimplements the transport integrals independently; it does not
  bundle, execute, or reproduce TransOpt source code. It does **not** calculate
  electron–phonon, impurity, or hopping rates from first principles. Named
  rate columns must come from a validated external calculation. This separation
  follows the scope of band-transport tools such as TransOpt [14](#ref-14)
  and Yang and co-workers' discussion of deformation-potential and full
  electron–phonon scattering [20](#ref-20), [21](#ref-21). First-principles
  scattering studies explain why a constant lifetime is insufficient in some
  systems [15](#ref-15), [16](#ref-16), [19](#ref-19).
- `renorm` reads VASP electron–phonon HDF5 gaps and checks the Fan and
  Debye–Waller arrays. It reports `E_gap(T)` and the shift from the Kohn–Sham
  gap; it does not infer lifetimes, renormalized velocities, or atom-group
  contributions. See the official [VASP gap workflow](https://vasp.at/wiki/Bandgap_renormalization_due_to_electron-phonon_coupling),
  [accumulator layout](https://vasp.at/wiki/Electron-phonon_accumulators), and
  [known issues](https://vasp.at/wiki/Known_issues). The renormalization
  studies by Ning *et al.* [22](#ref-22) and Zhao *et al.* [23](#ref-23)
  motivate temperature and band-edge checks; they do not validate this reader.
- Related work by Yang and co-workers on phonon scattering from carriers
  [24](#ref-24) and validated machine-learning potentials for half-Heusler
  lattice transport [25](#ref-25) provides future-method context. Neither
  TTEP nor a fitted force field is implemented in KappaLens.
- Main-chain/side-chain analysis is motivated by the polymer two-channel study
  of Xu *et al.* [26](#ref-26); the stacking-sensitive 2D framework study of
  Lu *et al.* [27](#ref-27) is a separate material example. These studies do
  not establish the same mechanism in every organic framework. Lu *et al.*
  is **not** a Jiong Yang group paper.

These references explain the underlying methods and their limitations. They
do **not** validate KappaLens against real VASP, Phono3py or MD outputs.

See the official [Phono3py HDF5 format](https://phonopy.github.io/phono3py/input-output-files.html),
[interband transport](https://phonopy.github.io/phono3py/inter-band-transport.html),
[LAMMPS heat flux](https://docs.lammps.org/compute_heat_flux.html), and
[LAMMPS units](https://docs.lammps.org/units.html) documentation for the
underlying conventions.

## Install and run the complete synthetic demo

Python 3.9 or newer is required. Work in an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[demo]"
python examples/demo/generate_demo.py --require-hdf5
kappalens check --config examples/demo/project.json
kappalens modes --config examples/demo/project.json
kappalens gk --config examples/demo/project.json
kappalens dsf --config examples/demo/project.json
kappalens electrons --config examples/demo/project.json
kappalens renorm --config examples/demo/project.json
kappalens thermoelectric --config examples/demo/project.json
kappalens compare --config examples/demo/project.json --stage modes
kappalens compare --config examples/demo/project.json --stage gk
kappalens compare --config examples/demo/project.json --stage electrons
```

The generated inputs and outputs are under `examples/demo/data/` and
`examples/demo/analysis_results/`; both directories are ignored by Git. If
`h5py` is unavailable, run the generator without `--require-hdf5` and run
`gk`, `dsf`, and `compare --stage gk`. The synthetic HDF5 fixtures are only a
format demonstration, **not** genuine force-constant calculations.

Run regression tests with:

```bash
python -m unittest discover -s tests -v
```

CI runs these tests and the complete generated demo on two Python versions.

## Use your own results

Create a project JSON using `examples/demo/project.json` as a syntax reference.
Paths are resolved relative to the JSON file, so the command can be called
from any working directory. Do not copy the demo's artificial confirmation
flags or physical parameters into a research calculation without checking them.

### 1. Define atom groups for `modes`

Provide an atom map and group CSV in the **Phono3py primitive-cell atom
order**. Both files need `element` and one of `atom_index_1based` or the legacy
`poscar_index_1based` columns. The group CSV also needs `group`:

```csv
atom_index_1based,element,group
1,C,framework
2,H,pendant
```

For a new atom map, `kappalens init-groups --config project.json --model NAME`
creates an `UNASSIGNED` template without guessing chemistry or overwriting an
existing file. Fill every group manually. Set
`primitive_order_matches_atom_map: true` only after checking the actual
primitive-cell order. Set `group_star_invariant: true` only if the chosen
groups are preserved by the q-star symmetries; otherwise use a full-grid
calculation. `modes` checks mesh, q-point and branch frequencies, q weights,
temperature, atom count, imaginary modes, and reconstruction of the original
conductivity. Phono3py supports several force calculators, including VASP,
QE and LAMMPS; KappaLens reads its HDF5 outputs rather than the force
calculator's raw files.

The eigenvector weight is the sum of `|e_iα|²` over a group's components of
Phono3py's normalized dynamical-matrix eigenvector. This is mass-weighted
mode character, not the physical displacement amplitude `|e_iα|²/m_i`. The
atom-group projection is KappaLens's stated diagnostic convention; the
Phono3py papers describe the upstream phonon calculation, not an endorsement
of a unique atom-owned conductivity ([1](#ref-1), [2](#ref-2)).

#### New in 0.4.0 — frequency windows and a second eigenvector input

Add the following object to a model or to the root of the project JSON.
The names refer to orthogonal unit directions in `directions_cart`. One axis
reports that direction. Two or three axes report the arithmetic mean of their
conductivity projections.

```json
{
  "mode_bands": {
    "directions": ["x", "y"],
    "edges_thz": [1, 3, 8],
    "minimum_thz": 0.0001,
    "threshold": 0.5
  }
}
```

Run `kappalens modes --config project.json`. The new `mode_bands.csv` has an
`all` row and one row per window for each group. Frequencies must exceed
`minimum_thz` (default 0). An exact edge goes into the higher window.
The summary records excluded conductivity, weights, signed terms and the
CSV digest. The regular tensor reconstruction still checks **all** modes.

- `projected_fraction_kappa` sums each mode's conductivity multiplied by
  the group's mass-weighted eigenvector character. It divides by the window
  conductivity. Group characters are averaged within degenerate blocks.
- `above_fraction_kappa` counts the **entire** conductivity of modes whose
  group character strictly exceeds the threshold (default 0.5). It uses
  the same denominator as the projection. These two diagnostics overlap.
  Never add them. A mode with character 0.4 contributes 40% of its
  conductivity to the projection and zero to the default threshold selection.
- `above_fraction_modes` and `above_fraction_heat_capacity` use star
  multiplicities. `window_fraction_kappa` compares the window to all
  retained modes. Fractions use units of one. Signed conductivities can
  produce fractions outside [0, 1]. Empty denominators yield blank fields.
- Optional Phono3py datasets provide more diagnostics. `heat_capacity` and
  `gv_by_gv` allow heat-capacity-weighted RMS projected velocities in m/s.
  With `kappa_unit_conversion` the program also reports a common-lifetime
  (1 ps) reference using the same harmonic modes. This reference removes
  lifetime variation by construction. It is a sensitivity test. `gamma`
  enables a linewidth-versus-frequency flag. Neither test proves a mechanism.

For a **primitive identity supercell only**, install
`python -m pip install -e ".[fc2]"` in a compatible Python environment.
Keep the original conductivity HDF5, group map and order confirmations.
Replace the model's `phonon_hdf5` key with the following field.

```json
{
  "primitive_fc2": {
    "poscar": "POSCAR",
    "force_constants": "fc2.hdf5",
    "identity_supercell": true
  }
}
```

Supply a full real (N, N, 3, 3) `FORCE_CONSTANTS` or HDF5 `force_constants`
dataset in eV/Å². The structure must already be primitive, in matching order,
with standard Phonopy masses and no non-analytical correction. Phonopy
diagonalizes at the stored q points. KappaLens checks element order, FC2
exchange symmetry and branch frequencies (default FC2 tolerance 2e-6 THz).
Independently verify same-element permutations. For a larger supercell,
custom masses or NAC, supply matched `phonon_hdf5` instead.
See [Phonopy conventions](https://phonopy.github.io/phonopy/formulation.html)
and the [Phono3py tensor layout](https://phonopy.github.io/phono3py/input-output-files.html).

Reconstruction now tests each component against
`0.002 × |reported| + 1e-10 × sum(|mode terms|)`. This avoids a fixed
absolute floor that could hide a missing small signal. Give each model an
optional `normalization` label to reject incompatible conventions in
`compare --stage modes`. Labels do not rescale data. Regenerate summaries
after changing inputs and check the recorded hashes and imaginary modes.

### 2. Export group heat currents for `gk`

Supply a CSV with one uniform `time_ps` **or** `time_fs` column,
`Q_total_x/y/z`, and `Q_<group>_x/y/z` for every group. These are **extensive**
heat currents, before division by volume. Use `heat_current_unit`:

| Value | Source units |
| --- | --- |
| `ev_angstrom_per_ps` | eV Å/ps, e.g. LAMMPS `units metal` |
| `kcal_per_mol_angstrom_per_fs` | (kcal/mol) Å/fs, e.g. LAMMPS `units real` |

KappaLens converts the latter using `1 kcal = 4184 J` and the exact Avogadro
and elementary-charge constants. Other units, including reduced `lj` units,
must be converted before input. Set `temperature_k`, `volume_ang3`,
`directions_cart`, `gk_blocks`, `max_lag_ps`, and an inspected `plateau_ps`
window. The CSV must satisfy `Q_total = Σ Q_group` at every sample; the
integrated group terms must reproduce the direct total. The block standard
error is a diagnostic, not proof that the integral has converged. Check the
curves, trajectory length, sampling, and plateau sensitivity
([5](#ref-5), [6](#ref-6), [11](#ref-11)).

For an MD-only system, omit `atom_map` and `groups_csv` and add, for example:

```json
"heat_current_groups": ["mainchain", "sidechain"]
```

If both a group map and this list are supplied, the names must agree. A CSV
cannot prove that the simulation assigned atoms correctly; retain the MD
group-definition script and validate its heat-flux implementation. In
particular, bonded, many-body, and long-range interactions may need a
potential-specific heat-current treatment ([8](#ref-8), [9](#ref-9),
[10](#ref-10)).
For LAMMPS, inspect its current [`compute heat/flux` guidance](https://docs.lammps.org/compute_heat_flux.html)
on per-atom stress and bonded interactions before exporting group currents.

### 3. Supply spectral data for `dsf`

Use **one** of `dsf_npz` (a trusted Dynasor sample) or `dsf_csv`. The CSV
requires `q_index,q_x,q_y,q_z,omega` and one or more spectrum columns. Every
q-point must use the same ascending frequency grid. Set `dsf_omega_unit` and
one or more `dsf_fit_windows` entries with `field`, `q_index`, `omega_min`, and
`omega_max`. The fit only accepts nonnegative auto spectra; inspect whether
the chosen window really contains a single peak ([12](#ref-12)).

### 4. Inspect and compare results

Each stage writes a `summary.json` and a CSV under
`<output_dir>/<model>/<stage>/`. Summaries include resolved source paths,
input SHA-256 hashes, method name, temperature where relevant, and directions.
`compare --stage modes` and `compare --stage gk` stay separate and require
matching temperatures and direction vectors. Group labels and their meaning
must be comparable across models. Never add the Phono3py projection to the
Green–Kubo result: they are different analyses of thermal transport.

### 5. Electronic transport, independently of phonons

`kappalens electrons --config project.json --model NAME` needs an `electronic`
section. It never calls `modes`, `gk`, `dsf`, or TransOpt. Choose one source:

- `source: "states_csv"`: one row per band/k/spin state, with columns
  `state_id,k_index,band_index,spin,energy_ev,v_x_m_s,v_y_m_s,v_z_m_s,k_weight`.
  Optional columns are `tau_s` for the `state_tau` lifetime mode and
  `k_x,k_y,k_z` for fractional coordinates. Every spin channel's unique k
  weights must sum to one, and every k/spin combination must have the same
  bands. Set `spin_degeneracy` explicitly: `2` for a nonmagnetic calculation
  without SOC, `1` for explicit spin channels or SOC spinors.
  Set `full_brillouin_zone: true` only after confirming the table contains the
  full integration grid. Irreducible k weights can also sum to one but do not
  suffice for a general tensor without symmetry rotation.
- `source: "vasp_legacy"`: specify `eigenval`, `groupvec`, `kpoints`,
  `symmetry`, and `poscar`. This adapter accepts the legacy `GROUPVEC` layout;
  standard VASP calculations do **not** necessarily create `GROUPVEC`.
  Specify `velocity_unit` as `m_per_s`, `ev_angstrom` (the derivative
  ∂E/∂k), or `custom` plus `velocity_scale_to_m_s`. Set `time_reversal`
  explicitly. The reader expands symmetry, rotates Cartesian velocities,
  and rejects incomplete, irregular, or duplicate/shifted meshes rather than
  indexing past a k-grid. Magnetic systems need a checked symmetry export;
  no time reversal is inferred from filenames. To inspect stable IDs before
  obtaining external rates, run `kappalens electron-export --config project.json
  --model NAME`; the resulting `expanded_states.csv` is also a valid
  `states_csv` input.

Use exactly one lifetime source in `relaxation`: `constant` with `tau_s`,
`state_tau` with a `tau_s` column and `temperature_k`, or `rates_csv` with a
matching `temperature_k`, `state_id`, and explicitly listed nonnegative rate
columns such as `acoustic_s_inv`, `optical_s_inv`, and `impurity_s_inv`.
Rates are combined as `τ⁻¹ = Σᵢ Γᵢ`; all included mechanisms must be listed,
and no old `TAU_fullmesh` is silently reused. The optional
`mechanism_fractions.csv` reports **transport-weighted rate fractions**, not
additive conductivity fractions. State-resolved optical rates can include
nonpolar low-energy modes that a single polar-optical-frequency model misses
in a 2D COF [16](#ref-16). EPW/Perturbo or another verified source may
produce these rates, but native output conversion and k/band alignment must
be validated separately [19](#ref-19).
The distinction between a deformation-potential approximation and full
mode-resolved electron–phonon scattering is discussed by Xi *et al.*
[20](#ref-20); Yang and co-workers' high-throughput workflow [21](#ref-21)
is a reference for screening assumptions, not a claim that this demo
calculates deformation potentials.

Set `dimensionality` explicitly to `3d` or `2d`; for a 2D sheet provide
`sheet_normal_cart`, `sheet_repeat_length_ang`, and in-plane
`electronic.directions_cart`. The output includes both vacuum-dependent 3D
values and vacuum-invariant sheet conductance/thermal conductance. Supply
either `chemical_potentials_ev`, `extra_electrons_per_cell`,
`extra_carriers_cm3` (3D) or `extra_carriers_cm2` (2D). Carrier targets require
`reference_electrons_per_cell`; the VASP adapter obtains it from EIGENVAL
`NELECT`. The band window must contain the required occupations.

Optional `state_character_csv` has `state_id` and exhaustive group weights
that sum to one per state. It reports orbital-character-weighted conductivity
as a **diagnostic**, not a unique framework/side-chain ownership or a new
scattering mechanism. Optional `transfer_fluctuations_csv` has
`time_ps,pair,transfer_ev`; it reports mean, standard deviation, and relative
fluctuation only. Those measurements can motivate a separate hopping or
transient-localization calculation, but do not identify a transport regime
on their own [17](#ref-17), [18](#ref-18).

For cross-system electron comparisons, choose an explicit
`electronic_comparison_basis`: `chemical_potential_ev`, `extra_carriers_cm3`,
or `extra_carriers_cm2`. A shared absolute chemical potential is meaningful
only if energy references are aligned. Density-based scans are generally more
useful for different chemical structures. `compare --stage electrons` checks
the basis, temperature, dimensionality, direction vectors and scan grid.

### 6. VASP electron–phonon renormalization HDF5 demo

`renorm` is a separate, read-only path. Add this to a model and run
`kappalens renorm --config project.json --model NAME`:

```json
"electron_phonon": {
  "vaspout_h5": "path/to/vaspout.h5",
  "incar": "path/to/INCAR",
  "poscar": "path/to/POSCAR",
  "kpoints": "path/to/KPOINTS",
  "outcar": "path/to/OUTCAR",
  "accumulator": 1
}
```

`incar` is optional if the HDF5 file contains a readable `/original/incar`.
If both are present, relevant settings must agree. Optional `outcar` checks
the independently printed VASP version and completed-run footer.
Optional `poscar` and `kpoints` must match the originals embedded in the HDF5
file (apart from line endings and final blank lines). These checks never copy
the input contents to the output report.
`accumulator` is optional
only when there is exactly one `self_energy_N` group. If the gap has more than
one channel, set zero-based `gap_channel`; if the temperature axis is
ambiguous, set zero-based `temperature_axis`. The reader checks VASP version,
spin and symmetry settings, complete Fan/Debye–Waller arrays, temperatures,
band count, broadening and gap shapes. It blocks VASP 6.5.0/6.5.1 `ISPIN=2`
results because of [known issues 54 and 65](https://vasp.at/wiki/Known_issues), and
requires `ISYM=0` for magnetic demo results because of open issue 109.
`summary.json`, `gaps.csv` and `report.md` appear under
`analysis_results/NAME/renorm/`. A 0 K row gives the zero-point gap shift.

The synthetic generator makes `vaspout-synthetic.h5` in each toy model's
ignored data directory. It demonstrates the documented layout and rejection
checks; it is **not** an actual VASP output or a compatibility validation
against one. The first real output must be checked against VASP or py4vasp,
then convergence in supercell size, k/q meshes, ENCUT, band sums and
broadening must be established separately. The Fan/Debye–Waller arrays are
checked for shape and finite values; the demo does not assign their individual
contributions to a gap without validated band-edge mapping. It also does not
feed corrected gaps into `electrons`, which still uses its explicit state and
lifetime inputs. `vaspout.h5` may contain licensed POTCAR contents: do not
publish an unredacted real file. [VASP HDF5 guidance](https://vasp.at/wiki/Vaspout.h5).
Examples by Yang and co-workers show why the temperature, band edge, and
electronic state being compared matter [22](#ref-22), [23](#ref-23); a gap
shift alone is not a corrected mobility or electronic thermal conductivity.

### 7. Join electronic and lattice estimates only when comparable

`kappalens thermoelectric --config project.json --model NAME` reads completed
results; it never reruns either calculation. Set `thermoelectric.lattice_stage`
to `modes` or `gk`, `lattice_dimensionality` to match the electronic result,
and `same_cell_normalization_verified: true` only after checking the source
cells and units. A 2D project also needs a matching
`lattice_sheet_repeat_length_ang`. It rejects mismatched temperatures,
directions, 2D repeat lengths and available GK volumes. `modes` supplies
**intraband-only** lattice conductivity, so its reported `ZT` is labelled a
proxy; omitted Wigner/interband transport can change the denominator. The GK
result includes only its lattice block standard error, not electronic-model
uncertainty. No electronic rate is mistaken for a phonon lifetime.

## Development and release status

This is version **0.4.0**, an alpha demo. The repository contains synthetic
tests and CI; any new reader or scientific interpretation should be validated
against real, independently checked software outputs before publication of a
material result. Contributions and issue reports should include a minimal
**synthetic or shareable** reproducer rather than unpublished research data.

Licensed under [MIT](LICENSE).

---

# 中文说明

**KappaLens：晶格与电子输运可独立运行、可核查的后处理程序**

KappaLens 读取已有的 Phono3py 热导结果、分组热流时间序列和振动谱数据。它
还可单独读取电子态、速度和弛豫时间，计算电子输运张量。它不会提交第一性原理
或分子动力学任务，也不会自动生成势函数。程序中的“分组贡献”
必须结合所用方法解释，不能理解为每个原子具有唯一、独立的热导率。

本仓库是可公开的**演示版**。`examples/demo/generate_demo.py` 生成两个完全合成的
玩具体系；原子表、热流、频谱和可选的 HDF5 文件均不对应真实材料。本仓库不含
任何研究结构、实际计算数据、论文稿件或服务器配置。

## 功能与适用范围

| 命令 | 输入 | 结果与含义 |
| --- | --- | --- |
| `modes` | Phono3py 的 `kappa-*.hdf5`、`phonon-*.hdf5`、原子分组表 | 逐模态原子组权重与带内热导投影；表示导热模态的原子组特征 |
| `gk` | 总热流和各组热流的时间序列 | Green–Kubo 自关联、全部有序交叉关联、积分曲线与分块标准误 |
| `dsf` | Dynasor NPZ 或频谱 CSV | 指定峰的阻尼振子拟合参数；峰宽本身不是热导率 |
| `compare` | 多个体系已经完成的结果 | 同一方法下的分组表和体系间差值 |
| `electron-export` | 旧式 VASP `EIGENVAL/GROUPVEC` 等文件 | 核查后展开为带稳定编号的全 k 网格电子态表 |
| `electrons` | 电子能量、速度及一种寿命来源 | 电导、Seebeck、电子热导的完整张量和载流子扫描 |
| `renorm` | VASP `vaspout.h5` 中的电声自能与带隙 | 检查版本和数据对应关系，生成带隙随温度变化的报告；不计算电输运 |
| `thermoelectric` | 分别完成的电子与晶格结果 | 在维度和单位一致时合并为功率因子与条件性 `ZT` |

原子组名称可以是 `framework`/`pendant`、`mainchain`/`sidechain` 等，不要求
某一组必须叫 `backbone`。对声子模态，每个原胞原子必须恰好归入一个组；仅做
MD 的 Green–Kubo 分析时可以直接指定 `heat_current_groups`，无需声子原子表。

`modes` 适用于具有一致的 Phono3py 热导和本征矢输出的**周期晶体**
([1](#ref-1), [2](#ref-2))，当前只投影 `mode_kappa` 对应的带内部分，
不能声称覆盖 Wigner 带间项 ([3](#ref-3), [4](#ref-4))。`gk` 可用于
有序或无序 MD 体系，但前提是势函数、逐原子能量与应力定义、热流、轨迹和体积
已得到验证 ([5](#ref-5), [6](#ref-6), [7](#ref-7), [8](#ref-8),
[9](#ref-9), [10](#ref-10))。有限孤立分子没有这里使用的体相热导张量；
含真空二维晶胞的 W/(m·K) 数值也需先明确片层厚度或面热导归一化
([13](#ref-13))。这些文献说明方法背景与限制，**不等于** KappaLens 已经通过
真实 VASP、Phono3py 或 MD 数据的验证。

## 安装并运行完整的合成示例

需要 Python 3.9 或更新版本，建议使用独立虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[demo]"
python examples/demo/generate_demo.py --require-hdf5
kappalens check --config examples/demo/project.json
kappalens modes --config examples/demo/project.json
kappalens gk --config examples/demo/project.json
kappalens dsf --config examples/demo/project.json
kappalens electrons --config examples/demo/project.json
kappalens renorm --config examples/demo/project.json
kappalens thermoelectric --config examples/demo/project.json
kappalens compare --config examples/demo/project.json --stage modes
kappalens compare --config examples/demo/project.json --stage gk
kappalens compare --config examples/demo/project.json --stage electrons
```

输入和结果分别生成在 `examples/demo/data/` 与
`examples/demo/analysis_results/`，这两个目录不会上传到 Git。如果尚未安装
`h5py`，可不加 `--require-hdf5` 运行生成器，先体验 `gk`、`dsf` 以及
`electrons`、`compare --stage gk/electrons`。演示 HDF5 只是用于验证文件接口，**不是**真正由
力常数计算得到的声子结果。

运行测试：

```bash
python -m unittest discover -s tests -v
```

## 使用自己的计算结果

以 `examples/demo/project.json` 为语法示例建立新的配置文件。相对路径以
**配置文件所在目录**为基准，与敲命令时所在目录无关。演示文件里的温度、体积、
方向和确认标志都是人工设定，不能直接套用于真实材料。

### 声子模态的原子分组

`atom_map` 与 `groups_csv` 必须采用 **Phono3py 原胞中的原子顺序**。
两者需要 `element` 以及 `atom_index_1based` 列；旧格式
`poscar_index_1based` 也可读取。分组表另需 `group` 列。可先运行：

```bash
kappalens init-groups --config project.json --model NAME
```

程序会生成标记为 `UNASSIGNED` 的模板，不会猜测化学归属，也不会覆盖已有
分组表。请逐原子填写。核对原胞顺序后才能将
`primitive_order_matches_atom_map` 设为 `true`；确认对称星操作不交换原子组
后才能将 `group_star_invariant` 设为 `true`，否则应使用完整 q 网格。
程序会检查网格、q 点、频率、权重、温度、原子数、虚频，以及投影能否还原
源文件中的带内热导。

使用的权重是组内本征矢分量 `|e_iα|²` 的和，表示质量加权坐标下的模态特征，
不同于物理位移平方 `|e_iα|²/m_i`。Phono3py 可接入多种力计算器；KappaLens
读取的是其 HDF5 结果，而不是各计算器原始输出。这个分组投影是 KappaLens
明确采用的一种诊断约定，不能把原始 Phono3py 文献理解为认可“原子独有热导率”
([1](#ref-1), [2](#ref-2))。

#### 0.4.0 新增频段分析与原胞二阶力常数输入

在项目或模型中加入上方的 `mode_bands` 配置，运行
`kappalens modes --config project.json`。指定多个正交方向时，程序取各方向
热导率的算术平均值。新增的 `mode_bands.csv` 按原子组列出全部保留模式和各频段
的统计结果。仅保留严格高于 `minimum_thz` 的频率，恰好落在分界点的模式
进入较高的频段。原有总热导率核对仍覆盖全部模式。

- `projected_fraction_kappa` 将每个模式的热导率乘以该组的质量加权
  本征矢权重，求和后除以该频段总热导率。
- `above_fraction_kappa` 只选权重严格超过阈值的模式，将入选模式的完整
  热导率求和后除以同一分母。例如，权重为 0.4 的模式在前者中按 40% 计入，
  在默认阈值 0.5 下不入选后者。两项含义不同，不能相加。
- 份额以 1 表示整体。分母为零或缺少可选数据时，对应字段留空。若有负贡献，
  份额可超出 0 到 1 的范围。热容、群速度平方、单位换算系数和线宽可分别
  支持热容份额、均方根群速度、统一寿命 1 ps 的对照和宽峰检查。统一寿命
  仅用于分析对寿命选择的敏感性。

如缺少声子本征矢文件，可安装 `python -m pip install -e ".[fc2]"`，
在模型中用上方的 `primitive_fc2` 替换 `phonon_hdf5`。仍需提供热导率文件。
此入口只适用原胞与超胞相同、默认原子质量且无非解析修正的情况。二阶力常数
支持完整的 `FORCE_CONSTANTS` 或 HDF5 格式，单位为 eV/Å²。请独立核实同种
元素的原子顺序。程序对照每条分支频率，默认容差为 2×10⁻⁶ THz。
新版按分量检查模态求和误差，容差随信号大小及各项绝对值之和缩放。
可在模型中写明 `normalization` 以检查比较时归一化约定是否一致。该标签
不会转换厚度或热导率。

### 分组热流与 Green–Kubo

CSV 需要等间隔的 `time_ps` 或 `time_fs` 列、`Q_total_x/y/z`，以及各组的
`Q_<group>_x/y/z`。热流必须是**未除体积**的总热流。`heat_current_unit`
支持 `ev_angstrom_per_ps`（例如 LAMMPS `metal`）和
`kcal_per_mol_angstrom_per_fs`（例如 LAMMPS `real`）；约化 `lj` 等其他单位
需要先转换。配置中还要填写 `temperature_k`、`volume_ang3`、
`directions_cart`、`gk_blocks`、`max_lag_ps` 和检查过的 `plateau_ps` 区间。

程序要求每一帧 `Q_total = Σ Q_group`，并要求全部组间积分之和还原直接
计算的总积分。输出的分块标准误只是诊断指标，仍需检查积分平台、轨迹长度和
采样收敛 ([5](#ref-5), [6](#ref-6), [7](#ref-7), [11](#ref-11))。只做 MD 时可省去
`atom_map` 和 `groups_csv`，改用
`"heat_current_groups": ["mainchain", "sidechain"]`。CSV 无法证明 MD 引擎
给原子分组正确，因此应保存分组脚本，并验证所用势函数的热流实现；成键、多体
和长程相互作用尤其需要检查 ([8](#ref-8), [9](#ref-9), [10](#ref-10))。
使用 LAMMPS 时还应
核对其 [`compute heat/flux` 官方说明](https://docs.lammps.org/compute_heat_flux.html)
中关于逐原子应力和成键项的提示。

### 振动谱与结构间比较

`dsf` 输入选择 `dsf_npz`（可信的 Dynasor 样本）或 `dsf_csv`，不能同时
设置。CSV 需要 `q_index,q_x,q_y,q_z,omega` 及至少一列频谱。每个 q 点
应采用相同的递增频率网格；配置中需给出 `dsf_omega_unit` 和包含
`field`、`q_index`、`omega_min`、`omega_max` 的拟合窗口。先检查窗口确实
只有一个可辨识的非负自谱峰 ([12](#ref-12))。

每个阶段在 `<output_dir>/<model>/<stage>/` 输出 CSV 和 `summary.json`，
后者记录源路径、SHA-256、方法、温度及方向。`compare` 分别对 `modes` 和
`gk` 运行；两者是不同的分析方法，**不可直接相加**。跨材料比较时还须保持
组定义、温度、方向和体积约定一致。

### 独立的电子输运模块

新模块独立实现电子玻尔兹曼弛豫时间近似，没有复制、打包或调用 TransOpt
源码；可参阅杨炯老师参与的 TransOpt 论文及电声输运综述
([14](#ref-14), [20](#ref-20))。原先的 `modes/gk/dsf` 命令及其输入格式不受影响。它用**矩阵运算**
处理非对角张量，先汇总自旋通道的输运矩再求 Seebeck 与电子热导，不再按
张量元素各自相乘。旧式 VASP 读取器检查完整 k 网格与对称性，并要求用户
明确声明速度单位、自旋简并和是否使用时间反演。标准 VASP 输出未必含有
`GROUPVEC`；所用 VASP 补丁与该文件单位需要单独核对。

最通用的输入是 `states_csv`：每个电子态一行，含
`state_id,k_index,band_index,spin,energy_ev,v_x_m_s,v_y_m_s,v_z_m_s,k_weight`。
确认覆盖完整布里渊区后才设置 `full_brillouin_zone: true`；仅有权重和为一的
不可约 k 网格不能直接用于一般输运张量。
也可选 `source: "vasp_legacy"`，提供 `eigenval/groupvec/kpoints/symmetry/poscar`；
先执行 `electron-export` 检查全网格状态编号，再用这些编号制作外部
散射率表。`relaxation` 只能选恒定 `tau_s`、每态 `tau_s`，或按 `state_id`
列出的多机制散射率。声学、光学、杂质等列可**分别**输入，程序按总散射率
求寿命；它目前**不会根据能带自动生成这些物理散射率**，也不会暗中读取旧的
`TAU_fullmesh`。低能非极性光学模对二维 COF 可能重要，不能拿单频极性模型
代替所有光学模 ([16](#ref-16))。

二维模型须写明 `dimensionality: "2d"`、片层法向与周期重复长度，输出
面内片电导和片热导，防止改变真空层时直接比较含真空的 W/(m·K)。载流子
扫描可以指定化学势、每晶胞多出的电子数，或三维 `cm⁻³` / 二维 `cm⁻²`
浓度；跨不同结构比较时优先使用可比的浓度，并检查能量零点。可选的
`state_character_csv` 只提供框架/侧链轨道特征的**投影诊断**，并非唯一
可分割的电导；`transfer_fluctuations_csv` 只报告转移积分的波动幅度，
不会凭这一指标宣称已算出跳跃或瞬态局域化迁移率 ([17](#ref-17),
[18](#ref-18))。

电子结果与晶格结果可以分别使用。需要合并时，先完成 `electrons` 和
`modes` 或 `gk`，再运行 `thermoelectric`。配置必须明确确认两部分温度、
方向、晶胞体积及二维厚度约定一致。`modes` 的晶格热导只含带内部分，
相应 `ZT` 标记为近似指标，不能冒充包含 Wigner 带间贡献的完整结果。
英文部分提供了完整 JSON 字段和输出含义。

`renorm` 是独立入口。在每个模型下配置 `electron_phonon.vaspout_h5`，可再指定
`incar`、`poscar`、`kpoints`、`outcar` 和自能累加器编号 `accumulator`。提供
`poscar` / `kpoints` 时核对 HDF5 内的原始输入文本；提供 `outcar` 时额外核对
版本与正常结束标记。报告不会复制输入结构。输出为 `renorm/summary.json`、
`gaps.csv` 和 `report.md`，列出 Kohn–Sham 带隙、重整化带隙及 meV 修正。
它检查 Fan/Debye–Waller 数据、温度与版本，但不会把带隙修正自动当作电子
寿命或速度。**VASP 6.5.0/6.5.1 的 `ISPIN=2` 电声结果会被拒绝**；磁性
体系的示例还要求 `ISYM=0`。这对应 VASP 官方[已知问题](https://vasp.at/wiki/Known_issues)。
合成 HDF5 仅供接口演示，真实文件仍需与 VASP/py4vasp 核对并完成收敛检查。
真实 `vaspout.h5` 可能包含有许可证限制的 POTCAR 内容，不能直接上传公开仓库。
带隙温度变化的研究背景见杨炯老师参与的填充方钴矿和二维材料论文
([22](#ref-22), [23](#ref-23))；这些论文不能替代本程序对真实 VASP 输出的
独立验证。杨老师团队的 TTEP 与 HH130 论文
([24](#ref-24), [25](#ref-25)) 是后续载流子-声子散射和机器学习势研究的
参考，本 demo 未实现这些方法。主链/侧链热输运的对照背景见
[Xu *et al.*](#ref-26)；侧链改变堆垛与电输运的二维框架实例见
[Lu *et al.*](#ref-27)，后者**不是**杨炯老师课题组论文。

## 开发状态

当前版本 **0.4.0** 为演示版，含合成测试和 CI。真实材料的科学结果仍需使用
独立核验过的输出进行验证。提交问题或改进建议时请使用合成或可公开的最小
示例，不要上传尚未公开的研究数据。

授权协议：[MIT](LICENSE)。

## References / 参考文献

The papers below support the method descriptions and cautions above; they are
not validation results for this demo. 使用真实结果撰写论文时，还应按实际使用的
计算软件及其版本要求引用原始方法与软件论文。

- <a id="ref-1"></a>**[1]** Togo, A., Chaput, L. & Tanaka, I. “Distributions of phonon lifetimes in Brillouin zones.” *Physical Review B* **91**, 094306 (2015). [doi:10.1103/PhysRevB.91.094306](https://doi.org/10.1103/PhysRevB.91.094306). Phono3py thermal-transport method.
- <a id="ref-2"></a>**[2]** Togo, A., Chaput, L., Tadano, T. & Tanaka, I. “Implementation strategies in phonopy and phono3py.” *Journal of Physics: Condensed Matter* **35**, 353001 (2023). [doi:10.1088/1361-648X/acd831](https://doi.org/10.1088/1361-648X/acd831). Software methods and data conventions.
- <a id="ref-3"></a>**[3]** Simoncelli, M., Marzari, N. & Mauri, F. “Unified theory of thermal transport in crystals and glasses.” *Nature Physics* **15**, 809–813 (2019). [doi:10.1038/s41567-019-0520-x](https://doi.org/10.1038/s41567-019-0520-x). Interband/coherence context.
- <a id="ref-4"></a>**[4]** Simoncelli, M., Marzari, N. & Mauri, F. “Wigner formulation of thermal transport in solids.” *Physical Review X* **12**, 041011 (2022). [doi:10.1103/PhysRevX.12.041011](https://doi.org/10.1103/PhysRevX.12.041011). Limits of an intraband-only interpretation.
- <a id="ref-5"></a>**[5]** Green, M. S. “Markoff random processes and the statistical mechanics of time-dependent phenomena. II. Irreversible processes in fluids.” *Journal of Chemical Physics* **22**, 398–413 (1954). [doi:10.1063/1.1740082](https://doi.org/10.1063/1.1740082). Correlation-function foundation.
- <a id="ref-6"></a>**[6]** Kubo, R. “Statistical-mechanical theory of irreversible processes. I.” *Journal of the Physical Society of Japan* **12**, 570–586 (1957). [doi:10.1143/JPSJ.12.570](https://doi.org/10.1143/JPSJ.12.570). Linear response and Green–Kubo foundation.
- <a id="ref-7"></a>**[7]** Manjunatha, L., Takamatsu, H. & Cannon, J. J. “Atomic-level breakdown of Green–Kubo relations provides new insight into the mechanisms of thermal conduction.” *Scientific Reports* **11**, 5597 (2021). [doi:10.1038/s41598-021-84446-9](https://doi.org/10.1038/s41598-021-84446-9). Example of current cross-correlation breakdown in molecular systems; not a validation of KappaLens.
- <a id="ref-8"></a>**[8]** Ercole, L., Marcolongo, A., Umari, P. & Baroni, S. “Gauge invariance of thermal transport coefficients.” *Journal of Low Temperature Physics* **185**, 79–86 (2016). [doi:10.1007/s10909-016-1617-6](https://doi.org/10.1007/s10909-016-1617-6). Microscopic-current convention and interpretation.
- <a id="ref-9"></a>**[9]** Fan, Z. *et al.* “Force and heat current formulas for many-body potentials in molecular dynamics simulations with applications to thermal conductivity calculations.” *Physical Review B* **92**, 094301 (2015). [doi:10.1103/PhysRevB.92.094301](https://doi.org/10.1103/PhysRevB.92.094301). Many-body heat-current formulas.
- <a id="ref-10"></a>**[10]** Surblys, D., Matsubara, H., Kikugawa, G. & Ohara, T. “Application of atomic stress to compute heat flux via molecular dynamics for systems with many-body interactions.” *Physical Review E* **99**, 051301(R) (2019). [doi:10.1103/PhysRevE.99.051301](https://doi.org/10.1103/PhysRevE.99.051301). Bonded/many-body stress caveat.
- <a id="ref-11"></a>**[11]** Ercole, L., Marcolongo, A. & Baroni, S. “Accurate thermal conductivities from optimally short molecular dynamics simulations.” *Scientific Reports* **7**, 15835 (2017). [doi:10.1038/s41598-017-15843-2](https://doi.org/10.1038/s41598-017-15843-2). Green–Kubo estimation and uncertainty context.
- <a id="ref-12"></a>**[12]** Fransson, E., Slabanja, M., Erhart, P. & Wahnström, G. “dynasor—A tool for extracting dynamical structure factors and current correlation functions from molecular dynamics simulations.” *Advanced Theory and Simulations* **4**, 2000240 (2021). [doi:10.1002/adts.202000240](https://doi.org/10.1002/adts.202000240). Spectral analysis context.
- <a id="ref-13"></a>**[13]** Wu, X. *et al.* “How to characterize thermal transport capability of 2D materials fairly? Sheet thermal conductance and the choice of thickness.” *Chemical Physics Letters* **669**, 233–237 (2017). [doi:10.1016/j.cplett.2016.12.054](https://doi.org/10.1016/j.cplett.2016.12.054). Thickness convention for 2D comparisons.
- <a id="ref-14"></a>**[14]** Li, X., Zhang, Z., Xi, J., Singh, D. J., Sheng, Y., Yang, J. & Zhang, W. “TransOpt. A code to solve electrical transport properties of semiconductors in constant electron–phonon coupling approximation.” *Computational Materials Science* **186**, 110074 (2021). [doi:10.1016/j.commatsci.2020.110074](https://doi.org/10.1016/j.commatsci.2020.110074). Yang-group software comparison; no TransOpt code is included.
- <a id="ref-15"></a>**[15]** Ganose, A. M. *et al.* “Efficient calculation of carrier scattering rates from first principles.” *Nature Communications* **12**, 2222 (2021). [doi:10.1038/s41467-021-22440-5](https://doi.org/10.1038/s41467-021-22440-5). Anisotropic scattering and the limits of constant lifetime models.
- <a id="ref-16"></a>**[16]** “Phonon-Limited Electron Transport in a Highly Conductive Two-Dimensional Covalent Organic Framework: A Computational Study.” *Journal of Physical Chemistry C* **126**, 20127–20134 (2022). [doi:10.1021/acs.jpcc.2c06211](https://doi.org/10.1021/acs.jpcc.2c06211). Mode-resolved optical-phonon scattering in a 2D COF.
- <a id="ref-17"></a>**[17]** Hutsch, S. & Ortmann, F. “Impact of heteroatoms and chemical functionalisation on crystal structure and carrier mobility of organic semiconductors.” *npj Computational Materials* **10**, 206 (2024). [doi:10.1038/s41524-024-01397-1](https://doi.org/10.1038/s41524-024-01397-1). Dynamic-disorder context.
- <a id="ref-18"></a>**[18]** “Intuitive and Efficient Approach to Determine the Band Structure of Covalent Organic Frameworks from Their Chemical Constituents.” *Journal of Chemical Theory and Computation* (2024). [doi:10.1021/acs.jctc.3c01302](https://doi.org/10.1021/acs.jctc.3c01302). Localized representation and alternative transport regimes in soft COFs.
- <a id="ref-19"></a>**[19]** “Perturbo: A software package for ab initio electron–phonon interactions, charge transport and ultrafast dynamics.” *Computer Physics Communications* **264**, 107970 (2021). [doi:10.1016/j.cpc.2021.107970](https://doi.org/10.1016/j.cpc.2021.107970). External state-resolved scattering and iterative BTE comparison.
- <a id="ref-20"></a>**[20]** Xi, J., Zhu, Z., Xi, L. & Yang, J. “Perspective of the electron–phonon interaction on the electrical transport in thermoelectric/electronic materials.” *Applied Physics Letters* **120**, 190503 (2022). [doi:10.1063/5.0089987](https://doi.org/10.1063/5.0089987). Yang-group perspective on approximate versus full electron–phonon scattering; context, not an implemented solver.
- <a id="ref-21"></a>**[21]** Jin, Y., Wang, X., Yao, M., Qiu, D., Singh, D. J., Xi, J., Yang, J. & Xi, L. “High-throughput deformation potential and electrical transport calculations.” *npj Computational Materials* **9**, 190 (2023). [doi:10.1038/s41524-023-01153-x](https://doi.org/10.1038/s41524-023-01153-x). Yang-group screening method; KappaLens does not calculate deformation potentials.
- <a id="ref-22"></a>**[22]** Ning, J., Lei, W., Yang, J. & Xi, J. “First-principles study of the temperature-induced band renormalization in thermoelectric filled skutterudites.” *Physical Chemistry Chemical Physics* **25**, 26006–26013 (2023). [doi:10.1039/D3CP03596D](https://doi.org/10.1039/D3CP03596D). Yang-group example of temperature-dependent band renormalization and state linewidths.
- <a id="ref-23"></a>**[23]** Zhao, Y., Li, Y., Xi, J. & Yang, J. “Significant temperature tunability of the band gap in two-dimensional materials.” *Computational Materials Today* **5**, 100019 (2025). [doi:10.1016/j.commt.2024.100019](https://doi.org/10.1016/j.commt.2024.100019). Yang-group 2D example showing band-edge and wave-vector dependence of thermal gap shifts.
- <a id="ref-24"></a>**[24]** Dai, S., Gan, L., Xi, J. & Yang, J. “TTEP: A code for efficient calculation of the thermal transport from constant electron-phonon coupling approximation.” *Computational Materials Science* **244**, 113190 (2024). [doi:10.1016/j.commatsci.2024.113190](https://doi.org/10.1016/j.commatsci.2024.113190). Yang-group phonon-transport method with approximate carrier–phonon scattering; not implemented here.
- <a id="ref-25"></a>**[25]** Yang, Y., Lin, Y., Dai, S., Zhu, Y., Xi, J., Xi, L., Gu, X., Singh, D. J., Zhang, W. & Yang, J. “HH130: a standardized database of machine learning interatomic potentials, datasets, and its applications in the thermal transport of half-Heusler thermoelectrics.” *Digital Discovery* **3**, 2201–2210 (2024). [doi:10.1039/D4DD00240G](https://doi.org/10.1039/D4DD00240G). Yang-group validation and higher-order-scattering context; its half-Heusler potentials are not COF potentials.
- <a id="ref-26"></a>**[26]** Xu, C., Wang, D., Zhu, Z. *et al.* “Understanding thermal transport in polymer semiconductors via two-channel mechanism.” *Nature Communications* **16**, 11545 (2025). [doi:10.1038/s41467-025-66720-w](https://doi.org/10.1038/s41467-025-66720-w). Main-chain/side-chain thermal-transport motivation in polymers; not a universal COF result or a Yang-group paper.
- <a id="ref-27"></a>**[27]** Lu, Y. *et al.* “Tunable Charge Transport and Spin Dynamics in Two-Dimensional Conjugated Metal–Organic Frameworks.” *Journal of the American Chemical Society* **146**, 2574–2582 (2024). [doi:10.1021/jacs.3c11172](https://doi.org/10.1021/jacs.3c11172). Stacking and side-group material context; authored by Yang Lu and collaborators, not Jiong Yang.

Software format details should be checked against the current [Phono3py HDF5 documentation](https://phonopy.github.io/phono3py/input-output-files.html), [Phono3py citation guidance](https://phonopy.github.io/phono3py/citation.html), and [LAMMPS heat-flux documentation](https://docs.lammps.org/compute_heat_flux.html).
