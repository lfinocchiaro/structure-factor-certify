# StructureFactorCertify

Package used to produce numerical results and plots for the project "Convergent hierarchy of bounds for the structure factor of spin systems".

We acknowledge the use of generative AI (Anthropic Claude Opus 5.5) for building the package from unpolished code and notes. While most functionalities were working in our test environment before giving it to the AI, the optimizations found by the agent (the `symmetries.jl` part) allowed for considerable speed-up for the plot generation. 

## Package layout

This repository follows a standard Julia package structure:

- `Project.toml` — package metadata and test targets
- `src/` — package source code
  - `pauli.jl` — `PauliMonomial`, `PauliPolynomial`
  - `interactions.jl` — interactions, lattices, Hamiltonians. Chains: TFIM, XY, Heisenberg; square lattice: TFIM, Heisenberg, J₁-J₂ Heisenberg. A square-lattice model is defined by the terms attached to one site (`site_terms`), from which follow its Hamiltonian on a window, its energy per site (`energy_density`) and its interaction graph (`bond_offsets`), whose connected sets give the `"contiguous"` basis
  - `symmetries.jl` — detection of time reversal and global Z₂ symmetries
  - `moment_map.jl` — moment variables ρ(Q), created lazily, and symmetry-blocked PSD constraints
  - `relaxation.jl` — `Relaxation` parameters, KMS conditions, construction of the SDP. The moment basis is `basis = Full(d)` (all Pauli strings of degree ≤ d), `Contiguous(d)` (strings within d consecutive sites, or on connected sets of ≤ d sites in 2D), or a union such as `[Full(2), Contiguous(3)]`; `Relaxation(; L, d, basis = "full")` is the same as `basis = Full(d)`, and `basis_size(system, L, basis)` gives the size of the moment matrix before solving
  - `string_operators.jl` — string operators of arXiv:2606.06584 (`Relaxation(...; string_op = true)`), which exclude domain walls in 1D symmetry-broken phases
  - `reduced_density_matrix.jl` — PSD reduced density matrices on the placements of shapes of sites (`Relaxation(...; rdm_shape)`): k-site segments or k×k squares (`k`), rectangles (`(w, h)`), named shapes of `RDM_SHAPES` (`:plus`), and combinations (`[2, :plus]`)
  - `problems/` — `GS_Energy_Problem`, `GS_Observable_Problem`, `StructureFactor_Problem`, and the test functions of the structure factor: `tf_dirichlet`, `tf_point_mass`, `tf_fejer`, `tf_jackson`, `tf_custom`, `tf_single_correlator`. The Fejér and Jackson kernels of order N, `tf_fejer(N, p₀)` and `tf_jackson(N, p₀)`, are non-negative and normalized to peak 1. Compared with the Fejér kernel, the Jackson kernel has much lighter tails, so a sharp feature such as a Bragg peak leaks less to other momenta. Its bias on a smooth structure factor is also O(1/N²) instead of O(1/N). The price is a slightly wider central peak. Reference: A. Weiße, G. Wellein, A. Alvermann, H. Fehske, *The kernel polynomial method*, Rev. Mod. Phys. **78**, 275 (2006), Sec. II.C.3
- `examples/` — runnable example scripts (own environment, with the solvers and Plots)
  - `chains_1d_plots.jl` — certified bounds vs exact thermodynamic-limit values, for the 1D TFIM (`:TFIM`, field g, Fejér test function at p₀ = 0) and the XY chain (`:XY`, anisotropy γ, p₀ = 1/2): exact correlators ⟨Z₀Z_x⟩ (free fermions) and figures, `table_theoretical`, SDP bounds `table_numerical`, joint plot `plot_bounds_vs_theory`, and `figure_correlator_vs_g`
  - `sf_sweep.jl` — smoothed structure factor (f̂ ⋆ φ̂_N)(p) against p ∈ [0, 1/2]: exact values and certified bounds for several N and levels (L, d). The test function is chosen with `kernel = :fejer` (default) or `kernel = :jackson`.
    - `sf_sweep_table` writes the table `plots/tables/sf_sweep_<model>_<θ>_<date>.csv`, or `plots/tables/sf_sweep_jackson_<model>_<θ>_<date>.csv` for the Jackson kernel.
    - Figures: `plot_sf_sweep` (one table), `plot_sf_sweep_stack` (one row per value of the parameter), `plot_sf_sweep_compare` (Fejér against Jackson) and `plot_sf_sweep_gaps` (widths of the bands).
    - With `normalization = :area`, the test function is rescaled to area 1 (φ_N(0) = 1), so that the curves of every N and kernel are smoothings of f̂ with the same normalization. The default `:peak` keeps φ̂_N(0) = 1.
- `runs/main.jl` — long computations, meant for a remote machine. Every step of `RUN` set to `true` is run, its tables go to `plots/tables/` and its figures to `plots/1d/` or `plots/2d/`, and all the output goes to `runs/mainDDMM.log`. The steps `sf_sweep` and `sf_sweep_jackson` run the same structure-factor sweeps (g = 0.5, 1, 1.5, N = 4, 5, 6, L = 11, 13) with the two kernels, then draw the comparison figures
- `notebooks/` — `structure_factor_figures.ipynb`: all the figures with some context (structure factor, Fejér test functions, exact overlaps, certified bounds with and without string operators, structure-factor sweep, and in section 5 the sweeps with Jackson test functions compared with the Fejér ones), drawn from the latest tables of `plots/tables/` without solving any SDP; `square_lattice_tests.ipynb`: square-lattice models in the thermodynamic limit (certified bounds on the energy per site and on correlators against known values, symmetry checks, bounds at several levels of the relaxation with and without the 2×2 reduced density matrix, and a sweep of the transverse field of the TFIM). The bounds at several levels and the sweep are stored in `plots/tables/table_square_levels_<date>.csv` and `plots/tables/table_square_TFIM_X_<date>.csv`, and the figures are drawn from the latest table of each kind
- `plots/` — generated files
  - `tables/` — all the data tables (`.csv`)
  - `1d/` — figures of the chains (`.png`): bounds vs exact values, structure-factor sweeps, two-time correlators
  - `2d/` — figures of the square lattice (`.png`)
- `test/` — unit tests (require a Mosek license)

## Quick start

```julia
using StructureFactorCertify
using Dualization, Mosek, MosekTools

system = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5))
prob   = StructureFactor_Problem(system, tf_single_correlator(1))   # bounds on ⟨Z₀Z₁⟩
relax  = Relaxation(L = 5, basis = Full(2), kms = CommutatorKMS())  # or AnticommutatorKMS(); basis = [Full(2), Contiguous(3)], ...

(lo, hi), model = compute_bounds(prob, relax; optimizer = Dualization.dual_optimizer(Mosek.Optimizer))
```

To run the examples, from the repository root:

```bash
julia --project=examples -e "using Pkg; Pkg.instantiate()"
julia --project=examples examples/structure_factor.jl
```

To produce the plots and tables for one model (here XY), in `julia --project=examples` from the repository root:

```julia
include("examples/chains_1d_plots.jl")
table_theoretical(:XY); figure_panels(:XY)
table_numerical(:XY; verbose = true)
plot_bounds_vs_theory(:XY)
```

A small structure-factor sweep with the Jackson kernel (a few minutes), drawn with the area normalization:

```julia
include("examples/sf_sweep.jl")
sf_sweep_table(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5)); kernel = :jackson, N_list = [4], Ld_list = [(9, 2)])
plot_sf_sweep(; kernel = :jackson, normalization = :area)
```

The long runs, from the repository root (`nohup ... &` to detach them):

```bash
julia --project=examples runs/main.jl
```

